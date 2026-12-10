"""Zero-shot graph replay of the frozen Step 3A text pruner."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path


HEAD_SHA = "ca1a836dddfda30557a6843512f6ff990bce339eb9adb98cbb2c3536da40d502"
GRAPH_COHORT_LF_SHA = "2b6398ae2462b727366ffd48edad9ce8eb81d0748cddd4a5dc1ee45bd9f7fd4a"
DOMAIN = "graph_pathfinding"
FORMAT = r"Show a brief derivation and put the final space-separated node path inside \boxed{...}."
CUE, CUTOFF, THRESHOLD = "Let's", 256, .25


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows, key="problem_id"):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return result


def graph_tasks(project):
    path = project / "sources" / "outputs" / "opening_core_tasks.jsonl"
    graph_lines, graph_rows = [], []
    for line in path.read_bytes().splitlines(keepends=True):
        if line.strip():
            row = json.loads(line)
            if row["domain"] == DOMAIN:
                graph_lines.append(line)
                graph_rows.append(row)
    tasks = index(graph_rows, "task_id")
    if len(tasks) != 500:
        raise ValueError("Expected exactly 500 graph_pathfinding tasks")
    if len({r["template_hash"] for r in tasks.values()}) != len(tasks):
        raise ValueError("Graph templates must be unique")
    cohort = b"".join(graph_lines)
    if hashlib.sha256(cohort.replace(b"\r\n", b"\n")).hexdigest() != GRAPH_COHORT_LF_SHA:
        raise ValueError("The graph cohort changed after the run was defined")
    return path, tasks, hashlib.sha256(cohort).hexdigest()


def make_packet(tasks):
    return [{"problem_id": pid, "family": DOMAIN,
             "repair_prompt": f"Problem:\n{r['prompt']}\n\n{FORMAT}\n\nSolution:\n{CUE}"}
            for pid, r in tasks.items()]


def body(prompt):
    prefix, suffix = "Problem:\n", f"\n\nSolution:\n{CUE}"
    if not prompt.startswith(prefix) or not prompt.endswith(suffix):
        raise ValueError("Invalid inference wrapper")
    return prompt[len(prefix):-len(suffix)]


def generate(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    packet = args.output / "graph_prompts.jsonl"
    prompts = read_rows(packet)
    cue_tokens = tokenizer.encode(CUE, add_special_tokens=False)
    inputs = [
        len(tokenizer.encode(r["repair_prompt"][:-len(CUE)], add_special_tokens=False)) + len(cue_tokens)
        for r in prompts
    ]
    context = max(2560, ((max(inputs) + 2048 - len(cue_tokens) + 255) // 256) * 256)
    launcher = args.runner.read_text(encoding="utf-8")
    line = "CONTEXT = 2560"
    if launcher.count(line) != 1:
        raise ValueError("Graph experiment requires the reference runner with CONTEXT = 2560")
    copied = args.output / "graph_generation_runner.py"
    copied.write_text(launcher.replace(line, f"CONTEXT = {context}"), encoding="utf-8")
    helper = args.runner.with_name("run_one_round_repair.py")
    (args.output / helper.name).write_bytes(helper.read_bytes())
    write_json(args.output / "generation_context.json", {
        "max_prompt_tokens": max(inputs), "min_prompt_tokens": min(inputs), "context_tokens": context,
        "budget": 2048, "reference_runner_sha256": sha(args.runner), "isolated_runner_sha256": sha(copied),
    })
    print(f"Graph input lengths {min(inputs)}–{max(inputs)}; context {context}", flush=True)
    subprocess.run([
        sys.executable, "-u", str(copied), "launch", "--prompts", str(packet), "--model", str(args.model),
        "--output", str(args.output / "generation"), "--max-gpus", str(args.max_gpus), "--k", "1",
    ], check=True)


def idle_cards():
    query = ["nvidia-smi", "--format=csv,noheader,nounits"]
    busy = set(subprocess.check_output(
        [*query, "--query-compute-apps=gpu_uuid"], text=True).split())
    inventory = subprocess.check_output(
        [*query, "--query-gpu=index,uuid,name,memory.used,utilization.gpu"], text=True)
    cards = []
    for fields in csv.reader(inventory.splitlines()):
        ident, uuid, name, mem, util = [x.strip() for x in fields]
        if "RTX 3090" in name and uuid not in busy and int(mem) <= 64 and int(util) == 0:
            cards.append({"id": int(ident), "uuid": uuid})
    return cards


def worker(args):
    import torch
    from pruner import Pruner, encode_text

    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdecimal() or torch.cuda.device_count() != 1:
        raise RuntimeError("Each text replay worker requires one explicit GPU")
    actual = str(getattr(torch.cuda.get_device_properties(0), "uuid", "")).removeprefix("GPU-")
    if actual and actual != os.environ["GRAPH_PRUNER_GPU_UUID"].removeprefix("GPU-"):
        raise RuntimeError("Pinned GPU UUID mismatch")
    model = Pruner(args.model, head_path=args.head, device="cuda")
    if model.prune_node != CUTOFF or model.threshold != THRESHOLD:
        raise ValueError("Frozen pruning working point differs")
    prompts = index(read_rows(args.output / "graph_prompts.jsonl"))
    candidates = read_rows(args.output / "generation" / "candidates.jsonl")
    rows = []
    for candidate in candidates[args.shard::args.shards]:
        pid = candidate["problem_id"]
        prompt = body(prompts[pid]["repair_prompt"])
        text = candidate["repaired_output"]
        _, tokens = encode_text(model.tokenizer, prompt, text)
        row = {
            "problem_id": pid, "output_tokens": len(tokens), "full_score": model.score(prompt, text),
            "prefix_score": None, "pruned": False, "prefix_retokenized": False,
        }
        if len(tokens) > CUTOFF:
            prefix = model.tokenizer.decode(tokens[:CUTOFF], skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
            result = model(prompt, prefix)
            row.update(prefix_score=result["score"], pruned=result["decision"] == "prune",
                       prefix_retokenized=encode_text(model.tokenizer, prompt, prefix)[1] != tokens[:CUTOFF])
        rows.append(row)
        if len(rows) % 50 == 0:
            print(f"Shard {args.shard}: {len(rows)} trajectories scored", flush=True)
    write_rows(args.output / f"score_shard_{args.shard}.jsonl", rows)


def score(args):
    if not 1 <= args.max_gpus <= 4:
        raise ValueError("Limit to 1–4 GPUs")
    if sha(args.head) != HEAD_SHA:
        raise ValueError("Frozen Step 3A head SHA-256 differs")
    prompts = args.output / "graph_prompts.jsonl"
    manifest = read_json(args.output / "generation" / "manifest.json")
    rows = read_rows(args.output / "generation" / "candidates.jsonl")
    if (manifest["prompt_sha256"] != sha(prompts) or manifest["model"] != "Qwen3-1.7B-Base"
            or manifest["k"] != 1 or manifest["rows"] != 500 or any(manifest["worker_exit_codes"])
            or len(index(rows)) != 500 or list(index(rows)) != list(index(read_rows(prompts)))
            or any(row["sample_index"] != 0 or not row["repaired_output"].startswith(CUE) for row in rows)):
        raise ValueError("Generation provenance mismatch")
    gpus = idle_cards()[-args.max_gpus:]
    if not gpus:
        raise RuntimeError("No idle RTX 3090 for the pruner")
    print(f"Frozen text API scoring on physical GPUs {[g['id'] for g in gpus]}", flush=True)
    started = time.monotonic()
    jobs = []
    for shard, card in enumerate(gpus):
        child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(card["id"]), "GRAPH_PRUNER_GPU_UUID": card["uuid"],
                     "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        command = [sys.executable, "-u", __file__, "worker", "--output", str(args.output),
                   "--model", str(args.model), "--head", str(args.head),
                   "--shard", str(shard), "--shards", str(len(gpus))]
        with (args.output / f"score_gpu_{card['id']}.log").open("w", encoding="utf-8") as log:
            jobs.append(subprocess.Popen(command, env=child_env, stdout=log, stderr=subprocess.STDOUT))
    exits = [job.wait() for job in jobs]
    if any(exits):
        raise RuntimeError(f"Graph text replay worker failed: {exits}")
    scores = index([r for i in range(len(gpus))
                    for r in read_rows(args.output / f"score_shard_{i}.jsonl")])
    if scores.keys() != index(rows).keys():
        raise ValueError("Incomplete graph scores")
    write_rows(args.output / "graph_scores.jsonl", [scores[r["problem_id"]] for r in rows])
    write_json(args.output / "score_manifest.json", {
        "host": socket.gethostname(), "gpu_ids": [g["id"] for g in gpus],
        "elapsed_sec": round(time.monotonic()-started, 2), "rows": len(scores),
        "head_sha256": sha(args.head), "pruner_sha256": sha(Path(__file__).with_name("pruner.py")),
        "cutoff": CUTOFF, "threshold": THRESHOLD,
    })
    print(f"Scored all {len(scores)} trajectories with the frozen pruner", flush=True)


def auc(rows, key):
    from sklearn.metrics import roc_auc_score

    labels = [r["accept"] for r in rows]
    return float(roc_auc_score(labels, [r[key] for r in rows])) if len(set(labels)) == 2 else None


def pct(value):
    return "不可估计" if value is None else f"{value:.2%}"


def auc_text(value):
    return "不可估计（只有一个标签类别）" if value is None else f"{value:.4f}"


def wilson_upper(errors, total):
    if not total:
        return None
    rate, z = errors / total, 1.959963984540054
    base = 1 + z*z/total
    return (rate + z*z/(2*total) + z*math.sqrt(rate*(1-rate)/total + z*z/(4*total*total))) / base


def recommend(data):
    reasons = []
    if data["prefix_auroc"] is None or data["prefix_auroc"] < .80:
        reasons.append("256 token 前缀 AUROC 未达到 0.80 或不可估计")
    if data["false_prune_rate"] is None or data["false_prune_rate"] > .05:
        reasons.append("冻结工作点的误剪率超过 5% 或不可估计")
    upper = wilson_upper(data["false_pruned"], data["eligible_accepted"])
    if upper is None or upper > .05:
        reasons.append("误剪率的 95% Wilson 上界无法证明低于 5%")
    if data["safe_token_savings_rate"] < .05 and data["oracle_safe_savings_ceiling"] >= .05:
        reasons.append("仅失败轨迹的节省低于 5%，仍有明显可剪空间")
    return reasons


def render_report(data):
    tags = "、".join(f"{k} {v}" for k, v in sorted(data["oracle_tags"].items()))
    gen, pruner = data["generation"], data["pruner_scoring"]
    context = data["generation_context"]
    generation_gpus = ", ".join(str(gpu["id"]) for gpu in gen["gpus"])
    scoring_gpus = ", ".join(map(str, pruner["gpu_ids"]))
    upper = wilson_upper(data["false_pruned"], data["eligible_accepted"])
    reasons = recommend(data)
    lines = [
        "# graph_pathfinding 零样本跨域剪枝 v1", "",
        "## 冻结的数学单域参考", "",
        "Step 3A 文本接口复核的 Precision 为 93.56%，FNR 为 9.69%，AUROC 为 0.9257。"
        "256 token、阈值 0.25 的工作点节省 8.67% tokens，误剪率为 4.33%。"
        "现有纯文本接口接收题面和作答，输出分数与 keep/prune。", "",
        "## 图寻路实验", "",
        "固定 graph_pathfinding 500 题，每题采样 1 条 Qwen3-1.7B-Base 轨迹。"
        "预算 2048，seed 42，temperature 0.6，top_p 0.95，前缀 Let's。"
        "原题后追加简短推导与将路径装入答案框的格式要求。标签逐条调用 OpeningCoreGraphSource.verify_ground_truth。"
        "数学训练数据和图题模板哈希交集为 0，分类头和阈值保持冻结。", "",
        f"图题实际入模长度为 {context['min_prompt_tokens']}–{context['max_prompt_tokens']} tokens，"
        f"本次设置上下文 {context['context_tokens']}，保留题面和生成预算。", "",
        f"自动真值通过 **{data['oracle_accepts']}/{data['total']}**。标签分布为 {tags}。"
        "评测按启动时的 graph_pathfinding 子集哈希校验，源文件后来加入的其他题型未计入。", "",
        "| 评估项 | 跨域结果 | 分母或定义 |", "|---|---:|---|",
        f"| 完整作答 AUROC | {auc_text(data['full_auroc'])} | 全部 {data['total']} 条 |",
        f"| 256 token 前缀 AUROC | {auc_text(data['prefix_auroc'])} | 超过检查点的 {data['eligible']} 条 |",
        f"| 误剪率 | {pct(data['false_prune_rate'])} | {data['false_pruned']}/{data['eligible_accepted']} 个达到检查点的真值正例 |",
        f"| 节省 token | {pct(data['token_savings_rate'])} | {data['saved_tokens']}/{data['output_tokens']} 个重分词 token |",
        f"| 仅失败轨迹节省 | {pct(data['safe_token_savings_rate'])} | 总重分词 token |",
        f"| 仅失败轨迹理论节省上限 | {pct(data['oracle_safe_savings_ceiling'])} | 在 256 token 剪掉全部可剪负例 |",
        "",
        f"共剪掉 {data['pruned']} 条。误剪率 Wilson 95% 上界为 {pct(upper)}。"
        f"{data['retokenized_prefixes']} 条前缀解码再编码后发生 token 变化。"
        "节省率来自完整轨迹回放，分母包含未到检查点的短作答。", "",
        f"生成使用 {generation_gpus} 号 RTX 3090，用时 {gen['elapsed_sec']:.2f} 秒。"
        f"冻结剪枝器打分使用 {scoring_gpus} 号 RTX 3090，用时 {pruner['elapsed_sec']:.2f} 秒。", "",
        "## 进入 24 卡 H20 前的判断", "",
    ]
    if reasons:
        lines.extend(["建议先用独立图题的自动标签增量扩训一轮，再用未见模板复验。"
                      "理由包括：" + "；".join(reasons) + "。"])
        if data["oracle_accepts"] < 20:
            lines.append("本批正例太少，AUROC 仅作点估计。先改善生成结果的可解析性，"
                         "用独立图模板收集足够的自动通过和失败作答，再拟合和校准。")
    else:
        lines.append("本轮结果支持先沿用冻结剪枝器。是否扩到 24 卡 H20 仍需实测生成端的实际吞吐。")
    return "\n".join(lines) + "\n"


def analyze(args):
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from sources.opening_core_adapter import OpeningCoreGraphSource

    task_path, tasks, graph_sha = graph_tasks(project)
    packet = args.output / "graph_prompts.jsonl"
    if read_rows(packet) != make_packet(tasks):
        raise ValueError("Inference packet differs from the frozen graph dataset")
    graph_hashes = {r["template_hash"] for r in tasks.values()}
    math_hashes = {r["template_hash"] for r in read_rows(
        project / "pruning_pipeline" / "outputs" / "trajectories.jsonl")}
    math_frozen = {r["template_hash"] for r in read_rows(
        project / "eval_pipeline" / "outputs" / "reusable_repaired_eval_set.jsonl")}
    if graph_hashes & (math_hashes | math_frozen):
        raise ValueError("Graph templates overlap a Step 3A math source")
    generations = index(read_rows(args.output / "graph_generations.jsonl"))
    scores = index(read_rows(args.output / "graph_scores.jsonl"))
    inference_meta, score_meta = (read_json(args.output / name)
                                  for name in ("generation_manifest.json", "score_manifest.json"))
    if (generations.keys() != tasks.keys() or scores.keys() != tasks.keys()
            or inference_meta["prompt_sha256"] != sha(packet) or score_meta["head_sha256"] != HEAD_SHA
            or score_meta["pruner_sha256"] != sha(project / "pruning_pipeline" / "pruner.py")):
        raise ValueError("Input, scores, or frozen pruning implementation failed provenance validation")
    oracle = OpeningCoreGraphSource()
    results = []
    for pid, task in tasks.items():
        generated = generations[pid]
        result = oracle.verify_ground_truth(task, generated["repaired_output"])
        if result["error_tag"] == "INVALID_TASK" or type(result["accept"]) is not bool:
            raise ValueError(f"Invalid automatic label for {pid}")
        scored = scores[pid]
        eligible = scored["output_tokens"] > CUTOFF
        values = [scored["full_score"]] + ([scored["prefix_score"]] if eligible else [])
        if (not all(math.isfinite(v) and 0 <= v <= 1 for v in values)
                or scored["pruned"] != (eligible and scored["prefix_score"] < THRESHOLD)):
            raise ValueError(f"Invalid pruning result: {pid}")
        results.append({**scored, **result, "template_hash": task["template_hash"],
                        "gen_tokens": generated["gen_tokens"], "stop_reason": generated["stop_reason"],
                        "raw_output": generated["repaired_output"]})
    eligible = [r for r in results if r["output_tokens"] > CUTOFF]
    pruned = [r for r in eligible if r["pruned"]]
    positives = sum(r["accept"] for r in results)
    eligible_positives = sum(r["accept"] for r in eligible)
    false_prune = sum(r["accept"] for r in pruned)
    tokens = sum(r["output_tokens"] for r in results)
    saved = sum(r["output_tokens"]-CUTOFF for r in pruned)
    safe = sum(r["output_tokens"]-CUTOFF for r in pruned if not r["accept"])
    potential = sum(r["output_tokens"]-CUTOFF for r in eligible if not r["accept"])
    labels = dict(Counter(r["error_tag"] for r in results))
    data = {
        "total": len(results), "oracle_accepts": positives, "oracle_tags": labels,
        "full_auroc": auc(results, "full_score"), "prefix_auroc": auc(eligible, "prefix_score"),
        "cutoff": CUTOFF, "threshold": THRESHOLD, "eligible": len(eligible),
        "eligible_accepted": eligible_positives, "pruned": len(pruned), "false_pruned": false_prune,
        "false_prune_rate": false_prune/eligible_positives if eligible_positives else None,
        "output_tokens": tokens, "saved_tokens": saved, "token_savings_rate": saved/tokens,
        "safe_token_savings_rate": safe/tokens, "oracle_safe_savings_ceiling": potential/tokens,
        "retokenized_prefixes": sum(r["prefix_retokenized"] for r in eligible),
        "dataset_sha256": graph_sha, "containing_source_file_sha256": sha(task_path),
        "oracle_sha256": sha(project/"sources"/"opening_core_adapter.py"),
        "generation": inference_meta, "pruner_scoring": score_meta,
        "generation_context": read_json(args.output / "generation_context.json"),
        "template_hash_overlap_with_math": 0,
    }
    write_rows(args.output / "graph_verified_predictions.jsonl", results)
    write_json(args.output / "cross_domain_metrics.json", data)
    (args.output / "cross_domain_eval_v1.md").write_text(render_report(data), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "generate", "worker", "score", "analyze"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.command == "prepare":
        write_rows(args.output / "graph_prompts.jsonl", make_packet(graph_tasks(args.project)[1]))
    else:
        {"generate": generate, "worker": worker, "score": score, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
