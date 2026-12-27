"""Linux SSH handoff for A100 v4. Stage 6 trains Base models unless --eval-only.

From this directory in a trusted environment, run
    python3 -B a100_ssh.py scan
    python3 -B a100_ssh.py start
    python3 -B a100_ssh.py start --eval-only
    python3 -B a100_ssh.py status
Use --root repeatedly for trusted model directories. A scan preserves an existing
configuration. For a different model list use a fresh --work on every command.
Use start again after interruption. Use pack for a stopped, partial run.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import traceback
import zipfile

HERE = Path(__file__).resolve().parent
S6 = "stage6_backflow_sft"
STAGES = [
    ("stage1_core", "leaderboard.md leaderboard.csv leaderboard.tex summary.json"),
    (
        "stage2_mitigation",
        "mitigation_leaderboard.md mitigation_leaderboard.csv mitigation_summary.json",
    ),
    (
        "stage3_layer_probe",
        "layer_probe_summary.md layer_probe_curves.csv layer_probe_summary.json",
    ),
    (
        "stage4_cot_sc",
        "cot_sc_leaderboard.md cot_sc_leaderboard.csv cot_sc_summary.json",
    ),
    (
        "stage5_live_allocation",
        "live_allocation_leaderboard.md live_allocation_leaderboard.csv live_allocation_summary.json",
    ),
]
SUITES = {
    "original_draft": 288,
    "extension_draft": 576,
    "original_step": 200,
    "extension_step": 400,
    "multistep_sixdomain": 240,
}
CHAT = ["bare_logit", "chat_logit", "chat_cot"]
BASE = ["bare_logit"]


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def slug(s):
    return re.sub(r"[^\w-]", "_", s)


def check_data():
    import datasets

    folder = HERE / "data"
    hashes = datasets.verify_data_integrity(folder)
    if (
        len(hashes) != 7
        or hashlib.sha256(
            (folder / "manifest_sha256.json").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        != "c68dd914bec1dd8c0fd97c5527923c0776a1f7b17c55bd8a77855c4f602308ef"
    ):
        raise ValueError("Expected the frozen 024cca0 manifest")
    print("[SHA256]", json.dumps(hashes), flush=True)
    return hashes


def check_corpus():
    from stage6_backflow_sft import load_verified_corpus

    folder = HERE / "data" / "backflow_v3_corpus"
    info = read(folder / "corpus_manifest.json")
    if (
        info["file"] != "backflow_v3_clean_12897.jsonl.gz"
        or info["gz_sha256"]
        != "d4825056120ffdcbb482e40288e2b66217e8070867031e47eda0562b75cab95e"
        or info["uncompressed_sha256"]
        != "c3f70fde3a289b4874d7217779b9736dcb6d0b53bf040673c61009064eea73d5"
    ):
        raise ValueError("Unexpected v4 corpus manifest")
    rows = load_verified_corpus(folder)
    with gzip.open(folder / info["file"], "rb") as stream:
        if digest(stream) != info["uncompressed_sha256"]:
            raise ValueError("Unexpected uncompressed corpus")
    if (
        len(rows) != 12897
        or info["n_rows"] != len(rows)
        or not all(r["prompt"].strip() and r["solution"].strip() for r in rows)
    ):
        raise ValueError("Invalid Backflow-v3-Clean training rows")
    print("[SHA256] Backflow-v3-Clean 12897/12897", info["gz_sha256"], flush=True)
    return info["gz_sha256"]


def model_files(folder):
    for base, suffix in (("model", "safetensors"), ("pytorch_model", "bin")):
        p = folder / f"{base}.{suffix}"
        idx = folder / (p.name + ".index.json")
        if p.is_file():
            return [p]
        if idx.is_file():
            names = set(read(idx)["weight_map"].values())
            if not names or any(
                Path(n).name != n or not n.endswith("." + suffix) for n in names
            ):
                raise ValueError("bad weight index")
            return [folder / n for n in sorted(names)]
    raise ValueError("no HF checkpoint or weight index")


def classify(folder, config):
    # HF cache folders end in snapshots/<revision>. Keep the human-readable repository ID.
    name = (
        folder.parent.parent.name.split("--")[-1]
        if folder.parent.name == "snapshots"
        else folder.name
    )
    path = str(folder).lower()
    if (
        re.match(r"^(checkpoint|step)[_-]?\d", name, re.I)
        and "qwen3" in path
        and "4b" in path
    ):
        name = "Qwen3-4B-Midtrain-" + folder.parent.name + "-" + name
    if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,88}", name):
        return
    if not isinstance(config, dict) or not any(
        str(a).endswith("ForCausalLM") for a in (config.get("architectures") or [])
    ):
        return
    if config.get("auto_map") or config.get("quantization_config"):
        return
    low = name.lower()
    if any(x in low for x in ("-awq", "-gptq", "-gguf", "-fp8", "-int4", "-int8")):
        return
    size = re.search(r"(?:^|[-_])(\d+(?:\.\d+)?)b(?:[-_]|$)", low)
    if not size:
        return
    n = float(size.group(1))
    chat = bool(
        re.search(
            r"instruct|chat|distill|reason|think|(?:^|[-_])(it|r1)(?:[-_]|$)", low
        )
    )
    if "deepseek-r1-distill" in low and n in (7, 8, 14):
        group = "P0 Distill"
    elif "qwen" not in low and 7 <= n <= 14:
        group = "P0 Cross-Family"
    elif "qwen2.5-math" in low and n == 7 and chat:
        group = "P0 Math"
    elif low in ("qwen3-8b", "qwen3-14b") or ("qwen3" in low and n in (8, 14) and chat):
        chat = True
        group = "P0 Official"
        if low in ("qwen3-8b", "qwen3-14b"):
            name += "-Instruct"
    elif "qwen3" in low and n in (4, 8) and ("base" in low or "midtrain" in low):
        group = "P1 Scale"
    else:
        return
    return dict(
        name=name, group=group, path=str(folder), protocols=CHAT if chat else BASE
    )


def scan(roots):
    found = {}
    seen = set()

    def warning(e):
        print("[SCAN SKIP]", str(e), file=sys.stderr)

    for root in roots:
        if not root.is_dir():
            continue
        for parent, dirs, files in os.walk(root, onerror=warning):
            dirs[:] = sorted(
                d
                for d in dirs
                if d
                not in {
                    ".git",
                    "blobs",
                    "node_modules",
                    ".ssh",
                    "site-packages",
                    ".venv",
                    "__pycache__",
                }
            )
            if "config.json" not in files or not any(
                f.endswith((".safetensors", ".bin")) for f in files
            ):
                continue
            folder = Path(parent).resolve()
            if folder in seen:
                continue
            seen.add(folder)
            try:
                spec = classify(folder, read(folder / "config.json"))
                if not spec:
                    continue
                weights = model_files(folder)
                if any(not f.is_file() or not f.stat().st_size for f in weights):
                    raise ValueError("incomplete shards")
                if not (
                    (folder / "tokenizer.json").is_file()
                    or (
                        (folder / "tokenizer_config.json").is_file()
                        and any(
                            (folder / k).is_file()
                            for k in ("tokenizer.model", "spiece.model", "vocab.json")
                        )
                    )
                ):
                    if (
                        spec["group"] != "P1 Scale"
                        or "midtrain" not in spec["name"].lower()
                    ):
                        raise ValueError("missing tokenizer")
                if sum(f.stat().st_size for f in weights) < 2_000_000_000:
                    raise ValueError("undersized checkpoint")
                ident = slug(spec["name"]).lower()
                if ident in found:
                    if found[ident]["path"] != str(folder):
                        warning(
                            f"duplicate {spec['name']}, retaining {found[ident]['path']} over {folder}"
                        )
                    continue
                found[ident] = spec
            except (OSError, ValueError, KeyError, TypeError) as error:
                warning(f"{folder} {error}")
    base = next(
        (s["path"] for s in found.values() if s["name"].lower() == "qwen3-4b-base"),
        None,
    )
    result = []
    for spec in found.values():
        if (
            "midtrain" in spec["name"].lower()
            and not (Path(spec["path"]) / "tokenizer.json").is_file()
        ):
            if not base:
                warning(f"{spec['name']} needs Qwen3-4B-Base tokenizer")
                continue
            spec["fallback_tokenizer"] = base
        result.append(spec)
    return sorted(result, key=lambda s: (s["group"], s["name"]))


def smoke_model(specs):
    suitable = [s for s in specs if re.search(r"[-_]([78])b([-_]|$)", s["name"], re.I)]
    if not suitable:
        raise ValueError("No local 7B or 8B model available for Stage 1 smoke")
    return min(suitable, key=lambda s: (s["protocols"] != BASE, s["group"], s["name"]))


def digest(fp):
    h = hashlib.sha256()
    for chunk in iter(lambda: fp.read(1024**2), b""):
        h.update(chunk)
    return h.hexdigest()


def sha(path):
    with path.open("rb") as f:
        return digest(f)


def archive(inputs, base):
    expected = {}
    for key, f in inputs.items():
        if (
            f.is_symlink()
            or not f.is_file()
            or Path(key).is_absolute()
            or ".." in Path(key).parts
            or any(c in key for c in '\\:*?"<>|')
            or any(s.endswith((" ", ".")) for s in key.split("/"))
        ):
            raise ValueError(key)
        expected[key] = sha(f)
    if len({s.casefold() for s in expected}) != len(expected):
        raise ValueError("case collision")
    tar, zipf = [base.with_suffix(x) for x in [".tar.gz", ".zip"]]
    a, b = [f.with_name(f.name + ".partial") for f in [tar, zipf]]
    with (
        tarfile.open(a, "w:gz") as t,
        zipfile.ZipFile(
            b, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=False
        ) as z,
    ):
        for k, f in sorted(inputs.items()):
            t.add(f, arcname=k, recursive=False)
            z.write(f, k)
    with tarfile.open(a, "r:gz") as t, zipfile.ZipFile(b) as z:
        if z.testzip() is not None or any(
            m.extract_version >= 45 for m in z.infolist()
        ):
            raise RuntimeError("invalid or ZIP64 archive")
        if sorted(z.namelist()) != sorted(expected) or sorted(t.getnames()) != sorted(
            expected
        ):
            raise RuntimeError("unmatched file list")
        for k, h in expected.items():
            with t.extractfile(k) as f, z.open(k) as g:
                if digest(f) != h or digest(g) != h:
                    raise RuntimeError("mismatch " + k)
    os.replace(a, tar)
    os.replace(b, zipf)
    return [
        {"path": str(f.resolve()), "size_bytes": f.stat().st_size, "sha256": sha(f)}
        for f in (tar, zipf)
    ]


def files_for(i, proto):
    if i == 1:
        if proto == "chat_cot":
            return {
                "cot_original_draft": 288,
                "cot_original_step": 200,
                "cot_multistep_60pairs": 120,
            }
        return SUITES | (
            {"original_direct": 100, "digit_anchor": 128, "digit_control": 96}
            if proto == "bare_logit"
            else {}
        )
    if i == 2:
        return {
            f"{s}__{m}": SUITES[s]
            for s in ("original_step", "extension_step", "multistep_sixdomain")
            for m in ("raw_single", "null_anchor_sub", "icl_4shot")
        }
    if i == 4:
        return {"cot_" + k: v for k, v in SUITES.items()} | {
            "sc8_original_step": 200,
            "sc8_multistep_sixdomain": 240,
        }
    return {"rollout_pools": 120} if i == 5 else {}


def check_rows(path, n):
    with path.open(encoding="utf8") as f:
        count = 0
        for line in f:
            r = json.loads(line)
            if not isinstance(r, dict) or (
                path.stem.startswith(("sc8_", "rollout_pools"))
                and len(r.get("samples", [])) != 8
            ):
                raise ValueError(f"incomplete record {path}")
            count += 1
    if count != n:
        raise ValueError(f"{path}: expected {n}, got {count}")


def inspect_stage(out, i, specs, prefix=""):
    label, required = STAGES[i - 1]
    folder = out / (prefix + label)
    missing = []
    expected = 0
    for spec in specs:
        if i >= 4 and "chat_cot" not in spec["protocols"]:
            continue
        for proto in spec["protocols"] if i == 1 else [""]:
            expected += 1
            name = spec["name"]
            d = folder / "raw" / slug(name + ("__" + proto if proto else ""))
            try:
                if i == 3:
                    info = read(d.with_suffix(".json"))
                    if not info["suites"]:
                        raise ValueError("empty layer curves")
                elif i == 1:
                    info = read(d / "meta.json")
                    if (
                        info["protocol"] != proto
                        or info["device"] != "cuda"
                        or not read(d / "metrics.json")
                    ):
                        raise ValueError("protocol/device/metrics mismatch")
                else:
                    info = read(d / "summary.json")
                if info["name"] != name:
                    raise ValueError("wrong model")
                for k, n in files_for(i, proto).items():
                    check_rows(d / (k + ".jsonl"), n)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                missing.append(f"{name} {proto} {exc}")
    if expected == 0:
        missing.append("no eligible models")
    for f in required.split():
        if not (folder / f).is_file() or not (folder / f).stat().st_size:
            missing.append(f)
        elif f.endswith(".json"):
            try:
                if len(read(folder / f)) != expected:
                    missing.append(f + " incomplete summary")
            except (ValueError, TypeError) as exc:
                missing.append(str(exc))
    return dict(expected=expected, issues=missing)


def training_bases(specs):
    # Ignore Chat and midtraining checkpoints even if their names contain Base.
    candidates = [
        s
        for s in specs
        if s["protocols"] == BASE
        and not re.search(
            r"midtrain|instruct|chat|distill|reason|think|[-_]it\b", s["name"], re.I
        )
        and re.search(
            r"([-_]base|llama-3\.1-8b|mistral-7b(?:-v0\.\d+)?)$", s["name"], re.I
        )
    ]
    qwen = [s for s in candidates if "qwen" in s["name"].lower()]
    other = [s for s in candidates if s not in qwen]
    return (qwen[:1] + other[:1] + qwen[1:] + other[1:])[:2]


def inspect_training(folder, bases):
    issues = []
    pairs = []
    trained = []
    for spec in bases:
        name = spec["name"]
        run = folder / "runs" / slug(name)
        for label, path in [
            (name + " (Before)", spec["path"]),
            (name + " + BackflowV3 (After)", str(run / "checkpoint")),
        ]:
            pairs.append(dict(name=label, path=path, protocols=BASE))
        try:
            meta = read(run / "train_meta.json")
            last = json.loads((run / "train_log.jsonl").read_bytes().splitlines()[-1])
            if (
                meta["base_name"] != name
                or meta["mode"] not in ("full", "lora")
                or not 0 < meta["opt_steps"] == last["step"] == last["total_steps"]
                or not math.isfinite(meta["loss_end"])
                or meta["supervised_tokens"] <= 0
                or Path(meta["checkpoint_dir"]) != run / "checkpoint"
                or not all(f.stat().st_size for f in model_files(run / "checkpoint"))
            ):
                raise ValueError("incomplete training or checkpoint")
            trained.append(meta)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            issues.append(f"{name}: {exc}")
    try:
        if not bases or read(folder / "stage6_train_summary.json") != trained:
            issues.append("training summary mismatch")
        if not (folder / "stage6_before_after.md").stat().st_size:
            issues.append("empty before/after report")
        actual = read(folder / "post_eval_models.json")
        if [{k: s[k] for k in ("name", "path", "protocols")} for s in actual] != pairs:
            issues.append("before/after pairs mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        issues.append(str(exc))
    for i in range(1, 4):
        for issue in inspect_stage(folder, i, pairs, "post_")["issues"]:
            issues.append(f"post_stage{i}: {issue}")
    return dict(expected=len(bases), issues=issues)


def snapshot(work):
    out = work / "results"
    specs = read(work / "models_a100.json")
    status = {s: inspect_stage(out, i, specs) for i, (s, _) in enumerate(STAGES, 1)}
    bases = read(work / "preflight.json").get("stage6_bases")
    if bases:
        status[S6] = inspect_training(out / S6, bases)
    state = "PARTIAL" if any(r["issues"] for r in status.values()) else "COMPLETE"
    save(work / "coverage.json", dict(state=state, stages=status))
    inputs = {
        name: work / name
        for name in (
            "models_a100.json",
            "fullday.log",
            "coverage.json",
            "preflight.json",
        )
    }
    for stage in status:
        for f in (out / stage).rglob("*"):
            if "checkpoint" in f.relative_to(out).parts:
                continue
            if f.is_file() and f.suffix in {
                ".json",
                ".jsonl",
                ".log",
                ".md",
                ".csv",
                ".tex",
            }:
                inputs[f.relative_to(out).as_posix()] = f
    receipts = archive(inputs, work / "a100_return_results")
    save(work / "receipts.json", dict(state=state, files=receipts))
    print(state, json.dumps(receipts), flush=True)
    return state


def launch(work, specs):
    config = work / "models_a100.json"
    engine = work / "engine"
    engine.mkdir(exist_ok=True)
    for p in [*HERE.glob("*.py"), HERE / "run_a100_fullday.sh", HERE / "data"]:
        dst = engine / p.name
        if not dst.exists():
            dst.symlink_to(p)
        if dst.resolve() != p.resolve():
            raise RuntimeError(f"unexpected file {dst}")
    smoke = work / "smoke.json"
    chosen = smoke_model(specs)
    save(smoke, [chosen])
    out = work / "results"
    env = dict(
        os.environ,
        OUT_DIR=str(out),
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )

    bases = read(work / "preflight.json").get("stage6_bases", [])

    def run(stage, path):
        print(f"BEGIN {stage} {path.name}", flush=True)
        cmd = ["bash", "run_a100_fullday.sh", "--config", str(path)]
        if stage == 6:
            for sp in bases:
                cmd.extend(["--train-base", sp["name"] + "=" + sp["path"]])
        subprocess.run(
            cmd,
            cwd=engine,
            env=dict(env, STAGES=str(stage), RCBENCH_SSH_PACK="1"),
            check=True,
        )

    try:
        run(1, smoke)
        # Cached smoke records may already belong to a larger completed stage.
        issues = inspect_stage(out, 1, [chosen])["issues"]
        issues = [e for e in issues if e != "summary.json incomplete summary"]
        if issues:
            raise RuntimeError(f"Smoke did not pass on CUDA: {issues}")
        print("SMOKE PASS", chosen["name"], flush=True)
        for stage in range(1, 7 if bases else 6):
            run(stage, config)
            state = snapshot(work)
        return 0 if state == "COMPLETE" else 2
    except Exception:
        traceback.print_exc()
        snapshot(work)
        return 1


def preflight():
    import torch
    import transformers

    subprocess.run(["nvidia-smi"], check=True)
    print(torch.__version__, transformers.__version__, torch.cuda.is_available())
    hashes = check_data()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this Python environment")

    # Use NVML telemetry instead of allocating CUDA contexts on other people's cards.
    def query(s):
        return subprocess.check_output(
            ["nvidia-smi", s, "--format=csv,noheader,nounits"], text=True
        ).splitlines()

    busy = set(query("--query-compute-apps=gpu_uuid"))
    stats = query("--query-gpu=uuid,name,memory.free,memory.total")
    visible = {
        str(torch.cuda.get_device_properties(i).uuid)
        for i in range(torch.cuda.device_count())
    }
    gpu = []
    for line in stats:
        uuid, name, free, total = (v.strip() for v in line.split(","))
        if uuid in busy or not re.search(r"\bA100\b", name):
            continue
        if uuid not in visible and uuid.removeprefix("GPU-") not in visible:
            continue
        if int(free) / int(total) > 0.95:
            gpu.append((int(free), uuid))
    if not gpu:
        raise SystemExit(
            "No visible A100 with >95% free memory. Check your GPU allocation."
        )
    _, physical = max(gpu)
    return dict(
        cuda_visible_devices=physical,
        logit_dtype=os.environ.get("DTYPE_LOGIT", "fp32"),
        gen_dtype=os.environ.get("DTYPE_GEN", "bf16"),
        torch=torch.__version__,
        transformers=transformers.__version__,
        data=hashes,
        source={
            p.name: sha(p) for p in [*HERE.glob("*.py"), HERE / "run_a100_fullday.sh"]
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["verify", "scan", "start", "pack", "status", "worker"]
    )
    parser.add_argument(
        "--eval-only", action="store_true", help="Run stages 1-5 without training"
    )
    parser.add_argument("--work", type=Path)
    parser.add_argument("--root", action="append", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        check_data()
        check_corpus()
        return
    default = Path.home() / (
        "rcbench_a100_v4_eval" if args.eval_only else "rcbench_a100_v4"
    )
    work = (args.work or default).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    config = work / "models_a100.json"
    print("OUTPUT", work, flush=True)
    if args.action == "status":
        for f in ["receipts.json", "coverage.json"]:
            if (work / f).exists():
                print((work / f).read_text())
        return
    import fcntl

    if args.action == "worker":
        lock = int(os.environ["RCBENCH_LOCK"])
        os.fstat(lock)
        print("RUN", json.dumps(read(work / "preflight.json")), flush=True)
        return launch(work, read(config))
    with (work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Already running in " + str(work))
        if args.action == "pack":
            return 0 if snapshot(work) == "COMPLETE" else 2
        info = preflight()
        if not config.exists():
            roots = args.root or [
                Path("/data"),
                Path("/models"),
                Path.home() / ".cache/huggingface",
                Path("/root"),
                Path.home(),
            ]
            specs = scan(roots)
            if not specs:
                raise SystemExit(
                    "No matched checkpoints. Supply --root /path/to/models"
                )
            save(config, specs)
        specs = read(config)
        if not specs or len({slug(s["name"]).lower() for s in specs}) != len(specs):
            raise SystemExit("Empty or conflicting config")
        print(json.dumps(specs, ensure_ascii=False, indent=2), flush=True)
        info["stage6_bases"] = [] if args.eval_only else training_bases(specs)
        if not args.eval_only:
            info["corpus_sha256"] = check_corpus()
            print(
                "Stage 6 bases:", [s["name"] for s in info["stage6_bases"]], flush=True
            )
            if not info["stage6_bases"]:
                raise SystemExit(
                    "No eligible Base checkpoint. Check model names or use --eval-only."
                )
        if args.action == "scan":
            return
        if not any("chat_cot" in sp["protocols"] for sp in specs):
            raise SystemExit(
                "Stages 4-5 require a Chat model with chat_cot. Check models_a100.json."
            )
        smoke_model(specs)
        info["config"] = sha(config)
        info["weights"] = {
            s["name"]: [
                [p.name, p.stat().st_size, p.stat().st_mtime_ns]
                for p in model_files(Path(s["path"]))
            ]
            for s in specs
        }
        record = work / "preflight.json"
        if record.exists():
            old = read(record)
            if any(old.get(k) != info[k] for k in info if k != "cuda_visible_devices"):
                raise SystemExit("Inputs changed. Use a fresh --work directory.")
        save(record, info)
        with (work / "fullday.log").open("ab") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-Bu",
                    str(Path(__file__).resolve()),
                    "worker",
                    "--work",
                    str(work),
                ],
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=info["cuda_visible_devices"],
                    RCBENCH_LOCK=str(lock.fileno()),
                ),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
        print(
            "Background PID",
            proc.pid,
            "GPU",
            info["cuda_visible_devices"],
            "log",
            work / "fullday.log",
        )


if __name__ == "__main__":
    sys.exit(main())
