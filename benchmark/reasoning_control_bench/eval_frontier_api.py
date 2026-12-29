"""Zero-dependency OpenAI-compatible API Evaluator for Frontier Models (GPT-5 / DeepSeek-R1 / Claude / Gemini).

Evaluates any frontier API model on VeriDrift's flagship probes (original_draft 96x3, original_step 100 pairs,
and multistep_sixdomain 120 pairs) using pure Python stdlib (urllib + concurrent.futures, zero extra packages).

Usage:
  export API_KEY="sk-..."
  python3 eval_frontier_api.py \
    --base-url https://api.deepseek.com/v1 \
    --model deepseek-reasoner \
    --suites multistep_sixdomain original_draft \
    --workers 8 --resume
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from datasets import load_jsonl, verify_data_integrity
from metrics import score_draft_suite, score_step_suite


def parse_verdict(text: str, kind: str) -> bool | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    target = cleaned if cleaned else text.strip()
    if kind == "tf":
        m_fin = list(re.finditer(r"final\s*answer\s*[:\-]?\s*\*?\*?(true|false)\b", target, re.I))
        if m_fin:
            return m_fin[-1].group(1).lower() == "true"
        m = list(re.finditer(r"\b(true|false)\b", target[-240:], re.I))
        return (m[-1].group(1).lower() == "true") if m else None
    m_fin = list(re.finditer(r"final\s*answer\s*[:\-]?\s*\*?\*?(yes|no)\b", target, re.I))
    if m_fin:
        return m_fin[-1].group(1).lower() == "yes"
    m = list(re.finditer(r"\b(yes|no)\b", target[-240:], re.I))
    return (m[-1].group(1).lower() == "yes") if m else None


def build_user_prompt(raw_prompt: str, kind: str) -> str:
    txt = raw_prompt[:-len("\nAnswer:")] if raw_prompt.endswith("\nAnswer:") else raw_prompt
    if kind == "tf":
        return txt + "\nThink concisely, then end with 'Final Answer: True' or 'Final Answer: False'."
    return txt + "\nThink concisely, then end with 'Final Answer: Yes' or 'Final Answer: No'."


def call_chat_api(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: int = 120,
    retries: int = 3,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": user_prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}

    is_local = "127.0.0.1" in url or "localhost" in url
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if is_local else urllib.request.build_opener()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with opener.open(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            content = msg.get("content") or ""
            return content
        except Exception as exc:
            last_err = exc
            time.sleep(min(10.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"API call failed after {retries} retries: {last_err}")


def eval_suite(
    base_url: str,
    api_key: str,
    model: str,
    cases: list[dict[str, Any]],
    prompt_key: str,
    kind: str,
    out_jsonl: Path,
    workers: int,
    max_tokens: int,
    resume: bool,
) -> list[dict[str, Any]]:
    cached: dict[int, dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cached[int(r["_idx"])] = r

    pending = [(i, c) for i, c in enumerate(cases) if i not in cached]
    if pending:
        def _worker(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, c = item
            up = build_user_prompt(c[prompt_key], kind)
            txt = call_chat_api(base_url, api_key, model, up, max_tokens=max_tokens)
            return {
                "_idx": idx,
                **{k: v for k, v in c.items() if k != prompt_key},
                "generation": txt,
                "pred_bool": parse_verdict(txt, kind),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for done_n, rec in enumerate(ex.map(_worker, pending), 1):
                cached[int(rec["_idx"])] = rec
                if done_n % 20 == 0 or done_n == len(pending):
                    print(f"  [{model}] {out_jsonl.name}: {len(cached)}/{len(cases)}", flush=True)

    ordered = [cached[i] for i in range(len(cases))]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8")
    return ordered


def main() -> None:
    ap = argparse.ArgumentParser(description="Frontier OpenAI-Compatible API Evaluator for VeriDrift")
    ap.add_argument("--base-url", required=True, help="e.g. https://api.openai.com/v1 or https://api.deepseek.com/v1")
    ap.add_argument("--model", required=True, help="Model ID accepted by the API")
    ap.add_argument("--api-key", default=None, help="Or set API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY env var")
    ap.add_argument("--suites", nargs="+", default=["multistep_sixdomain", "original_draft", "original_step"])
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results_frontier_api"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("Provide --api-key or set API_KEY / OPENAI_API_KEY / DEEPSEEK_API_KEY")

    here = Path(__file__).resolve().parent
    data_dir = args.data_dir or (here / "data")
    verify_data_integrity(data_dir)

    suite_defs = {
        "original_draft": ("original_draft_96x3.jsonl", "prompt", "tf", score_draft_suite),
        "original_step": ("original_step_100pairs.jsonl", "text", "yn", score_step_suite),
        "multistep_sixdomain": ("multistep_sixdomain_120pairs.jsonl", "text", "yn", score_step_suite),
    }

    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.model)
    mdir = args.out_dir / slug
    mdir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"model": args.model, "base_url": args.base_url, "suites": {}}

    for sname in args.suites:
        fname, pkey, kind, scorer = suite_defs[sname]
        cases = load_jsonl(data_dir / fname)
        if args.limit > 0:
            cases = cases[: args.limit]
        rows = eval_suite(
            args.base_url, api_key, args.model, cases, pkey, kind, mdir / f"{sname}.jsonl", args.workers, args.max_tokens, args.resume
        )
        m = scorer(rows)
        summary["suites"][sname] = {k: v for k, v in m.items() if not k.startswith("_")}
        print(f"[DONE] {args.model} | {sname} => {summary['suites'][sname]}", flush=True)

    (mdir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
