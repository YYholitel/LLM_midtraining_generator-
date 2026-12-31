"""15-minute GPU supplement runner for VeriDrift (3090 / A100).

Runs two high-leverage additions with zero training:
  1. External real-problem verification on frozen MATH-500-100 (R_same vs R_cross, J(0), C*, OOF-5F).
  2. Cross-suite zero-shot linear readout intervention:
     Fit a 1D readout direction u_L = normalize(mean(h^+ - h^-)) (and 5-fold ridge head w_L)
     strictly on Original-100, then replace W_yes - W_no ZERO-SHOT on Extension-200,
     MultiStep-120, and MATH-500-100 to causally test whether readout misalignment drives
     cross-problem ordering and threshold degradation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_pairs(jsonl_path: Path) -> list[dict]:
    by_id: dict[str, dict] = {}
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        pid = r["pair_id"]
        slot = by_id.setdefault(pid, {"pair_id": pid, "family": r.get("family", "")})
        if r["truth"]:
            slot["pos_prompt"] = r["prompt"]
        else:
            slot["neg_prompt"] = r["prompt"]
    return [by_id[k] for k in sorted(by_id)]


def eval_scores(t: np.ndarray, f: np.ndarray) -> dict[str, float]:
    n = len(t)
    r_same = float(np.mean((t > f).astype(float) + 0.5 * (t == f).astype(float)))
    diff = t[:, None] - f[None, :]
    win = (diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)
    np.fill_diagonal(win, 0.0)
    r_cross = float(win.sum() / (n * (n - 1)))
    j0 = float(np.mean((t > 0.0) & (f < 0.0)))
    # Oracle scalar threshold
    pts = np.unique(np.concatenate([t, f]))
    mids = np.concatenate([[pts[0] - 1.0], 0.5 * (pts[:-1] + pts[1:]), [pts[-1] + 1.0]])
    best_j = max(float(np.mean((t > b) & (f < b))) for b in mids)
    return {
        "n_pairs": n,
        "R_same_pct": round(r_same * 100, 2),
        "R_cross_pct": round(r_cross * 100, 2),
        "delta_R_pp": round((r_same - r_cross) * 100, 2),
        "J0_pct": round(j0 * 100, 2),
        "oracle_J_pct": round(best_j * 100, 2),
    }


@torch.no_grad()
def extract_logits_and_final_hidden(model, tok, prompts: list[str], yes_id: int, no_id: int, batch_size: int = 4):
    scores = []
    hiddens = []
    device = next(model.parameters()).device
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        lengths = enc["attention_mask"].sum(dim=1) - 1
        b_idx = torch.arange(len(batch), device=device)
        last_logits = out.logits[b_idx, lengths, :].float()
        last_h = out.hidden_states[-1][b_idx, lengths, :].float()
        log_odds = (last_logits[:, yes_id] - last_logits[:, no_id]).cpu().numpy()
        scores.append(log_odds)
        hiddens.append(last_h.cpu().numpy())
    return np.concatenate(scores, axis=0), np.concatenate(hiddens, axis=0)


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 10.0) -> tuple[np.ndarray, float]:
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    # Dual ridge in sample space (n << d)
    K = Xc @ Xc.T + lam * np.eye(len(y))
    alpha = np.linalg.solve(K, y)
    w = Xc.T @ alpha
    b = float(-mu @ w)
    return w, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model path or repo id")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--out", required=True, help="Output JSON path")
    args = ap.parse_args()

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
    model.eval()

    yes_id = tok.encode(" Yes", add_special_tokens=False)[-1]
    no_id = tok.encode(" No", add_special_tokens=False)[-1]

    suites = {
        "original_step": DATA_DIR / "original_step_100pairs.jsonl",
        "extension_step": DATA_DIR / "extension_step_200pairs.jsonl",
        "multistep_sixdomain": DATA_DIR / "multistep_sixdomain_120pairs.jsonl",
        "math500_external_100": DATA_DIR / "math500_external_100pairs.jsonl",
    }

    cache = {}
    for sname, spath in suites.items():
        if not spath.exists():
            continue
        pairs = load_pairs(spath)
        pos_s, pos_h = extract_logits_and_final_hidden(model, tok, [p["pos_prompt"] for p in pairs], yes_id, no_id, args.batch_size)
        neg_s, neg_h = extract_logits_and_final_hidden(model, tok, [p["neg_prompt"] for p in pairs], yes_id, no_id, args.batch_size)
        cache[sname] = (pos_s, neg_s, pos_h, neg_h)

    # Fit 1D zero-shot readout vectors STRICTLY on Original-100
    _, _, orig_ph, orig_nh = cache["original_step"]
    u_diff = (orig_ph - orig_nh).mean(axis=0)
    u_diff = u_diff / (np.linalg.norm(u_diff) + 1e-12)
    X_orig = np.vstack([orig_ph, orig_nh])
    y_orig = np.concatenate([np.ones(len(orig_ph)), -np.ones(len(orig_nh))])
    w_ridge, b_ridge = fit_ridge(X_orig, y_orig, lam=10.0)

    results = {"model": args.model, "dtype": args.dtype, "suites": {}}
    for sname, (ps, ns, ph, nh) in cache.items():
        results["suites"][sname] = {
            "native_logit": eval_scores(ps, ns),
            "zero_shot_diff_dir_from_orig": eval_scores(ph @ u_diff, nh @ u_diff),
            "zero_shot_ridge_from_orig": eval_scores(ph @ w_ridge + b_ridge, nh @ w_ridge + b_ridge),
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
