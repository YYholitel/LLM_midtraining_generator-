"""Quantitative Backflow Metrics Engine: Difficulty, Diversity, Reasoning Density & NLL/Entropy.

Computes auditable per-trajectory and pool-level indicators for mid-training data curation:
  - Difficulty proxies: exact Qwen3 token length quantiles, step count, LaTeX operator complexity
  - Diversity metrics: unique mother problems, multiplicity distribution, Gini, Shannon entropy,
    TF-IDF + SVD + K-Means semantic clusters, Vendi Score (effective independent problems), Distinct-n
  - Reasoning / Information Density: zlib compression ratio, formula/equation line density,
    logical transition density, 4-gram repetition ratio, filler/shell noise rate, composite density score
  - Reference-model learnability & exploration (optional GPU/CPU pass): token-level conditional NLL,
    Perplexity, mean policy entropy H_t, and high-entropy bifurcation-token fraction (H_t > 1.0 nats)
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .pack_shards import DEFAULT_TOKENIZER_PATH, Qwen3CpuTokenizer

LATEX_CMD_RE = re.compile(
    r"\\(?:frac|dfrac|tfrac|int|iint|sum|prod|sqrt|sin|cos|tan|cot|sec|csc|ln|log|exp|lim|infty|"
    r"alpha|beta|gamma|delta|theta|pi|sigma|omega|le|leq|ge|geq|neq|approx|equiv|cdot|times|"
    r"pm|mp|to|rightarrow|Rightarrow|implies|iff|in|notin|subset|cup|cap|binom|choose|boxed|left|right)\b"
)
MATH_SPAN_RE = re.compile(
    r"\$\$.*?\$\$|\\\[.*?\\\]|\\\((?:[^\\]|\\[^)])*?\\\)|\$(?!\s)[^$\n]+?(?<!\s)\$",
    re.DOTALL,
)
EQUATION_LINE_RE = re.compile(
    r"(?:=|\\le|\\ge|\\leq|\\geq|\\neq|\\equiv|\\approx|\\Rightarrow|\\implies|\\to|\\frac|\\int|\\sqrt|\\boxed|\$)"
)
LOGICAL_CONNECTOR_RE = re.compile(
    r"\b(?:therefore|hence|thus|since|because|suppose|assume|substitute|substituting|let|case|"
    r"verify|check|contradiction|implies|consequently|follows|obtain|yields|simplify|expanding|"
    r"factoring|differentiate|integrate|domain|constraint)\b|"
    r"(?:因此|所以|因为|由于|假设|设|令|代入|验证|检查|矛盾|可得|化简|展开|求导|积分|定义域|分类讨论)",
    re.IGNORECASE,
)
FILLER_PHRASE_RE = re.compile(
    r"\b(?:wait,?\s*let me|hmm+|let's see|let me think|oh,?\s*wait|actually,?\s*wait|"
    r"double[\s-]check|just to be sure|hold on|let me check again)\b",
    re.IGNORECASE,
)
SHELL_OR_FENCE_RE = re.compile(
    r"```(?:python|output)\b|Action:\s*verify|Self-Verification Step:|\[VERIFIER_LOG\]|\[SOLVER_DUMP\]",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"\\[a-zA-Z]+|[a-zA-Z0-9_]+|[\u4e00-\u9fff]")
STEP_MARKER_RE = re.compile(
    r"(?:^|\n)\s*(?:Step\s*\d+|#{1,4}\s+|\d+\.\s+|\*\*(?:Step|\d+)|[-*]\s+)",
    re.IGNORECASE,
)


def gini_coefficient(values: Sequence[float]) -> float:
    """Exact Gini coefficient in [0, 1] (0 = perfectly uniform, 1 = maximal concentration)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(arr == 0):
        return 0.0
    arr = np.sort(np.maximum(arr, 0.0))
    n = arr.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def normalized_shannon_entropy(counts: Sequence[float]) -> float:
    """Normalized Shannon entropy H / log(K) in [0, 1]."""
    arr = np.asarray(counts, dtype=np.float64)
    arr = arr[arr > 0]
    k = arr.size
    if k <= 1:
        return 0.0
    p = arr / np.sum(arr)
    h = -float(np.sum(p * np.log(p)))
    return float(h / math.log(k))


def compute_vendi_score(tfidf_matrix: Any, max_samples: int = 500, seed: int = 42) -> Dict[str, Any]:
    """Compute Vendi Score = exp(-sum(lambda_i * log(lambda_i))) on cosine similarity kernel.

    Represents the effective number of semantically independent problems in the sample.
    """
    n_total = tfidf_matrix.shape[0]
    if n_total < 2:
        return {"sample_size": n_total, "vendi_score": float(n_total), "normalized_vendi_ratio": 1.0}

    rng = np.random.default_rng(seed)
    if n_total > max_samples:
        idx = rng.choice(n_total, size=max_samples, replace=False)
        sub = tfidf_matrix[idx]
    else:
        sub = tfidf_matrix

    n = sub.shape[0]
    # L2-normalized TF-IDF rows => dense cosine similarity kernel K = (X X^T) / n
    gram = (sub @ sub.T).toarray().astype(np.float64) / float(n)
    eigvals = np.linalg.eigvalsh(gram)
    eigvals = eigvals[eigvals > 1e-10]
    eigvals = eigvals / np.sum(eigvals)
    entropy = -float(np.sum(eigvals * np.log(eigvals)))
    vendi = float(math.exp(entropy))
    return {
        "sample_size": int(n),
        "vendi_score": round(vendi, 2),
        "normalized_vendi_ratio": round(vendi / float(n), 4),
    }


def compute_trajectory_metrics(
    prompt: str,
    solution: str,
    *,
    tokenizer: Optional[Qwen3CpuTokenizer] = None,
) -> Dict[str, Any]:
    """Compute per-trajectory difficulty proxies and reasoning density indicators."""
    p_txt = (prompt or "").strip()
    s_txt = (solution or "").strip()
    full_txt = f"Problem:\n{p_txt}\n\nSolution:\n{s_txt}"

    if tokenizer is not None:
        p_toks = len(tokenizer.tokenizer.encode(p_txt, add_special_tokens=False).ids)
        s_toks = len(tokenizer.tokenizer.encode(s_txt, add_special_tokens=False).ids)
        full_toks = p_toks + s_toks + 4
    else:
        p_toks = max(1, len(p_txt) // 4)
        s_toks = max(1, len(s_txt) // 4)
        full_toks = p_toks + s_toks

    # 1. Zlib compression ratio (low header overhead -> measures non-redundancy / information density)
    s_bytes = s_txt.encode("utf-8")
    if len(s_bytes) >= 32:
        zlib_ratio = len(zlib.compress(s_bytes, level=6)) / float(len(s_bytes))
    else:
        zlib_ratio = 0.0

    # 2. Formula & equation derivation density
    non_ws_len = max(1, len(re.sub(r"\s+", "", s_txt)))
    math_chars = sum(len(re.sub(r"\s+", "", m.group(0))) for m in MATH_SPAN_RE.finditer(s_txt))
    formula_char_ratio = min(1.0, math_chars / float(non_ws_len))

    lines = [ln.strip() for ln in s_txt.splitlines() if ln.strip()]
    eq_lines = sum(1 for ln in lines if EQUATION_LINE_RE.search(ln))
    equation_line_ratio = eq_lines / float(max(1, len(lines)))

    latex_ops_count = len(LATEX_CMD_RE.findall(s_txt))
    step_count = max(1, len(STEP_MARKER_RE.findall(s_txt)) or len(lines))
    has_boxed = r"\boxed{" in s_txt

    # 3. Logical transition density & filler/shell noise
    denom_100 = max(s_toks / 100.0, 0.25)
    logical_hits = len(LOGICAL_CONNECTOR_RE.findall(s_txt))
    logical_per_100 = logical_hits / denom_100

    filler_hits = len(FILLER_PHRASE_RE.findall(s_txt))
    filler_per_100 = filler_hits / denom_100
    shell_or_fence = bool(SHELL_OR_FENCE_RE.search(s_txt))

    # 4. 4-gram repetition ratio inside solution
    words = WORD_RE.findall(s_txt.lower())
    if len(words) >= 8:
        ng4 = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        ngram4_rep = 1.0 - (len(set(ng4)) / float(len(ng4)))
    else:
        ngram4_rep = 0.0

    # 5. Composite Reasoning Density Score in [0, 1]
    c_zlib = min(1.0, max(0.0, zlib_ratio / 0.55))
    c_eq = min(1.0, max(0.0, equation_line_ratio / 0.70))
    c_logic = min(1.0, max(0.0, logical_per_100 / 4.0))
    c_nonrep = 1.0 - min(1.0, max(0.0, ngram4_rep / 0.40))
    penalty = 0.10 if shell_or_fence else 0.0
    penalty += min(0.10, 0.02 * filler_per_100)
    composite_density = max(
        0.0,
        min(1.0, 0.35 * c_zlib + 0.30 * c_eq + 0.20 * c_logic + 0.15 * c_nonrep - penalty),
    )

    return {
        "prompt_tokens": int(p_toks),
        "solution_tokens": int(s_toks),
        "total_tokens": int(full_toks),
        "step_count": int(step_count),
        "latex_ops_count": int(latex_ops_count),
        "has_boxed_answer": bool(has_boxed),
        "zlib_compression_ratio": round(zlib_ratio, 4),
        "formula_char_ratio": round(formula_char_ratio, 4),
        "equation_line_ratio": round(equation_line_ratio, 4),
        "logical_connector_per_100tok": round(logical_per_100, 4),
        "filler_phrase_per_100tok": round(filler_per_100, 4),
        "ngram4_repetition_ratio": round(ngram4_rep, 4),
        "shell_or_fence_hit": shell_or_fence,
        "composite_reasoning_density": round(composite_density, 4),
    }


def _quantiles(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "p99": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
    }


def compute_lexical_distinct_n(texts: Sequence[str], max_docs: int = 2000, seed: int = 42) -> Dict[str, float]:
    """Compute Distinct-1, Distinct-2, and Distinct-4 lexical diversity across solution texts."""
    if not texts:
        return {"distinct_1": 0.0, "distinct_2": 0.0, "distinct_4": 0.0}
    rng = np.random.default_rng(seed)
    if len(texts) > max_docs:
        idxs = rng.choice(len(texts), size=max_docs, replace=False)
        sample = [texts[int(i)] for i in idxs]
    else:
        sample = list(texts)

    u1: set[str] = set()
    u2: set[Tuple[str, str]] = set()
    u4: set[Tuple[str, str, str, str]] = set()
    t1 = t2 = t4 = 0
    for txt in sample:
        ws = WORD_RE.findall(txt.lower())
        n = len(ws)
        t1 += n
        u1.update(ws)
        if n >= 2:
            t2 += n - 1
            u2.update((ws[i], ws[i + 1]) for i in range(n - 1))
        if n >= 4:
            t4 += n - 3
            u4.update((ws[i], ws[i + 1], ws[i + 2], ws[i + 3]) for i in range(n - 3))
    return {
        "distinct_1": round(len(u1) / float(max(1, t1)), 4),
        "distinct_2": round(len(u2) / float(max(1, t2)), 4),
        "distinct_4": round(len(u4) / float(max(1, t4)), 4),
    }


def _spherical_kmeans_numpy(
    emb: np.ndarray,
    n_clusters: int,
    *,
    n_iter: int = 15,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic, dependency-free Spherical K-Means on L2-normalized embeddings."""
    n_docs = emb.shape[0]
    k = min(max(1, int(n_clusters)), n_docs)
    rng = np.random.default_rng(seed)
    # K-means++ style spread initialization on cosine distance
    chosen = [int(rng.integers(0, n_docs))]
    centers = np.empty((k, emb.shape[1]), dtype=np.float64)
    centers[0] = emb[chosen[0]]
    min_dist = np.full(n_docs, np.inf, dtype=np.float64)
    for c_idx in range(1, k):
        sims = emb @ centers[c_idx - 1]
        dists = np.maximum(0.0, 1.0 - sims)
        min_dist = np.minimum(min_dist, dists)
        total = float(np.sum(min_dist))
        if total <= 1e-12:
            pick = int(rng.integers(0, n_docs))
        else:
            probs = min_dist / total
            pick = int(rng.choice(n_docs, p=probs))
        centers[c_idx] = emb[pick]

    labels = np.zeros(n_docs, dtype=np.int32)
    for _ in range(n_iter):
        sims = emb @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                mean_vec = np.mean(emb[mask], axis=0)
                norm = float(np.linalg.norm(mean_vec))
                centers[c_idx] = mean_vec / max(norm, 1e-8)
    return labels


def compute_semantic_diversity(
    prompts: Sequence[str],
    *,
    n_clusters: int = 32,
    vendi_max_samples: int = 500,
    seed: int = 42,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute TF-IDF + SVD + Spherical K-Means semantic cluster balance and Vendi Score on unique prompts."""
    n_docs = len(prompts)
    if n_docs < 4:
        return (
            {
                "unique_prompts_analyzed": n_docs,
                "vendi": {"sample_size": n_docs, "vendi_score": float(n_docs), "normalized_vendi_ratio": 1.0},
                "clusters_requested": 1,
                "active_clusters": 1,
                "cluster_normalized_entropy": 0.0,
                "top5_cluster_share": 1.0,
                "mean_nn_cosine_distance": 0.0,
            },
            np.zeros(n_docs, dtype=np.int32),
        )

    vec = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        token_pattern=r"(?u)\\?[a-zA-Z0-9_]+|[\u4e00-\u9fff]",
    )
    X = vec.fit_transform(prompts)
    vendi_info = compute_vendi_score(X, max_samples=vendi_max_samples, seed=seed)

    # Mean nearest-neighbor cosine distance on the same stratified sample
    rng = np.random.default_rng(seed)
    nn_n = min(n_docs, vendi_max_samples)
    nn_idx = rng.choice(n_docs, size=nn_n, replace=False) if n_docs > nn_n else np.arange(n_docs)
    sub_X = X[nn_idx]
    sim_mat = (sub_X @ sub_X.T).toarray()
    np.fill_diagonal(sim_mat, -1.0)
    max_nn_sim = np.max(sim_mat, axis=1)
    mean_nn_dist = float(np.mean(1.0 - np.clip(max_nn_sim, 0.0, 1.0)))

    # SVD + Spherical K-Means clustering
    eff_k = min(n_clusters, max(2, n_docs // 10))
    svd_dim = min(64, X.shape[1] - 1, n_docs - 1)
    if svd_dim >= 2:
        svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
        emb = svd.fit_transform(X).astype(np.float64)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-8)
    else:
        emb = X.toarray().astype(np.float64)

    labels = _spherical_kmeans_numpy(emb, n_clusters=eff_k, n_iter=15, seed=seed)
    c_counts = Counter(labels.tolist())
    counts_sorted = sorted(c_counts.values(), reverse=True)
    top5_share = sum(counts_sorted[:5]) / float(n_docs)

    summary = {
        "unique_prompts_analyzed": int(n_docs),
        "vendi": vendi_info,
        "clusters_requested": int(eff_k),
        "active_clusters": int(len(c_counts)),
        "cluster_normalized_entropy": round(normalized_shannon_entropy(counts_sorted), 4),
        "cluster_gini": round(gini_coefficient(counts_sorted), 4),
        "top5_cluster_share": round(top5_share, 4),
        "mean_nn_cosine_distance": round(mean_nn_dist, 4),
    }
    return summary, labels.astype(np.int32)


def compute_pool_summary(
    pool_name: str,
    records: Sequence[Dict[str, Any]],
    *,
    vendi_max_samples: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate all difficulty, diversity, reasoning density, and optional NLL/entropy metrics for a pool."""
    n = len(records)
    if n == 0:
        return {"pool_name": pool_name, "count": 0}

    template_counts = Counter(str(r.get("template_hash") or r.get("problem_id") or i) for i, r in enumerate(records))
    mult_vals = list(template_counts.values())
    source_counts = Counter(str(r.get("sub_source") or r.get("source") or "unknown") for r in records)

    # Deduplicate prompts by template_hash for semantic diversity of mother problems
    unique_prompt_map: Dict[str, str] = {}
    for i, r in enumerate(records):
        th = str(r.get("template_hash") or r.get("problem_id") or i)
        if th not in unique_prompt_map:
            unique_prompt_map[th] = str(r.get("prompt") or "")
    sem_div, _ = compute_semantic_diversity(
        list(unique_prompt_map.values()),
        vendi_max_samples=vendi_max_samples,
        seed=seed,
    )

    sol_texts = [str(r.get("solution") or "") for r in records]
    lex_div = compute_lexical_distinct_n(sol_texts, seed=seed)

    def _vals(key: str) -> List[float]:
        return [float(r["metrics"][key]) for r in records if key in r.get("metrics", {}) and r["metrics"][key] is not None]

    nll_vals = _vals("ref_mean_nll")
    ent_vals = _vals("ref_mean_entropy")
    hi_ent_vals = _vals("ref_high_entropy_frac")

    summary: Dict[str, Any] = {
        "pool_name": pool_name,
        "count": n,
        "total_tokens": int(sum(int(r["metrics"]["total_tokens"]) for r in records)),
        "total_solution_tokens": int(sum(int(r["metrics"]["solution_tokens"]) for r in records)),
        "sub_source_distribution": dict(source_counts.most_common(20)),
        "difficulty_proxies": {
            "total_tokens": _quantiles(_vals("total_tokens")),
            "solution_tokens": _quantiles(_vals("solution_tokens")),
            "step_count": _quantiles(_vals("step_count")),
            "latex_ops_count": _quantiles(_vals("latex_ops_count")),
            "boxed_answer_rate": round(
                sum(1 for r in records if r["metrics"].get("has_boxed_answer")) / float(n), 4
            ),
        },
        "diversity": {
            "unique_templates": len(template_counts),
            "avg_trajectories_per_template": round(n / float(max(1, len(template_counts))), 4),
            "max_trajectories_per_template": int(max(mult_vals)),
            "p95_trajectories_per_template": round(float(np.percentile(mult_vals, 95)), 2),
            "frac_templates_gt_4": round(sum(1 for v in mult_vals if v > 4) / float(len(mult_vals)), 4),
            "template_gini": round(gini_coefficient(mult_vals), 4),
            "template_normalized_entropy": round(normalized_shannon_entropy(mult_vals), 4),
            "semantic_problem_diversity": sem_div,
            "lexical_solution_diversity": lex_div,
        },
        "reasoning_density": {
            "zlib_compression_ratio": _quantiles(_vals("zlib_compression_ratio")),
            "formula_char_ratio": _quantiles(_vals("formula_char_ratio")),
            "equation_line_ratio": _quantiles(_vals("equation_line_ratio")),
            "logical_connector_per_100tok": _quantiles(_vals("logical_connector_per_100tok")),
            "filler_phrase_per_100tok": _quantiles(_vals("filler_phrase_per_100tok")),
            "ngram4_repetition_ratio": _quantiles(_vals("ngram4_repetition_ratio")),
            "shell_or_fence_rate": round(
                sum(1 for r in records if r["metrics"].get("shell_or_fence_hit")) / float(n), 4
            ),
            "composite_reasoning_density": _quantiles(_vals("composite_reasoning_density")),
        },
    }
    if nll_vals:
        summary["reference_model_nll_entropy"] = {
            "scored_sample_count": len(nll_vals),
            "ref_mean_nll": _quantiles(nll_vals),
            "ref_perplexity_median": round(math.exp(float(np.median(nll_vals))), 3),
            "ref_perplexity_mean_exp": round(math.exp(float(np.mean(nll_vals))), 3),
            "ref_mean_entropy_nats": _quantiles(ent_vals),
            "ref_high_entropy_frac_gt1nat": _quantiles(hi_ent_vals),
        }
    return summary
