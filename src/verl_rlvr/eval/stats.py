"""Paired evaluation statistics: Exact McNemar, Bootstrap 95% CI, unbiased Pass@k, Error Taxonomy."""

from __future__ import annotations

from collections import Counter
import math
import random
from typing import Any, Sequence

from verl_rlvr.sandbox.code_verifier import TAXONOMY_CATEGORIES


def exact_mcnemar_test(base_outcomes: Sequence[bool], cand_outcomes: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary pass/fail outcomes (log-space safe for any n)."""
    if len(base_outcomes) != len(cand_outcomes):
        raise ValueError("Paired outcomes must have identical length.")
    n = len(base_outcomes)
    b = sum(1 for x, y in zip(base_outcomes, cand_outcomes) if (not x) and y)
    c = sum(1 for x, y in zip(base_outcomes, cand_outcomes) if x and (not y))
    discordant = b + c

    if discordant == 0:
        p_val = 1.0
    else:
        k = min(b, c)
        log_half = -math.log(2.0)
        log_fact_n = math.lgamma(discordant + 1)
        log_terms = [
            log_fact_n - math.lgamma(j + 1) - math.lgamma(discordant - j + 1) + discordant * log_half
            for j in range(k + 1)
        ]
        m_log = max(log_terms)
        tail = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
        p_val = min(1.0, 2.0 * tail)

    base_solves = sum(1 for x in base_outcomes if x)
    cand_solves = sum(1 for y in cand_outcomes if y)
    return {
        "n": n,
        "base_solves": base_solves,
        "cand_solves": cand_solves,
        "delta_solves": cand_solves - base_solves,
        "base_rate": round(base_solves / float(n), 4) if n else 0.0,
        "cand_rate": round(cand_solves / float(n), 4) if n else 0.0,
        "delta_pp": round(((cand_solves - base_solves) / float(n)) * 100.0, 2) if n else 0.0,
        "b_cand_only": b,
        "c_base_only": c,
        "p_value_exact_two_sided": round(p_val, 6),
    }


def bootstrap_paired_ci(
    base_outcomes: Sequence[bool],
    cand_outcomes: Sequence[bool],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Deterministic paired bootstrap CI for `(cand_rate - base_rate)`."""
    if len(base_outcomes) != len(cand_outcomes):
        raise ValueError("Paired outcomes must have identical length.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(base_outcomes)
    if n == 0:
        return {"mean_delta_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0}

    diffs = [int(y) - int(x) for x, y in zip(base_outcomes, cand_outcomes)]
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append((total / float(n)) * 100.0)
    samples.sort()

    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_resamples)))
    hi_idx = min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1)
    mean_d_pp = (sum(diffs) / float(n)) * 100.0
    return {
        "mean_delta_pp": round(mean_d_pp, 2),
        "ci_low_pp": round(samples[lo_idx], 2),
        "ci_high_pp": round(samples[hi_idx], 2),
    }


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased Pass@k estimator (Chen et al., 2021): 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    if c < 0 or c > n:
        raise ValueError(f"c must be in [0, n], got c={c}, n={n}")
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def summarize_error_taxonomy(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Return 100%-summing mutually exclusive 5-way Error Taxonomy counts and percentages."""
    n = len(results)
    counts = Counter(r["category"] for r in results)
    for cat in TAXONOMY_CATEGORIES:
        counts.setdefault(cat, 0)
    pcts = {cat: round(100.0 * counts[cat] / n, 2) if n else 0.0 for cat in TAXONOMY_CATEGORIES}
    return {
        "n": n,
        "counts": {cat: int(counts[cat]) for cat in TAXONOMY_CATEGORIES},
        "pcts": pcts,
        "pass_rate": round(counts["passed"] / n, 4) if n else 0.0,
    }


def compare_paired_arms(
    arm_a_name: str,
    arm_a_outcomes: Sequence[bool],
    arm_b_name: str,
    arm_b_outcomes: Sequence[bool],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Full paired statistical comparison between two arms (e.g., M1 SFT vs M3 DAPO)."""
    mc = exact_mcnemar_test(arm_a_outcomes, arm_b_outcomes)
    ci = bootstrap_paired_ci(arm_a_outcomes, arm_b_outcomes, n_resamples=n_resamples, seed=seed)
    return {
        "base_arm": arm_a_name,
        "cand_arm": arm_b_name,
        **mc,
        **ci,
        "significant_p01": mc["p_value_exact_two_sided"] < 0.01 and mc["delta_solves"] > 0,
        "significant_p05": mc["p_value_exact_two_sided"] < 0.05 and mc["delta_solves"] > 0,
    }
