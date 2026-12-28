"""Trainer–Rollout Numerical Parity Auditor (vLLM rollout_log_probs vs FSDP old_log_probs).

In disaggregated RL engines (verl + vLLM + FSDP), BF16/PagedAttention/CUDA-Graph rollout
log-probs can diverge from FSDP Actor recomputed `old_log_probs`, silently skewing
Importance Sampling ratios `pi_theta / pi_old` and triggering training instability.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def audit_trainer_rollout_parity(
    rollout_log_probs: Sequence[float],
    actor_old_log_probs: Sequence[float],
    *,
    response_mask: Sequence[int | bool] | None = None,
    precision_label: str = "bf16_vllm_vs_fsdp",
) -> dict[str, Any]:
    """Compute token-level divergence and IS ratio drift between vLLM rollout and FSDP actor."""
    if len(rollout_log_probs) != len(actor_old_log_probs):
        raise ValueError(
            f"Length mismatch: rollout={len(rollout_log_probs)} vs actor={len(actor_old_log_probs)}"
        )
    if response_mask is not None and len(response_mask) != len(rollout_log_probs):
        raise ValueError("response_mask length must match log_prob sequences.")

    signed_diffs: list[float] = []
    abs_diffs: list[float] = []
    is_drifts: list[float] = []

    for idx, (r_lp, a_lp) in enumerate(zip(rollout_log_probs, actor_old_log_probs)):
        if response_mask is not None and not response_mask[idx]:
            continue
        rf = float(r_lp)
        af = float(a_lp)
        if not (math.isfinite(rf) and math.isfinite(af)):
            raise ValueError(f"Non-finite log_prob at index {idx}: rollout={rf}, actor={af}")
        diff = af - rf
        signed_diffs.append(diff)
        abs_diffs.append(abs(diff))
        # IS drift if rollout policy were used directly without recomputation: |exp(actor - rollout) - 1|
        clamped = max(-20.0, min(20.0, diff))
        is_drifts.append(abs(math.exp(clamped) - 1.0))

    n = len(abs_diffs)
    if n == 0:
        return {
            "precision_label": precision_label,
            "n_tokens": 0,
            "parity_status": "EMPTY",
        }

    abs_sorted = sorted(abs_diffs)
    drift_sorted = sorted(is_drifts)

    mean_abs = sum(abs_diffs) / float(n)
    mean_signed = sum(signed_diffs) / float(n)
    med_abs = _percentile(abs_sorted, 0.50)
    p95_abs = _percentile(abs_sorted, 0.95)
    p99_abs = _percentile(abs_sorted, 0.99)
    max_abs = abs_sorted[-1]
    p95_drift = _percentile(drift_sorted, 0.95)
    max_drift = drift_sorted[-1]
    frac_over_005 = sum(1 for d in abs_diffs if d > 0.05) / float(n)

    if p99_abs < 0.05 and p95_drift < 0.05:
        status = "PASS_TIGHT"
    elif p99_abs < 0.15 and p95_drift < 0.15:
        status = "WARN_MODERATE_DRIFT"
    else:
        status = "FAIL_HIGH_DRIFT"

    return {
        "precision_label": precision_label,
        "n_tokens": n,
        "mean_signed_delta_logp": round(mean_signed, 6),
        "mean_abs_delta_logp": round(mean_abs, 6),
        "median_abs_delta_logp": round(med_abs, 6),
        "p95_abs_delta_logp": round(p95_abs, 6),
        "p99_abs_delta_logp": round(p99_abs, 6),
        "max_abs_delta_logp": round(max_abs, 6),
        "p95_is_ratio_drift": round(p95_drift, 6),
        "max_is_ratio_drift": round(max_drift, 6),
        "frac_tokens_abs_diff_gt_0_05": round(frac_over_005, 6),
        "parity_status": status,
    }
