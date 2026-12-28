"""Pure-stdlib reference implementations for Standard GRPO vs. DAPO objectives and KL."""

from __future__ import annotations

import math
from typing import Any, Sequence


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    variant: str = "grpo",
    min_spread: float = 1e-6,
    eps: float = 1e-8,
) -> tuple[list[float], bool]:
    """Compute group-relative advantages and detect zero-std groups.

    Variants:
      - `grpo`: A_i = (R_i - mean(R)) / (std(R) + eps)
      - `dapo`: same group normalization on surviving non-zero-std groups, paired with
        dynamic group filtering (see `filter_zero_std_groups`).
      - `dr_grpo`: A_i = R_i - mean(R) (unnormalized advantage for reference).
    """
    if variant not in ("grpo", "dapo", "dr_grpo"):
        raise ValueError(f"Unknown RL variant: {variant!r}")
    n = len(rewards)
    if n == 0:
        return [], True
    vals = [float(r) for r in rewards]
    if any(not math.isfinite(x) for x in vals):
        raise ValueError(f"Non-finite reward in group: {vals}")

    mean_r = sum(vals) / float(n)
    spread = max(vals) - min(vals)
    std = math.sqrt(sum((x - mean_r) ** 2 for x in vals) / float(n))
    is_zero_std = (spread <= min_spread) or (std <= min_spread)
    if is_zero_std:
        return [0.0] * n, True

    if variant == "dr_grpo":
        return [x - mean_r for x in vals], False
    return [(x - mean_r) / (std + eps) for x in vals], False


def schulman_k3_kl(logp_theta: float, logp_ref: float) -> float:
    """Exact non-negative Schulman k3 per-token KL estimator: exp(d) - d - 1, d = logp_ref - logp_theta."""
    if not (math.isfinite(logp_theta) and math.isfinite(logp_ref)):
        raise ValueError(f"Non-finite logprob in schulman_k3_kl: theta={logp_theta}, ref={logp_ref}")
    diff = max(-20.0, min(20.0, float(logp_ref) - float(logp_theta)))
    return max(0.0, math.exp(diff) - diff - 1.0)


def clipped_surrogate_loss(
    seq_logp_new: Sequence[Sequence[float]],
    seq_logp_old: Sequence[Sequence[float]],
    seq_advantages: Sequence[float],
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    loss_agg_mode: str = "seq-mean-token-mean",
) -> dict[str, float]:
    """Reference PPO/GRPO/DAPO clipped surrogate objective demonstrating exact loss aggregation.

    - Standard GRPO: `clip_low=0.2, clip_high=0.2, loss_agg_mode='seq-mean-token-mean'`
    - DAPO:          `clip_low=0.2, clip_high=0.28, loss_agg_mode='token-mean'`
    """
    if not (len(seq_logp_new) == len(seq_logp_old) == len(seq_advantages)):
        raise ValueError("Sequence counts for logp_new, logp_old, and advantages must match.")
    if loss_agg_mode not in ("seq-mean-token-mean", "token-mean"):
        raise ValueError(f"Unsupported loss_agg_mode: {loss_agg_mode!r}")
    if not seq_logp_new:
        return {"loss": 0.0, "clip_fraction": 0.0, "n_tokens": 0}

    per_seq_means: list[float] = []
    all_token_losses: list[float] = []
    n_clipped = 0
    n_tokens = 0

    for new_lps, old_lps, adv in zip(seq_logp_new, seq_logp_old, seq_advantages):
        if len(new_lps) != len(old_lps):
            raise ValueError("Token length mismatch within sequence.")
        if not new_lps:
            continue
        tok_losses: list[float] = []
        for ln, lo in zip(new_lps, old_lps):
            ratio = math.exp(max(-20.0, min(20.0, float(ln) - float(lo))))
            clipped_ratio = min(1.0 + clip_high, max(1.0 - clip_low, ratio))
            obj1 = ratio * float(adv)
            obj2 = clipped_ratio * float(adv)
            if obj2 < obj1:
                n_clipped += 1
            tok_loss = -min(obj1, obj2)
            tok_losses.append(tok_loss)
            all_token_losses.append(tok_loss)
            n_tokens += 1
        per_seq_means.append(sum(tok_losses) / float(len(tok_losses)))

    if n_tokens == 0:
        return {"loss": 0.0, "clip_fraction": 0.0, "n_tokens": 0}

    if loss_agg_mode == "token-mean":
        loss = sum(all_token_losses) / float(n_tokens)
    else:
        loss = sum(per_seq_means) / float(len(per_seq_means))

    return {
        "loss": round(loss, 6),
        "clip_fraction": round(n_clipped / float(n_tokens), 4),
        "n_tokens": n_tokens,
    }


def filter_zero_std_groups(
    groups: Sequence[dict[str, Any]],
    *,
    min_spread: float = 1e-6,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Simulate/audit DAPO online Zero-Std group filtering and effective gradient token share.

    Each group dict contains:
      - `prompt_id`: str
      - `rewards`: list[float]
      - `response_tokens`: list[int] (optional; defaults to 1 per response)
    """
    kept: list[dict[str, Any]] = []
    n_groups = len(groups)
    n_zero_std = 0
    total_tokens = 0
    active_grad_tokens = 0

    for g in groups:
        rewards = [float(r) for r in g["rewards"]]
        toks = sum(int(t) for t in g.get("response_tokens", [1] * len(rewards)))
        total_tokens += toks
        _, is_zero = compute_group_advantages(rewards, variant="dapo", min_spread=min_spread)
        if is_zero:
            n_zero_std += 1
        else:
            kept.append(g)
            active_grad_tokens += toks

    zero_frac = (n_zero_std / float(n_groups)) if n_groups else 0.0
    eff_tok_ratio = (active_grad_tokens / float(total_tokens)) if total_tokens else 0.0
    return kept, {
        "n_groups_total": n_groups,
        "n_groups_kept": len(kept),
        "n_groups_zero_std": n_zero_std,
        "zero_std_group_fraction": round(zero_frac, 4),
        "total_tokens": total_tokens,
        "effective_grad_tokens": active_grad_tokens,
        "effective_grad_token_ratio": round(eff_tok_ratio, 4),
    }
