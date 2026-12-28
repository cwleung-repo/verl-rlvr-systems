"""Difficulty sweet-spot filtering (anti-Zero-Std) and prompt length bucketing (Opt-4)."""

from __future__ import annotations

import random
from typing import Any, Sequence


def filter_difficulty_sweet_spot(
    probe_records: Sequence[dict[str, Any]],
    *,
    min_passes: int = 1,
    max_passes: int = 6,
    expected_k: int = 8,
    target_size: int | None = 2500,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep prompts whose Base k-sample pass count lies strictly in [min_passes, max_passes].

    Removes 0/k (unlearnable zero-gradient) and (k-1..k)/k (saturated zero-std) prompts
    before RL training begins.
    """
    if min_passes < 0 or max_passes > expected_k or min_passes > max_passes:
        raise ValueError(
            f"Invalid sweet-spot bounds: min_passes={min_passes}, max_passes={max_passes}, k={expected_k}"
        )

    kept: list[dict[str, Any]] = []
    too_hard = 0
    too_easy = 0
    histogram: dict[int, int] = {i: 0 for i in range(expected_k + 1)}

    for rec in probe_records:
        c = int(rec["n_passed"])
        n = int(rec.get("n_samples", expected_k))
        if n != expected_k:
            raise ValueError(f"Expected {expected_k} samples for {rec.get('task_id')}, got {n}")
        if c < 0 or c > n:
            raise ValueError(f"Invalid n_passed={c} for n_samples={n}")
        histogram[c] = histogram.get(c, 0) + 1
        if c < min_passes:
            too_hard += 1
        elif c > max_passes:
            too_easy += 1
        else:
            kept.append(rec)

    rng = random.Random(seed)
    rng.shuffle(kept)
    if target_size is not None and len(kept) > target_size:
        selected = kept[:target_size]
    else:
        selected = kept

    n_in = len(probe_records)
    zero_std_before = (histogram.get(0, 0) + histogram.get(expected_k, 0)) / float(max(1, n_in))
    report = {
        "n_input": n_in,
        "expected_k": expected_k,
        "sweet_spot_range": [min_passes, max_passes],
        "n_too_hard": too_hard,
        "n_too_easy": too_easy,
        "n_eligible": len(kept),
        "n_selected": len(selected),
        "raw_zero_std_fraction": round(zero_std_before, 4),
        "pass_count_histogram": {str(k): v for k, v in sorted(histogram.items())},
    }
    return selected, report


def length_bucket_batches(
    items: Sequence[dict[str, Any]],
    batch_size: int,
    *,
    length_key: str = "est_tokens",
    mega_batch_mult: int = 8,
    seed: int = 42,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Group prompts into length-homogeneous batches (Opt-4) to slash rollout straggler bubbles.

    Uses semi-sorted mega-batches (length-sort inside random mega-batches, then shuffle
    resulting micro-batches) so gradient stochasticity is preserved while within-batch
    max-minus-mean straggler padding drops sharply.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not items:
        return [], {"n_items": 0, "n_batches": 0, "unbucketed_bubble_pct": 0.0, "bucketed_bubble_pct": 0.0}

    def _bubble_pct(batches: Sequence[Sequence[dict[str, Any]]]) -> float:
        total_slots = 0
        wasted_slots = 0
        for b in batches:
            lens = [max(1, int(x.get(length_key, len(str(x.get("prompt", ""))) // 4))) for x in b]
            mx = max(lens)
            total_slots += mx * len(lens)
            wasted_slots += sum(mx - ln for ln in lens)
        return round(100.0 * wasted_slots / float(max(1, total_slots)), 2)

    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    unbucketed_batches = [shuffled[i : i + batch_size] for i in range(0, len(shuffled), batch_size)]

    mega_size = max(batch_size, batch_size * mega_batch_mult)
    bucketed_batches: list[list[dict[str, Any]]] = []
    for start in range(0, len(shuffled), mega_size):
        chunk = shuffled[start : start + mega_size]
        chunk.sort(key=lambda x: int(x.get(length_key, len(str(x.get("prompt", ""))) // 4)))
        for i in range(0, len(chunk), batch_size):
            bucketed_batches.append(chunk[i : i + batch_size])
    rng.shuffle(bucketed_batches)

    unb = _bubble_pct(unbucketed_batches)
    bkt = _bubble_pct(bucketed_batches)
    reduction_pct = round(100.0 * (unb - bkt) / unb, 2) if unb > 0 else 0.0
    return bucketed_batches, {
        "n_items": len(items),
        "batch_size": batch_size,
        "n_batches": len(bucketed_batches),
        "unbucketed_bubble_pct": unb,
        "bucketed_bubble_pct": bkt,
        "straggler_bubble_reduction_pct": reduction_pct,
    }
