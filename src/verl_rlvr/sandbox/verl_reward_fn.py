"""Drop-in `verl` custom_reward_function (`compute_score` + batch Ray dispatch).

Wire directly into verl Hydra CLI:
  reward.custom_reward_function.path=/abs/path/to/verl_reward_fn.py
  reward.custom_reward_function.name=compute_score
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from verl_rlvr.eval.math_verifier import verify_math_answer
from verl_rlvr.sandbox.code_verifier import verify_python_solution
from verl_rlvr.sandbox.ray_sandbox import verify_batch_parallel


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """verl-compatible single-sample reward function returning dict with `score` + `acc` + taxonomy."""
    src = (data_source or "").lower().strip()
    if src == "math500":
        mres = verify_math_answer(solution_str, str(ground_truth))
        return {
            "score": 1.0 if mres["passed"] else 0.0,
            "acc": 1.0 if mres["passed"] else 0.0,
            "category": "passed" if mres["passed"] else mres["reason"],
        }

    meta: dict[str, Any]
    if isinstance(ground_truth, str):
        try:
            meta = json.loads(ground_truth)
        except json.JSONDecodeError:
            meta = {"benchmark": src or "assert_suite", "test_code": ground_truth}
    elif isinstance(ground_truth, dict):
        meta = ground_truth
    else:
        raise ValueError(f"Unsupported ground_truth type: {type(ground_truth)!r}")

    res = verify_python_solution(
        solution_str,
        test_code=str(meta.get("test_code", "")),
        benchmark=str(meta.get("benchmark") or src or "assert_suite"),
        entry_point=str(meta.get("entry_point") or (extra_info or {}).get("entry_point", "")),
        prepend_prompt=str(meta.get("prepend_prompt", "")),
        timeout_sec=float(meta.get("timeout_sec", 5.0)),
    )
    return {
        "score": float(res.binary_reward),
        "acc": 1.0 if res.passed else 0.0,
        "category": res.category,
        "wall_sec": res.wall_sec,
    }


def compute_score_batch(
    data_sources: Sequence[str],
    solution_strs: Sequence[str],
    ground_truths: Sequence[Any],
    extra_infos: Sequence[dict[str, Any] | None] | None = None,
    *,
    backend: str = "auto",
    max_workers: int | None = None,
    timeout_sec: float = 5.0,
) -> list[dict[str, Any]]:
    """Batch reward evaluator that parallelizes Python code verifications on Ray/ThreadPool."""
    n = len(solution_strs)
    if not (len(data_sources) == n == len(ground_truths)):
        raise ValueError("Batch inputs must have equal length.")
    extras = extra_infos if extra_infos is not None else [None] * n

    out: list[dict[str, Any] | None] = [None] * n
    code_indices: list[int] = []
    code_items: list[dict[str, Any]] = []

    for i in range(n):
        src = (data_sources[i] or "").lower().strip()
        if src == "math500":
            out[i] = compute_score(src, solution_strs[i], ground_truths[i], extras[i])
            continue

        gt = ground_truths[i]
        meta = json.loads(gt) if isinstance(gt, str) else dict(gt)
        code_indices.append(i)
        code_items.append(
            {
                "task_id": (extras[i] or {}).get("task_id", f"idx_{i}"),
                "completion": solution_strs[i],
                "test_code": str(meta.get("test_code", "")),
                "benchmark": str(meta.get("benchmark") or src or "assert_suite"),
                "entry_point": str(meta.get("entry_point") or (extras[i] or {}).get("entry_point", "")),
                "prepend_prompt": str(meta.get("prepend_prompt", "")),
            }
        )

    if code_items:
        results, _, _ = verify_batch_parallel(
            code_items, backend=backend, max_workers=max_workers, timeout_sec=timeout_sec
        )
        for idx, res in zip(code_indices, results):
            out[idx] = {
                "score": float(res["binary_reward"]),
                "acc": 1.0 if res["passed"] else 0.0,
                "category": res["category"],
                "wall_sec": res["wall_sec"],
            }

    return [r for r in out if r is not None]
