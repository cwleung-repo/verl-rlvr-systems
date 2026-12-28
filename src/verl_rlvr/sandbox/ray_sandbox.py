"""Opt-0 sequential vs. Opt-1 Ray async CPU sandbox verifier pool & latency benchmarker."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any, Sequence

from verl_rlvr.sandbox.code_verifier import VerifyResult, verify_python_solution


def _verify_one_dict(item: dict[str, Any], timeout_sec: float, mem_limit_mb: int) -> dict[str, Any]:
    res = verify_python_solution(
        item["completion"],
        item["test_code"],
        benchmark=item.get("benchmark", "assert_suite"),
        entry_point=item.get("entry_point", ""),
        is_raw_code=bool(item.get("is_raw_code", False)),
        prepend_prompt=item.get("prepend_prompt", ""),
        timeout_sec=timeout_sec,
        mem_limit_mb=mem_limit_mb,
    )
    out = res.to_dict()
    if "task_id" in item:
        out["task_id"] = item["task_id"]
    return out


def verify_batch_sequential(
    items: Sequence[dict[str, Any]],
    *,
    timeout_sec: float = 5.0,
    mem_limit_mb: int = 1024,
) -> tuple[list[dict[str, Any]], float]:
    """Opt-0 baseline: single-threaded sequential subprocess verification."""
    t0 = time.perf_counter()
    results = [_verify_one_dict(item, timeout_sec, mem_limit_mb) for item in items]
    return results, round(time.perf_counter() - t0, 4)


def verify_batch_parallel(
    items: Sequence[dict[str, Any]],
    *,
    backend: str = "auto",
    max_workers: int | None = None,
    timeout_sec: float = 5.0,
    mem_limit_mb: int = 1024,
) -> tuple[list[dict[str, Any]], float, str]:
    """Opt-1 parallel sandbox verification via Ray `@ray.remote` (when active) or ThreadPool.

    Note: Each verification spawns an isolated Python subprocess (`subprocess.Popen`), so
    a ThreadPool releases the GIL immediately while waiting on child processes and has
    zero pickling overhead when Ray is not initialized; on a Ray cluster (`backend='ray'`
    or `'auto'` with Ray installed), `@ray.remote` distributes workers cleanly across CPU
    cores under Ray's scheduler.
    """
    if backend not in ("auto", "ray", "thread"):
        raise ValueError(f"Unsupported backend: {backend!r}")

    n_workers = max_workers or max(1, min(len(items) or 1, os.cpu_count() or 4))
    t0 = time.perf_counter()

    use_ray = False
    ray_mod = None
    if backend in ("auto", "ray"):
        try:
            import ray as _ray  # type: ignore[import-not-found]
            if backend == "ray" or _ray.is_initialized():
                ray_mod = _ray
                use_ray = True
        except ImportError:
            if backend == "ray":
                raise RuntimeError("backend='ray' requested, but `ray` is not installed.")

    if use_ray and ray_mod is not None:
        if not ray_mod.is_initialized():
            ray_mod.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

        # Chunk items to amortize Ray task scheduling overhead while preserving exact order
        n_chunks = min(max(1, n_workers * 2), max(1, len(items)))
        indexed_chunks: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(n_chunks)]
        for i, item in enumerate(items):
            indexed_chunks[i % n_chunks].append((i, item))

        @ray_mod.remote(num_cpus=0.5)
        def _ray_verify_indexed(
            chunk: list[tuple[int, dict[str, Any]]], to_sec: float, mem_mb: int
        ) -> list[tuple[int, dict[str, Any]]]:
            return [(idx, _verify_one_dict(it, to_sec, mem_mb)) for idx, it in chunk]

        futures = [_ray_verify_indexed.remote(c, timeout_sec, mem_limit_mb) for c in indexed_chunks if c]
        ordered: list[dict[str, Any] | None] = [None] * len(items)
        for part in ray_mod.get(futures):
            for idx, res in part:
                ordered[idx] = res
        results = [r for r in ordered if r is not None]
        return results, round(time.perf_counter() - t0, 4), "ray"

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_verify_one_dict, item, timeout_sec, mem_limit_mb) for item in items]
        results = [f.result() for f in futs]
    return results, round(time.perf_counter() - t0, 4), "thread"


def benchmark_sandbox(
    items: Sequence[dict[str, Any]],
    *,
    parallel_backend: str = "auto",
    max_workers: int | None = None,
    timeout_sec: float = 5.0,
    gate_max_wall_sec: float = 3.0,
) -> dict[str, Any]:
    """Compare Opt-0 sequential vs Opt-1 parallel sandbox throughput on identical candidates."""
    seq_res, seq_wall = verify_batch_sequential(items, timeout_sec=timeout_sec)
    par_res, par_wall, used_backend = verify_batch_parallel(
        items, backend=parallel_backend, max_workers=max_workers, timeout_sec=timeout_sec
    )

    # Exact verdict parity check between Opt-0 and Opt-1
    exact_match = all(
        a["passed"] == b["passed"] and a["category"] == b["category"]
        for a, b in zip(seq_res, par_res)
    )
    speedup = round(seq_wall / par_wall, 2) if par_wall > 0 else 0.0
    reduction_pct = round(100.0 * (1.0 - par_wall / seq_wall), 2) if seq_wall > 0 else 0.0
    n = len(items)
    return {
        "n_items": n,
        "backend": used_backend,
        "max_workers": max_workers or (os.cpu_count() or 4),
        "sequential_wall_sec": seq_wall,
        "parallel_wall_sec": par_wall,
        "speedup_x": speedup,
        "latency_reduction_pct": reduction_pct,
        "parallel_tasks_per_sec": round(n / par_wall, 1) if par_wall > 0 else 0.0,
        "verdict_parity_exact": exact_match,
        "gate_max_wall_sec": gate_max_wall_sec,
        "gate_passed": exact_match and (par_wall <= gate_max_wall_sec),
    }
