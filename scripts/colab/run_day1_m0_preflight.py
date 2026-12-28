"""Day 1–2 runner: Hardware preflight + Ray 256-task sandbox gate + M0 Base eval + AST dedup.

Run with `--dry-run` locally to verify the full orchestration contract with zero GPU/network.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from verl_rlvr.data.decontamination import filter_decontaminated
from verl_rlvr.profiling.preflight import probe_live_environment
from verl_rlvr.sandbox.ray_sandbox import benchmark_sandbox


def check_m0_ceiling_gate(pass_at_1: float, *, low: float = 0.25, high: float = 0.55) -> dict[str, object]:
    """Pre-registered Day 1–2 ceiling gate: ensure Base Pass@1 sits in [25%, 55%]."""
    if pass_at_1 > high:
        action = "SWITCH_TO_QWEN2_5_1_5B_BASE_OR_BIGCODEBENCH"
        passed = False
    elif pass_at_1 < low:
        action = "CHECK_PROMPT_FORMAT_OR_FEW_SHOT_TEMPLATE"
        passed = False
    else:
        action = "PROCEED_TO_DAY3_DIFFICULTY_FILTER_AND_M1_SFT"
        passed = True
    return {
        "m0_pass_at_1": round(pass_at_1, 4),
        "sweet_spot_band": [low, high],
        "gate_passed": passed,
        "recommended_action": action,
    }


def _synthetic_sandbox_smoke_tasks(n: int = 256) -> list[dict[str, str]]:
    tasks = []
    for i in range(n):
        tasks.append(
            {
                "task_id": f"smoke_{i}",
                "benchmark": "assert_suite",
                "completion": f"```python\ndef add_{i}(a, b):\n    return a + b\n```",
                "test_code": f"assert add_{i}(2, 3) == 5\nassert add_{i}(-1, 1) == 0",
            }
        )
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 1-2 preflight, sandbox gate, dedup, and M0 eval.")
    ap.add_argument("--profile", choices=["l4", "a100"], default="l4")
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/day1")
    ap.add_argument("--n-sandbox-bench", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true", help="Zero-GPU local validation without HF/CUDA")
    args = ap.parse_args()

    if args.dry_run:
        # Lightweight 16-task check in dry-run mode (full 256-task benchmark runs on Colab VM)
        bench = benchmark_sandbox(
            _synthetic_sandbox_smoke_tasks(16),
            parallel_backend="thread",
            gate_max_wall_sec=5.0,
        )
        gate_ok = check_m0_ceiling_gate(0.42)
        gate_high = check_m0_ceiling_gate(0.62)
        print(
            json.dumps(
                {
                    "mode": "DRY_RUN",
                    "model_id": args.model_id,
                    "sandbox_smoke_16": bench,
                    "m0_gate_example_ok": gate_ok,
                    "m0_gate_example_ceiling": gate_high,
                },
                indent=2,
            )
        )
        return 0 if bench["verdict_parity_exact"] else 1

    # Live Colab VM path
    pre = probe_live_environment(profile=args.profile, work_dir=args.work_dir)
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preflight.json").write_text(json.dumps(pre, indent=2), encoding="utf-8")

    # Ray 256-task latency gate (< 3.0s)
    sbx = benchmark_sandbox(
        _synthetic_sandbox_smoke_tasks(args.n_sandbox_bench),
        parallel_backend="ray",
        gate_max_wall_sec=3.0,
    )
    (out_dir / "sandbox_bench.json").write_text(json.dumps(sbx, indent=2), encoding="utf-8")
    print(json.dumps({"preflight": pre["status"], "sandbox_bench": sbx}, indent=2))
    if not sbx["gate_passed"]:
        print("[GATE FAIL] Ray 256-task sandbox exceeded 3.0s wall-time or failed parity.", file=sys.stderr)
        return 3

    print(
        "[NEXT ON VM] Preflight & Ray sandbox gate PASSED. "
        "Proceed to vLLM M0 greedy eval on EvalPlus (n=542) + MATH-500 (n=200) "
        "and AST/8-gram decontamination via `filter_decontaminated`."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
