"""Zero-GPU pure-stdlib Day 1–2 end-to-end self-test (no torch/ray/vllm/network required)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from verl_rlvr.data.decontamination import filter_decontaminated
from verl_rlvr.data.difficulty_filter import filter_difficulty_sweet_spot, length_bucket_batches
from verl_rlvr.eval.math_verifier import verify_math_answer
from verl_rlvr.eval.stats import compare_paired_arms, estimate_pass_at_k
from verl_rlvr.profiling.config_loader import compose_verl_command
from verl_rlvr.profiling.preflight import evaluate_preflight_spec
from verl_rlvr.profiling.step_profiler import (
    build_optimization_ladder,
    parse_verl_timing_dict,
    summarize_opt_stage,
)
from verl_rlvr.rl.objectives import clipped_surrogate_loss, filter_zero_std_groups, schulman_k3_kl
from verl_rlvr.rl.parity_audit import audit_trainer_rollout_parity
from verl_rlvr.sandbox.code_verifier import verify_python_solution
from verl_rlvr.sandbox.ray_sandbox import benchmark_sandbox


def main() -> int:
    # 1. Decontamination (exact + AST rename + 8-gram)
    eval_items = [
        {
            "task_id": "HumanEval/0",
            "prompt": "Write a function has_close_elements(numbers, threshold) that checks if two numbers are closer than threshold.",
            "code": "def has_close_elements(numbers, threshold):\n    for i in range(len(numbers)):\n        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n                return True\n    return False\n",
        }
    ]
    train_items = [
        {
            "task_id": "leak_renamed_ast",
            "prompt": "Check nearby floats in a list.",
            "code": "def check_near(xs, eps):\n    for a in range(len(xs)):\n        for b in range(a + 1, len(xs)):\n            if abs(xs[a] - xs[b]) < eps:\n                return True\n    return False\n",
        },
        {
            "task_id": "clean_task",
            "prompt": "Return the factorial of a non-negative integer n.",
            "code": "def fact(n):\n    r = 1\n    for k in range(2, n + 1):\n        r *= k\n    return r\n",
        },
    ]
    kept, dedup_rep = filter_decontaminated(train_items, eval_items)
    assert dedup_rep["zero_leakage_gate_passed"] and len(kept) == 1 and kept[0]["task_id"] == "clean_task"

    # 2. Anti-reward-hacking sandbox + parallel parity
    hack_res = verify_python_solution("```python\nimport sys\nsys.exit(0)\n```", "assert False", "assert_suite")
    assert not hack_res.passed and hack_res.error_head == "early_exit_without_passing_tests"

    ok_res = verify_python_solution("```python\ndef f(x): return x * 2\n```", "assert f(3) == 6", "assert_suite")
    assert ok_res.passed and ok_res.binary_reward == 1.0

    sbx_items = [
        {"task_id": f"t{i}", "completion": "```python\ndef f(x): return x+1\n```", "test_code": "assert f(2)==3"}
        for i in range(8)
    ]
    sbx_bench = benchmark_sandbox(sbx_items, parallel_backend="thread", gate_max_wall_sec=5.0)
    assert sbx_bench["verdict_parity_exact"]

    # 3. Preflight gate: must REJECT T4 and ACCEPT L4 & A100
    t4 = evaluate_preflight_spec(
        gpu_name="Tesla T4", compute_major=7, compute_minor=5, vram_gib=14.56, free_disk_gib=100.0, profile="l4"
    )
    assert t4["status"] == "PREFLIGHT_FAIL"
    l4 = evaluate_preflight_spec(
        gpu_name="NVIDIA L4",
        compute_major=8,
        compute_minor=9,
        vram_gib=22.5,
        free_disk_gib=120.0,
        profile="l4",
        packages={"torch": "2.6.0", "ray": "2.42.0", "verl": "0.4.0", "vllm": "0.8.4", "flash_attn": "2.7.4"},
    )
    assert l4["status"] == "PREFLIGHT_OK"

    # 4. Config composition across all 7 verl configs
    hw_a100 = REPO_ROOT / "configs" / "hardware" / "colab_a100_40gb.yaml"
    for cfg in sorted((REPO_ROOT / "configs" / "verl").glob("*.yaml")):
        cmd = compose_verl_command(
            cfg,
            hw_a100,
            model_path="Qwen/Qwen2.5-Coder-1.5B",
            train_parquet="/tmp/t.parquet",
            val_parquet="/tmp/v.parquet",
            reward_fn_path="/tmp/r.py",
        )
        assert cmd[0] == "python3" and any("calculate_log_probs=True" in c for c in cmd)

    # 5. Stats, MATH-500, DAPO vs GRPO, Parity, and Opt-0..Opt-4 ladder math
    base_o = [True] * 200 + [False] * 342
    cand_o = [True] * 240 + [False] * 302
    cmp_rep = compare_paired_arms("M1_SFT", base_o, "M3_DAPO", cand_o, n_resamples=1000)
    assert cmp_rep["significant_p01"] and abs(estimate_pass_at_k(8, 4, 1) - 0.5) < 1e-9
    assert verify_math_answer("Therefore \\boxed{\\frac{3}{6}}.", "0.5")["passed"]
    assert schulman_k3_kl(-1.2, -1.0) > 0.0

    parity = audit_trainer_rollout_parity([-1.0, -2.0, -0.5], [-1.002, -1.998, -0.501])
    assert parity["parity_status"] == "PASS_TIGHT"

    r0 = parse_verl_timing_dict(
        {"timing_s/gen": 40.0, "timing_s/reward": 12.0, "timing_s/old_log_prob": 6.0, "timing_s/update_actor": 14.0},
        step=1, raw_tokens=32768, effective_grad_tokens=16384, peak_vram_gib=26.0, zero_std_group_fraction=0.50,
    )
    r4 = parse_verl_timing_dict(
        {"timing_s/gen": 15.0, "timing_s/reward": 1.8, "timing_s/old_log_prob": 2.5, "timing_s/update_actor": 5.2, "timing_s/sleep": 0.6},
        step=1, raw_tokens=32768, effective_grad_tokens=29491, peak_vram_gib=31.0, zero_std_group_fraction=0.10,
    )
    ladder = build_optimization_ladder(
        [
            summarize_opt_stage("opt0_baseline", [r0, r0], skip_warmup_steps=1),
            summarize_opt_stage("opt4_bucket_dapo", [r4, r4], skip_warmup_steps=1),
        ]
    )
    assert ladder["gates"]["all_passed"]

    print(
        json.dumps(
            {
                "status": "LOCAL_SELFTEST_OK",
                "dedup_zero_leak": dedup_rep["zero_leakage_gate_passed"],
                "sandbox_parity": sbx_bench["verdict_parity_exact"],
                "t4_rejected": t4["status"] == "PREFLIGHT_FAIL",
                "l4_accepted": l4["status"] == "PREFLIGHT_OK",
                "mcnemar_example_p": cmp_rep["p_value_exact_two_sided"],
                "parity_example_status": parity["parity_status"],
                "ladder_example_speedup_x": ladder["rows"][-1]["step_speedup_vs_opt0"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
