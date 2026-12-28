"""Unit tests for 5-segment RL step profiler, Opt-0..Opt-4 ladder, preflight gate, and YAML configs."""

from __future__ import annotations

from pathlib import Path
import unittest

from verl_rlvr.profiling.config_loader import compose_verl_command, load_simple_yaml
from verl_rlvr.profiling.preflight import evaluate_preflight_spec
from verl_rlvr.profiling.step_profiler import (
    build_optimization_ladder,
    parse_verl_timing_dict,
    summarize_opt_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestProfilingAndConfigs(unittest.TestCase):
    def test_preflight_rejects_t4_and_old_vllm(self) -> None:
        t4 = evaluate_preflight_spec(
            gpu_name="Tesla T4",
            compute_major=7,
            compute_minor=5,
            vram_gib=14.56,
            free_disk_gib=110.0,
            profile="l4",
            packages={"torch": "2.6.0", "ray": "2.42.0", "verl": "0.4.0", "vllm": "0.8.4", "flash_attn": "2.7.4"},
            work_dir="/content/work",
        )
        self.assertEqual(t4["status"], "PREFLIGHT_FAIL")
        self.assertTrue(any("sm_75" in e for e in t4["errors"]))
        self.assertTrue(any("ephemeral" in w for w in t4["warnings"]))

        old_vllm = evaluate_preflight_spec(
            gpu_name="NVIDIA A100-SXM4-40GB",
            compute_major=8,
            compute_minor=0,
            vram_gib=39.6,
            free_disk_gib=150.0,
            profile="a100",
            packages={"torch": "2.6.0", "ray": "2.42.0", "verl": "0.4.0", "vllm": "0.6.3", "flash_attn": "2.7.4"},
            work_dir="/content/drive/MyDrive/verl_work",
        )
        self.assertEqual(old_vllm["status"], "PREFLIGHT_FAIL")
        self.assertTrue(any("0.8.2" in e for e in old_vllm["errors"]))
        self.assertEqual(old_vllm["warnings"], [])

    def test_step_profiler_skips_warmup_and_checks_gates(self) -> None:
        warmup = parse_verl_timing_dict(
            {"timing_s/gen": 120.0, "timing_s/reward": 20.0, "timing_s/old_log_prob": 10.0, "timing_s/update_actor": 30.0},
            step=0, raw_tokens=32768, effective_grad_tokens=16384, peak_vram_gib=25.0, zero_std_group_fraction=0.50,
        )
        steady0 = parse_verl_timing_dict(
            {"timing_s/gen": 45.0, "timing_s/reward": 12.0, "timing_s/old_log_prob": 6.0, "timing_s/update_actor": 15.0},
            step=1, raw_tokens=32768, effective_grad_tokens=16384, peak_vram_gib=25.0, zero_std_group_fraction=0.50,
        )
        steady4 = parse_verl_timing_dict(
            {"timing_s/gen": 16.0, "timing_s/reward": 1.6, "timing_s/old_log_prob": 2.4, "timing_s/update_actor": 5.5, "timing_s/sleep": 0.7},
            step=1, raw_tokens=32768, effective_grad_tokens=29491, peak_vram_gib=31.0, zero_std_group_fraction=0.10,
        )
        s0 = summarize_opt_stage("opt0_baseline", [warmup, steady0, steady0], skip_warmup_steps=1, gpu_type="A100")
        s4 = summarize_opt_stage("opt4_bucket_dapo", [warmup, steady4, steady4], skip_warmup_steps=1, gpu_type="A100")
        self.assertAlmostEqual(s0["mean_step_sec"], 78.0, places=2)
        ladder = build_optimization_ladder([s0, s4])
        self.assertTrue(ladder["gates"]["all_passed"])
        self.assertGreater(ladder["rows"][-1]["effective_grad_tps_speedup_vs_opt0"], ladder["rows"][-1]["step_speedup_vs_opt0"])

    def test_all_verl_and_hardware_configs_compose_cleanly(self) -> None:
        hw_l4 = REPO_ROOT / "configs" / "hardware" / "colab_l4_24gb.yaml"
        hw_a100 = REPO_ROOT / "configs" / "hardware" / "colab_a100_40gb.yaml"
        self.assertTrue(load_simple_yaml(hw_l4)["verl_overrides"]["actor_rollout_ref.actor.fsdp_config.param_offload"])
        self.assertFalse(load_simple_yaml(hw_a100)["verl_overrides"]["actor_rollout_ref.actor.fsdp_config.param_offload"])

        opt0_cmd = compose_verl_command(
            REPO_ROOT / "configs" / "verl" / "opt0_baseline.yaml",
            hw_a100,
            model_path="Qwen/Qwen2.5-Coder-1.5B",
            train_parquet="/tmp/tr.parquet",
            val_parquet="/tmp/va.parquet",
            reward_fn_path="/tmp/rf.py",
        )
        self.assertIn("actor_rollout_ref.model.use_remove_padding=False", opt0_cmd)
        self.assertIn("actor_rollout_ref.rollout.enforce_eager=True", opt0_cmd)
        self.assertIn("actor_rollout_ref.rollout.enable_sleep_mode=False", opt0_cmd)

        m3_cmd = compose_verl_command(
            REPO_ROOT / "configs" / "verl" / "m3_dapo.yaml",
            hw_l4,
            model_path="/tmp/sft",
            train_parquet="/tmp/tr.parquet",
            val_parquet="/tmp/va.parquet",
            reward_fn_path="/tmp/rf.py",
        )
        self.assertEqual(m3_cmd[:3], ["python3", "-m", "recipe.dapo.main_dapo"])
        self.assertIn("actor_rollout_ref.actor.clip_ratio_high=0.28", m3_cmd)
        self.assertIn("actor_rollout_ref.actor.loss_agg_mode=token-mean", m3_cmd)
        self.assertIn("algorithm.filter_groups.enable=True", m3_cmd)
        self.assertIn("actor_rollout_ref.actor.fsdp_config.param_offload=True", m3_cmd)


if __name__ == "__main__":
    unittest.main()
