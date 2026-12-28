"""5-segment RL step decomposition, MFU estimator, and Opt-0..Opt-4 optimization ladder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

SEGMENTS = ("gen", "reward", "log_prob", "update_actor", "sync_sleep")

# Peak dense BF16 Tensor Core TFLOP/s (without sparsity) for MFU calculations
GPU_PEAK_BF16_TFLOPS = {
    "A100": 312.0,
    "L4": 121.0,
    "H100": 989.0,
}


@dataclass
class StepTimingRecord:
    step: int
    gen_sec: float
    reward_sec: float
    log_prob_sec: float
    update_actor_sec: float
    sync_sleep_sec: float
    raw_tokens: int
    effective_grad_tokens: int
    peak_vram_gib: float
    zero_std_group_fraction: float = 0.0

    @property
    def total_sec(self) -> float:
        return (
            self.gen_sec
            + self.reward_sec
            + self.log_prob_sec
            + self.update_actor_sec
            + self.sync_sleep_sec
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_sec"] = round(self.total_sec, 4)
        return d


def parse_verl_timing_dict(
    timing_s: Mapping[str, float],
    *,
    step: int,
    raw_tokens: int,
    effective_grad_tokens: int,
    peak_vram_gib: float,
    zero_std_group_fraction: float = 0.0,
) -> StepTimingRecord:
    """Map raw `verl` `timing_s/*` log metrics into our 5 canonical RL step segments."""
    def _get(*keys: str) -> float:
        total = 0.0
        for k in keys:
            if k in timing_s:
                total += float(timing_s[k])
            elif f"timing_s/{k}" in timing_s:
                total += float(timing_s[f"timing_s/{k}"])
        return max(0.0, total)

    gen = _get("gen")
    reward = _get("reward", "adv")
    log_prob = _get("old_log_prob", "ref", "log_prob")
    update_actor = _get("update_actor")
    sync_sleep = _get("sync_sleep", "sleep", "wake_up", "weight_sync", "offload")

    return StepTimingRecord(
        step=step,
        gen_sec=round(gen, 4),
        reward_sec=round(reward, 4),
        log_prob_sec=round(log_prob, 4),
        update_actor_sec=round(update_actor, 4),
        sync_sleep_sec=round(sync_sleep, 4),
        raw_tokens=int(raw_tokens),
        effective_grad_tokens=int(effective_grad_tokens),
        peak_vram_gib=round(float(peak_vram_gib), 2),
        zero_std_group_fraction=round(float(zero_std_group_fraction), 4),
    )


def estimate_actor_mfu_pct(
    *,
    num_params: int,
    tokens_processed: int,
    actor_update_sec: float,
    gpu_peak_bf16_tflops: float,
    num_gpus: int = 1,
    grad_checkpointing: bool = True,
) -> float:
    """Estimate Model FLOPs Utilization (%) during `update_actor` (6N standard, 8N with grad ckpt)."""
    if actor_update_sec <= 0 or gpu_peak_bf16_tflops <= 0 or num_gpus <= 0:
        return 0.0
    flops_per_param_tok = 8.0 if grad_checkpointing else 6.0
    achieved_tflops = (flops_per_param_tok * float(num_params) * float(tokens_processed)) / (
        actor_update_sec * 1e12
    )
    peak_total = gpu_peak_bf16_tflops * float(num_gpus)
    return round(100.0 * achieved_tflops / peak_total, 2)


def summarize_opt_stage(
    stage_name: str,
    records: Sequence[StepTimingRecord],
    *,
    num_params: int = 1_540_000_000,
    gpu_type: str = "A100",
    num_gpus: int = 1,
    skip_warmup_steps: int = 1,
    grad_checkpointing: bool = True,
) -> dict[str, Any]:
    """Aggregate steady-state metrics (excluding warm-up step) for one Opt stage."""
    if not records:
        raise ValueError(f"No step records supplied for {stage_name}")
    steady = list(records[skip_warmup_steps:]) if len(records) > skip_warmup_steps else list(records)
    n = float(len(steady))

    mean_gen = sum(r.gen_sec for r in steady) / n
    mean_rew = sum(r.reward_sec for r in steady) / n
    mean_lp = sum(r.log_prob_sec for r in steady) / n
    mean_act = sum(r.update_actor_sec for r in steady) / n
    mean_sync = sum(r.sync_sleep_sec for r in steady) / n
    mean_total = mean_gen + mean_rew + mean_lp + mean_act + mean_sync

    total_raw_tok = sum(r.raw_tokens for r in steady)
    total_eff_tok = sum(r.effective_grad_tokens for r in steady)
    total_time = sum(r.total_sec for r in steady)
    total_gen_time = sum(r.gen_sec for r in steady)
    total_act_time = sum(r.update_actor_sec for r in steady)

    peak_vram = max(r.peak_vram_gib for r in steady)
    mean_zero_std = sum(r.zero_std_group_fraction for r in steady) / n
    peak_tflops = GPU_PEAK_BF16_TFLOPS.get(gpu_type.upper(), 312.0)

    mfu_pct = estimate_actor_mfu_pct(
        num_params=num_params,
        tokens_processed=total_eff_tok if total_eff_tok > 0 else total_raw_tok,
        actor_update_sec=total_act_time,
        gpu_peak_bf16_tflops=peak_tflops,
        num_gpus=num_gpus,
        grad_checkpointing=grad_checkpointing,
    )

    return {
        "stage": stage_name,
        "n_steady_steps": len(steady),
        "skip_warmup_steps": skip_warmup_steps,
        "gpu_type": gpu_type,
        "mean_step_sec": round(mean_total, 4),
        "segments_sec": {
            "gen": round(mean_gen, 4),
            "reward": round(mean_rew, 4),
            "log_prob": round(mean_lp, 4),
            "update_actor": round(mean_act, 4),
            "sync_sleep": round(mean_sync, 4),
        },
        "segments_pct": {
            "gen": round(100.0 * mean_gen / mean_total, 2) if mean_total > 0 else 0.0,
            "reward": round(100.0 * mean_rew / mean_total, 2) if mean_total > 0 else 0.0,
            "log_prob": round(100.0 * mean_lp / mean_total, 2) if mean_total > 0 else 0.0,
            "update_actor": round(100.0 * mean_act / mean_total, 2) if mean_total > 0 else 0.0,
            "sync_sleep": round(100.0 * mean_sync / mean_total, 2) if mean_total > 0 else 0.0,
        },
        "raw_tok_per_sec": round(total_raw_tok / total_time, 1) if total_time > 0 else 0.0,
        "rollout_gen_tok_per_sec": round(total_raw_tok / total_gen_time, 1) if total_gen_time > 0 else 0.0,
        "effective_grad_tok_per_sec": round(total_eff_tok / total_time, 1) if total_time > 0 else 0.0,
        "actor_mfu_pct": mfu_pct,
        "peak_vram_gib": round(peak_vram, 2),
        "zero_std_group_fraction": round(mean_zero_std, 4),
    }


def build_optimization_ladder(stage_summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compare Opt-0..Opt-4 against Opt-0 baseline and check Day 5–7 stop-loss gates."""
    if not stage_summaries:
        raise ValueError("stage_summaries must not be empty.")
    base = stage_summaries[0]
    base_step = float(base["mean_step_sec"])
    base_gen_tps = float(base["rollout_gen_tok_per_sec"])
    base_eff_tps = float(base["effective_grad_tok_per_sec"])
    base_rew = float(base["segments_sec"]["reward"])

    rows: list[dict[str, Any]] = []
    for st in stage_summaries:
        cur_step = float(st["mean_step_sec"])
        cur_gen_tps = float(st["rollout_gen_tok_per_sec"])
        cur_eff_tps = float(st["effective_grad_tok_per_sec"])
        cur_rew = float(st["segments_sec"]["reward"])

        rows.append(
            {
                **st,
                "step_speedup_vs_opt0": round(base_step / cur_step, 2) if cur_step > 0 else 0.0,
                "rollout_tps_speedup_vs_opt0": round(cur_gen_tps / base_gen_tps, 2) if base_gen_tps > 0 else 0.0,
                "effective_grad_tps_speedup_vs_opt0": round(cur_eff_tps / base_eff_tps, 2)
                if base_eff_tps > 0
                else 0.0,
                "reward_reduction_pct_vs_opt0": round(100.0 * (1.0 - cur_rew / base_rew), 2)
                if base_rew > 0
                else 0.0,
            }
        )

    final = rows[-1]
    gate_speedup_ok = final["step_speedup_vs_opt0"] >= 2.0
    gate_sync_ok = final["segments_pct"]["sync_sleep"] < 5.0
    return {
        "baseline_stage": base["stage"],
        "final_stage": final["stage"],
        "rows": rows,
        "gates": {
            "final_speedup_ge_2x": gate_speedup_ok,
            "final_sync_sleep_lt_5pct": gate_sync_ok,
            "all_passed": gate_speedup_ok and gate_sync_ok,
        },
    }
