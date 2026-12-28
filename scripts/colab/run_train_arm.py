"""Day 8–12 runner: M2 Standard GRPO & M3 DAPO training driver with Drive checkpoint safety."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from verl_rlvr.profiling.config_loader import compose_verl_command
from verl_rlvr.profiling.preflight import probe_live_environment


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch M2 Standard GRPO or M3 DAPO training via verl.")
    ap.add_argument("--arm", choices=["m2_standard_grpo", "m3_dapo"], required=True)
    ap.add_argument("--hardware", choices=["l4", "g4", "a100", "h100"], default="l4")
    ap.add_argument("--sft-checkpoint", required=True, help="Path to M1 SFT checkpoint")
    ap.add_argument("--train-parquet", required=True)
    ap.add_argument("--val-parquet", required=True)
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/rl_runs")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hw_map = {
        "l4": "colab_l4_24gb.yaml",
        "g4": "colab_g4_24gb.yaml",
        "a100": "colab_a100_40gb.yaml",
        "h100": "colab_h100_80gb.yaml",
    }
    hw_yaml = REPO_ROOT / "configs" / "hardware" / hw_map[args.hardware]
    st_yaml = REPO_ROOT / "configs" / "verl" / f"{args.arm}.yaml"
    reward_fn = str(REPO_ROOT / "src" / "verl_rlvr" / "sandbox" / "verl_reward_fn.py")

    cmd = compose_verl_command(
        st_yaml,
        hw_yaml,
        model_path=args.sft_checkpoint,
        train_parquet=args.train_parquet,
        val_parquet=args.val_parquet,
        reward_fn_path=reward_fn,
        extra_overrides={
            "trainer.experiment_name": args.arm,
            "trainer.default_local_dir": f"{args.work_dir}/{args.arm}",
            "trainer.total_training_steps": args.steps,
        },
    )

    if args.dry_run:
        print(json.dumps({"mode": "DRY_RUN", "arm": args.arm, "hardware": args.hardware, "cmd": cmd}, indent=2))
        return 0

    pre = probe_live_environment(profile=args.hardware, work_dir=args.work_dir)
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
