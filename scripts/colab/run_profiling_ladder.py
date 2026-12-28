"""Day 5–7 runner: Fixed 5-step verl Profiling Ladder (Opt-0 -> Opt-4) + Trainer-Rollout parity.

On `--dry-run`, composes and prints the exact Hydra CLI commands for all 5 stages without GPU.
"""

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

OPT_STAGES = (
    "opt0_baseline",
    "opt1_ray_async",
    "opt2_pack_dynbsz",
    "opt3_vllm_sleep_cg",
    "opt4_bucket_dapo",
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run 5-stage verl profiling ladder (Opt-0..Opt-4).")
    ap.add_argument("--hardware", choices=["l4", "g4", "a100", "h100"], default="a100")
    ap.add_argument("--model-path", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--train-parquet", default="/content/drive/MyDrive/verl_rlvr_work/data/train_2500.parquet")
    ap.add_argument("--val-parquet", default="/content/drive/MyDrive/verl_rlvr_work/data/evalplus_542.parquet")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/profiling")
    ap.add_argument("--stages", nargs="+", default=list(OPT_STAGES))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hw_map = {
        "l4": "colab_l4_24gb.yaml",
        "g4": "colab_g4_24gb.yaml",
        "a100": "colab_a100_40gb.yaml",
        "h100": "colab_h100_80gb.yaml",
    }
    hw_yaml = REPO_ROOT / "configs" / "hardware" / hw_map[args.hardware]
    reward_fn = str(REPO_ROOT / "src" / "verl_rlvr" / "sandbox" / "verl_reward_fn.py")

    commands: dict[str, list[str]] = {}
    for stage in args.stages:
        st_yaml = REPO_ROOT / "configs" / "verl" / f"{stage}.yaml"
        if not st_yaml.is_file():
            raise FileNotFoundError(f"Unknown profiling stage config: {st_yaml}")
        commands[stage] = compose_verl_command(
            st_yaml,
            hw_yaml,
            model_path=args.model_path,
            train_parquet=args.train_parquet,
            val_parquet=args.val_parquet,
            reward_fn_path=reward_fn,
            extra_overrides={
                "trainer.experiment_name": stage,
                "trainer.default_local_dir": f"{args.work_dir}/{stage}",
            },
        )

    if args.dry_run:
        print(json.dumps({"mode": "DRY_RUN", "hardware": args.hardware, "commands": commands}, indent=2))
        return 0

    pre = probe_live_environment(profile=args.hardware, work_dir=args.work_dir)
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    for stage, cmd in commands.items():
        print(f"=== Running {stage} (5 RL steps) ===")
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
