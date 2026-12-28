"""Headless Colab CLI card launcher with multi-account `--colab-config` isolation.

Never overwrites the default Colab CLI token: pass `--colab-config ~/.config/colab-cli/ha116911.json`
to drive Derek's `ha116911@gmail.com` account cleanly. Supports `--dry-run` (zero spend).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_COLAB_BIN = str(Path.home() / ".local/bin/colab")
DEFAULT_HA_CONFIG = str(Path.home() / ".config/colab-cli/ha116911.json")


def build_colab_base_cmd(colab_bin: str, colab_config: str | None) -> list[str]:
    cmd = ["env", "-u", "PYTHONPATH", colab_bin]
    if colab_config:
        cmd.extend(["--config", colab_config])
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch a verl-rlvr-systems job on Google Colab CLI.")
    ap.add_argument("--session", required=True, help="Colab session name (e.g. verl-day1-l4)")
    ap.add_argument("--gpu", choices=["L4", "A100"], required=True, help="Target GPU (T4 strictly disallowed)")
    ap.add_argument("--colab-config", default=DEFAULT_HA_CONFIG, help="Isolated colab-cli config JSON path")
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN, help="Path to colab CLI binary")
    ap.add_argument("--remote-script", required=True, help="Local python runner to execute via `colab exec -f`")
    ap.add_argument("--dry-run", action="store_true", help="Print exact commands without allocating a VM")
    args = ap.parse_args()

    base = build_colab_base_cmd(args.colab_bin, args.colab_config)
    plan = [
        base + ["whoami"],
        base + ["usage"],
        base + ["new", "-s", args.session, "--gpu", args.gpu],
        base + ["exec", "-s", args.session, "-f", args.remote_script],
        base + ["stop", "-s", args.session],
        base + ["usage"],
    ]

    if args.dry_run:
        print("=== DRY RUN (0 CU spent) ===")
        for step in plan:
            print(" ".join(step))
        return 0

    if not Path(args.colab_config).is_file():
        print(
            f"[BLOCKED] Colab config not found: {args.colab_config}\n"
            f"Run interactive login ONCE in your own terminal for ha116911@gmail.com:\n"
            f"  env -u PYTHONPATH {args.colab_bin} --config {args.colab_config} sessions",
            file=sys.stderr,
        )
        return 2

    # Check identity & starting CU balance before provisioning
    for pre in plan[:2]:
        subprocess.run(pre, check=True)

    try:
        subprocess.run(plan[2], check=True)
        subprocess.run(plan[3], check=True)
    finally:
        # Always stop VM on exit to avoid idle CU drain
        subprocess.run(plan[4], check=False)
        subprocess.run(plan[5], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
