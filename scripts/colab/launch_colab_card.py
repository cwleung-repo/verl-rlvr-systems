"""Headless Colab CLI card launcher with strict account email verification (`--expect-email`).

Verifies `colab whoami` matches `--expect-email` (or `COLAB_EXPECT_EMAIL` env var) BEFORE
allocating any GPU VM, logs `colab usage` before and after, and always runs `colab stop`
on exit. Supports `--dry-run` (zero spend).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_COLAB_BIN = str(Path.home() / ".local/bin/colab")
DEFAULT_EXPECT_EMAIL = os.environ.get("COLAB_EXPECT_EMAIL", "")


def build_colab_base_cmd(colab_bin: str) -> list[str]:
    return ["env", "-u", "PYTHONPATH", colab_bin]


def verify_colab_account(colab_bin: str, expect_email: str) -> tuple[bool, str]:
    """Run `colab whoami` and confirm the active OAuth2 email matches `expect_email`."""
    res = subprocess.run(
        build_colab_base_cmd(colab_bin) + ["whoami"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        return False, f"colab whoami failed (rc={res.returncode}): {out.strip()}"
    for line in out.splitlines():
        if line.strip().lower().startswith("email:"):
            actual = line.split(":", 1)[1].strip()
            if actual.lower() == expect_email.lower():
                return True, actual
            return False, f"Active Colab account is `{actual}`, expected `{expect_email}`."
    return False, f"Could not parse Email from `colab whoami` output:\n{out.strip()}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Launch a verl-rlvr-systems job on Google Colab CLI.")
    ap.add_argument("--session", required=True, help="Colab session name (e.g. verl-day1-l4)")
    ap.add_argument("--gpu", choices=["L4", "G4", "A100", "H100"], required=True, help="Target GPU (T4 strictly disallowed)")
    ap.add_argument("--expect-email", default=DEFAULT_EXPECT_EMAIL, help="Required Google account email")
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN, help="Path to colab CLI binary")
    ap.add_argument("--remote-script", required=True, help="Local python runner to execute via `colab exec -f`")
    ap.add_argument("--dry-run", action="store_true", help="Print exact commands without allocating a VM")
    args = ap.parse_args()

    base = build_colab_base_cmd(args.colab_bin)
    plan = [
        base + ["whoami"],
        base + ["usage"],
        base + ["new", "-s", args.session, "--gpu", args.gpu],
        base + ["exec", "-s", args.session, "-f", args.remote_script],
        base + ["stop", "-s", args.session],
        base + ["usage"],
    ]

    if args.dry_run:
        print(f"=== DRY RUN (0 CU spent; expect_email={args.expect_email}) ===")
        for step in plan:
            print(" ".join(step))
        return 0

    ok, detail = verify_colab_account(args.colab_bin, args.expect_email)
    if not ok:
        print(
            f"[BLOCKED] {detail}\n"
            f"Switch account once in your terminal (no sudo):\n"
            f"  env -u PYTHONPATH {args.colab_bin} logout\n"
            f"  env -u PYTHONPATH {args.colab_bin} whoami",
            file=sys.stderr,
        )
        return 2

    print(f"[OK] Verified Colab account: {detail}")
    subprocess.run(plan[1], check=True)
    try:
        subprocess.run(plan[2], check=True)
        subprocess.run(plan[3], check=True)
    finally:
        subprocess.run(plan[4], check=False)
        subprocess.run(plan[5], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
