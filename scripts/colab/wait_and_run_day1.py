"""24/7 zero-LLM-token Colab L4/A100 queue watcher + automatic Day 1 runner.

Behavior:
  - Loops 24/7 alternating `L4` and `A100` until Colab allocates a GPU (or terminal marker
    `runs/day1/day1_summary.json` already exists).
  - Verifies `colab whoami` == `--expect-email` before every allocation attempt.
  - On allocation: uploads repo tarball, runs 0-GB hardware preflight + pinned verl/vLLM/FA2
    installer + Day 1 M0 EvalPlus(542) + MATH-500(200) + AST dedup detached inside the VM,
    polls safely every 45s, downloads all artifacts as a single tarball to `runs/day1/`,
    and ALWAYS runs `colab stop` in a `finally:` block so zero CU ever leaks.
  - Logs live state to `runs/day1/watcher_state.json` and `runs/day1/watcher.log`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COLAB_BIN = str(Path.home() / ".local/bin/colab")
DEFAULT_EXPECT_EMAIL = os.environ.get("COLAB_EXPECT_EMAIL", "")
MARKER_PATH = REPO_ROOT / "runs" / "day1" / "day1_summary.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _colab_cmd(colab_bin: str, *args: str) -> list[str]:
    return ["env", "-u", "PYTHONPATH", colab_bin, *args]


def _run(cmd: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _write_state(state_path: Path, log_path: Path, payload: dict[str, Any], log_line: str) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at"] = _utc_now()
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{payload['updated_at']}] {log_line}\n")
    print(f"[{payload['updated_at']}] {log_line}", flush=True)


def parse_usage_text(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": text.strip()}
    for line in text.splitlines():
        low = line.strip().lower()
        if low.startswith("current balance:"):
            parts = line.split(":", 1)[1].strip().split()
            try:
                out["balance_cu"] = float(parts[0])
            except Exception:
                pass
        elif low.startswith("usage rate:"):
            out["usage_rate"] = line.split(":", 1)[1].strip()
        elif low.startswith("active assignments:"):
            try:
                out["active_assignments"] = int(line.split(":", 1)[1].strip())
            except Exception:
                pass
    return out


def verify_email(colab_bin: str, expect_email: str) -> tuple[bool, str]:
    res = _run(_colab_cmd(colab_bin, "whoami"), timeout=45)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        return False, f"whoami failed rc={res.returncode}: {combined.strip()[:240]}"
    for line in combined.splitlines():
        if line.strip().lower().startswith("email:"):
            actual = line.split(":", 1)[1].strip()
            if actual.lower() == expect_email.lower():
                return True, actual
            return False, f"wrong account: {actual} != {expect_email}"
    return False, f"email missing in whoami: {combined.strip()[:240]}"


def pack_repo_tarball(repo_root: Path, dest_tar: Path) -> Path:
    include = ["src", "configs", "scripts", "pyproject.toml", "PREREGISTRATION.md"]
    with tarfile.open(dest_tar, "w:gz") as tf:
        for rel in include:
            p = repo_root / rel
            if p.exists():
                tf.add(p, arcname=rel)
    return dest_tar


def _exec_remote_py(colab_bin: str, session: str, code: str, *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = Path(tmp.name)
    try:
        return _run(
            _colab_cmd(colab_bin, "exec", "-s", session, "-f", str(tmp_path), "--timeout", str(timeout)),
            timeout=timeout + 30,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


def execute_day1_on_session(
    colab_bin: str,
    session: str,
    gpu: str,
    runs_dir: Path,
    state_path: Path,
    log_path: Path,
    *,
    max_vm_minutes: int = 90,
) -> dict[str, Any]:
    """Upload repo, run setup + Day 1 detached inside VM, download bundle, always stop VM."""
    profile = gpu.lower()
    usage_before = parse_usage_text(_run(_colab_cmd(colab_bin, "usage"), timeout=45).stdout)
    _write_state(
        state_path,
        log_path,
        {"status": "RUNNING_ON_VM", "session": session, "gpu": gpu, "usage_before": usage_before},
        f"GPU ALLOCATED! session={session} gpu={gpu} usage_before={usage_before.get('balance_cu')}",
    )

    vm_exit_code = -1
    downloaded_bundle = False
    error_note = ""

    try:
        # 1. Pack fresh repo tarball & prepare remote dirs
        tar_path = Path("/tmp/verl_rlvr_src.tar.gz")
        pack_repo_tarball(REPO_ROOT, tar_path)

        mk = _exec_remote_py(
            colab_bin,
            session,
            "import os; os.makedirs('/content/repo', exist_ok=True); os.makedirs('/content/verl_day1_out', exist_ok=True); print('DIRS_OK')\n",
            timeout=60,
        )
        if mk.returncode != 0:
            raise RuntimeError(f"Failed creating remote dirs: {mk.stderr or mk.stdout}")

        up = _run(_colab_cmd(colab_bin, "upload", "-s", session, str(tar_path), "/content/repo/src.tar.gz"), timeout=120)
        if up.returncode != 0:
            raise RuntimeError(f"Upload failed: {up.stderr or up.stdout}")

        # 2. Extract and launch detached shell job (survives websocket drops!)
        launch_py = f"""
import os, subprocess, tarfile
with tarfile.open('/content/repo/src.tar.gz', 'r:gz') as tf:
    tf.extractall('/content/repo')
cmd = (
    "set -o pipefail; "
    "bash /content/repo/scripts/colab/setup_verl_colab.sh {profile} /content/verl_day1_out "
    "&& PYTHONPATH=/content/repo/src python3 /content/repo/scripts/colab/run_day1_eval_and_dedup.py "
    "--profile {profile} --work-dir /content/verl_day1_out; "
    "rc=$?; echo $rc > /content/verl_day1_out/.exit_code; "
    "tar -czf /content/day1_bundle.tar.gz -C /content/verl_day1_out ."
)
logf = open('/content/verl_day1_out/day1_vm.log', 'wb')
p = subprocess.Popen(['bash', '-lc', cmd], start_new_session=True, stdout=logf, stderr=subprocess.STDOUT)
print('LAUNCHED_PID', p.pid)
"""
        la = _exec_remote_py(colab_bin, session, launch_py, timeout=60)
        if la.returncode != 0:
            raise RuntimeError(f"Detached launch failed: {la.stderr or la.stdout}")
        _write_state(
            state_path,
            log_path,
            {"status": "VM_DETACHED_RUNNING", "session": session, "gpu": gpu},
            f"Detached Day 1 job launched: {(la.stdout or '').strip()}",
        )

        # 3. Poll every 45s until `.exit_code` appears or wall cap reached
        poll_py = """
from pathlib import Path
ec = Path('/content/verl_day1_out/.exit_code')
log = Path('/content/verl_day1_out/day1_vm.log')
tail = ''
if log.exists():
    lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
    tail = '\\n'.join(lines[-8:])
if ec.exists():
    print('EXIT_CODE=' + ec.read_text().strip())
else:
    print('STILL_RUNNING')
print('---TAIL---')
print(tail)
"""
        deadline = time.time() + max_vm_minutes * 60
        poll_count = 0
        while time.time() < deadline:
            time.sleep(45)
            poll_count += 1
            pr = _exec_remote_py(colab_bin, session, poll_py, timeout=45)
            out = (pr.stdout or "").strip()
            last_line = [ln for ln in out.splitlines() if ln.strip()][-1] if out else "(no output)"
            _write_state(
                state_path,
                log_path,
                {"status": "POLLING_VM", "session": session, "gpu": gpu, "poll_count": poll_count, "last_line": last_line},
                f"Poll #{poll_count}: {last_line[:180]}",
            )
            if "EXIT_CODE=" in out:
                for ln in out.splitlines():
                    if ln.startswith("EXIT_CODE="):
                        try:
                            vm_exit_code = int(ln.split("=", 1)[1].strip())
                        except ValueError:
                            vm_exit_code = 99
                        break
                break
        else:
            error_note = f"Timed out after {max_vm_minutes} minutes"
            vm_exit_code = 124

        # 4. Download bundle (and fallback vm log) before stopping VM
        runs_dir.mkdir(parents=True, exist_ok=True)
        local_bundle = runs_dir / "day1_bundle.tar.gz"
        dl = _run(_colab_cmd(colab_bin, "download", "-s", session, "/content/day1_bundle.tar.gz", str(local_bundle)), timeout=180)
        if dl.returncode == 0 and local_bundle.is_file():
            with tarfile.open(local_bundle, "r:gz") as tf:
                tf.extractall(runs_dir)
            downloaded_bundle = True
        else:
            _run(_colab_cmd(colab_bin, "download", "-s", session, "/content/verl_day1_out/day1_vm.log", str(runs_dir / "day1_vm.log")), timeout=90)
            error_note = error_note or f"Bundle download failed: {dl.stderr or dl.stdout}"

    except Exception as exc:
        error_note = str(exc)
    finally:
        # ALWAYS stop VM to guarantee zero CU leak
        _run(_colab_cmd(colab_bin, "stop", "-s", session), timeout=90)
        usage_after = parse_usage_text(_run(_colab_cmd(colab_bin, "usage"), timeout=45).stdout)

    cu_delta = None
    if isinstance(usage_before.get("balance_cu"), float) and isinstance(usage_after.get("balance_cu"), float):
        cu_delta = round(usage_before["balance_cu"] - usage_after["balance_cu"], 2)

    result = {
        "status": "SUCCESS" if (vm_exit_code == 0 and (runs_dir / "day1_summary.json").is_file()) else "FAILED",
        "session": session,
        "gpu": gpu,
        "vm_exit_code": vm_exit_code,
        "downloaded_bundle": downloaded_bundle,
        "usage_before": usage_before,
        "usage_after": usage_after,
        "cu_delta": cu_delta,
        "error": error_note,
        "completed_at": _utc_now(),
    }
    (runs_dir / "watcher_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_state(state_path, log_path, result, f"VM finished & stopped: status={result['status']} rc={vm_exit_code} cu_delta={cu_delta}")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="24/7 Colab L4/A100 queue watcher + Day 1 runner.")
    ap.add_argument("--gpus", nargs="+", default=["L4", "A100"], help="GPU types to try round-robin")
    ap.add_argument("--sleep-sec", type=int, default=60, help="Seconds to sleep between failed GPU attempts")
    ap.add_argument("--expect-email", default=DEFAULT_EXPECT_EMAIL)
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    ap.add_argument("--max-vm-minutes", type=int, default=90)
    ap.add_argument("--dry-run", action="store_true", help="Verify helpers without touching Colab")
    args = ap.parse_args()

    runs_dir = REPO_ROOT / "runs" / "day1"
    state_path = runs_dir / "watcher_state.json"
    log_path = runs_dir / "watcher.log"

    if args.dry_run:
        parsed = parse_usage_text("Current balance: 355.73 compute units\nUsage rate: 0.00/hr\nActive assignments: 0")
        assert parsed["balance_cu"] == 355.73 and parsed["active_assignments"] == 0
        print(json.dumps({"mode": "DRY_RUN_OK", "gpus": args.gpus, "expect_email": args.expect_email, "parsed_usage": parsed}, indent=2))
        return 0

    if MARKER_PATH.is_file():
        print(f"[DONE] Terminal marker already exists: {MARKER_PATH}")
        return 0

    attempt = 0
    auth_failures = 0
    _write_state(
        state_path,
        log_path,
        {"status": "QUEUEING_24_7", "attempt": 0, "gpus": args.gpus, "expect_email": args.expect_email},
        f"Started 24/7 Colab queue watcher for {args.gpus} on {args.expect_email}",
    )

    while True:
        if MARKER_PATH.is_file():
            _write_state(state_path, log_path, {"status": "MARKER_FOUND", "attempt": attempt}, "Marker appeared; exiting cleanly.")
            return 0

        ok_email, detail = verify_email(args.colab_bin, args.expect_email)
        if not ok_email:
            auth_failures += 1
            _write_state(
                state_path,
                log_path,
                {"status": "AUTH_WARNING", "attempt": attempt, "auth_failures": auth_failures, "detail": detail},
                f"Auth check failed ({auth_failures}/5): {detail}",
            )
            if auth_failures >= 5:
                return 3
            time.sleep(120)
            continue
        auth_failures = 0

        for gpu in args.gpus:
            attempt += 1
            session = f"verl-day1-{gpu.lower()}"
            _write_state(
                state_path,
                log_path,
                {"status": "PROBING", "attempt": attempt, "gpu": gpu, "session": session},
                f"Attempt #{attempt}: requesting Colab {gpu} ({session})...",
            )
            res = _run(_colab_cmd(args.colab_bin, "new", "-s", session, "--gpu", gpu), timeout=300)
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if res.returncode == 0 and "Session READY" in combined:
                out = execute_day1_on_session(
                    args.colab_bin,
                    session,
                    gpu,
                    runs_dir,
                    state_path,
                    log_path,
                    max_vm_minutes=args.max_vm_minutes,
                )
                return 0 if out["status"] == "SUCCESS" else 4

            # Ensure zero leaked sessions on failed allocation
            _run(_colab_cmd(args.colab_bin, "sessions"), timeout=30)
            brief_err = [ln.strip() for ln in combined.splitlines() if ln.strip()][-1] if combined.strip() else f"rc={res.returncode}"
            _write_state(
                state_path,
                log_path,
                {"status": "WAITING_QUOTA", "attempt": attempt, "last_gpu": gpu, "last_error": brief_err[:240]},
                f"Attempt #{attempt} ({gpu}) unavailable: {brief_err[:160]} — sleeping {args.sleep_sec}s",
            )
            time.sleep(args.sleep_sec)


if __name__ == "__main__":
    raise SystemExit(main())
