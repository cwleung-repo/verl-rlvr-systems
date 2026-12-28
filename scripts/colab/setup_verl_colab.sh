#!/usr/bin/env bash
# Pinned Colab L4/A100 environment setup for Ray + verl + vLLM>=0.8.2 + FlashAttention-2.
# Runs 0-GB hardware preflight FIRST so a silent T4 (sm_75) fallback aborts in <2s with 0 CU wasted.
set -euo pipefail

PROFILE="${1:-l4}"
WORK_DIR="${2:-/content/drive/MyDrive/verl_rlvr_work}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "[1/4] 0-GB GPU compute capability preflight (profile=${PROFILE})..."
python3 - <<'PY' "${PROFILE}"
import sys
try:
    import torch
except ImportError:
    print("PREFLIGHT_FAIL: torch not found on VM", file=sys.stderr)
    sys.exit(2)
if not torch.cuda.is_available():
    print("PREFLIGHT_FAIL: no CUDA GPU attached", file=sys.stderr)
    sys.exit(2)
props = torch.cuda.get_device_properties(0)
vram = props.total_memory / (1024 ** 3)
min_vram = {"l4": 22.0, "g4": 22.0, "a100": 38.0, "h100": 70.0}.get(sys.argv[1], 22.0)
print(f"[GPU] {props.name} | sm_{props.major}{props.minor} | {vram:.2f} GiB")
if props.major < 8:
    print(f"PREFLIGHT_FAIL: sm_{props.major}{props.minor} < sm_80 (T4 forbidden for verl+FA2).", file=sys.stderr)
    sys.exit(2)
if vram < min_vram:
    print(f"PREFLIGHT_FAIL: {vram:.2f} GiB < {min_vram:.1f} GiB for {sys.argv[1]}.", file=sys.stderr)
    sys.exit(2)
PY

echo "[2/4] Installing pinned Ray + vLLM>=0.8.2 + verl + evalplus..."
pip install -q --upgrade pip uv
uv pip install --system "vllm>=0.8.2,<0.10.0" "ray[default]>=2.40.0" "verl>=0.4.0" "evalplus>=0.3.1" "datasets>=3.2.0" "pyyaml>=6.0.2"

echo "[3/4] Checking / installing prebuilt flash-attn wheel (never compiling from source on paid GPU)..."
python3 - <<'PY'
import importlib, subprocess, sys
try:
    import flash_attn
    print(f"[OK] flash_attn already present: {flash_attn.__version__}")
except ImportError:
    print("[INFO] Installing flash-attn with --only-binary=:all: (refuses 45-min source builds)...")
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--only-binary=:all:", "flash-attn"],
        check=False,
    )
    if res.returncode != 0:
        print(
            "[WARN] No prebuilt flash-attn wheel matched this torch/CUDA ABI. "
            "Pin matching prebuilt wheel URL from Dao-AILab/flash-attention releases before training!",
            file=sys.stderr,
        )
        sys.exit(3)
PY

echo "[4/4] Running full verl_rlvr preflight check..."
PYTHONPATH="${REPO_ROOT}/src" python3 -m verl_rlvr.profiling.preflight "${PROFILE}" "${WORK_DIR}"
echo "[READY] Colab environment verified for profile=${PROFILE}."
