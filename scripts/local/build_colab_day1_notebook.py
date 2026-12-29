"""Build a 100% self-contained single-file Colab Web UI notebook for Day 1–2.

Embeds the gzipped repo tarball (base64 + SHA-256) directly in Cell 1 so the user only
needs to upload ONE `.ipynb` file to Google Colab and click Runtime -> Run all.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_day1_all_in_one.ipynb"


def _build_embedded_tarball() -> tuple[str, str, int]:
    include = ["src", "configs", "scripts", "pyproject.toml", "PREREGISTRATION.md"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in include:
            p = REPO_ROOT / rel
            if p.exists():
                tf.add(p, arcname=rel, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, sha, len(raw)


def _code_cell(src: str) -> dict[str, object]:
    lines = src.lstrip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _md_cell(src: str) -> dict[str, object]:
    lines = src.lstrip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def main() -> int:
    b64, sha, n_bytes = _build_embedded_tarball()
    # Chunk base64 for readable notebook JSON
    b64_chunks = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "colab": {
                "name": "verl_rlvr_day1_all_in_one.ipynb",
                "provenance": [],
                "gpuType": "L4",
            },
            "accelerator": "GPU",
        },
        "cells": [
            _md_cell(
                """
# `verl-rlvr-systems` — Day 1–2 All-in-One Colab Runner

Upload **this single `.ipynb` file** to your allocated Colab GPU runtime (L4 / A100 / G4) and click **Runtime → Run all**:
1. **Cell 1**: Unpacks the embedded `verl-rlvr-systems` repo (`SHA-256` verified), auto-detects GPU (`sm_80+` enforced; aborts on T4 `sm_75`), and sets up Google Drive persistence.
2. **Cell 2**: Installs pinned `vLLM >= 0.8.2`, `Ray`, `verl`, `evalplus`, `datasets`, and checks prebuilt `flash-attn` wheel availability (never compiles from source).
3. **Cell 3**: Runs **Ray 256-task sandbox latency gate (`<3.0s`)**, **M0 Base evaluation (`EvalPlus n=542` + `MATH-500 n=200`)** with automatic `>55%` ceiling fallback to `Qwen2.5-1.5B`, and **AST + 8-gram zero-leakage decontamination**.
4. **Cell 4**: Prints the summary table and automatically downloads `day1_bundle.tar.gz`.
"""
            ),
            _code_cell(
                f"""
# Cell 1: Unpack embedded repo (SHA-256 verified) + 0-GB GPU auto-detect + Drive mount
import base64, hashlib, io, os, sys, tarfile
from pathlib import Path

EXPECTED_SHA256 = "{sha}"
PAYLOAD_B64 = \"\"\"
{b64_chunks}
\"\"\".strip()

REPO_DIR = Path("/content/verl-rlvr-systems")
REPO_DIR.mkdir(parents=True, exist_ok=True)

raw = base64.b64decode(PAYLOAD_B64)
actual_sha = hashlib.sha256(raw).hexdigest()
assert actual_sha == EXPECTED_SHA256, f"Payload SHA mismatch: {{actual_sha}} != {{EXPECTED_SHA256}}"
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall(REPO_DIR)
print(f"[OK] Unpacked verl-rlvr-systems ({{len(raw)/1024:.1f}} KB, sha256={{actual_sha[:12]}}...) -> {{REPO_DIR}}")

# 0-GB GPU check (hard-aborts on T4 sm_75 before installing or downloading anything)
import torch
assert torch.cuda.is_available(), "NO CUDA GPU ATTACHED! Switch runtime to L4 / A100 / G4."
props = torch.cuda.get_device_properties(0)
vram_gib = props.total_memory / (1024 ** 3)
name_up = props.name.upper()
print(f"[GPU] {{props.name}} | sm_{{props.major}}{{props.minor}} | {{vram_gib:.2f}} GiB | torch={{torch.__version__}} | cuda={{torch.version.cuda}}")
if props.major < 8:
    raise RuntimeError(f"PREFLIGHT_FAIL: {{props.name}} (sm_{{props.major}}{{props.minor}}) < sm_80. T4 is unsupported for verl+FA2.")

if "H100" in name_up or vram_gib >= 70.0:
    PROFILE = "h100"
elif "A100" in name_up or vram_gib >= 38.0:
    PROFILE = "a100"
elif "L4" in name_up:
    PROFILE = "l4"
else:
    PROFILE = "g4"
print(f"[OK] Selected hardware profile: PROFILE={{PROFILE}}")

# Optional Google Drive mount for crash-safe persistence
MOUNT_DRIVE = True
WORK_DIR = "/content/verl_day1_out"
if MOUNT_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        WORK_DIR = "/content/drive/MyDrive/verl_rlvr_work/day1"
    except Exception as exc:
        print(f"[WARN] Drive mount skipped ({{exc}}); falling back to ephemeral {{WORK_DIR}}")

Path(WORK_DIR).mkdir(parents=True, exist_ok=True)
os.environ["VERL_PROFILE"] = PROFILE
os.environ["VERL_WORK_DIR"] = WORK_DIR
print(f"[OK] WORK_DIR={{WORK_DIR}}")
"""
            ),
            _code_cell(
                """
# Cell 2: Install pinned vLLM >= 0.8.2 + Ray + verl + evalplus + check prebuilt flash-attn wheel
import importlib, os, subprocess, sys

def run_cmd(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "uv"])
run_cmd([
    "uv", "pip", "install", "--system", "-q",
    "vllm>=0.8.2,<0.10.0",
    "ray[default]>=2.40.0",
    "verl>=0.4.0",
    "evalplus>=0.3.1",
    "datasets>=3.2.0",
    "pyyaml>=6.0.2",
])

# Check prebuilt flash-attn wheel WITHOUT triggering a 45-min source compile
try:
    import flash_attn
    print(f"[OK] flash_attn already installed: {flash_attn.__version__}")
except ImportError:
    print("[INFO] Trying prebuilt flash-attn wheel (--only-binary=:all:)...")
    rc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--only-binary=:all:", "flash-attn"],
        check=False,
    ).returncode
    if rc == 0:
        import flash_attn
        print(f"[OK] Prebuilt flash_attn installed: {flash_attn.__version__}")
    else:
        print("[WARN] No prebuilt flash-attn wheel matched this torch/CUDA ABI; Day 1 M0 vLLM eval will still run cleanly (--allow-no-fa2), and we will pin the exact wheel URL before Day 5 verl profiling.")

for pkg in ("torch", "vllm", "ray", "verl", "evalplus", "datasets", "flash_attn"):
    try:
        m = importlib.import_module(pkg)
        print(f"  {pkg:12s}: {getattr(m, '__version__', 'installed')}")
    except Exception:
        print(f"  {pkg:12s}: NOT INSTALLED")
"""
            ),
            _code_cell(
                """
# Cell 3: Run Day 1 pipeline (Ray 256-task gate + M0 EvalPlus n=542 + MATH-500 n=200 + AST/8-gram dedup)
import os, subprocess, sys

env = os.environ.copy()
env["PYTHONPATH"] = "/content/verl-rlvr-systems/src"
cmd = [
    sys.executable, "-u",
    "/content/verl-rlvr-systems/scripts/colab/run_day1_eval_and_dedup.py",
    "--profile", os.environ["VERL_PROFILE"],
    "--work-dir", os.environ["VERL_WORK_DIR"],
    "--primary-model", "Qwen/Qwen2.5-Coder-1.5B",
    "--fallback-model", "Qwen/Qwen2.5-1.5B",
    "--max-train-scan", "12000",
    "--allow-no-fa2",
]
print("Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"Day 1 script failed with exit code {rc}")
print("\\n[DONE] Day 1 pipeline finished cleanly!")
"""
            ),
            _code_cell(
                """
# Cell 4: Display Day 1 Summary & Download day1_bundle.tar.gz
import json, os, tarfile
from pathlib import Path

work_dir = Path(os.environ["VERL_WORK_DIR"])
summary_path = work_dir / "day1_summary.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
print(json.dumps(summary, indent=2))

bundle_path = Path("/content/day1_bundle.tar.gz")
with tarfile.open(bundle_path, "w:gz") as tf:
    for item in work_dir.iterdir():
        # Include all JSON/JSONL reports & predictions (exclude giant caches if any)
        if item.name != "decontaminated_train_pool.jsonl":
            tf.add(item, arcname=item.name)

print(f"\\n[OK] Packed downloadable bundle: {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)")
print(f"[INFO] Full decontaminated_train_pool.jsonl stays persisted in {work_dir}")
try:
    from google.colab import files
    files.download(str(bundle_path))
except Exception as exc:
    print(f"[INFO] Download manually from Files panel: {bundle_path} ({exc})")
"""
            ),
        ],
    }

    OUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    OUT_NOTEBOOK.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {OUT_NOTEBOOK} ({OUT_NOTEBOOK.stat().st_size / 1024:.1f} KB; payload={n_bytes/1024:.1f} KB, sha256={sha[:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
