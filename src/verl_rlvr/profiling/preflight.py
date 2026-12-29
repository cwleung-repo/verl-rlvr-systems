"""0-GB-download GPU hardware and package preflight gate for verl + vLLM + FlashAttn-2.

Hard-aborts BEFORE downloading any model weights if:
  - GPU compute capability < 8.0 (e.g., Tesla T4 sm_75 lacks native BF16 & FA2 varlen)
  - VRAM is below the selected profile minimum (22 GiB for L4, 38 GiB for A100)
  - Free disk space is below 35 GiB
  - Required package versions (`vllm >= 0.8.2`, `verl`, `ray`, `flash_attn`) are missing
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in (ver or "").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        nums.append(int(digits))
    return tuple(nums)


def evaluate_preflight_spec(
    *,
    gpu_name: str,
    compute_major: int,
    compute_minor: int,
    vram_gib: float,
    free_disk_gib: float,
    profile: str = "l4",
    packages: dict[str, str | None] | None = None,
    work_dir: str = "",
    require_flash_attn: bool = True,
) -> dict[str, Any]:
    """Pure-function preflight verdict (unit-testable with zero GPU)."""
    prof = profile.lower().strip()
    min_vram_map = {"l4": 22.0, "g4": 22.0, "a100": 38.0, "h100": 70.0}
    if prof not in min_vram_map:
        raise ValueError(f"Unsupported hardware profile: {profile!r}")

    min_vram = min_vram_map[prof]
    min_disk = 35.0
    errors: list[str] = []
    warnings: list[str] = []

    if compute_major < 8:
        errors.append(
            f"GPU `{gpu_name}` compute capability sm_{compute_major}{compute_minor} < sm_80. "
            "Turing/T4 GPUs lack native BF16 and FlashAttention-2 varlen (`use_remove_padding=True`). "
            "Aborting immediately before downloading weights to save CU."
        )

    if vram_gib < min_vram:
        errors.append(
            f"GPU VRAM {vram_gib:.2f} GiB < required {min_vram:.1f} GiB for `{prof}` profile."
        )

    if free_disk_gib < min_disk:
        errors.append(
            f"Free disk {free_disk_gib:.1f} GiB < required {min_disk:.1f} GiB for HF cache + checkpoints."
        )

    if packages is not None:
        required_pkgs = ("torch", "ray", "verl", "vllm", "flash_attn") if require_flash_attn else ("torch", "ray", "vllm")
        for req in required_pkgs:
            ver = packages.get(req)
            if not ver:
                errors.append(f"Missing required package: `{req}`.")
        if not require_flash_attn and not packages.get("flash_attn"):
            warnings.append("`flash_attn` not installed yet (OK for Day 1 vLLM M0 eval; required for Day 5-7 verl use_remove_padding=True).")
        vllm_ver = packages.get("vllm")
        if vllm_ver and _parse_version_tuple(vllm_ver) < (0, 8, 2):
            errors.append(
                f"vLLM {vllm_ver} < 0.8.2: Sleep Mode + CUDA Graphs requires vLLM >= 0.8.2."
            )

    if work_dir and work_dir.startswith("/content") and not work_dir.startswith("/content/drive"):
        warnings.append(
            f"`--work-dir {work_dir}` is on ephemeral Colab disk and will be lost on disconnect. "
            "Mount Google Drive and write checkpoints under `/content/drive/MyDrive/...`."
        )

    return {
        "status": "PREFLIGHT_OK" if not errors else "PREFLIGHT_FAIL",
        "profile": prof,
        "gpu_name": gpu_name,
        "sm": f"sm_{compute_major}{compute_minor}",
        "vram_gib": round(vram_gib, 2),
        "free_disk_gib": round(free_disk_gib, 2),
        "packages": packages or {},
        "warnings": warnings,
        "errors": errors,
    }


def probe_live_environment(
    profile: str = "l4",
    work_dir: str = "/content/work",
    *,
    require_flash_attn: bool = True,
) -> dict[str, Any]:
    """Probe the live Colab GPU VM without downloading any model weights."""
    gpu_name = "NONE"
    major, minor = 0, 0
    vram_gib = 0.0
    pkgs: dict[str, str | None] = {}

    for mod_name in ("torch", "ray", "verl", "vllm", "flash_attn", "evalplus"):
        try:
            m = importlib.import_module(mod_name)
            pkgs[mod_name] = str(getattr(m, "__version__", "installed"))
        except Exception:
            pkgs[mod_name] = None

    if pkgs.get("torch"):
        import torch  # type: ignore[import-not-found]
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            major, minor = int(props.major), int(props.minor)
            vram_gib = props.total_memory / (1024.0 ** 3)

    disk_target = Path(work_dir) if Path(work_dir).exists() else Path("/")
    free_disk_gib = shutil.disk_usage(disk_target).free / (1024.0 ** 3)
    return evaluate_preflight_spec(
        gpu_name=gpu_name,
        compute_major=major,
        compute_minor=minor,
        vram_gib=vram_gib,
        free_disk_gib=free_disk_gib,
        profile=profile,
        packages=pkgs,
        work_dir=work_dir,
        require_flash_attn=require_flash_attn,
    )


if __name__ == "__main__":
    prof_arg = sys.argv[1] if len(sys.argv) > 1 else "l4"
    wd_arg = sys.argv[2] if len(sys.argv) > 2 else "/content/work"
    verdict = probe_live_environment(profile=prof_arg, work_dir=wd_arg)
    print(json.dumps(verdict, indent=2))
    sys.exit(0 if verdict["status"] == "PREFLIGHT_OK" else 2)
