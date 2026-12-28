"""Pure-stdlib YAML config loader & verl Hydra CLI command composer (zero PyYAML needed)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none"):
        return None
    try:
        if "." in s or "e" in low:
            return float(s)
        return int(s)
    except ValueError:
        return s


def load_simple_yaml(path: Path) -> dict[str, Any]:
    """Parse our flat/two-level YAML configs cleanly using stdlib only."""
    data: dict[str, Any] = {}
    current_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, val = line.strip().partition(":")
        key = key.strip()
        val = val.strip()
        if indent == 0:
            if val == "":
                data[key] = {}
                current_section = key
            else:
                data[key] = _parse_scalar(val)
                current_section = None
        else:
            if current_section is None or not isinstance(data.get(current_section), dict):
                raise ValueError(f"Unexpected indented line in {path}: {raw_line!r}")
            data[current_section][key] = _parse_scalar(val)
    return data


def compose_verl_command(
    stage_yaml: Path,
    hardware_yaml: Path,
    *,
    model_path: str,
    train_parquet: str,
    val_parquet: str,
    reward_fn_path: str,
    extra_overrides: dict[str, Any] | None = None,
) -> list[str]:
    """Merge hardware overlay + stage config into an executable `python3 -m <entrypoint>` command."""
    hw = load_simple_yaml(hardware_yaml)
    st = load_simple_yaml(stage_yaml)

    merged: dict[str, Any] = {}
    merged.update(hw.get("verl_overrides", {}))
    # Stage overrides take precedence on profiling switches (e.g. Opt-0 disables sleep_mode & sets mem=0.40)
    merged.update(st.get("verl_overrides", {}))
    merged["actor_rollout_ref.model.path"] = model_path
    merged["data.train_files"] = train_parquet
    merged["data.val_files"] = val_parquet
    merged["custom_reward_function.path"] = reward_fn_path
    merged["custom_reward_function.name"] = "compute_score"
    if extra_overrides:
        merged.update(extra_overrides)

    entrypoint = str(st.get("entrypoint", "verl.trainer.main_ppo"))
    cmd = ["python3", "-m", entrypoint]
    for k, v in merged.items():
        if isinstance(v, bool):
            val_str = "True" if v else "False"
        else:
            val_str = str(v)
        cmd.append(f"{k}={val_str}")
    return cmd
