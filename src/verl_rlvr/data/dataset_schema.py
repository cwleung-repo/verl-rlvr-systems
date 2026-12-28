"""verl-compatible dataset row builders for Code (EvalPlus/KodCode) and OOD MATH-500."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

CODE_SYSTEM_PROMPT = (
    "You are an expert Python engineer. Solve the coding problem accurately and concisely. "
    "Output a single self-contained Python solution inside a ```python ... ``` code block "
    "that satisfies all edge cases."
)

MATH_SYSTEM_PROMPT = (
    "You are a careful mathematical problem solver. Show your reasoning step by step and "
    "put the final answer inside \\boxed{}."
)


def build_verl_code_row(
    *,
    task_id: str,
    prompt: str,
    test_code: str,
    benchmark: str,
    entry_point: str = "",
    prepend_prompt: str = "",
    split: str = "train",
) -> dict[str, Any]:
    """Build a single verl RL dataset row for verifiable Python coding tasks."""
    return {
        "data_source": benchmark.lower().strip(),
        "prompt": [
            {"role": "system", "content": CODE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt.strip()},
        ],
        "ability": "code",
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(
                {
                    "benchmark": benchmark.lower().strip(),
                    "test_code": test_code,
                    "entry_point": entry_point,
                    "prepend_prompt": prepend_prompt,
                },
                ensure_ascii=False,
            ),
        },
        "extra_info": {
            "task_id": str(task_id),
            "split": split,
            "entry_point": entry_point,
            "est_tokens": max(16, len(prompt) // 4),
        },
    }


def build_verl_math_row(
    *,
    task_id: str,
    problem: str,
    answer: str,
    level: str = "",
    subject: str = "",
    split: str = "test",
) -> dict[str, Any]:
    """Build a single verl RL/eval row for the MATH-500 OOD forgetting guard."""
    return {
        "data_source": "math500",
        "prompt": [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": problem.strip()},
        ],
        "ability": "math",
        "reward_model": {
            "style": "rule",
            "ground_truth": str(answer).strip(),
        },
        "extra_info": {
            "task_id": str(task_id),
            "split": split,
            "level": level,
            "subject": subject,
            "est_tokens": max(16, len(problem) // 4),
        },
    }


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows
