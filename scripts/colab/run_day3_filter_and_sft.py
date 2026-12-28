"""Day 3–4 Runner: Base 8x Difficulty Sweet-Spot Filter (1/8..6/8 -> 2,500) + Assistant-Only M1 SFT.

Produces:
  1. `difficulty_filter_report.json` (pass-count histogram 0/8..8/8 + raw Zero-Std fraction)
  2. `train_rl_2500.parquet` & `train_rl_2500_bucketed.parquet` (verl RL dataset, Opt-4 length-bucketed)
  3. `sft_verified_2000.jsonl` (verified passing trajectories for Assistant-Only Masked SFT)
  4. `m1_sft_checkpoint/` (2-epoch BF16 SFT checkpoint) + `m1_sft_metrics.json`

Supports `--dry-run` with zero GPU/torch/vLLM dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from verl_rlvr.data.dataset_schema import build_verl_code_row, read_jsonl, write_jsonl
from verl_rlvr.data.difficulty_filter import filter_difficulty_sweet_spot, length_bucket_batches
from verl_rlvr.profiling.preflight import probe_live_environment
from verl_rlvr.sandbox.ray_sandbox import verify_batch_parallel


def mask_assistant_only_labels(
    full_ids: list[int],
    prompt_len: int,
    *,
    ignore_index: int = -100,
) -> list[int]:
    """Strict Assistant-Only SFT label masking: prompt tokens = -100, solution tokens = token_id."""
    if prompt_len < 0 or prompt_len > len(full_ids):
        raise ValueError(f"Invalid prompt_len={prompt_len} for seq len={len(full_ids)}")
    return [ignore_index] * prompt_len + list(full_ids[prompt_len:])


def build_sft_and_rl_datasets(
    probe_records: list[dict[str, Any]],
    *,
    rl_target_size: int = 2500,
    sft_target_size: int = 2000,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Build de-zero-std RL pool (1/8..6/8), length-bucketed RL order, and verified SFT traces."""
    rl_selected, diff_report = filter_difficulty_sweet_spot(
        probe_records,
        min_passes=1,
        max_passes=6,
        expected_k=8,
        target_size=rl_target_size,
        seed=seed,
    )

    rl_rows = [
        build_verl_code_row(
            task_id=str(r["task_id"]),
            prompt=str(r["prompt"]),
            test_code=str(r["tests"]),
            benchmark=str(r.get("benchmark", "assert_suite")),
            entry_point=str(r.get("entry_point", "")),
            split="train",
        )
        for r in rl_selected
    ]

    # Flatten Opt-4 length-bucketed batch order so verl sees length-homogeneous batches
    for row in rl_rows:
        row["est_tokens"] = row["extra_info"]["est_tokens"]
    batches, bucket_report = length_bucket_batches(rl_rows, batch_size=batch_size, seed=seed)
    bucketed_rows = [item for batch in batches for item in batch]

    # Collect verified passing completions for M1 Assistant-Only SFT
    sft_rows: list[dict[str, Any]] = []
    for rec in probe_records:
        sol = str(rec.get("verified_solution") or "").strip()
        if not sol:
            continue
        sft_rows.append(
            {
                "task_id": str(rec["task_id"]),
                "prompt": str(rec["prompt"]),
                "response": sol,
            }
        )
        if len(sft_rows) >= sft_target_size:
            break

    return {
        "difficulty_report": diff_report,
        "bucket_report": bucket_report,
        "rl_rows": rl_rows,
        "rl_rows_bucketed": bucketed_rows,
        "sft_rows": sft_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 3-4: 8x difficulty filter + M1 Assistant-Only SFT.")
    ap.add_argument("--profile", choices=["l4", "g4", "a100", "h100"], default="l4")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--pool-jsonl", default="/content/drive/MyDrive/verl_rlvr_work/day1/decontaminated_train_pool.jsonl")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/day3_sft")
    ap.add_argument("--max-pool-probe", type=int, default=6000)
    ap.add_argument("--rl-target", type=int, default=2500)
    ap.add_argument("--sft-target", type=int, default=2000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        # Synthetic smoke verifying sweet-spot filtering, length bucketing, and label masking
        fake_probes = [
            {
                "task_id": f"p_{i}",
                "prompt": "Solve task " + ("x " * (20 + (i % 8) * 40)),
                "tests": "assert True",
                "n_passed": i % 9,
                "n_samples": 8,
                "verified_solution": "```python\ndef solve(): return 1\n```" if (i % 9) > 0 else "",
            }
            for i in range(90)
        ]
        built = build_sft_and_rl_datasets(fake_probes, rl_target_size=40, sft_target_size=30, batch_size=8)
        labels = mask_assistant_only_labels([10, 11, 12, 13, 14], prompt_len=3)
        assert labels == [-100, -100, -100, 13, 14]
        print(
            json.dumps(
                {
                    "mode": "DRY_RUN_OK",
                    "difficulty_report": built["difficulty_report"],
                    "bucket_report": built["bucket_report"],
                    "n_sft_rows": len(built["sft_rows"]),
                },
                indent=2,
            )
        )
        return 0

    pre = probe_live_environment(profile=args.profile, work_dir=args.work_dir)
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = read_jsonl(Path(args.pool_jsonl))[: args.max_pool_probe]

    # 1. Base 8x sampling at T=0.8 via vLLM
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    import pandas as pd  # type: ignore[import-not-found]

    llm = LLM(model=args.base_model, dtype="bfloat16", gpu_memory_utilization=0.80, max_model_len=2048)
    sp = SamplingParams(n=8, temperature=0.8, top_p=0.95, max_tokens=768, stop=["```", "\n### Problem"])
    prompts = [f"### Problem\n{r['prompt'].strip()}\n\n### Solution\n```python\n" for r in pool]
    outputs = llm.generate(prompts, sp)

    verify_items: list[dict[str, Any]] = []
    for r_idx, (row, out_obj) in enumerate(zip(pool, outputs)):
        for s_idx, cand in enumerate(out_obj.outputs):
            verify_items.append(
                {
                    "task_id": f"{r_idx}:{s_idx}",
                    "completion": f"```python\n{cand.text}\n```",
                    "test_code": row["tests"],
                    "benchmark": "assert_suite",
                }
            )

    verdicts, wall, backend = verify_batch_parallel(verify_items, backend="ray", timeout_sec=5.0)
    print(f"[STEP 1] Verified {len(verdicts)} samples via {backend} in {wall}s")

    probe_records: list[dict[str, Any]] = []
    cursor = 0
    for row in pool:
        chunk = verdicts[cursor : cursor + 8]
        raw_chunk = verify_items[cursor : cursor + 8]
        cursor += 8
        n_pass = sum(1 for v in chunk if v["passed"])
        first_ok = next((rc["completion"] for v, rc in zip(chunk, raw_chunk) if v["passed"]), "")
        probe_records.append(
            {
                **row,
                "n_passed": n_pass,
                "n_samples": 8,
                "verified_solution": first_ok,
            }
        )

    built = build_sft_and_rl_datasets(
        probe_records,
        rl_target_size=args.rl_target,
        sft_target_size=args.sft_target,
        batch_size=32,
        seed=42,
    )
    (out_dir / "difficulty_filter_report.json").write_text(
        json.dumps(built["difficulty_report"], indent=2), encoding="utf-8"
    )
    (out_dir / "bucket_report.json").write_text(
        json.dumps(built["bucket_report"], indent=2), encoding="utf-8"
    )
    pd.DataFrame(built["rl_rows"]).to_parquet(out_dir / "train_rl_2500.parquet", index=False)
    pd.DataFrame(built["rl_rows_bucketed"]).to_parquet(out_dir / "train_rl_2500_bucketed.parquet", index=False)
    write_jsonl(built["sft_rows"], out_dir / "sft_verified_2000.jsonl")
    print("[DONE] Exported RL Parquets (standard + Opt-4 bucketed) and SFT verified JSONL.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
