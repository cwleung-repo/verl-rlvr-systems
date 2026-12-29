"""Day 3–4 End-to-End Runner:
  1. Reads `recommended_base_model` from Day 1 `day1_summary.json` (or `--base-model`).
  2. Base 8x vLLM sampling (T=0.8) on decontaminated pool -> Ray parallel verification ->
     Difficulty Sweet-Spot filter (1/8..6/8 -> 2,500 RL tasks) -> exports `train_rl_2500.parquet`
     and Opt-4 length-bucketed `train_rl_2500_bucketed.parquet`.
  3. Builds 2,000 verified passing Python traces -> trains full-parameter BF16 Assistant-Only
     Masked SFT (`M1`, 2 epochs, strict `-100` prompt mask, gradient checkpointing).
  4. Evaluates `M1` on the exact same matched EvalPlus (n=542) + MATH-500 (n=200) protocol as
     `M0`, and runs paired Exact McNemar + Paired Bootstrap 95% CI against `M0`.

Zero GPU/PyTorch imports occur under `--dry-run`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab"))

from verl_rlvr.data.dataset_schema import build_verl_code_row, read_jsonl, write_jsonl
from verl_rlvr.data.difficulty_filter import filter_difficulty_sweet_spot, length_bucket_batches
from verl_rlvr.eval.stats import compare_paired_arms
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

    for row in rl_rows:
        row["est_tokens"] = row["extra_info"]["est_tokens"]
    batches, bucket_report = length_bucket_batches(rl_rows, batch_size=batch_size, seed=seed)
    bucketed_rows = [item for batch in batches for item in batch]

    # Collect verified passing completions for M1 Assistant-Only SFT (preferring Base self-verified,
    # falling back to verified ground-truth code if pool needs more traces to hit sft_target_size)
    sft_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in probe_records:
        sol = str(rec.get("verified_solution") or "").strip()
        tid = str(rec["task_id"])
        if not sol or tid in seen_ids:
            continue
        seen_ids.add(tid)
        sft_rows.append({"task_id": tid, "prompt": str(rec["prompt"]), "response": sol})
        if len(sft_rows) >= sft_target_size:
            break

    return {
        "difficulty_report": diff_report,
        "bucket_report": bucket_report,
        "rl_rows": rl_rows,
        "rl_rows_bucketed": bucketed_rows,
        "sft_rows": sft_rows,
    }


def train_m1_assistant_only_sft(
    base_model: str,
    sft_rows: list[dict[str, Any]],
    save_dir: Path,
    *,
    epochs: int = 2,
    lr: float = 2e-5,
    micro_batch_size: int = 2,
    grad_accum_steps: int = 8,
    max_seq_len: int = 1536,
    seed: int = 42,
) -> dict[str, Any]:
    """Train full-parameter BF16 Assistant-Only Masked SFT (M1) using pure PyTorch + transformers."""
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore[import-not-found]
    from run_day1_eval_and_dedup import format_code_prompt

    torch.manual_seed(seed)
    random.Random(seed).shuffle(sft_rows)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Pre-tokenize with strict Assistant-Only masking (-100 on prompt tokens)
    encoded: list[tuple[list[int], list[int]]] = []
    total_prompt_toks = 0
    total_asst_toks = 0
    for row in sft_rows:
        prompt_str = format_code_prompt(row["prompt"])
        resp_body = row["response"].strip()
        # Strip leading ```python if already present because format_code_prompt ends with ```python\n
        if resp_body.startswith("```python"):
            resp_body = resp_body[len("```python") :].lstrip("\n")
        elif resp_body.startswith("```"):
            resp_body = resp_body[3:].lstrip("\n")
        if not resp_body.endswith("```"):
            resp_body = resp_body.rstrip() + "\n```"
        resp_str = resp_body + (tokenizer.eos_token or "")

        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        r_ids = tokenizer.encode(resp_str, add_special_tokens=False)
        if not r_ids or len(p_ids) + 8 >= max_seq_len:
            continue
        full_ids = (p_ids + r_ids)[:max_seq_len]
        prompt_len = min(len(p_ids), len(full_ids))
        labels = mask_assistant_only_labels(full_ids, prompt_len)
        asst_cnt = sum(1 for x in labels if x != -100)
        if asst_cnt < 4:
            continue
        encoded.append((full_ids, labels))
        total_prompt_toks += prompt_len
        total_asst_toks += asst_cnt

    if not encoded:
        raise RuntimeError("No valid SFT examples remained after tokenization.")

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    steps_per_epoch = max(1, math.ceil(len(encoded) / float(micro_batch_size * grad_accum_steps)))
    total_opt_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_history: list[dict[str, Any]] = []
    opt_step = 0
    pad_id = int(tokenizer.pad_token_id)

    for ep in range(epochs):
        random.Random(seed + ep).shuffle(encoded)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0

        for start in range(0, len(encoded), micro_batch_size):
            batch = encoded[start : start + micro_batch_size]
            max_len = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device="cuda")
            attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device="cuda")
            labels = torch.full((len(batch), max_len), -100, dtype=torch.long, device="cuda")
            for bi, (ids, lbls) in enumerate(batch):
                L = len(ids)
                input_ids[bi, :L] = torch.tensor(ids, dtype=torch.long)
                attn_mask[bi, :L] = 1
                labels[bi, :L] = torch.tensor(lbls, dtype=torch.long)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / float(grad_accum_steps)
            loss.backward()
            accum_loss += float(out.loss.item())
            micro_count += 1

            is_last = (start + micro_batch_size) >= len(encoded)
            if micro_count == grad_accum_steps or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_l = accum_loss / float(micro_count)
                if opt_step == 1 or opt_step % 10 == 0 or is_last:
                    rec = {
                        "opt_step": opt_step,
                        "epoch": ep + 1,
                        "loss": round(mean_l, 4),
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                    }
                    loss_history.append(rec)
                    print(f"[M1 SFT] step={opt_step}/{total_opt_steps} ep={ep+1} loss={mean_l:.4f}", flush=True)
                accum_loss = 0.0
                micro_count = 0

    wall_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "base_model": base_model,
        "n_sft_examples": len(encoded),
        "total_prompt_tokens_masked": total_prompt_toks,
        "total_assistant_tokens_trained": total_asst_toks,
        "masked_fraction_pct": round(100.0 * total_prompt_toks / float(max(1, total_prompt_toks + total_asst_toks)), 2),
        "epochs": epochs,
        "opt_steps": opt_step,
        "wall_sec": wall_sec,
        "peak_vram_gib": peak_vram_gib,
        "start_loss": loss_history[0]["loss"] if loss_history else None,
        "end_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "checkpoint_dir": str(save_dir),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 3-4: 8x difficulty filter + M1 Assistant-Only SFT + Eval.")
    ap.add_argument("--profile", choices=["l4", "g4", "a100", "h100"], default="l4")
    ap.add_argument("--base-model", default="", help="Override model; default reads day1_summary.json")
    ap.add_argument("--day1-dir", default="/content/drive/MyDrive/verl_rlvr_work/day1")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/day3_sft")
    ap.add_argument("--max-pool-probe", type=int, default=4500)
    ap.add_argument("--rl-target", type=int, default=2500)
    ap.add_argument("--sft-target", type=int, default=2000)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--allow-no-fa2", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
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

    pre = probe_live_environment(
        profile=args.profile,
        work_dir=args.work_dir,
        require_flash_attn=not args.allow_no_fa2,
    )
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    day1_dir = Path(args.day1_dir)
    day1_sum = json.loads((day1_dir / "day1_summary.json").read_text(encoding="utf-8"))
    base_model = args.base_model or str(day1_sum["recommended_base_model"])
    pool_path = day1_dir / "decontaminated_train_pool.jsonl"

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = read_jsonl(pool_path)[: args.max_pool_probe]
    print(f"[DAY 3] Using base_model={base_model}, probing {len(pool)} decontaminated tasks (8x T=0.8)...", flush=True)

    # 1. Base 8x sampling at T=0.8 via vLLM
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    import pandas as pd  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    from run_day1_eval_and_dedup import (
        evaluate_model_vllm,
        format_code_prompt,
        stratified_sample_math500,
    )

    llm = LLM(model=base_model, dtype="bfloat16", gpu_memory_utilization=0.80, max_model_len=2048)
    sp = SamplingParams(n=8, temperature=0.8, top_p=0.95, max_tokens=768, stop=["```", "\n### Problem"])
    prompts = [format_code_prompt(r["prompt"]) for r in pool]
    outputs = llm.generate(prompts, sp)

    del llm
    gc.collect()
    torch.cuda.empty_cache()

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
    print(f"[STEP 1] Verified {len(verdicts)} samples via {backend} in {wall}s", flush=True)

    probe_records: list[dict[str, Any]] = []
    cursor = 0
    for row in pool:
        chunk = verdicts[cursor : cursor + 8]
        raw_chunk = verify_items[cursor : cursor + 8]
        cursor += 8
        n_pass = sum(1 for v in chunk if v["passed"])
        first_ok = next((rc["completion"] for v, rc in zip(chunk, raw_chunk) if v["passed"]), "")
        if not first_ok and row.get("code"):
            # Fallback to verified ground-truth code only if Base got 0/8
            first_ok = f"```python\n{row['code'].strip()}\n```"
        probe_records.append({**row, "n_passed": n_pass, "n_samples": 8, "verified_solution": first_ok})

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

    # 2. Train M1 Assistant-Only Masked SFT
    sft_ckpt_dir = out_dir / "m1_sft_checkpoint"
    sft_metrics = train_m1_assistant_only_sft(
        base_model,
        built["sft_rows"],
        sft_ckpt_dir,
        epochs=args.sft_epochs,
    )
    (out_dir / "m1_sft_metrics.json").write_text(json.dumps(sft_metrics, indent=2), encoding="utf-8")

    # 3. Matched-protocol M1 Evaluation on EvalPlus (n=542) + MATH-500 (n=200) + Paired McNemar vs M0
    from evalplus.data import get_human_eval_plus, get_mbpp_plus  # type: ignore[import-not-found]
    from datasets import load_dataset  # type: ignore[import-not-found]

    he_problems = get_human_eval_plus()
    mbpp_problems = get_mbpp_plus()
    math_200 = stratified_sample_math500(list(load_dataset("HuggingFaceH4/MATH-500", split="test")), n=200, seed=42)

    m1_eval = evaluate_model_vllm(str(sft_ckpt_dir), he_problems, mbpp_problems, math_200, out_dir)

    # Paired Exact McNemar + Bootstrap 95% CI against M0
    m0_tag = base_model.replace("/", "__")
    m0_pred_path = day1_dir / f"m0_{m0_tag}" / "m0_evalplus_predictions.jsonl"
    m1_tag = str(sft_ckpt_dir).replace("/", "__")
    m1_pred_path = out_dir / f"m0_{m1_tag}" / "m0_evalplus_predictions.jsonl"

    paired_stats = {}
    if m0_pred_path.is_file() and m1_pred_path.is_file():
        m0_map = {r["task_id"]: bool(r["plus_passed"]) for r in read_jsonl(m0_pred_path)}
        m1_map = {r["task_id"]: bool(r["plus_passed"]) for r in read_jsonl(m1_pred_path)}
        shared_ids = sorted(set(m0_map) & set(m1_map))
        paired_stats = compare_paired_arms(
            "M0_Base",
            [m0_map[k] for k in shared_ids],
            "M1_SFT",
            [m1_map[k] for k in shared_ids],
            n_resamples=10_000,
            seed=42,
        )

    day3_summary = {
        "status": "DAY3_4_COMPLETE",
        "base_model": base_model,
        "difficulty_report": built["difficulty_report"],
        "bucket_report": built["bucket_report"],
        "m1_sft_metrics": {k: v for k, v in sft_metrics.items() if k != "loss_history"},
        "m1_eval": m1_eval,
        "paired_m1_vs_m0": paired_stats,
        "gate_m1_gain_ge_3pp": bool(paired_stats.get("delta_pp", 0.0) >= 3.0),
    }
    (out_dir / "day3_4_summary.json").write_text(json.dumps(day3_summary, indent=2), encoding="utf-8")
    print("[DONE] Day 3-4 Summary:\n", json.dumps(day3_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
