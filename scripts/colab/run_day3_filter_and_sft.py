"""Day 3–4 Crash-Proof Subprocess-Isolated Runner (L4 22 GB & A100 40/80 GB safe).

Runs 3 cleanly isolated GPU stages via `--stage`:
  - `--stage filter`: Base 8x vLLM sampling (T=0.8) on decontaminated KodCode pool (with AST-extracted
                      function signatures) -> Ray parallel KodCode/pytest verification ->
                      warm-Ray 256-task steady-state latency benchmark -> Difficulty Sweet-Spot filter
                      (1/8..6/8 -> 2,500 RL tasks, standard + Opt-4 length-bucketed Parquets) +
                      2,000 verified SFT traces (`sft_verified_2000.jsonl`).
  - `--stage sft`:    Full-parameter BF16 Assistant-Only Masked SFT (`M1`, 2 epochs, micro_bsz=1,
                      grad_accum=16, gradient checkpointing, strict `-100` prompt mask -> ~14 GB VRAM on L4).
  - `--stage eval`:   Matched-protocol vLLM evaluation of `M1` on EvalPlus (n=542) + MATH-500 (n=200) +
                      Paired Exact McNemar & Bootstrap 95% CI vs `M0` + `day3_4_summary.json`.
  - `--stage all`:    Orchestrates `filter` -> `sft` -> `eval` in 3 separate child subprocesses so CUDA/vLLM
                      memory is 100.0% released between stages (zero vLLM EngineCore VRAM leak / OOM!).

Zero GPU/PyTorch imports occur under `--dry-run`.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import random
import subprocess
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
from verl_rlvr.sandbox.ray_sandbox import benchmark_sandbox, verify_batch_parallel


def extract_function_signatures(code: str) -> list[str]:
    """Extract top-level Python function signatures from ground-truth KodCode solution via AST."""
    if not (code or "").strip():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    sigs: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args_str = ast.unparse(node.args) if hasattr(ast, "unparse") else ""
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            sigs.append(f"{prefix} {node.name}({args_str}):")
        elif isinstance(node, ast.ClassDef):
            sigs.append(f"class {node.name}:")
    return sigs


def enrich_kodcode_prompt(prompt: str, code: str) -> str:
    """Append exact target function signature(s) so Base models match KodCode pytest imports."""
    sigs = extract_function_signatures(code)
    p = prompt.strip()
    if not sigs:
        return p
    # Skip if primary function name already explicitly appears in prompt
    primary_name = sigs[0].split("(", 1)[0].split()[-1].rstrip(":")
    if primary_name and f"def {primary_name}" in p:
        return p
    sig_block = "\n".join(sigs[:3])
    return f"{p}\n\nUse the exact Python definition signature(s):\n```python\n{sig_block}\n```"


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
            prompt=str(r["enriched_prompt"] if "enriched_prompt" in r else r["prompt"]),
            test_code=str(r["tests"]),
            benchmark=str(r.get("benchmark", "kodcode")),
            entry_point=str(r.get("entry_point", "")),
            split="train",
        )
        for r in rl_selected
    ]

    for row in rl_rows:
        row["est_tokens"] = row["extra_info"]["est_tokens"]
    batches, bucket_report = length_bucket_batches(rl_rows, batch_size=batch_size, seed=seed)
    bucketed_rows = [item for batch in batches for item in batch]

    sft_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Prefer Base-generated passing solutions first (in-distribution), then verified ground-truth
    ordered_recs = sorted(probe_records, key=lambda r: (0 if r.get("self_verified") else 1))
    for rec in ordered_recs:
        sol = str(rec.get("verified_solution") or "").strip()
        tid = str(rec["task_id"])
        if not sol or tid in seen_ids:
            continue
        seen_ids.add(tid)
        sft_rows.append(
            {
                "task_id": tid,
                "prompt": str(rec.get("enriched_prompt") or rec["prompt"]),
                "response": sol,
                "self_verified": bool(rec.get("self_verified", False)),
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


def _stage_filter(args: argparse.Namespace, base_model: str, day1_dir: Path, out_dir: Path) -> None:
    import pandas as pd  # type: ignore[import-not-found]
    import ray  # type: ignore[import-not-found]
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from run_day1_eval_and_dedup import format_code_prompt

    # Warm Ray BEFORE timing steady-state 256-task sandbox benchmark!
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, log_to_driver=False)

    smoke_256 = [
        {
            "task_id": f"warm_{i}",
            "benchmark": "assert_suite",
            "completion": f"```python\ndef fn_{i}(x):\n    return x * 2 + 1\n```",
            "test_code": f"assert fn_{i}(3) == 7",
        }
        for i in range(256)
    ]
    warm_bench = benchmark_sandbox(smoke_256, parallel_backend="ray", gate_max_wall_sec=3.0)
    (out_dir / "sandbox_bench_warm.json").write_text(json.dumps(warm_bench, indent=2), encoding="utf-8")
    print("[STAGE 1a] Warm-Ray 256-task sandbox:", json.dumps(warm_bench), flush=True)

    pool = read_jsonl(day1_dir / "decontaminated_train_pool.jsonl")[: args.max_pool_probe]
    for r in pool:
        r["enriched_prompt"] = enrich_kodcode_prompt(str(r["prompt"]), str(r.get("code", "")))
        r["benchmark"] = "kodcode"

    print(f"[STAGE 1b] Sampling 8x T=0.8 on {len(pool)} decontaminated KodCode tasks with {base_model}...", flush=True)
    t0 = time.perf_counter()
    llm = LLM(model=base_model, dtype="bfloat16", gpu_memory_utilization=0.80, max_model_len=2048)
    sp = SamplingParams(n=8, temperature=0.8, top_p=0.95, max_tokens=640, stop=["```", "\n### Problem"])
    prompts = [format_code_prompt(r["enriched_prompt"]) for r in pool]
    outputs = llm.generate(prompts, sp)
    gen_sec = round(time.perf_counter() - t0, 2)
    print(f"[STAGE 1b] Generated {len(pool)*8} completions in {gen_sec}s", flush=True)

    verify_items: list[dict[str, Any]] = []
    for r_idx, (row, out_obj) in enumerate(zip(pool, outputs)):
        for s_idx, cand in enumerate(out_obj.outputs):
            verify_items.append(
                {
                    "task_id": f"{r_idx}:{s_idx}",
                    "completion": f"```python\n{cand.text}\n```",
                    "test_code": row["tests"],
                    "benchmark": "kodcode",
                }
            )

    verdicts, ver_wall, backend = verify_batch_parallel(verify_items, backend="ray", timeout_sec=4.0)
    print(f"[STAGE 1c] Verified {len(verdicts)} KodCode samples via {backend} in {ver_wall}s", flush=True)

    probe_records: list[dict[str, Any]] = []
    cursor = 0
    for row in pool:
        chunk = verdicts[cursor : cursor + 8]
        raw_chunk = verify_items[cursor : cursor + 8]
        cursor += 8
        n_pass = sum(1 for v in chunk if v["passed"])
        first_ok = next((rc["completion"] for v, rc in zip(chunk, raw_chunk) if v["passed"]), "")
        self_ok = bool(first_ok)
        if not first_ok and row.get("code"):
            first_ok = f"```python\n{row['code'].strip()}\n```"
        probe_records.append(
            {
                **row,
                "n_passed": n_pass,
                "n_samples": 8,
                "verified_solution": first_ok,
                "self_verified": self_ok,
            }
        )

    built = build_sft_and_rl_datasets(
        probe_records,
        rl_target_size=args.rl_target,
        sft_target_size=args.sft_target,
        batch_size=32,
        seed=42,
    )
    built["difficulty_report"]["gen_sec"] = gen_sec
    built["difficulty_report"]["verify_sec"] = ver_wall
    (out_dir / "difficulty_filter_report.json").write_text(
        json.dumps(built["difficulty_report"], indent=2), encoding="utf-8"
    )
    (out_dir / "bucket_report.json").write_text(
        json.dumps(built["bucket_report"], indent=2), encoding="utf-8"
    )
    pd.DataFrame(built["rl_rows"]).to_parquet(out_dir / "train_rl_2500.parquet", index=False)
    pd.DataFrame(built["rl_rows_bucketed"]).to_parquet(out_dir / "train_rl_2500_bucketed.parquet", index=False)
    write_jsonl(built["sft_rows"], out_dir / "sft_verified_2000.jsonl")
    print("[STAGE 1 DONE]", json.dumps(built["difficulty_report"], indent=2), flush=True)


def _stage_sft(args: argparse.Namespace, base_model: str, out_dir: Path) -> None:
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore[import-not-found]
    from run_day1_eval_and_dedup import format_code_prompt

    sft_rows = read_jsonl(out_dir / "sft_verified_2000.jsonl")
    save_dir = out_dir / "m1_sft_checkpoint"
    seed = 42
    torch.manual_seed(seed)
    random.Random(seed).shuffle(sft_rows)

    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_seq_len = args.max_seq_len
    encoded: list[tuple[list[int], list[int]]] = []
    total_prompt_toks = 0
    total_asst_toks = 0
    for row in sft_rows:
        prompt_str = format_code_prompt(row["prompt"])
        resp_body = row["response"].strip()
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
        raise RuntimeError("No valid SFT rows remained after tokenization.")

    print(f"[STAGE 2] Training BF16 M1 SFT on {len(encoded)} verified examples ({args.sft_epochs} epochs)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    # micro_bsz=1, grad_accum=16 -> effective batch 16, peak ~14 GB VRAM on L4 22 GB!
    micro_bsz = 1
    grad_accum = 16
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    steps_per_epoch = max(1, math.ceil(len(encoded) / float(micro_bsz * grad_accum)))
    total_opt_steps = steps_per_epoch * args.sft_epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.05 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loss_history: list[dict[str, Any]] = []
    opt_step = 0

    for ep in range(args.sft_epochs):
        random.Random(seed + ep).shuffle(encoded)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_count = 0

        for idx, (ids, lbls) in enumerate(encoded):
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            labels = torch.tensor([lbls], dtype=torch.long, device="cuda")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss / float(grad_accum)
            loss.backward()
            accum_loss += float(out.loss.item())
            micro_count += 1

            is_last = (idx + 1) == len(encoded)
            if micro_count == grad_accum or is_last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                mean_l = accum_loss / float(micro_count)
                if opt_step == 1 or opt_step % 15 == 0 or is_last:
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

    metrics = {
        "base_model": base_model,
        "n_sft_examples": len(encoded),
        "total_prompt_tokens_masked": total_prompt_toks,
        "total_assistant_tokens_trained": total_asst_toks,
        "masked_fraction_pct": round(100.0 * total_prompt_toks / float(max(1, total_prompt_toks + total_asst_toks)), 2),
        "epochs": args.sft_epochs,
        "opt_steps": opt_step,
        "wall_sec": wall_sec,
        "peak_vram_gib": peak_vram_gib,
        "start_loss": loss_history[0]["loss"] if loss_history else None,
        "end_loss": loss_history[-1]["loss"] if loss_history else None,
        "loss_history": loss_history,
        "checkpoint_dir": str(save_dir),
    }
    (out_dir / "m1_sft_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[STAGE 2 DONE]", json.dumps({k: v for k, v in metrics.items() if k != "loss_history"}, indent=2), flush=True)


def _stage_eval(args: argparse.Namespace, base_model: str, day1_dir: Path, out_dir: Path) -> None:
    from datasets import load_dataset  # type: ignore[import-not-found]
    from evalplus.data import get_human_eval_plus, get_mbpp_plus  # type: ignore[import-not-found]
    from run_day1_eval_and_dedup import evaluate_model_vllm, stratified_sample_math500

    sft_ckpt_dir = out_dir / "m1_sft_checkpoint"
    he_problems = get_human_eval_plus()
    mbpp_problems = get_mbpp_plus()
    math_200 = stratified_sample_math500(list(load_dataset("HuggingFaceH4/MATH-500", split="test")), n=200, seed=42)

    m1_eval = evaluate_model_vllm(str(sft_ckpt_dir), he_problems, mbpp_problems, math_200, out_dir)

    m0_tag = base_model.replace("/", "__")
    m0_pred_path = day1_dir / f"m0_{m0_tag}" / "m0_evalplus_predictions.jsonl"
    m1_tag = str(sft_ckpt_dir).replace("/", "__")
    m1_pred_path = out_dir / f"m0_{m1_tag}" / "m0_evalplus_predictions.jsonl"

    paired_stats: dict[str, Any] = {}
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

    diff_rep = json.loads((out_dir / "difficulty_filter_report.json").read_text(encoding="utf-8"))
    bkt_rep = json.loads((out_dir / "bucket_report.json").read_text(encoding="utf-8"))
    sft_met = json.loads((out_dir / "m1_sft_metrics.json").read_text(encoding="utf-8"))
    warm_sbx = (
        json.loads((out_dir / "sandbox_bench_warm.json").read_text(encoding="utf-8"))
        if (out_dir / "sandbox_bench_warm.json").is_file()
        else {}
    )

    day3_summary = {
        "status": "DAY3_4_COMPLETE",
        "base_model": base_model,
        "sandbox_bench_warm_256": warm_sbx,
        "difficulty_report": diff_rep,
        "bucket_report": bkt_rep,
        "m1_sft_metrics": {k: v for k, v in sft_met.items() if k != "loss_history"},
        "m1_eval": m1_eval,
        "paired_m1_vs_m0": paired_stats,
        "gate_m1_gain_ge_3pp": bool(paired_stats.get("delta_pp", 0.0) >= 3.0),
    }
    (out_dir / "day3_4_summary.json").write_text(json.dumps(day3_summary, indent=2), encoding="utf-8")
    print("[STAGE 3 DONE] Day 3-4 Summary:\n", json.dumps(day3_summary, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 3-4 subprocess-isolated filter + M1 SFT + Eval.")
    ap.add_argument("--stage", choices=["all", "filter", "sft", "eval"], default="all")
    ap.add_argument("--profile", choices=["l4", "g4", "a100", "h100"], default="l4")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--day1-dir", default="/content/drive/MyDrive/verl_rlvr_work/day1")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/day3_sft")
    ap.add_argument("--max-pool-probe", type=int, default=3600)
    ap.add_argument("--rl-target", type=int, default=2500)
    ap.add_argument("--sft-target", type=int, default=2000)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--allow-no-fa2", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        sigs = extract_function_signatures("def find_missing(nums: list[int]) -> int:\n    return 0\n")
        assert sigs == ["def find_missing(nums: list[int]):"]
        enriched = enrich_kodcode_prompt("Find the missing number.", "def find_missing(nums):\n    return 0\n")
        assert "def find_missing(nums):" in enriched
        labels = mask_assistant_only_labels([10, 11, 12, 13, 14], prompt_len=3)
        assert labels == [-100, -100, -100, 13, 14]
        print(json.dumps({"mode": "DRY_RUN_OK", "sigs": sigs}, indent=2))
        return 0

    day1_dir = Path(args.day1_dir)
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    day1_sum = json.loads((day1_dir / "day1_summary.json").read_text(encoding="utf-8"))
    base_model = args.base_model or str(day1_sum["recommended_base_model"])

    if args.stage == "all":
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        for sub in ("filter", "sft", "eval"):
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--stage", sub,
                "--profile", args.profile,
                "--base-model", base_model,
                "--day1-dir", str(day1_dir),
                "--work-dir", str(out_dir),
                "--max-pool-probe", str(args.max_pool_probe),
                "--rl-target", str(args.rl_target),
                "--sft-target", str(args.sft_target),
                "--sft-epochs", str(args.sft_epochs),
                "--lr", str(args.lr),
                "--max-seq-len", str(args.max_seq_len),
            ]
            if args.allow_no_fa2:
                cmd.append("--allow-no-fa2")
            print(f"\n================ LAUNCHING SUBPROCESS STAGE: {sub} ================", flush=True)
            subprocess.run(cmd, env=env, check=True)
        return 0

    pre = probe_live_environment(
        profile=args.profile,
        work_dir=str(out_dir),
        require_flash_attn=not args.allow_no_fa2,
    )
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    if args.stage == "filter":
        _stage_filter(args, base_model, day1_dir, out_dir)
    elif args.stage == "sft":
        _stage_sft(args, base_model, out_dir)
    elif args.stage == "eval":
        _stage_eval(args, base_model, day1_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
