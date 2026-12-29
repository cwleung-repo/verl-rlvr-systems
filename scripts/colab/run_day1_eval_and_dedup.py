"""Day 1–2 Live Colab L4 Runner: Preflight + Ray 256-Task Gate + M0 EvalPlus(542) + MATH-500(200) + Dedup.

Designed to run inside a Colab L4/A100 VM (detached via Popen so websocket drops never kill work).
Zero PyTorch/vLLM imports happen when `--dry-run` is passed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from verl_rlvr.data.decontamination import filter_decontaminated
from verl_rlvr.eval.math_verifier import verify_math_answer
from verl_rlvr.eval.stats import summarize_error_taxonomy
from verl_rlvr.profiling.preflight import probe_live_environment
from verl_rlvr.sandbox.code_verifier import extract_python_code
from verl_rlvr.sandbox.ray_sandbox import benchmark_sandbox

# Matched 2-shot Python coding prefix usable identically for Base (M0), SFT (M1), GRPO (M2), DAPO (M3)
FEW_SHOT_CODE_PREFIX = (
    "You are an expert Python engineer. Solve each Python problem by outputting a clean, "
    "self-contained solution inside a single ```python ... ``` block.\n\n"
    "### Problem\n"
    "def add_two(a: int, b: int) -> int:\n"
    '    """Return the sum of two integers."""\n\n'
    "### Solution\n"
    "```python\n"
    "def add_two(a: int, b: int) -> int:\n"
    "    return a + b\n"
    "```\n\n"
    "### Problem\n"
    "def is_even(n: int) -> bool:\n"
    '    """Return True if n is even, else False."""\n\n'
    "### Solution\n"
    "```python\n"
    "def is_even(n: int) -> bool:\n"
    "    return n % 2 == 0\n"
    "```\n\n"
)

FEW_SHOT_MATH_PREFIX = (
    "Solve each math problem step by step and put ONLY the final answer inside \\boxed{}.\n\n"
    "Problem: What is 12 + 15?\n"
    "Solution: Adding 12 and 15 gives 27. Final answer: \\boxed{27}\n\n"
    "Problem: Simplify 6/8 as a reduced fraction.\n"
    "Solution: Dividing numerator and denominator by 2 gives 3/4. Final answer: \\boxed{\\frac{3}{4}}\n\n"
)


def format_code_prompt(problem_prompt: str) -> str:
    return f"{FEW_SHOT_CODE_PREFIX}### Problem\n{problem_prompt.strip()}\n\n### Solution\n```python\n"


def format_math_prompt(problem: str) -> str:
    return f"{FEW_SHOT_MATH_PREFIX}Problem: {problem.strip()}\nSolution:"


def stratified_sample_math500(rows: list[dict[str, Any]], n: int = 200, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic level-stratified n=200 sample from HuggingFaceH4/MATH-500."""
    rng = random.Random(seed)
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_level[int(r.get("level", 0))].append(r)
    selected: list[dict[str, Any]] = []
    total = len(rows)
    for lvl in sorted(by_level):
        grp = list(by_level[lvl])
        rng.shuffle(grp)
        take = max(1, round(n * len(grp) / float(total)))
        selected.extend(grp[:take])
    rng.shuffle(selected)
    if len(selected) > n:
        selected = selected[:n]
    elif len(selected) < n:
        seen = {r.get("unique_id", r.get("problem")) for r in selected}
        rem = [r for r in rows if r.get("unique_id", r.get("problem")) not in seen]
        rng.shuffle(rem)
        selected.extend(rem[: n - len(selected)])
    return selected


def classify_evalplus_outcome(
    raw_completion: str,
    extracted_code: str,
    extraction_mode: str,
    plus_status: str,
    plus_details: Any,
) -> str:
    """Map an EvalPlus result + extracted code into our 5-way mutually exclusive Error Taxonomy."""
    if plus_status == "pass":
        return "passed"
    if extraction_mode == "empty" or not extracted_code.strip():
        return "format_or_extract_error"
    try:
        compile(extracted_code, "<candidate>", "exec")
    except SyntaxError:
        return "syntax_or_import_error"
    if plus_status == "timeout":
        return "runtime_or_timeout_error"
    detail_str = str(plus_details or "")
    if any(k in detail_str for k in ("SyntaxError", "IndentationError", "NameError", "ImportError", "ModuleNotFoundError")):
        return "syntax_or_import_error"
    if plus_status == "fail":
        # EvalPlus marks wrong outputs as "fail"; distinguish pure runtime exceptions if present
        if any(k in detail_str for k in ("TypeError", "ValueError", "IndexError", "KeyError", "ZeroDivisionError", "RecursionError", "AttributeError")):
            return "runtime_or_timeout_error"
        return "assertion_or_edge_case_fail"
    return "runtime_or_timeout_error"


def _synthetic_sandbox_tasks(n: int = 256) -> list[dict[str, str]]:
    return [
        {
            "task_id": f"sbx_{i}",
            "benchmark": "assert_suite",
            "completion": f"```python\ndef fn_{i}(x):\n    return x * 2 + 1\n```",
            "test_code": f"assert fn_{i}(3) == 7\nassert fn_{i}(0) == 1",
        }
        for i in range(n)
    ]


def evaluate_model_vllm(
    model_id: str,
    he_problems: dict[str, Any],
    mbpp_problems: dict[str, Any],
    math_subset: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Run greedy vLLM M0 evaluation on HumanEval+(164), MBPP+(378), and MATH-500(200)."""
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]

    tag = model_id.replace("/", "__")
    model_out = out_dir / f"m0_{tag}"
    model_out.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=2048,
        trust_remote_code=False,
    )
    load_sec = round(time.perf_counter() - t_load, 2)

    code_params = SamplingParams(
        temperature=0.0,
        max_tokens=768,
        stop=["```", "\n### Problem", "\n### Solution"],
    )
    math_params = SamplingParams(
        temperature=0.0,
        max_tokens=768,
        stop=["\nProblem:", "\n\nProblem:"],
    )

    def _run_evalplus_split(split_name: str, probs: dict[str, Any]) -> dict[str, Any]:
        task_ids = list(probs.keys())
        prompts = [format_code_prompt(probs[tid]["prompt"]) for tid in task_ids]
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, code_params)
        gen_sec = round(time.perf_counter() - t0, 2)

        samples_jsonl = model_out / f"{split_name}_samples.jsonl"
        raw_records: dict[str, dict[str, Any]] = {}
        with samples_jsonl.open("w", encoding="utf-8") as f:
            for tid, out_obj in zip(task_ids, outputs):
                raw_text = out_obj.outputs[0].text
                # We primed with ```python\n so wrap back for unified extractor
                wrapped = f"```python\n{raw_text}\n```"
                ep = probs[tid].get("entry_point", "")
                code, mode = extract_python_code(wrapped, entry_point=ep)
                # Ensure prompt header is kept if model only emitted function body
                if code and ep and f"def {ep}" not in code:
                    code = probs[tid]["prompt"].rstrip() + "\n" + code
                raw_records[tid] = {
                    "task_id": tid,
                    "raw_completion": raw_text,
                    "solution": code,
                    "extraction_mode": mode,
                    "output_tokens": len(out_obj.outputs[0].token_ids),
                }
                f.write(json.dumps({"task_id": tid, "solution": code}, ensure_ascii=False) + "\n")

        # Run official evalplus.evaluate for standardized base + plus grading
        eval_cmd = [
            sys.executable,
            "-m",
            "evalplus.evaluate",
            "--dataset",
            split_name,
            "--samples",
            str(samples_jsonl),
            "--parallel",
            str(max(2, min(8, os.cpu_count() or 4))),
        ]
        subprocess.run(eval_cmd, check=True)
        eval_results_path = samples_jsonl.with_name(samples_jsonl.stem + "_eval_results.json")
        eval_data = json.loads(eval_results_path.read_text(encoding="utf-8"))

        eval_map = eval_data.get("eval", {})
        per_task_rows: list[dict[str, Any]] = []
        base_pass = 0
        plus_pass = 0
        for tid in task_ids:
            rec = raw_records[tid]
            entries = eval_map.get(tid, [])
            e0 = entries[0] if entries else {}
            b_st = str(e0.get("base_status", "fail"))
            p_st = str(e0.get("plus_status", "fail"))
            if b_st == "pass":
                base_pass += 1
            if p_st == "pass":
                plus_pass += 1
            cat = classify_evalplus_outcome(
                rec["raw_completion"],
                rec["solution"],
                rec["extraction_mode"],
                p_st,
                e0.get("plus_details"),
            )
            per_task_rows.append(
                {
                    "task_id": tid,
                    "split": split_name,
                    "base_passed": b_st == "pass",
                    "plus_passed": p_st == "pass",
                    "category": cat,
                    "output_tokens": rec["output_tokens"],
                }
            )

        n_t = len(task_ids)
        return {
            "split": split_name,
            "n": n_t,
            "gen_sec": gen_sec,
            "base_pass_count": base_pass,
            "plus_pass_count": plus_pass,
            "base_pass_at_1": round(base_pass / float(n_t), 4),
            "plus_pass_at_1": round(plus_pass / float(n_t), 4),
            "taxonomy": summarize_error_taxonomy(per_task_rows),
            "rows": per_task_rows,
        }

    he_res = _run_evalplus_split("humaneval", he_problems)
    mbpp_res = _run_evalplus_split("mbpp", mbpp_problems)

    # MATH-500 OOD Guard (n=200)
    t_math = time.perf_counter()
    math_prompts = [format_math_prompt(r["problem"]) for r in math_subset]
    math_outs = llm.generate(math_prompts, math_params)
    math_gen_sec = round(time.perf_counter() - t_math, 2)
    math_rows: list[dict[str, Any]] = []
    math_pass = 0
    for row, out_obj in zip(math_subset, math_outs):
        txt = out_obj.outputs[0].text
        vres = verify_math_answer(txt, str(row["answer"]))
        if vres["passed"]:
            math_pass += 1
        math_rows.append(
            {
                "unique_id": row.get("unique_id", ""),
                "level": row.get("level", 0),
                "subject": row.get("subject", ""),
                "passed": vres["passed"],
                "reason": vres["reason"],
                "extracted": vres["extracted"],
                "ground_truth": str(row["answer"]),
                "output_tokens": len(out_obj.outputs[0].token_ids),
            }
        )

    # Release vLLM GPU memory cleanly before any fallback model load
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_code_rows = he_res["rows"] + mbpp_res["rows"]
    total_n = len(all_code_rows)
    total_plus_pass = he_res["plus_pass_count"] + mbpp_res["plus_pass_count"]
    total_base_pass = he_res["base_pass_count"] + mbpp_res["base_pass_count"]
    combined_plus_rate = round(total_plus_pass / float(total_n), 4)
    combined_base_rate = round(total_base_pass / float(total_n), 4)

    # Write per-task predictions JSONL (needed for paired Exact McNemar against M1/M2/M3!)
    with (model_out / "m0_evalplus_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in all_code_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (model_out / "m0_math500_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in math_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    in_sweet_spot = 0.25 <= combined_plus_rate <= 0.55
    summary = {
        "model_id": model_id,
        "load_sec": load_sec,
        "evalplus_total_n": total_n,
        "evalplus_base_pass_count": total_base_pass,
        "evalplus_plus_pass_count": total_plus_pass,
        "evalplus_base_pass_at_1": combined_base_rate,
        "evalplus_plus_pass_at_1": combined_plus_rate,
        "sweet_spot_band": [0.25, 0.55],
        "sweet_spot_gate_passed": in_sweet_spot,
        "humaneval": {k: v for k, v in he_res.items() if k != "rows"},
        "mbpp": {k: v for k, v in mbpp_res.items() if k != "rows"},
        "combined_taxonomy": summarize_error_taxonomy(all_code_rows),
        "math500_ood": {
            "n": len(math_rows),
            "gen_sec": math_gen_sec,
            "pass_count": math_pass,
            "pass_at_1": round(math_pass / float(len(math_rows)), 4),
        },
    }
    (model_out / "m0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_kodcode_dedup(
    he_problems: dict[str, Any],
    mbpp_problems: dict[str, Any],
    math_all: list[dict[str, Any]],
    out_dir: Path,
    max_train_scan: int = 12000,
) -> dict[str, Any]:
    """Pull open verifiable Python pool (KodCode / AceCode fallback) and run AST+8-gram dedup."""
    from datasets import load_dataset  # type: ignore[import-not-found]

    eval_items: list[dict[str, Any]] = []
    for tid, p in he_problems.items():
        eval_items.append({"task_id": tid, "prompt": p["prompt"], "code": p.get("canonical_solution", "")})
    for tid, p in mbpp_problems.items():
        eval_items.append({"task_id": tid, "prompt": p["prompt"], "code": p.get("canonical_solution", "")})
    for r in math_all:
        eval_items.append({"task_id": str(r.get("unique_id", "math")), "prompt": r.get("problem", ""), "code": ""})

    source_name = ""
    train_items: list[dict[str, Any]] = []
    candidates = [
        ("KodCode/KodCode-V1", "train", "question", "solution", "test", "question_id"),
        ("TIGER-Lab/AceCode-87K", "train", "question", "", "test_cases", "id"),
    ]
    last_err = ""
    for ds_id, split, p_col, c_col, t_col, id_col in candidates:
        try:
            ds = load_dataset(ds_id, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx >= max_train_scan:
                    break
                prompt = str(row.get(p_col) or "")
                code = str(row.get(c_col) or "") if c_col else ""
                tests = row.get(t_col)
                if not prompt.strip() or not tests:
                    continue
                train_items.append(
                    {
                        "task_id": str(row.get(id_col) or f"{ds_id}_{idx}"),
                        "prompt": prompt,
                        "code": code,
                        "tests": tests if isinstance(tests, str) else "\n".join(str(x) for x in tests),
                        "source": ds_id,
                    }
                )
            source_name = ds_id
            break
        except Exception as exc:
            last_err = f"{ds_id}: {exc}"

    if not train_items:
        return {"status": "DATASET_LOAD_FAILED", "error": last_err}

    kept, report = filter_decontaminated(train_items, eval_items)
    report["source_dataset"] = source_name
    (out_dir / "dedup_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out_dir / "decontaminated_train_pool.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 1-2 full preflight, Ray sandbox, M0 eval, and dedup.")
    ap.add_argument("--profile", choices=["l4", "g4", "a100", "h100"], default="l4")
    ap.add_argument("--primary-model", default="Qwen/Qwen2.5-Coder-1.5B")
    ap.add_argument("--fallback-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--work-dir", default="/content/verl_day1_out")
    ap.add_argument("--max-train-scan", type=int, default=12000)
    ap.add_argument("--allow-no-fa2", action="store_true", help="Allow Day 1 vLLM M0 eval even if flash_attn wheel is not yet pinned")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        sample_rows = [{"unique_id": f"m{i}", "level": (i % 5) + 1, "problem": f"p{i}", "answer": str(i)} for i in range(500)]
        sub = stratified_sample_math500(sample_rows, n=200, seed=42)
        assert len(sub) == 200
        print(json.dumps({"mode": "DRY_RUN_OK", "math500_sample_n": len(sub)}, indent=2))
        return 0

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hardware + package preflight
    pre = probe_live_environment(
        profile=args.profile,
        work_dir=str(out_dir),
        require_flash_attn=not args.allow_no_fa2,
    )
    (out_dir / "preflight.json").write_text(json.dumps(pre, indent=2), encoding="utf-8")
    if pre["status"] != "PREFLIGHT_OK":
        print(json.dumps(pre, indent=2))
        return 2

    # 2. Ray 256-task sandbox latency benchmark
    sbx = benchmark_sandbox(
        _synthetic_sandbox_tasks(256),
        parallel_backend="ray",
        gate_max_wall_sec=3.0,
    )
    (out_dir / "sandbox_bench.json").write_text(json.dumps(sbx, indent=2), encoding="utf-8")
    print("[STEP 2] Ray 256-task sandbox:", json.dumps(sbx))

    # 3. Load EvalPlus (164 + 378 = 542) + MATH-500 (500 -> stratified 200)
    from evalplus.data import get_human_eval_plus, get_mbpp_plus  # type: ignore[import-not-found]
    from datasets import load_dataset  # type: ignore[import-not-found]

    he_problems = get_human_eval_plus()
    mbpp_problems = get_mbpp_plus()
    math_ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    math_200 = stratified_sample_math500(math_ds, n=200, seed=42)
    print(f"[STEP 3] Loaded HumanEval+={len(he_problems)}, MBPP+={len(mbpp_problems)}, MATH-500_sub={len(math_200)}")

    # 4. Evaluate primary M0 Base model; if >55% ceiling, also evaluate fallback Base model
    m0_runs: dict[str, Any] = {}
    primary_sum = evaluate_model_vllm(args.primary_model, he_problems, mbpp_problems, math_200, out_dir)
    m0_runs[args.primary_model] = primary_sum
    print("[STEP 4a] Primary M0:", json.dumps(primary_sum, indent=2))

    selected_model = args.primary_model
    if primary_sum["evalplus_plus_pass_at_1"] > 0.55 and args.fallback_model:
        print(
            f"[CEILING TRIGGER] {args.primary_model} EvalPlus+ Pass@1="
            f"{primary_sum['evalplus_plus_pass_at_1']:.2%} > 55%. Evaluating fallback {args.fallback_model}..."
        )
        fb_sum = evaluate_model_vllm(args.fallback_model, he_problems, mbpp_problems, math_200, out_dir)
        m0_runs[args.fallback_model] = fb_sum
        print("[STEP 4b] Fallback M0:", json.dumps(fb_sum, indent=2))
        if fb_sum["sweet_spot_gate_passed"]:
            selected_model = args.fallback_model

    # 5. Zero-leakage AST + 8-gram decontamination
    dedup_rep = run_kodcode_dedup(he_problems, mbpp_problems, math_ds, out_dir, max_train_scan=args.max_train_scan)
    print("[STEP 5] Dedup report:", json.dumps({k: v for k, v in dedup_rep.items() if k != "dropped_samples"}, indent=2))

    final_summary = {
        "status": "DAY1_COMPLETE",
        "preflight": pre,
        "sandbox_bench_256": sbx,
        "m0_runs": m0_runs,
        "recommended_base_model": selected_model,
        "dedup_summary": {k: v for k, v in dedup_rep.items() if k != "dropped_samples"},
    }
    (out_dir / "day1_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print("[DONE] Wrote day1_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
