"""Day 5a runner: Real Trainer-Rollout Logprob Numerical Parity Audit + verl 0.10.0 API Probe.

Runs 3 isolated GPU subprocesses so vLLM and PyTorch Actor never fight for L4 VRAM:
  1. vllm_cg     : vLLM BF16 (CUDA Graphs ON) generates N=64 KodCode completions + rollout log_probs
  2. vllm_eager  : vLLM BF16 (enforce_eager=True) teacher-forces exact same token_ids for prompt_logprobs
  3. torch_actor : PyTorch BF16 (SDPA) + FP32 reference compute exact Actor old_log_probs on same token_ids
  4. verl_probe  : Inspects installed verl Hydra config keys, recipe.dapo availability, flash_attn/SDPA
                   padding behavior, and tokenizer chat_template so Day 5b (Opt-0..Opt-4) runs cleanly.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "colab"))

from verl_rlvr.rl.parity_audit import audit_trainer_rollout_parity


def _extract_user_prompt(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, (list, tuple)):
        for msg in raw_prompt:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
        return "\n".join(str(m.get("content", "")) for m in raw_prompt if isinstance(m, dict))
    try:
        # pyarrow / numpy array of dicts
        items = list(raw_prompt)
        for msg in items:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content", ""))
    except Exception:
        pass
    return str(raw_prompt)


def _stage_vllm_cg(args: argparse.Namespace, out_dir: Path) -> None:
    import pandas as pd  # type: ignore[import-not-found]
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from run_day1_eval_and_dedup import format_code_prompt

    df = pd.read_parquet(args.train_parquet)
    rows = df.head(args.n_prompts).to_dict(orient="records")
    prompts = [format_code_prompt(_extract_user_prompt(r["prompt"])) for r in rows]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.75,
        max_model_len=2048,
        enforce_eager=False,
        trust_remote_code=False,
    )
    load_sec = round(time.perf_counter() - t0, 2)

    sp = SamplingParams(
        n=1,
        temperature=0.8,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
        seed=42,
        logprobs=1,
    )
    t_gen = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    gen_sec = round(time.perf_counter() - t_gen, 2)

    records: list[dict[str, Any]] = []
    total_toks = 0
    for idx, out in enumerate(outputs):
        p_ids = list(out.prompt_token_ids)
        seq = out.outputs[0]
        g_ids = list(seq.token_ids)
        lp_list = seq.logprobs or []
        chosen_lps: list[float] = []
        valid = True
        if len(lp_list) != len(g_ids) or not g_ids:
            valid = False
        else:
            for tid, lp_dict in zip(g_ids, lp_list):
                if lp_dict is None or tid not in lp_dict:
                    valid = False
                    break
                entry = lp_dict[tid]
                val = float(entry.logprob if hasattr(entry, "logprob") else entry)
                chosen_lps.append(val)
        if valid:
            total_toks += len(g_ids)
            records.append(
                {
                    "idx": idx,
                    "prompt_token_ids": p_ids,
                    "gen_token_ids": g_ids,
                    "vllm_cg_logprobs": chosen_lps,
                }
            )

    payload = {
        "model_path": args.model_path,
        "n_prompts_requested": len(prompts),
        "n_records_valid": len(records),
        "total_gen_tokens": total_toks,
        "load_sec": load_sec,
        "gen_sec": gen_sec,
        "records": records,
    }
    (out_dir / "parity_vllm_cg.json").write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"[PARITY 1/3 vLLM CUDA-Graph] valid={len(records)}/{len(prompts)} "
        f"tokens={total_toks} load={load_sec}s gen={gen_sec}s",
        flush=True,
    )


def _stage_vllm_eager(args: argparse.Namespace, out_dir: Path) -> None:
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]

    cg_data = json.loads((out_dir / "parity_vllm_cg.json").read_text(encoding="utf-8"))
    records = [r for r in cg_data["records"] if len(r["prompt_token_ids"]) + len(r["gen_token_ids"]) <= 2000]
    try:
        from vllm.inputs import TokensPrompt  # type: ignore[import-not-found]
        full_inputs = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"] + r["gen_token_ids"]) for r in records]
    except Exception:
        full_inputs = [{"prompt_token_ids": r["prompt_token_ids"] + r["gen_token_ids"]} for r in records]

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.75,
        max_model_len=2048,
        enforce_eager=True,
        trust_remote_code=False,
    )
    load_sec = round(time.perf_counter() - t0, 2)

    sp = SamplingParams(
        n=1,
        max_tokens=1,
        temperature=0.0,
        prompt_logprobs=1,
    )
    t_eval = time.perf_counter()
    outputs = llm.generate(full_inputs, sp, use_tqdm=False)
    eval_sec = round(time.perf_counter() - t_eval, 2)

    eager_lps_all: list[list[float]] = []
    for rec, out in zip(records, outputs):
        p_len = len(rec["prompt_token_ids"])
        g_ids = rec["gen_token_ids"]
        plps = out.prompt_logprobs or []
        seq_lps: list[float] = []
        for j, tid in enumerate(g_ids):
            pos = p_len + j
            lp_dict = plps[pos] if pos < len(plps) else None
            if lp_dict is None or tid not in lp_dict:
                seq_lps = []
                break
            entry = lp_dict[tid]
            seq_lps.append(float(entry.logprob if hasattr(entry, "logprob") else entry))
        eager_lps_all.append(seq_lps)

    (out_dir / "parity_vllm_eager.json").write_text(
        json.dumps({"load_sec": load_sec, "eval_sec": eval_sec, "vllm_eager_logprobs": eager_lps_all}),
        encoding="utf-8",
    )
    n_ok = sum(1 for x in eager_lps_all if x)
    print(f"[PARITY 2/3 vLLM Eager] valid={n_ok}/{len(records)} load={load_sec}s eval={eval_sec}s", flush=True)


def _compute_torch_logprobs(model_path: str, records: list[dict[str, Any]], dtype_name: str) -> tuple[list[list[float]], float, float]:
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if dtype_name == "bfloat16" else torch.float32
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        device_map="cuda",
        trust_remote_code=False,
    )
    model.eval()
    torch.cuda.reset_peak_memory_stats()

    all_lps: list[list[float]] = []
    with torch.inference_mode():
        for rec in records:
            p_ids = rec["prompt_token_ids"]
            g_ids = rec["gen_token_ids"]
            p_len = len(p_ids)
            full = torch.tensor([p_ids + g_ids], dtype=torch.long, device="cuda")
            logits = model(input_ids=full).logits[0, p_len - 1 : p_len - 1 + len(g_ids), :]
            # Compute log_softmax in float32 (matching verl's logprobs_from_logits)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            target = torch.tensor(g_ids, dtype=torch.long, device="cuda")
            chosen = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu().tolist()
            all_lps.append([float(x) for x in chosen])

    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    wall = round(time.perf_counter() - t0, 2)
    del model
    torch.cuda.empty_cache()
    return all_lps, wall, peak_gib


def _stage_torch_and_summarize(args: argparse.Namespace, out_dir: Path) -> None:
    cg_data = json.loads((out_dir / "parity_vllm_cg.json").read_text(encoding="utf-8"))
    eager_data = json.loads((out_dir / "parity_vllm_eager.json").read_text(encoding="utf-8"))
    records = [r for r in cg_data["records"] if len(r["prompt_token_ids"]) + len(r["gen_token_ids"]) <= 2000]
    eager_lps_all = eager_data["vllm_eager_logprobs"]

    bf16_lps_all, bf16_sec, bf16_vram = _compute_torch_logprobs(args.model_path, records, "bfloat16")
    fp32_lps_all, fp32_sec, fp32_vram = _compute_torch_logprobs(args.model_path, records, "float32")

    flat_cg: list[float] = []
    flat_eager: list[float] = []
    flat_bf16: list[float] = []
    flat_fp32: list[float] = []
    n_seq_used = 0
    for rec, eg, bf, fp in zip(records, eager_lps_all, bf16_lps_all, fp32_lps_all):
        cg = rec["vllm_cg_logprobs"]
        if len(cg) == len(eg) == len(bf) == len(fp) and len(cg) > 0:
            flat_cg.extend(cg)
            flat_eager.extend(eg)
            flat_bf16.extend(bf)
            flat_fp32.extend(fp)
            n_seq_used += 1

    comparisons = [
        audit_trainer_rollout_parity(flat_cg, flat_bf16, precision_label="vllm_bf16_cudagraph_vs_torch_bf16_actor"),
        audit_trainer_rollout_parity(flat_eager, flat_bf16, precision_label="vllm_bf16_eager_vs_torch_bf16_actor"),
        audit_trainer_rollout_parity(flat_cg, flat_eager, precision_label="vllm_bf16_cudagraph_vs_vllm_bf16_eager"),
        audit_trainer_rollout_parity(flat_cg, flat_fp32, precision_label="vllm_bf16_cudagraph_vs_torch_fp32_ref"),
        audit_trainer_rollout_parity(flat_bf16, flat_fp32, precision_label="torch_bf16_actor_vs_torch_fp32_ref"),
    ]
    report = {
        "status": "PARITY_AUDIT_COMPLETE",
        "model_path": args.model_path,
        "n_sequences": n_seq_used,
        "n_tokens_audited": len(flat_cg),
        "timings_sec": {
            "vllm_cg_load": cg_data["load_sec"],
            "vllm_cg_gen": cg_data["gen_sec"],
            "vllm_eager_load": eager_data["load_sec"],
            "vllm_eager_eval": eager_data["eval_sec"],
            "torch_bf16_eval": bf16_sec,
            "torch_fp32_eval": fp32_sec,
        },
        "peak_vram_gib": {"torch_bf16": bf16_vram, "torch_fp32": fp32_vram},
        "comparisons": comparisons,
    }
    (out_dir / "trainer_rollout_parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[PARITY 3/3 COMPLETE] Summary:", flush=True)
    for c in comparisons:
        print(
            f"  - {c['precision_label']}: n={c['n_tokens']} "
            f"median={c['median_abs_delta_logp']:.5f} p95={c['p95_abs_delta_logp']:.5f} "
            f"p99={c['p99_abs_delta_logp']:.5f} max={c['max_abs_delta_logp']:.5f} "
            f"p95_IS_drift={c['p95_is_ratio_drift']:.5f} status={c['parity_status']}",
            flush=True,
        )


def _stage_verl_probe(args: argparse.Namespace, out_dir: Path) -> None:
    """Inspect installed verl 0.10.0 Hydra config, modules, and tokenizer chat_template."""
    probe: dict[str, Any] = {}
    import verl  # type: ignore[import-not-found]
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    probe["verl_version"] = getattr(verl, "__version__", "unknown")
    verl_dir = Path(verl.__file__).resolve().parent
    probe["verl_dir"] = str(verl_dir)

    # Check entrypoints
    for mod in ("verl.trainer.main_ppo", "recipe.dapo.main_dapo", "verl.workers.rollout.vllm_rollout"):
        try:
            m = importlib.import_module(mod)
            probe[f"import_{mod}"] = f"OK:{getattr(m, '__file__', '')}"
        except Exception as exc:
            probe[f"import_{mod}"] = f"ERR:{type(exc).__name__}:{exc}"

    # Inspect ppo_trainer.yaml top-level + critical nested keys
    cfg_candidates = list(verl_dir.rglob("ppo_trainer.yaml"))
    probe["ppo_trainer_yaml_paths"] = [str(p) for p in cfg_candidates[:5]]
    if cfg_candidates:
        try:
            import yaml  # type: ignore[import-not-found]
            cfg = yaml.safe_load(cfg_candidates[0].read_text(encoding="utf-8")) or {}
            probe["ppo_top_keys"] = sorted(cfg.keys())
            rollout_cfg = (cfg.get("actor_rollout_ref") or {}).get("rollout") or {}
            actor_cfg = (cfg.get("actor_rollout_ref") or {}).get("actor") or {}
            model_cfg = (cfg.get("actor_rollout_ref") or {}).get("model") or {}
            algo_cfg = cfg.get("algorithm") or {}
            data_cfg = cfg.get("data") or {}
            trainer_cfg = cfg.get("trainer") or {}
            probe["rollout_keys"] = sorted(rollout_cfg.keys())
            probe["actor_keys"] = sorted(actor_cfg.keys())
            probe["model_keys"] = sorted(model_cfg.keys())
            probe["algorithm_keys"] = sorted(algo_cfg.keys())
            probe["data_keys"] = sorted(data_cfg.keys())
            probe["trainer_keys"] = sorted(trainer_cfg.keys())
            probe["reward_related_top_keys"] = {
                k: sorted(cfg[k].keys()) if isinstance(cfg[k], dict) else cfg[k]
                for k in cfg
                if "reward" in k.lower()
            }
            # Check default rollout defaults yaml if composed via hydra defaults
            probe["ppo_defaults"] = cfg.get("defaults", [])
        except Exception as exc:
            probe["yaml_parse_err"] = repr(exc)

    # Also locate rollout / actor sub-configs if Hydra modularized them in verl 0.10.0
    sub_cfgs = sorted(str(p.relative_to(verl_dir)) for p in verl_dir.rglob("*.yaml"))
    probe["verl_yaml_files"] = sub_cfgs[:40]

    # Check flash_attn vs SDPA / remove_padding support in verl
    try:
        from verl.utils.model import check_exclude_modules  # noqa: F401
    except Exception:
        pass
    rmpad_hits: list[str] = []
    for pyf in verl_dir.rglob("*.py"):
        try:
            txt = pyf.read_text(encoding="utf-8", errors="ignore")
            if "use_remove_padding" in txt and ("flash_attn" in txt or "is_flash_attn" in txt):
                rmpad_hits.append(str(pyf.relative_to(verl_dir)))
        except Exception:
            pass
    probe["use_remove_padding_files"] = sorted(rmpad_hits)[:15]

    # Check tokenizer chat_template
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    probe["tokenizer_has_chat_template"] = bool(getattr(tok, "chat_template", None))
    probe["tokenizer_eos_token"] = tok.eos_token
    probe["tokenizer_pad_token"] = tok.pad_token

    # Inspect key verl 0.10.0 hydra YAML files + monkey_patch/rmpad support
    for rel in (
        "trainer/config/ppo_trainer.yaml",
        "trainer/config/actor/actor.yaml",
        "trainer/config/rollout/rollout.yaml",
        "trainer/config/reward/reward.yaml",
        "trainer/config/reward_model/reward_model.yaml",
        "workers/config/rollout.py",
        "workers/config/actor.py",
        "models/transformers/monkey_patch.py",
    ):
        fp = verl_dir / rel
        if fp.is_file():
            probe[f"snippet_{rel}"] = fp.read_text(encoding="utf-8")[:2000]

    # Also test Hydra compose of ppo_trainer defaults without launching Ray
    try:
        from hydra import compose, initialize_config_dir  # type: ignore[import-not-found]
        from omegaconf import OmegaConf  # type: ignore[import-not-found]
        cfg_dir = str((verl_dir / "trainer" / "config").resolve())
        with initialize_config_dir(config_dir=cfg_dir, version_base=None):
            hcfg = compose(config_name="ppo_trainer")
        hc = OmegaConf.to_container(hcfg, resolve=False)
        if isinstance(hc, dict):
            probe["composed_top_keys"] = sorted(hc.keys())
            arr = hc.get("actor_rollout_ref") or {}
            probe["composed_rollout_keys"] = sorted((arr.get("rollout") or {}).keys())
            probe["composed_actor_keys"] = sorted((arr.get("actor") or {}).keys())
            probe["composed_model_keys"] = sorted((arr.get("model") or {}).keys())
            probe["composed_ref_keys"] = sorted((arr.get("ref") or {}).keys())
            probe["composed_algo_keys"] = sorted((hc.get("algorithm") or {}).keys())
            probe["composed_reward_keys"] = {
                k: sorted(hc[k].keys()) if isinstance(hc[k], dict) else hc[k]
                for k in hc
                if "reward" in k.lower()
            }
    except Exception as exc:
        probe["hydra_compose_err"] = repr(exc)

    (out_dir / "verl_probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    compact = {
        "verl_version": probe.get("verl_version"),
        "import_main_ppo": probe.get("import_verl.trainer.main_ppo"),
        "import_dapo": probe.get("import_recipe.dapo.main_dapo"),
        "ppo_top_keys": probe.get("ppo_top_keys"),
        "ppo_defaults": probe.get("ppo_defaults"),
        "reward_related_top_keys": probe.get("reward_related_top_keys"),
        "tokenizer_has_chat_template": probe.get("tokenizer_has_chat_template"),
        "n_verl_yamls": len(probe.get("verl_yaml_files", [])),
        "verl_yaml_sample": probe.get("verl_yaml_files", [])[:20],
    }
    print("[VERL 0.10 PROBE]", json.dumps(compact, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Day 5a: Trainer-Rollout Parity Audit + verl 0.10.0 API Probe.")
    ap.add_argument("--stage", choices=["all", "vllm_cg", "vllm_eager", "torch_summarize", "verl_probe"], default="all")
    ap.add_argument("--model-path", default="/content/drive/MyDrive/verl_rlvr_work/day3_sft/m1_sft_checkpoint")
    ap.add_argument("--train-parquet", default="/content/drive/MyDrive/verl_rlvr_work/day3_sft/train_rl_2500.parquet")
    ap.add_argument("--work-dir", default="/content/drive/MyDrive/verl_rlvr_work/profiling")
    ap.add_argument("--n-prompts", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "all":
        env = dict(os.environ)
        env.pop("TQDM_DISABLE", None)
        env["VLLM_LOGGING_LEVEL"] = "WARNING"
        for sub in ("verl_probe", "vllm_cg", "vllm_eager", "torch_summarize"):
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--stage",
                sub,
                "--model-path",
                args.model_path,
                "--train-parquet",
                args.train_parquet,
                "--work-dir",
                str(out_dir),
                "--n-prompts",
                str(args.n_prompts),
                "--max-new-tokens",
                str(args.max_new_tokens),
            ]
            print(f"\n=== STAGE: {sub} ===", flush=True)
            res = subprocess.run(cmd, env=env)
            if res.returncode != 0:
                if sub == "verl_probe":
                    print(f"[WARN] verl_probe exited {res.returncode}; continuing parity audit.", flush=True)
                    continue
                return res.returncode
        return 0

    if args.stage == "verl_probe":
        _stage_verl_probe(args, out_dir)
    elif args.stage == "vllm_cg":
        _stage_vllm_cg(args, out_dir)
    elif args.stage == "vllm_eager":
        _stage_vllm_eager(args, out_dir)
    elif args.stage == "torch_summarize":
        _stage_torch_and_summarize(args, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
