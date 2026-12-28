# verl-rlvr-systems

Production-grade **Verifiable-Reward Reinforcement Learning (SFT -> GRPO -> DAPO)** and **5-Stage RL Systems Profiling (`Opt-0` -> `Opt-4`)** built on **Ray + verl + vLLM**, targeting `Qwen2.5-Coder-1.5B` (Base) / `Qwen2.5-1.5B` (Base) on **EvalPlus (`n=542`: MBPP+ 378 + HumanEval+ 164)** with an out-of-domain **MATH-500 (`n=200`)** forgetting guard.

## Repository Layout

- `PREREGISTRATION.md` — Locked hypotheses, 4-arm ablation (`M0`–`M3`), 5-stage profiling ladder (`Opt-0`–`Opt-4`), stop-loss gates, and pre-registered analysis plan.
- `src/verl_rlvr/` — Pure-Python stdlib core (zero GPU/torch imports on CPU):
  - `data/decontamination.py` — AST structural hashing + 8-gram decontamination against EvalPlus & MATH-500 (zero-leakage gate).
  - `data/difficulty_filter.py` — Base 8x sampling sweet-spot filter (`1/8`–`6/8` pass rate) and prompt length bucketing.
  - `data/dataset_schema.py` — `verl`-compatible prompt formatting and dataset manifests.
  - `sandbox/code_verifier.py` — Anti-reward-hacking isolated Python verifier (`UUID` sentinel defeating `sys.exit(0)`, `resource.setrlimit`, `start_new_session` + `killpg`, sanitized env, 5-way mutually exclusive Error Taxonomy).
  - `sandbox/ray_sandbox.py` — Sequential baseline (`Opt-0`) vs. Ray `@ray.remote` / multiprocessing parallel CPU sandbox (`Opt-1+`) with throughput benchmarking.
  - `sandbox/verl_reward_fn.py` — Drop-in `verl` `custom_reward_function` (`compute_score` + batch verifier).
  - `eval/stats.py` — Exact two-sided McNemar test, deterministic paired bootstrap 95% CI, exact unbiased Pass@k, Error Taxonomy summarizer.
  - `eval/math_verifier.py` — Pure-stdlib `\boxed{}` extractor & symbolic/numeric normalizer for OOD MATH-500 guard.
  - `rl/objectives.py` — Standard GRPO vs. DAPO (Clip-Higher `0.28`, token-level loss, online zero-std group filtering, Schulman k3 KL).
  - `rl/parity_audit.py` — Trainer–Rollout Numerical Parity auditor (`vLLM rollout_log_probs` vs. `FSDP old_log_probs`: mean/median/p99/max `|Δ log p|` and IS ratio drift).
  - `profiling/step_profiler.py` — 5-segment RL step decomposition (`gen`, `reward`, `log_prob`, `update_actor`, `sync_sleep`), MFU estimator, Raw vs. Effective Gradient tok/s, `Opt-0`..`Opt-4` ladder comparison.
  - `profiling/preflight.py` — 0-GB-download GPU hardware & package compatibility gate (enforces `SM >= 8.0`, hard-aborts on `T4 sm_75`).
- `configs/hardware/` — Colab Pro L4 (24 GB, SM 8.9, offload + sleep mode) and A100 (40/80 GB, SM 8.0, zero offload) overlays.
- `configs/verl/` — Hydra configs for `Opt-0`..`Opt-4`, `M2` Standard GRPO, and `M3` DAPO.
- `scripts/colab/` — Pinned wheel installer, multi-account Colab CLI launcher (`--colab-config`), Day 1–2 M0 preflight runner, Day 5–7 profiling ladder runner, and M1/M2/M3 training driver.
- `tests/` — Fast pure-stdlib unit tests (zero GPU, zero network).

## Quick Local Verification (Zero GPU)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/local/run_local_selftest.py
```

## Colab Execution Policy

- **Never run `verl + vLLM + FlashAttention-2` on T4 (`sm_75`).** `preflight.py` hard-aborts before downloading weights if compute capability `< 8.0`.
- Target account: `ha116911@gmail.com` via `--colab-config ~/.config/colab-cli/ha116911.json` (never overwrites other CLI tokens).
- Always run `colab usage` before and after every session and `colab stop -s <name>` immediately upon completion.
