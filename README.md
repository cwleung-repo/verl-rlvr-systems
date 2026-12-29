# verl-rlvr-systems

**RLVR Data Pipeline, Ray-Parallel Python Verifier, Length Bucketing & vLLM–Trainer Numerical Parity Diagnostics** (`Qwen2.5-1.5B` on `EvalPlus n=542` + `MATH-500 n=200` OOD Guard).

[![Stdlib Tests](https://img.shields.io/badge/stdlib_tests-28%2F28_PASS-brightgreen)](#quick-local-verification-zero-gpu)
[![Decontamination](https://img.shields.io/badge/AST%2B8--gram_Leaks-0_Post--Filter-brightgreen)](#measured-results-colab-pro-l4-24-gb-sm-89)
[![Ray Sandbox](https://img.shields.io/badge/Ray_Verifier-5.46x_Speedup_(100%25_Parity)-blue)](#measured-results-colab-pro-l4-24-gb-sm-89)
[![Parity Audit](https://img.shields.io/badge/vLLM_vs_PyTorch_IS_Drift-Max_22.8%25_(44.0%25_CG_vs_Eager)-orange)](#trainerrollout-numerical-parity-audit-vllm-0360-vs-pytorch-214)

---

## Measured Results (`Colab Pro L4 24 GB`, SM 8.9)

Every number below comes directly from saved raw JSON artifacts under [`runs/`](runs/) (`torch 2.14.0+cu130`, `vllm 0.36.0`, `verl 0.10.0`, `ray 2.61.0`, `evalplus 0.3.1`; total measured cloud spend: **`8.33 CU`** across all stages).

### 1. Trainer–Rollout Numerical Parity Audit (`vLLM 0.36.0` vs. `PyTorch 2.14`)

Audited token-level log-probabilities across **`64` real KodCode completions (`6,420` generated tokens)** on `m1_sft_checkpoint` (`Qwen2.5-1.5B`) in isolated GPU subprocesses ([`runs/day5a_parity/trainer_rollout_parity.json`](runs/day5a_parity/trainer_rollout_parity.json)):

| Engine Comparison | Median `\|Δ log p\|` | p95 `\|Δ log p\|` | p99 `\|Δ log p\|` | Max `\|Δ log p\|` | Max IS Drift `\|e^Δ - 1\|` | `% Tokens > 0.05` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **vLLM BF16 (CUDA Graph) vs. PyTorch BF16 Actor** | `1e-6` | `0.0204` | **`0.1075`** | **`0.2088`** | **`22.8%`** | `2.65%` |
| **vLLM BF16 (Eager) vs. PyTorch BF16 Actor** | `1e-6` | `0.0192` | `0.1010` | `0.3649` | `32.5%` | `2.59%` |
| **vLLM BF16 (CUDA Graph) vs. vLLM BF16 (Eager)** | `1e-6` | `0.0215` | `0.1028` | **`0.4083`** | **`44.0%`** | `2.99%` |
| **vLLM BF16 (CUDA Graph) vs. PyTorch FP32 Ref** | `2e-6` | `0.0188` | `0.0758` | `0.2228` | `25.0%` | `1.74%` |
| **PyTorch BF16 Actor vs. PyTorch FP32 Ref** | `2e-6` | `0.0225` | `0.0804` | `0.2932` | `25.4%` | `1.98%` |

**Key Engineering Findings:**
- **Heavy-tail IS drift hides behind median parity:** While median `|Δ log p|` is `1e-6` (mean `0.0041`), the top 1% tail reaches `p99 = 0.1075` and `max = 0.2088` (**`22.8%` importance-sampling ratio drift**, and **`44.0%`** between vLLM CUDA Graph decode vs. vLLM Eager prefill)—exceeding standard GRPO's `ε = 0.20` clip band.
- **Root-cause decomposition:** Even `PyTorch BF16` vs. `PyTorch FP32` already exhibits `p99 = 0.0804` / `25.4%` max IS drift, showing ~75% of tail divergence stems from BF16 mantissa rounding on high-entropy decision tokens rather than purely a serving-engine bug.
- **Upstream `vLLM 0.36.0` bug discovered:** Setting `TQDM_DISABLE=1` triggers `ZeroDivisionError` in `vllm/entrypoints/common/offline.py:649` (`total_in_toks / pbar.format_dict["elapsed"]` where `elapsed == 0`); bypassed cleanly via `llm.generate(..., use_tqdm=False)`.

### 2. Zero-Leakage Data Pipeline, Ray Sandbox & Length Bucketing

| Stage | Scope | Measured Result | Gate / Artifact |
| :--- | :--- | :--- | :--- |
| **M0 Ceiling Gate** | `EvalPlus+` (`n=542`) + `MATH-500` (`n=200`) | `Qwen2.5-Coder-1.5B` hit `60.70%` (`>55%` ceiling) → auto-selected **`Qwen2.5-1.5B`** at **`50.37%`** (`273/542`; `HumanEval+ 43.29%`, `MBPP+ 53.44%`) + **`30.50%`** `MATH-500` | `PASS` ([`day1_summary.json`](runs/day1/day1_summary.json)) |
| **AST + 8-Gram Decontamination** | `12,000` `KodCode-V1` vs. `1,042` eval items | Dropped **`2,151` (`17.93%`)** (`2,127` 8-gram + `24` AST structural hash clones); kept **`9,849`** clean tasks; **`0`** post-filter leaks | `PASS` ([`dedup_report.json`](runs/day1/dedup_report.json)) |
| **Warm-Ray Python Verifier** | `256` isolated tasks (`12` Ray workers) | `22.35s` sequential → **`4.10s`** parallel (**`5.46×` speedup**, **`-81.67%` latency**, `62.5 tasks/s`, **100% verdict parity**) | Missed `<3.0s` gate honestly ([`sandbox_bench_warm.json`](runs/day3_sft/sandbox_bench_warm.json)) |
| **Base 8× Difficulty Filtering** | `3,600 × 8 = 28,800` live rollouts | Measured **`48.42%` raw zero-std groups** (`1,631` `0/8` + `112` `8/8`); retained **`1,737` sweet-spot prompts (`1/8–6/8`)** | `PASS` ([`difficulty_filter_report.json`](runs/day3_sft/difficulty_filter_report.json)) |
| **Length-Bucketed Batching** | `1,737` RL prompts (`B=32`) | Cut within-batch straggler bubble **`50.80% → 17.02%`** (**`-66.50%` reduction**) | `PASS` ([`bucket_report.json`](runs/day3_sft/bucket_report.json)) |
| **M1 Self-RFT Diagnostic** | `2,000` samples (`98.5%` self-verified), BF16 (`13.37 GiB` peak) | `EvalPlus+` `50.37% → 50.55%` (`+0.18 pp`, Exact McNemar `p = 1.0`, `MATH-500` `-2.0 pp`): caught **on-policy echo effect** (`start_loss = 0.1828`) via pre-registered stop-loss gate | `STOP-LOSS` ([`day3_4_summary.json`](runs/day3_sft/day3_4_summary.json)) |

---

## Repository Layout

- `PREREGISTRATION.md` — Locked hypotheses, stop-loss gates, 4-arm ablation & profiling design.
- `src/verl_rlvr/` — Pure-Python stdlib core (zero GPU/torch imports on CPU):
  - `data/decontamination.py` — AST structural hashing + 8-gram decontamination against EvalPlus & MATH-500.
  - `data/difficulty_filter.py` — Base 8× sweet-spot filter (`1/8`–`6/8`) and length-bucketed batching.
  - `sandbox/code_verifier.py` & `ray_sandbox.py` — Anti-reward-hacking isolated Python verifier (`UUID` sentinel defeating `sys.exit(0)`, `setrlimit`, process-group kill, Ray parallel pool).
  - `sandbox/verl_reward_fn.py` — Drop-in `verl` `custom_reward_function` (`compute_score` + batch verifier).
  - `eval/stats.py` & `math_verifier.py` — Exact two-sided McNemar, paired bootstrap 95% CI, unbiased Pass@k, `\boxed{}` verifier.
  - `rl/objectives.py` & `parity_audit.py` — GRPO vs. DAPO objectives and Trainer–Rollout log-prob parity auditor.
  - `profiling/` — 5-segment RL step decomposition, MFU estimator, hardware preflight gate (`SM >= 8.0`), Hydra command composer.
- `configs/hardware/` & `configs/verl/` — Colab L4/G4/A100/H100 overlays and `Opt-0`..`Opt-4` / `M2` / `M3` configs.
- `scripts/colab/` & `notebooks/` — Reproducible Colab runners (Day 1 preflight/eval/dedup, Day 3–4 filter/SFT, Day 5a parity & `verl 0.10.0` probe).
- `runs/` — Raw measured JSON artifacts (`day1/`, `day3_sft/`, `day5a_parity/`).
- `tests/` — `28` pure-stdlib unit & regression tests (`~1.2s`, zero GPU).

## Quick Local Verification (Zero GPU)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/local/run_local_selftest.py
```
