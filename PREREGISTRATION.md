# Pre-Registration: Verifiable-Reward RL (GRPO -> DAPO) & Ray + verl + vLLM Systems Profiling

- **Status:** Pre-registered (no GPU compute run yet — Day 1–2 scaffold stage)
- **Target Compute Account:** Google Colab Pro (`ha116911@gmail.com`, with 200-credit reserve; L4 24 GB SM 8.9 + A100 40/80 GB SM 8.0; **T4 SM 7.5 strictly forbidden**)
- **Primary Seed:** `seed = 42` (single-seed screen per standing rule; no seed shopping)

---

## 1. Hypotheses

1. **H1 (Capability — Statistical Power on `n=542`):** On a base model whose EvalPlus (`MBPP+ n=378` + `HumanEval+ n=164`, total `n=542`) Pass@1 lies in the learnable sweet spot (`25%–55%`), zero-leakage SFT (`M1`) followed by verifiable-reward RL (`M2` GRPO, `M3` DAPO) improves paired EvalPlus Pass@1 by at least `+5.0 pp` over `M1` with two-sided Exact McNemar `p < 0.01`, while preserving OOD `MATH-500 (n=200)` accuracy within `-2.0 pp`.
2. **H2 (RL Optimization Stability — DAPO vs. GRPO):** Under matched GPU compute budget and KL control (`KL <= 0.15`), `M3` (DAPO: Clip-Higher `eps_high=0.28`, `token-mean` loss, online zero-std group filtering) maintains higher policy entropy, lower zero-std wasted group fraction, and equal-or-higher EvalPlus Pass@1 than `M2` (Standard GRPO) without response-length explosion (`< 1.5x` length growth without accuracy gain).
3. **H3 (Systems Profiling Ladder `Opt-0 -> Opt-4`):** On fixed 5 RL steps on a zero-offload A100 (`SM 8.0`), progressing from `Opt-0` (baseline) through `Opt-1` (Ray async CPU sandbox), `Opt-2` (`use_remove_padding` + `use_dynamic_bsz`), `Opt-3` (vLLM Sleep Mode + CUDA Graphs + `gpu_memory_utilization=0.65`), to `Opt-4` (prompt length bucketing + online zero-std filtering) cuts end-to-end step wall-time by `2.0x–3.5x`, keeps `sync_sleep < 5%` of step time, and multiplies **Effective Gradient tok/s** strictly faster than Raw tok/s.
4. **H4 (Trainer–Rollout Numerical Parity):** Auditing `vLLM rollout_log_probs` against `FSDP old_log_probs` reveals quantifiable token-level log-prob divergence (`median / p99 / max |Δ log p|`), establishing whether BF16 + CUDA Graphs remains within safe Importance Sampling ratio bounds (`|exp(Δ) - 1| < 0.05` at p95).

---

## 2. Experimental Arms (Pre-Registered)

| Arm ID | Parent | Single Change vs. Parent | Axis | Primary Metric | Pre-Registered Gate / Target |
|---|---|---|---|---|---|
| `M0` | None | Few-shot Base baseline (`Qwen2.5-Coder-1.5B` Base; fallback `Qwen2.5-1.5B` Base if `>55%`) | `evaluation` | EvalPlus Pass@1 (`n=542`), MATH-500 (`n=200`) | `25% <= Pass@1 <= 55%` (else switch base/benchmark before SFT) |
| `M1` | `M0` | Assistant-only masked SFT on 2,000 decontaminated verified traces (2 epochs) | `mechanism` | EvalPlus Pass@1, Syntax/Format Error % | `>= +3.0 pp` over `M0` & syntax/format error drops |
| `M2` | `M1` | `verl` Standard GRPO (`G=8`, `clip=0.2`, `seq-mean-token-mean`, `beta_KL=0.04`) | `objective` | EvalPlus Pass@1, Pass@8, KL, Entropy, Zero-Std % | Paired McNemar `p < 0.05` vs `M1`, `KL <= 0.15` |
| `M3` | `M2` | `verl` DAPO (`clip_ratio_high=0.28`, `loss_agg_mode=token-mean`, `filter_groups=true`) | `objective` | EvalPlus Pass@1, Effective Grad tok/s, Entropy | Paired McNemar `p < 0.01` vs `M1`, lower Zero-Std % & slower entropy decay than `M2` |
| `Opt-0..4` | `Opt-(k-1)` | 5-stage systems ladder on identical 5 RL steps (zero-offload A100) | `architecture` | Step wall-time (5 segments), MFU %, Peak VRAM, Eff. Grad tok/s | `Opt-4` >= `2.0x` wall-time speedup vs `Opt-0`, `sync_sleep < 5%`, 0 OOM |

---

## 3. Pre-Registered Stop-Loss Gates

| Stage | Hard Gate | Action If Gate Fails |
|---|---|---|
| Day 1 Hardware Preflight | `compute_capability >= 8.0`, `VRAM >= 22 GiB`, `flash_attn` & `vllm >= 0.8.2` smoke PASS | Abort immediately before downloading weights (0 CU wasted). |
| Day 1 Decontamination | `0` exact/AST/8-gram leaks between train pool and EvalPlus(542) / MATH-500(200) | Fix normalizer / drop colliding items; never train with leaks. |
| Day 1–2 M0 Base Ceiling | `25% <= M0 EvalPlus Pass@1 <= 55%` | If `> 55%`, immediately switch starting model to `Qwen2.5-1.5B` (general Base) or eval to `BigCodeBench-Instruct (n=300)` before spending SFT/RL CU. |
| Day 1–2 Ray Sandbox | 256 Python candidate verifications complete in `< 3.0s` wall-time on Colab CPU pool | Tune worker pool concurrency / `ulimit` before running Opt-1. |
| Day 5–7 Profiling Probe | `Opt-0..4` completes 5 steps each with 0 OOM and `Opt-4 >= 2.0x` speedup | Debug bottleneck from 5-segment timing breakdown before full RL run. |
| Day 8–12 RL Stability | `KL <= 0.15`, no NaN/Inf gradients, no >2x length drift without reward gain | Halt run early (checkpoint persisted to Drive); adjust `beta_KL` or `lr` and log deviation. |

---

## 4. Pre-Registered Analysis Plan Table

| Check / Script | Output File | Question Answered | Result If Change Helped | Result If Change Did Not Help |
|---|---|---|---|---|
| `decontamination.py` | `runs/day1/dedup_report.json` | Is the training pool free of AST & 8-gram overlap with EvalPlus & MATH-500? | `leak_count == 0` after filtering; dropped IDs logged. | `leak_count > 0` blocks pipeline launch. |
| `ray_sandbox.py --bench` | `runs/day1/sandbox_bench.json` | Does Ray CPU worker pool cut verifier wall-time vs sequential (`Opt-0 -> Opt-1`)? | Reward stage drops `>= 70%` and 256 tasks finish `< 3.0s`. | Speedup `< 2x` or worker timeout/OOM -> fix pool sizing. |
| `step_profiler.py` | `runs/profiling/opt_ladder.json` | How much does each `Opt-0..Opt-4` switch cut the 5 RL step segments (`gen`, `reward`, `log_prob`, `update_actor`, `sync_sleep`)? | Monotonic step wall-time reduction reaching `>= 2.0x`, `sync_sleep < 5%`, higher MFU & Effective Grad tok/s. | Any stage regresses wall-time or spikes `sync_sleep >= 10%` -> reject that flag and report trade-off honestly. |
| `parity_audit.py` | `runs/profiling/parity_audit.json` | Do vLLM rollout logprobs match FSDP actor `old_log_probs` tightly enough for stable IS ratios? | Median `|Δ log p| < 0.01`, p99 `< 0.05`, IS ratio drift `< 5%`. | Large tail `|Δ log p| >= 0.1` -> document numerical mismatch and enable off-policy IS clipping / fp32 logits check. |
| `eval/stats.py` | `runs/eval/paired_stats.json` | Are `M0 -> M1 -> M2 -> M3` gains statistically significant on EvalPlus (`n=542`) without hurting MATH-500 (`n=200`)? | `M3` vs `M1` delta `>= +5.0 pp`, Exact McNemar `p < 0.01`, 95% CI strictly `> 0`, MATH-500 delta `>= -2.0 pp`. | `p >= 0.05` or CI crosses `0` or MATH-500 drops `> 2.0 pp` -> report null/regression honestly; do NOT shop seeds. |
| `eval/stats.py` (Taxonomy) | `runs/eval/error_taxonomy.json` | Which mutually exclusive failure modes (`format`, `syntax`, `runtime/timeout`, `assertion`) does each stage eliminate? | `M1` crushes `format`+`syntax` errors; `M2/M3` shifts `assertion` failures to `passed`. | Failure mode distribution unchanged or `timeout` spikes -> flag reward hacking / truncation bug. |

---

## 5. Compute Budget Ledger (Estimates — Not Yet Measured)

All runtime numbers below are **pre-probe estimates** and will be replaced by **measured** values after Day 1–2 and Day 5–7 probes (`colab usage` logged before and after every session):

| Phase | Target GPU | Estimated Wall-Clock | Estimated CU (Colab Pro) | Status |
|---|---|---|---|---|
| Day 1–2: Preflight + M0 Eval + Dedup | L4 (24 GB, ~1.9 CU/hr est.) | ~2.0 h | ~3.8 CU (est.) | Not yet run |
| Day 3–4: 8x Difficulty Filter + M1 SFT | L4 (24 GB) | ~5.0 h | ~9.5 CU (est.) | Not yet run |
| Day 5–7: 5-Stage Profiling (`Opt-0..4`) + Parity | A100 (40/80 GB, ~9.0 CU/hr est.) | ~2.0 h | ~18.0 CU (est.) | Not yet run |
| Day 8–10: M2 Standard GRPO (150–200 steps) | L4 (24 GB) or A100 | ~8.0 h L4 / ~3.5 h A100 | ~15.2 CU (L4 est.) | Not yet run |
| Day 11–12: M3 DAPO (matched budget) | L4 (24 GB) or A100 | ~7.0 h L4 / ~3.0 h A100 | ~13.3 CU (L4 est.) | Not yet run |
| **Total Projected** | L4 + A100 | ~24 h | **~59.8 CU (est.)** | Within `ha116911@gmail.com` + 200-credit reserve |

*Note: Exact per-GPU CU/hr rates on `ha116911@gmail.com` will be measured via `colab usage` on the first 10-minute preflight probe.*
