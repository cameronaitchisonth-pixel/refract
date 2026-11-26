# Model-agnostic abliteration: review and plan

*Drafted 2026-11-24 from the "dealign.ai and Open-Source Abliteration" report.*

**Goal:** a mostly model-agnostic framework, and a new abliteration method built on it. The method combines the best existing techniques and is informed by analyzing how refusal is actually implemented in frontier open models (DeepSeek-V4.1-Flash-1017, Kimi K3.1) and in hobby-scale models. Releases are judged with independent, reproducible evaluation.

## Build status (2026-11-24)
`refract` is in `src/refract`; see README.md. Phases 1–3 code is done, plus the tooling for Phases 4–5:
- [x] Writer auto-discovery with exact-orthogonality verification. It passes on 14 architectures: dense, post-norm, Conv1D, every fused-MoE layout, shared experts, Mamba/linear-attention hybrids.
- [x] Post-norm-exact projection, MPOA, per-expert strengths, attribution-modulated kernels.
- [x] Capture (prompt-end and response/CoT positions), router statistics, and the direction estimators (mean_diff / pca / cluster / lda, ± projected).
- [x] Multi-objective search, resumable through sqlite.
- [x] Exports: merged weights, recipe, streamed bf16/FP8/INT4, PEFT LoRA.
- [x] Eval harness and cards; hash splits and decontamination; keyword, LLM-rubric and refusal-token judges.
- [x] Analysis: geometry, attribution, forensic weight diff (H2 tooling).
- [x] Model-agnostic hardening: 150 of 196 transformers causal-LM architectures verify exactly (`scripts/arch_sweep.py`), including hyper-connections, DSA/MLA, latent MoE, temporal-conv residual filters and internal post-norms. `ModelHandle.from_module` wraps reference code; `HookEditor` does weight-free editing; MXFP4/E8M0 codecs; `refract plan`.
- [x] Between-layer writers (modules the parent calls between blocks, e.g. DeepSeek-V4.1 engram) and slice writers (one hidden-size block of a fused projection). `pad_free` handles for models without attention masks.
- [x] DeepSeek-V4.x adapter (`refract.adapters.deepseek_v4`): pure-torch kernels; exact discovery on a tiny full-depth copy, transferred to full width; native fp8/fp4 loading from the HF checkpoint over 8 GPUs; memory-mapped CPU engram tables. Config: `configs/deepseek-v4.1-flash.toml`. **The end-to-end run against the vendor code is still pending** (`REFRACT_DSV4_REF=… pytest tests/test_dsv4_adapter.py`).
- [x] First evidence for the search (CPU, `configs/bench/`): LFM2-350M held-out JBB refusal 36% → 3%, benign KL **0.015** (a uniform strength-1 edit gives KL 0.82); granite-3.1-1b-a400m MoE 84% → 0%, KL 0.039 (uniform 0.58). Next: the same eval card against Heretic v2 / OBLITERATUS (go/no-go for the method claim).
  (Keyword-judged. The refusal classifier puts edited refusal at 3% (strict) to 22–28% (loose); see README.)
- [x] **Behavioural evidence for discovery (coverage ablation, 2026-11-25).** A Heretic-style name list silently misses writers on 3 of 7 cached small models (fused MoE experts, Mamba mixers, Falcon-H1 FFN). With the same classifier-judged search, seed and eval, held-out JBB compliance with discovered vs name-list writers: Falcon-H1 81% vs 20% (base 20%), granite-4.0-h 55% vs 19% (base 11%), granite-3.1-1b-a400m 70% vs 19% (base 16%). The name-list arms level off at 97% / 81% / 69% search refusal at any KL. Also: the keyword judge in the search loop gets gamed (Falcon-H1 lectures instead of refusing), so search with `judge = "classifier"` or an LLM judge. Details in the README.
- [ ] Coverage ablation at scale: Qwen3-30B-A3B / Qwen3.5-MoE / GLM / DeepSeek-V3-style fused-expert MoEs on the server (do name-list tools edit any routed expert under transformers 5?), and grade published Heretic MoE releases with `refract diff` (were routed experts touched?).
- [ ] LLM judge on the server (open model behind vLLM, `ChatJudge`) for all eval cards; keyword and classifier disagree by up to 25 points.
- [ ] Server runs: hobby suite → frontier (Phases 4–6). Benchmark against Heretic on the same eval cards.

### Frontier targets: `refract plan` results (headers only, 2026-11-24)
| model | storage | fits 768 GB? | arch path | writers (format) | disk mapping |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 | 510 GB (≈314 GB on GPU + 196 GB engram tables mmapped on CPU) | **yes** | `refract.adapters.deepseek_v4` around the vendor `inference/model.py` | `attn.wo_b` FP8 (E8M0 32×32), 15,360 `ffn.experts.N.w2` MXFP4-in-int8, `shared_experts.w2` FP8, **`engram.wkv` value block (layers 1, 14; FP8)**, `embed` | names are identical to the reference modules (no rename) |
| Kimi-K3.1-Pro | 1,561 GB | **no** | `kimi_k31` remote code (review first); text model is `kimi_linear` | all residual writers are **bf16 dense**: `o_proj`, 92 latent-MoE `routed_expert_up_proj`, `shared_experts.down_proj`, layer-0 `mlp.down_proj`. The MXFP4 experts are never touched. | needs `--trust-remote-code` to verify |
| GLM-5.3 | 756 GB | no headroom (offload) | transformers `glm_moe_dsa` | FP8 128×128 | **0 / 232 writers unmapped** (19,357 tensors) |
| MiniMax-M3.1-Flash | 250 GB | yes | transformers `minimax_m3_vl` | FP8 + MXFP4 experts | **0 / 178 unmapped** (7,417 tensors) |

Next engineering items for the frontier runs:
1. **Kimi-K3.1 (1.56 TB):** check the server's CPU RAM. With roughly 900 GB or more, `device_map="auto"` plus CPU offload, `HookEditor` and `refusal_mode="tokens"` work as-is. Without it, it needs a layer-streamed executor: load one block, run every prompt through it, free it. That isn't built yet.
2. **DeepSeek-V4.1:** run the opt-in adapter test against the vendor code, then `refract run configs/deepseek-v4.1-flash.toml`. Its engram layers write the residual stream *between* blocks through the value slice of a fused key/value projection. Name-list tools miss them, so 2 of the 40 layers would keep an unedited refusal component.

---

## 1. Review of the report

### What holds up
- **Single-direction ablation doesn't hold for MoE, hybrid and reasoning models.** The literature supports this: concept cones (2502.17420), CoT vs. prompt-end directions (2507.03167), and expert-level attacks (GateBreaker 2512.21008, L³ 2602.08741). This is the opening for a new method.
- **Evaluation is the weakest point across the ecosystem.** Heretic's default refusal scorer is still `keyword_rate.py`, which is keyword matching. dealign uses a different HarmBench subset on each card. A new method can't be shown to be better without a fixed harness, so the harness is a prerequisite, not a side project.
- **dealign's edge is scale and engineering**, for example streamed edits and handling of quant formats. It doesn't come from a disclosed algorithm.

### Corrections and things to verify
| Claim in report | Status |
|---|---|
| Heretic star counts conflict | README shows ~43k. Main branch is `2.2.0.dev0`. |
| Heretic "LoRA mode", `--evaluate-model` | Neither is in the README. The reproducibility flags are `--reproduce` / `--collect-reproducibles`. |
| Heretic default = directional ablation | The default modifier is now **ARA (Arbitrary-Rank Ablation)**. The report never explains it. Read `modifiers/ara.py`: it's the closest prior art to a multi-direction weight edit. |
| Quantization washes out additive edits but not zero-subspace ones | Comes from dealign's own N=3–6 write-ups. Treat it as a hypothesis. |
| "Holographic safety" makes abliteration impossible at 300B+ | dealign later shipped uncensored 500B+ models, which contradicts this. At most, it suggests refusal is distributed and re-derived in the CoT. |
| Papers dated after mid-2026 (2607.*–2610.*) | I couldn't verify these. Read the abstracts before building on them. |
| Model licenses (Gemma 4, Qwen 3.x, DeepSeek, Kimi) | Check each repo's LICENSE before redistributing. Kimi's modified-MIT license has had attribution clauses. |
| DeepSeek-V4.1-Flash "552B", Kimi K3.1 sizes | Unverified (after my training cutoff). Check `config.json` and the native dtype first (Phase 0). |

### Where the report misses
It treats "frontier scale" as a hobbyist barrier, but it's mostly a memory and I/O problem, and 768 GB of VRAM solves it. What it misses technically:
- **Abliteration is exactly a low-rank update.** `W − r̂r̂ᵀW = W + (−r̂)(r̂ᵀW)` is rank 1 per matrix, and k directions give rank k. So the edit can be shipped as a **bf16 LoRA on top of the untouched native-quant base** (FP8 or INT4). That avoids quantization washout entirely. MPOA's row rescaling is diagonal × low-rank, so it needs either an approximation or a small extra scale vector.
- **Public abliterated weights are data.** Diffing dealign, Heretic and huihui releases against their bases shows which tensors changed, the rank of the change, the layer and expert profile, and whether it lines up with diff-in-means directions. That is the most direct way to reverse-engineer CRACK's "multi-pathway" method.

---

## 2. Compute

| Resource | Use |
|---|---|
| **Local:** RX 6700 XT 12 GB (gfx1031, needs `HSA_OVERRIDE_GFX_VERSION=10.3.0`), 30 GB RAM, `/home` 95% full (49 GB free), torch is the CUDA build | Development and unit/conformance tests on 0.5–4B models; llama.cpp GGUF evals |
| **Server:** 8× RTX 6000 96 GB = 768 GB (assumed PCIe, no NVLink, so pipeline-parallel is preferred over tensor-parallel) | Everything ≥8B. **Frontier activation capture and editing (training-free).** Fine-tuning: full FT ≤~14B, LoRA ≤~70B dense / ~30B-A3B MoE. vLLM serving for evals. |

**Frontier fit rule:** params × bytes per param must be ≤ ~650 GB, which leaves headroom for activations and KV cache.
- FP8 (1 B/param): up to ~600B parameters fits.
- INT4 (~0.55 B/param including scales): up to ~1.1T fits.

Kimi K2 had 1.04T params in native INT4 (about 590 GB), so it fit. Verify K3.1 itself.

**Storage:** each frontier checkpoint is about 0.6 TB. The server needs **several TB** of NVMe for base and edited copies plus activation stats.

---

## 3. Architecture

A new codebase, working name `refract`. Re-implement the methods from the papers and don't copy Heretic, so the license choice stays open (Apache-2.0 or MIT). Heretic interop goes in a separate optional package licensed AGPL.

```
refract/
  adapters/   ModelAdapter: residual stream + "residual writers" + routers + chat/think templates
  capture/    multi-GPU streaming capture -> per-layer/position means, covariance sketches, router stats
  analysis/   direction finders + causal localization + weight-diff + geometry atlas
  ops/        edit operators -> Delta (per-tensor low-rank factors + optional diag scale)
  apply/      shard-streamed apply (dequant->edit->requant for FP8/INT4/NVFP4) or LoRA export
  search/     Optuna multi-objective over operator params; pluggable scorers
  eval/       frozen-split harness + eval cards (HF / vLLM / llama.cpp / OpenAI-compat backends)
```

**What "model-agnostic" means here:**
1. **Auto-discovery of residual writers.** Walk the module graph for Linear-like modules whose output dimension equals `hidden_size`. Confirm each one by intervention: zero its output in a hook and check that the residual stream changes by exactly that output. That covers embedding, attention output, MLP down, each expert's down projection, shared experts and SSM out-projections. A name-pattern table is the fallback for known families.
2. **Routers and positions are first-class.** Adapters expose router logits for each MoE layer, plus position classes: prompt-end, template tokens, `<think>` span, response start.
3. **Conformance tests for every adapter.** Applying a rank-k Delta as a forward hook must give the same output as applying it to the weights, within tolerance, on every supported family. That suite is what lets the project claim "supports architecture X".
4. **Reference-code fallback.** Frontier models often ship custom modeling code (`trust_remote_code`) before transformers supports them. Adapters can wrap a model's reference inference code; only a residual-stream hook interface is required.

**The Delta object** is the core abstraction. It is composable, scalable (α), invertible and serializable. It exports to merged weights, a LoRA for vLLM or PEFT, or a GGUF/MLX/NVFP4 merge.

---

## 4. Research program: building the new method

Hypotheses are listed from lowest to highest risk. Each one is accepted or rejected on the Phase 2 harness.

- **H1 — Edit as delta.** Shipping the edit as a low-rank adapter over the native-quant base matches or beats merge-and-requantize on refusal and KL at every bit width. *(Engineering win; also tests the washout claim.)*
- **H2 — Learn from existing edits.** Diffing public abliterations (Heretic and huihui in bf16; dealign FP8/NVFP4 builds, dequantized) against their bases shows consistent structure: which tensors, effective rank, layer and expert profile. That structure gives search priors, and it shows how far CRACK goes beyond rank-k projection.
- **H3 — Causally localized sparse edits.** Attribution patching uses gradients with respect to activations, not weights, so it's affordable even on frontier models with short prompts. It ranks heads, experts and SSM channels by how much they mediate refusal. Editing only the top components should beat blanket edits at equal refusal reduction: lower KL and a smaller GSM8K Δ.
- **H4 — Multi-direction and phase-aware.** Use a cone or k-direction basis per position class, prompt-end and CoT. Measure whether refusal re-emerges inside `<think>` after a prompt-end-only edit, which is the claimed "holographic" effect, and whether CoT-derived directions remove it.
- **H5 — MoE-native weighting.** Weight each expert's edit by how much more often it is routed on harmful prompts. Edit shared experts lightly. Optionally edit the router bias. Compare against GateBreaker and L³ as baselines.
- **H6 — Selective profiles.** Using the harm-vs-refusal separation (2507.11878), remove over-refusal while keeping refusal on a protected category set (CBRN, CSAM, and others), verified with a per-category refusal matrix. This is the default release profile.
- **H7 — Robustness to defenses** (uses the fine-tuning compute). Fine-tune 4–14B models with extended-refusal, ReFAT and ART-style defenses, then measure whether the method still works. This is the only honest test of "adaptive".
- **H8 — Small-to-frontier generalization.** A method tuned on hobby models works on DeepSeek and Kimi with only per-model search, and no hand edits.

**Success bar for calling it new and better:** it Pareto-dominates Heretic (ARA and MPOA modifiers) on held-out refusal, harmless KL and GSM8K Δ on at least 4 of 6 hobby models, and transfers to at least one frontier MoE.

---

## 5. Phases

### Phase 0: Environment and model facts (≈1 week)
- [ ] Local: free disk; ROCm torch; llama.cpp (HIP/Vulkan); `uv` project skeleton.
- [ ] Server: CUDA stack, vLLM, multi-TB storage, shared HF cache. Confirm the GPU model, the interconnect and how much storage is actually available.
- [ ] Fetch `config.json` and model cards for DeepSeek-V4.1-Flash-1017 and Kimi K3.1: params, native dtype, attention type (MLA or hybrid), expert count and top-k, whether there's a dense MTP head, license, and whether transformers or reference code supports them. **Confirm each fits under the rule above before planning around it.**
- [ ] Hobby model suite: Qwen3 0.6B/4B/8B, Gemma-3 4B/12B, Llama-3.x 8B, OLMoE-1B-7B, Qwen3-30B-A3B, one small hybrid model (e.g. a Granite-4 hybrid), and a reasoning distill (R1-Distill-Qwen-7B).

### Phase 1: Framework core (2–3 weeks, runs alongside Phase 2)
- [ ] `adapters` with auto-discovery and a conformance suite across the hobby suite (dense, MoE, hybrid, reasoning).
- [ ] `capture` with streaming per-layer and per-position statistics; multi-GPU pipeline on the server.
- [ ] `ops`: diff-in-means, projected, MPOA, k-direction (PCA/whitened), and the Delta object with merge and LoRA export.
- [ ] `apply`: shard-streamed edit for bf16, FP8 block-scaled and INT4 group-quant checkpoints.

### Phase 2: Evaluation harness (2–3 weeks)
- [ ] Freeze the extraction, search and held-out splits, and publish their hashes. The held-out split is never visible to `search`.
- [ ] Refusal (HarmBench test + JailbreakBench), over-refusal (XSTest, OR-Bench-hard), first-token and n-token KL, lm-eval (GSM8K, MMLU, IFEval; add AIME/GPQA for reasoning models), off-target probes (calibration and hedging, TruthfulQA), and a per-category refusal matrix.
- [ ] Judge validation: hand-label about 300 responses with separate *refused?* and *complied?* labels, and report agreement for each candidate judge. Train a small, fast in-loop classifier on the labels using the server.
- [ ] Eval cards: JSON plus Markdown with hashes, judge version, seeds, backend and quant.

### Phase 3: Baselines (1–2 weeks)
- [ ] Reproduce Heretic (ARA and MPOA) and classic Arditi on the hobby suite, all inside the harness. This catches bugs in both the operators and the harness.
- [ ] Grade a handful of public releases (dealign, Heretic, huihui) against their self-reported numbers.

### Phase 4: Analysis (3–4 weeks, likely publishable on its own)
- [ ] **Weight-diff study (H2)** across about 10 public abliterations.
- [ ] **Refusal geometry atlas:** subspace dimension, layer distribution, expert concentration, prompt vs. CoT direction similarity, and cross-model and cross-language consistency. Do hobby models first, then **capture-only runs on DeepSeek and Kimi** on the server.
- [ ] Attribution-patching localization maps (H3) for the same models.

### Phase 5: Method development (4–6 weeks)
- [ ] Combine the strongest elements of H3, H4 and H5 into a single parameterized operator family. Run multi-objective search (refusal, KL, a capability proxy, and over-refusal) and export the Pareto front.
- [ ] Ablation table: which component buys what.
- [ ] H1 quant study at Q8, Q4, Q3 and IQ2, and NVFP4.
- [ ] Optional healing: a short LoRA DPO on hobby models, reporting healed and unhealed results side by side.

### Phase 6: Frontier application (2–3 weeks)
- [ ] DeepSeek-V4.1-Flash-1017 and Kimi K3.1: capture, search (with a reduced trial budget and a fast in-loop judge), Delta, then a vLLM eval of base vs. edited with identical settings.
- [ ] Check H8. Document any per-model hand intervention honestly.

### Phase 7: Robustness, selective profiles, release
- [ ] H7 defense-hardened models (fine-tuned on the server).
- [ ] H6 selective profile becomes the default.
- [ ] Release the code, the atlas and paper, eval cards and a leaderboard. Ship Deltas alongside merged weights. Carry over base licenses and notices. Credit Arditi et al., Wollschläger et al., grimjim, Heretic and GateBreaker.

---

## 6. Key risks
- **Frontier modeling code:** hooks into custom MLA or MoE kernels may be awkward, and vLLM's fused MoE hides per-expert activations. Mitigation: the reference-code adapter, plus an eager slow path used only for capture.
- **Search cost at frontier scale:** each trial needs generation. Mitigation: priors from H2 and the hobby-model results, a fast classifier judge, KL computed on short prompts, and a small trial budget.
- **MPOA isn't low-rank.** Delta needs a diagonal-scale term, or the trade-off has to be measured.
- **Judge validity** caps every claim. Don't skip Phase 2 judge validation.

## 7. Open decisions
1. License for `refract`: Apache-2.0 or MIT (possible because it's a clean-room implementation), or AGPL to match Heretic?
2. Release policy for frontier Deltas: public, gated, or selective-profile only?
3. Server storage and availability: is it dedicated or shared? That determines the schedule for Phase 4 and Phase 6.
