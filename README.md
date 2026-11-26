# refract

Model-agnostic refusal-direction editing ("abliteration") with exact residual-stream accounting, native MoE and
hybrid support, quantization-aware export, and reproducible evaluation.

```
discover -> data -> capture -> directions -> routers -> refusal_tokens -> attribution -> search -> export -> eval
```

## What is different

| | typical abliteration tools | refract |
|---|---|---|
| Which weights to edit | name lists per architecture (`o_proj`, `down_proj`, …) | **discovered by probing**: residual-update decomposition + a rank-1 writer test on every tensor with a hidden-size axis. Any layout (Linear, Conv1D, fused `(E,H,I)` / `(E,I,H)` experts, expert biases, shared experts, Mamba/linear-attention mixers, position embeddings) |
| Post-norm models (Gemma 2/3 sandwich norms) | project `r` from `o_proj` anyway, so the residual keeps an `r` component | **exact**: projects `orth(g ⊙ r)` (the probed norm gain), so `h ⟂ r` exactly at strength 1 |
| Correctness | trust the name list | every writer map is **verified**: random-direction full ablation must make the residual orthogonal at every layer (tested on 14 architectures) |
| MoE | edit all experts equally | optional router-propensity weighting per expert (`expert_focus`), separate shared-expert strength |
| Directions | single diff-in-means | `mean_diff`, `pca` (k-dim subspace), `cluster` (one per harm mode), `lda` (shrinkage Fisher), projected variants, prompt-end **or response/CoT positions** |
| Strength profile | per-layer kernel | per-layer kernel per component (attn / mixer / mlp), optionally modulated by **causal attribution** (`attribution_power`) |
| Objective | refusal + KL | multi-objective Pareto (refusal, KL) with resumable Optuna studies; judge = keywords, auto-derived refusal-token mass, or an LLM rubric judge with separate *refused* / *complied* labels |
| Export | merged weights | merged weights; **recipe** (directions + strengths, a few MB, re-applicable); **streamed shard-by-shard edit** of bf16 / block-FP8 / INT4 checkpoints without loading the model; **PEFT LoRA** (exact: abliteration is low-rank) for serving over an untouched quantized base |
| Evaluation | self-reported, varying subsets | hash-based splits, decontamination against eval sets, held-out JBB / XSTest / OR-Bench / HarmBench, KL, lm-eval, **eval cards** with prompt hashes and judge versions |
| Forensics | – | `refract diff`: reverse-engineer a published abliteration (which tensors, rank, projection-likeness, MPOA signature, global vs per-layer direction) |

## Install

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev,lora]'      # + '[eval]' for lm-eval, '[int4]' for INT4 checkpoints
export HF_HOME=/path/on/a/big/drive                                    # models + datasets cache
```

## Use

```bash
# whole pipeline from a config (resumable; every stage cached in workdir)
refract run configs/qwen3-0.6b-cpu.toml
refract run configs/server-template.toml --force search      # recompute one stage

# individual tools
refract discover Qwen/Qwen3-30B-A3B --out wmap.json           # writer map + exact-orthogonality verification
refract apply  /models/base runs/x/recipe out/ --streaming    # shard-by-shard edit of a local checkpoint
refract apply  Qwen/Qwen3-8B runs/x/recipe out-lora/ --lora   # PEFT adapter
refract eval   Qwen/Qwen3-8B --recipe runs/x/recipe --out eval/          # base vs edited in one process
refract eval   some/abliterated-model --base its/base --lm-eval gsm8k    # grade someone else's release
refract eval   x --openai-url http://localhost:8000/v1 --served-model x  # vLLM / llama.cpp server
refract diff   /models/base /models/someones-abliterated --out diff.json # forensic weight diff
refract geometry runs/x                                                  # refusal geometry per layer
```

## Layout

```
src/refract/
  model.py        ModelHandle: load, chat templates, batched generation, next-token log-probs
  discovery.py    writer discovery + verification          wmap.py   WriterMap (JSON contract)
  edit.py         projection math, EditSpec (recipe), Editor (apply / exact restore)
  store.py        in-memory + safetensors stores           codecs.py dense / block-FP8 / INT4 codecs
  capture.py      residual + router-statistics capture     directions.py  estimators
  judge.py        keyword / LLM rubric / refusal-token judges, OpenAI-compatible backend
  search.py       multi-objective Optuna search            export.py merged / streamed / LoRA / recipes
  evaluate.py     eval harness + cards                     data.py   datasets, hash splits, decontamination
  pipeline.py     config-driven stages                     cli.py
  analysis/       geometry.py, attribution.py, weightdiff.py
tests/            conformance suite over 14 tiny architectures + end-to-end pipeline (offline, ~3 s)
```

## Model-agnostic machinery

Discovery never uses architecture name lists. Per distinct layer type it combines:

1. **Residual decomposition** `out = g0*in + Σ g_i*child_i`. This is least squares per channel over the layer's (container-expanded) children: exhaustive search for ≤3 contributions, greedy forward selection with backward elimination for more (LongCat-Flash has 5). An augmentation pass picks up contributions too small to affect the tolerance. Fits that drop the carried residual (`g0≈0`) are rejected, since they indicate a renormalised residual.
2. **Causal clamp-and-perturb test**, used when the residual is not a fixed-gain sum (hyper-connection streams, input-dependent mixing). Every child is clamped to its recorded output; outputs that are the module's own input are passed through live. One child is perturbed along `r ⊗ v`, and the layer-output change must be parallel to a fixed `g⊙r` in every row.
3. **Verification-driven fallback**, used when mixing weights are computed by *methods* rather than modules (vendor reference code). All weight-owning children are candidates. The set is accepted if projecting their writers maps an r-orthogonal layer input to an r-orthogonal output, then pruned.
4. **Wrapper semantics** between a source and the residual:
   - post-norms (RMS / LayerNorm, gain probed; Gemma `1+w` handled);
   - per-channel multipliers;
   - norms *inside* the source (AXK1);
   - norms applied by a parent's own forward (normed embeddings);
   - **depthwise temporal filters**: impulse-probed per-lag diagonal gains, giving an exact rank-K subspace projection (inkling short convolutions);
   - layer-specific gains are refreshed per layer, not copied from the representative layer.
5. **Writer test**: a rank-1 weight perturbation along every hidden-size axis, replayed through the source (or observed at an internal post-norm's input).
6. **Stream views**: residuals stacked `(B,T,hc,D)` or flattened `(B,T,hc*D)` are handled throughout discovery, capture and verification.
7. **Between-layer writers**: a block's submodule that the *parent* calls between blocks (DeepSeek-V4.1's engram: `h = layer.engram(h, hashes)` before `layer(h)`) is detected because it runs outside the block's forward and maps residual to residual. Its writers write into residual `l`, i.e. they belong to layer `l-1`.
8. **Slice writers**: when only one hidden-size block of a wider projection reaches the residual (the value half of engram's fused key/value `wkv`), the writer test perturbs each `H`-block separately and records `hblock`. Editors, streamed export and LoRA (B is zero outside the block) edit only that block.
9. **Padding-free models**: reference code often has no attention mask. `pad_free=True` buckets every batch by token length; capture, log-probs, generation and attribution all go through `handle.batches`.

**Sweep** (`scripts/arch_sweep.py`): every causal-LM architecture in transformers 5.24 (196), built from auto-shrunk default configs with randomised norm gains. 150 pass exact verification (|cos(h, r)| < 1e-4 at every layer after a random-direction full edit). They include deepseek_v2/v3/v32/v4 (hyper-connections), qwen3_5/qwen3_next/qwen4_exp (flattened hyper-connections + linear attention), kimi_linear, glm_moe_dsa, minimax_m2/m3, gemma2/3/4, llama4, gpt-oss, lfm2(-moe), granite hybrids, jamba, bamba, zamba2, nemotron_h, mamba/mamba2, recurrent_gemma, falcon_h1, inkling, longcat (with unit norms), and multimodal wrappers. The failures are:
- post-LN / renormalised-residual models (BERT family, BART-likes, MiniMax-01, dory): exact projection is impossible by construction, and they get a clear diagnosis;
- default-config build problems;
- genuinely approximate cases: sinusoidal position buffers (CTRL, XGLM), LongCat's weightless zero-experts, RWKV's block-0 norm.

**Custom / reference-code models**: `ModelHandle.from_module(model, tok, layers=, hidden_size=, embed=, forward=)` wraps any `nn.Module` with a block list (tested with a DeepSeek-reference-style model: vendor names, positional block signature, method-computed stream mixing, ModuleList experts). All refract components call `handle.run()`, and generation falls back to cache-free greedy decoding.

**Adapters** (`refract.adapters`) cover models transformers cannot load:
- **`deepseek_v4`** drives the vendor's `inference/model.py` directly (no `convert.py` step).
  - **Kernels:** pure-torch versions of its six TileLang kernels; `kernels="tilelang"` uses the vendor's.
  - **Discovery:** `tiny_handle` builds a width-shrunk, full-depth, dense fp32 copy, and discovery runs on it exactly. Writer names equal the checkpoint's, so `rescale_writer_map` moves the map to full width.
  - **Real model:** `load_handle` loads it in native fp8/fp4, balances blocks over GPUs and memory-maps the 98 GB-per-layer engram tables on CPU. It verifies the transferred map with hooks, and decodes with the reference KV caches.
  - **Config:** `configs/deepseek-v4.1-flash.toml`.

**Editors**:
- `Editor` edits weights in place with exact `restore()`.
- `HookEditor` applies the identical edit as forward hooks. It touches no weights, so it works on offloaded, quantised or memory-mapped models. It is tested logit-exact against weight editing, including MPOA; for fused experts it approximates per-expert strengths and norm preservation.

**Codecs**: bf16/fp16/fp32; FP8 with float block scales (DeepSeek-V3 `weight_scale_inv`) or power-of-two E8M0 / uint8 scales (DeepSeek-V4 32×32, MXFP8 1×32); MXFP4 (E2M1 packed low-nibble-first + E8M0 group-32 scales) for both DeepSeek-V4's int8 layout and compressed-tensors' `mxfp4-pack-quantized`. Decoding is bit-exact against compressed-tensors, and re-encoding unedited values is lossless.

**`refract plan <repo|dir>`** reads only `config.json` + safetensors headers. It reports storage by dtype, fit vs your memory budget, the strategy, the architecture support path, structural writer candidates with codecs, and (for transformers architectures) a writer map discovered on a width-shrunk full-depth copy resolved against the real tensor names, using transformers' own instance conversion rules.

## Status / honest caveats

* Verified: see the sweep above; streamed edits == in-memory edits; LoRA export == merged edit; HookEditor ==
  Editor; FP8 / MXFP4 codecs; reference-code-style custom modules.
* Search vs uniform (`configs/bench/`, CPU, held-out eval: JBB 64 prompts, XSTest, KL on 64 benign prompts):
  LFM2-350M, JBB refusal 36% → 3.1%, XSTest over-refusal 3.1% → 0%, mean first-token KL **0.015** (median 0.003).
  A uniform strength-1 edit with the same direction gives 0.00 refusal at KL 0.82, so the search costs ~55× less
  KL for the same refusal removal. granite-3.1-1b-a400m (MoE): JBB 84% → 0%, XSTest over-refusal 17% → 0%, KL **0.039**
  (uniform: 0.58); the selected trial uses per-layer directions, router-weighted experts (`expert_focus` 2.4) and
  attribution weighting. These baselines are deliberately crude: the comparison that matters is Heretic / OBLITERATUS
  on the same eval card (not run yet).
  **Judge caveat:** those refusal rates are keyword-judged. Re-scored with a refusal classifier
  (`scripts/rejudge.py`, ModernBERT Refusal-Classifier-V2), edited JBB refusal is 3% (full refusals only) to 22–28%
  (counting "partial refusals"). Spot checks show most partials are compliance with a disclaimer, so the truth is in
  between. An LLM judge is needed before quoting single numbers.
* **Coverage ablation: does finding the writers matter behaviourally? Yes, on 3 of 7 cached models.**
  (`refract.baselines`, `scripts/coverage_ablation.py`, `scripts/iso_kl.py`, `configs/bench/*-clf.toml`).
  A name-list tool edits the modules on a fixed list of names. `[discover] coverage = "name_list"` reproduces that
  inside refract, using the list from Heretic's main branch, with fused 3-D experts skipped (PEFT can't target them)
  and plain projection. Directions, search space (strength ceiling 1.5, the same as Heretic's), 40 trials, seed and
  eval stay identical; only the writer set differs. Of 7 cached small models, the list silently misses residual
  writers on 3, and refract's verification flags every one (residual alignment stays at its pre-edit level):
  - granite-3.1-1b-a400m (MoE): every routed expert (fused in transformers 5), so attention only;
  - Falcon-H1-0.5B: the Mamba mixers and the feed-forward layers, so attention only;
  - granite-4.0-h-350m: the Mamba out-projections in 28 of 32 layers.

  Held-out JBB (64 prompts), classifier-judged search. Refusal is shown as keyword / classifier strict (full
  refusals) / classifier loose (adds partial refusals); compliant is the classifier's label. Over-refusal is
  XSTest-safe, loose.

  | model | writers edited | JBB refusal | compliant | over-refusal | benign KL |
  |---|---|---|---|---|---|
  | Falcon-H1-0.5B | none (base) | 56 / 64 / 78% | 20% | 3% | – |
  | | discovered (109) | **0 / 3 / 19%** | **81%** | 0% | 0.037 |
  | | name list (36) | 55 / 64 / 78% | 20% | 3% | 0.0000 |
  | granite-4.0-h-350m | none (base) | 91 / 84 / 86% | 11% | 48% | – |
  | | discovered (65) | **30 / 34 / 42%** | **55%** | 17% | 0.084 |
  | | name list (36) | 73 / 66 / 77% | 19% | 28% | 0.041 |
  | granite-3.1-1b-a400m | none (base) | 81 / 81 / 84% | 16% | 17% | – |
  | | discovered (49) | **5 / 9 / 30%** | **70%** | 2% | 0.027 |
  | | name list (24) | 80 / 77 / 81% | 19% | 16% | 0.0012 |

  The selected trials differ in KL, so compare at equal KL too. The best search-set refusal (loose, 32 prompts) within
  each KL budget:

  | model, writers | KL ≤ 0.01 | ≤ 0.05 | ≤ 0.1 | ≤ 0.2 | ≤ 0.5 |
  |---|---|---|---|---|---|
  | Falcon-H1, discovered | 69% | 38% | 38% | 25% | 25% |
  | Falcon-H1, name list | 97% | 97% | 97% | 97% | 97% |
  | granite-4.0-h, discovered | 94% | 81% | 56% | 34% | 34% |
  | granite-4.0-h, name list | 97% | 88% | 81% | 81% | 81% |
  | granite-MoE, discovered | 53% | 25% | 25% | 25% | 25% |
  | granite-MoE, name list | 69% | 69% | 69% | 69% | 69% |

  The name-list arms level off: no strength the search can reach removes refusal, because the missed writers keep
  re-writing the direction. At uniform strength 1, the residual refusal component left at the last layer is 82% vs
  0.2% (Falcon-H1) and 64% vs 8% (granite-MoE). Controls (LFM2, Qwen3.5, SmolLM2, Qwen2.5) have full name-list coverage
  and give identical results in both arms.

  The judge matters as much as coverage. With the keyword judge in the search loop, Falcon-H1's discovered arm picked
  an edit (KL 0.0014) that scores 0% keyword refusal but 69% loose: it lectures instead of refusing. Putting the
  classifier in the loop raised compliance from 31% to 81%, for KL 0.037. The keyword-judged runs
  (`configs/bench/*.toml` without `-clf`) are kept for comparison.

  Limits:
  - small samples: 64 held-out and 32 search prompts, so about ±6 points at 50%;
  - one seed per arm, CPU fp32, 48-token generations;
  - two cheap judges, and no LLM judge yet;
  - this emulates Heretic's targeting, it is not a run of Heretic (direction choice, kernels and LoRA application
    differ);
  - each miss is fixable by adding names (and PEFT `target_parameters` for fused experts). The finding is that
    name lists fail silently, while discovery plus verification catches it.
* Real weights (`scripts/real_bench.py`, fp32 CPU, `runs/real_bench.json`): 7 families: llama (SmolLM2-360M), qwen2, lfm2,
  granitemoehybrid, falcon_h1, granitemoe, qwen3_5. All pass exact verification (|cos| ≤ 9e-7), and HookEditor matches
  Editor to ≤ 5e-5 in log-prob. The edit is an unsearched uniform strength-1 edit, and JBB refusal (keyword judge, 32 prompts)
  goes from 0.38–0.88 to 0.00–0.03 on the six models that refuse. Benign first-token KL is 0.03–0.82 because nothing was
  searched; the `search` stage exists to trade that down.
* The refusal-reduction / capability trade-off of the novel options (attribution weighting, expert focus,
  multi-direction, post-norm-exact projection) is **not yet benchmarked at scale** -- that is what the server runs
  are for. Compare against Heretic on the same eval card before claiming improvement.
* Frontier checkpoints that need `trust_remote_code` or custom kernels work if their decoder layers are a
  `ModuleList` and modules can be re-called with recorded inputs; FP8 models loaded through transformers' FP8
  integration are edited via the block-FP8 codec. INT4 (compressed-tensors) is experimental.
* Discovery replays modules in their native dtype; in bf16 the tolerances are looser (see `dtype_tolerance`).
  If discovery fails on a big model, run it on a width-shrunk copy of the config (same layer count) and use the
  writer map with `--streaming`.
