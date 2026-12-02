# RFC: Gemma 4 decision models as a workload for the Gemma 26B performance work

| Field | Value |
|---|---|
| Status | Draft proposal |
| Authors | Chen Wang ([@wangchen615](https://github.com/wangchen615)) |
| Created | 2026-12-02 |
| Relation to other work | A complement to the 2027 runtime goal "Fast Gemma 26B in June 2027" (THINK 2027), not a separate model-enablement project. Supersedes Qwen3.5 GDN enablement as the first decision-model target; that work stays on `feat/spyre-gdn-kernel` as an option. |

## 1. Summary

System One decision models score a fixed set of options with a single forward pass and generate no
text. Several of the strongest ones are now built on Gemma 4. The best fit for us is
**Strands Decider 26B-A4B v2** (`StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611`). It uses
the same base architecture as the Gemma 4 26B-A4B checkpoint that spyre-inference already serves
and tests.

The proposal: **treat Gemma 4 decision models as a second workload of the Gemma 26B performance
work.**

- **What they share with generative Gemma:** the GEMMs, MoE dispatch, tensor parallelism, memory
  management and runtime overhead reductions.
- **What they add:** a prefill-only serving path with *prefix-bidirectional* attention and a small
  readout head.
- **What they drop:** the decode path.
- **No new kernels:** unlike Qwen3.5-based decision models (vllm-sr d3/vela3), these need no Gated
  DeltaNet kernel.

## 2. The models

### 2.1 Strands Decider v2 family

All figures are from the model cards.

| Variant | Parameters | Base | Weights (bf16) | Decision Index |
|---|---|---|---|---|
| **26B-A4B** | 25.2B total, **3.8B active** (128 experts, top-8) | `google/gemma-4-26B-A4B-it` | 52 GB | **69.0** (DI 0.3 public) |
| 31B | 30.7B dense | Gemma 4 31B | 63 GB | 71.5 |
| 12B | 11.95B | Gemma 4 | 24 GB | — |
| E4B | 4.5B effective | Gemma 4 E4B | 16 GB | — |
| E2B | 2.3B effective | Gemma 4 E2B | 10.3 GB | — |

Reported performance of the 26B-A4B on one H100 in bf16, as medians over JevBench's 231 items:
**86 ms with 1 question, 220 ms with 30 questions on the same state.** Other scores: JevBench 92.6,
OpenDecisions 88.6, calibration gap 0.9 points. License: Apache-2.0.

These Decision Index 0.3 public scores don't share a scale with the vllm-sr d3 scores (Decision
Index boards / 0.4.1), so don't compare across the two families.

### 2.2 26B-A4B configuration

From `config.json` and `decision_config.json`:

| Field | Value |
|---|---|
| Architecture | `Gemma4ForConditionalGeneration` (text + vision tower) |
| Layers | 30, pattern 5 × sliding + 1 × full; the shipped decider runs every layer at full width (§2.3) |
| `hidden_size` | 2816 |
| Attention | 16 query heads. Sliding layers: 8 KV heads × `head_dim` 256. Full layers: 2 KV heads × `global_head_dim` 512, with `attention_k_eq_v` (K and V share a projection) |
| RoPE | Sliding layers θ = 1e4. Full layers θ = 1e6, `partial_rotary_factor` 0.25, `proportional` |
| MLP | A dense branch (`intermediate_size` 2112) **plus** 128 experts (`moe_intermediate_size` 704, top-8), per layer |
| Vocab | 262,144, tied embeddings |
| Readout | `readout.safetensors`, bf16 `[255, 2816]`; each row is initialized from the LM-head row of its answer code |
| `attention_mode` | `prefix_bidir` |
| `pooling` | `last` |
| `temperature` | 1.502 (applied to readout logits) |
| `final_logit_softcapping` | 30.0 |
| Context | 32,768 validated (`max_length_validated`); up to 131,072 |

### 2.3 Attention: prefix-bidirectional

From the model card:

- **"`prefix_bidir` on every layer, with no window."**
- **State tokens:** "A state token sees all of the state, the text before it and the text after it,
  and never a question."
- **Question tokens:** "A question token sees the state and its own question, so no question sees
  another."
- **The sliding window is off:** Gemma 4 normally uses sliding-window layers for most of its depth,
  but here "every layer sees the whole prompt."
- **Questions are independent:** "The state is encoded once, and every question reads it. … An
  answer does not change when you add, remove or reorder the other questions of a request."

For a request `[prefix | state | q₁ | q₂ | … | qₙ]`, the mask is:

```text
                 keys:  prefix  state  q1   q2  ...  qn
queries: prefix          bidir  bidir   ·    ·        ·
         state           bidir  bidir   ·    ·        ·
         q1              all    all   causal ·        ·
         q2              all    all     ·  causal     ·
         ...
         qn              all    all     ·    ·     causal
```

The state block is bidirectional and blind to questions. Each question block sees the whole state
plus itself.

**Correction from the reference runtime** (`strands-decider` 0.4.0,
`backends/transformers_attention.py`): attention inside a question block is **bidirectional**, not
causal. The runtime runs the state as one pass with no mask (bidirectional over the state) and
keeps its K/V in a `StateCache`. It then runs the questions as a batch over the frozen cache, with
only a key-padding mask. Every `causal` cell in the table above is therefore `bidir`. Sliding
windows are dropped on every layer (`attention_mask={t: mask for t in layer_types}` replaces
Gemma 4's own masks).

**The mask matters for serving.** State tokens never see a question, so the state's keys and values
are the same for every question. That makes "encode the state once, then answer N questions" exact,
not an approximation. It's the reverse of d3, whose full-attention layers let state tokens see the
question.

## 3. Where it fits in the 2027 runtime roadmap

| 2027 runtime work | Generative Gemma 26B | Gemma 26B decision model |
|---|---|---|
| GEMM and kernel optimization | Benefits | Benefits (prefill-heavy, large M) |
| KTIR / operator fusion | Benefits | Benefits |
| Tensor parallelism | Benefits | Benefits |
| Expert parallelism, token dispatch and return | Benefits | Benefits. Prefill-heavy dispatch is a second traffic profile to measure |
| P2P data movement | Benefits | Benefits |
| NUMA-aware allocation | Benefits | Benefits |
| Runtime submission overhead | Benefits | Benefits. Short requests make overhead more visible |
| KV cache offloading | Benefits | Benefits, to persist agent state across requests |
| Autoregressive decode | Required | Not needed |
| Prefix-bidirectional attention | Not needed | **New** (§4.2) |
| Multi-question state sharing | Not a main scenario | **New**, and the main optimization (§4.3) |

What carries over is the shared runtime and compiler infrastructure. KV tensors don't carry over:
the decider and the generative model have different weights, so one can't reuse the other's cache.

## 4. What spyre-inference has, and the gaps

### 4.1 Already supported

The Gemma 4 26B-A4B base is a first-class model in spyre-inference today:

- **Model and tests:** `SpyreGemma4ForCausalLM` (`models/gemma4.py`), MoE layers via
  `configure_gemma4_moe_layers`, and coverage in `tests/test_model_configs.py` and
  `tests/e2e/test_model_quality.py` (`google/gemma-4-26B-A4B`).
- **Gemma 4 specifics:** `attention_k_eq_v` full-attention layers (K and V loaded from one
  projection), the `head_dim`/`global_head_dim` split, per-layer sliding vs full KV specs, the
  text-only backbone override, and the vision tower (`models/gemma4_mm.py`).
- **Serving:** documented with TP4 and 32K context (`docs/user_guide/configuration.md`).
  Speculative decoding (XPress) is also supported.
- **Pooling:** the pooling runner, encoder attention with key-pad and causal masks
  (`spyre_encoder_attn.py`), and the rectangular grid.

### 4.2 Gaps

| # | Gap | Detail | Effort |
|---|---|---|---|
| G1 | **Readout head** | Take the last-token hidden state of each question, compute `z = h · Rᵀ` with `R` from `readout.safetensors` (`[255, 2816]`), then `softmax(tanh(z / 30) · 30 / 1.502)` in fp32 over the question's own codes. `R` is **not** the LM-head rows: only 80 of 255 rows match the tied embedding exactly (cosine 0.991–1.0), so the readout must be loaded. Possibly no code change: convert the checkpoint to a sequence-classification head (`score.weight = R`, 255 labels) for vLLM's `--convert classify` with last-token pooling, and apply the soft-cap, temperature and per-question softmax in the client. To verify on Gemma 4. | Low (checkpoint conversion) to medium (pooler) |
| G2 | **Prefix-bidirectional mask** | **The one real code change.** vLLM's switch for bidirectional pooling (`is_causal=False` → `encoder_only`) gives *full* bidirectional attention, where the state would see the question, so it doesn't match the model. spyre-inference's encoder attention has key-pad and causal masks only. It needs the prefix-bidir block mask (§2.3): the state block attends to the state, each question block to the state and itself, questions never to each other. On every layer, at full width. | Medium (spyre-inference) |
| G3 | **Sliding window off** | 25 of 30 layers are `sliding_attention` (window 1024), but the decider runs them full-width. Override `sliding_window` to at least `max_model_len` through `hf_overrides`. Don't change `layer_types`: sliding and full layers have different head dims, KV heads, RoPE and K = V, so retyping them would mismatch the weights. Config only; check that the encoder path honors it. | Low (config) |
| G4 | **Multi-question packing** | One request becomes one sequence `[state, q₁…qₙ]` under the G2 mask, with one readout per question at its last token. The pooler gathers N rows per request instead of one. | Medium |
| G5 | **Long sequences on the pooling path** | Pooling bodies cap at 2048 rows today. Decider requests reach 32K tokens. Needs larger declared rectangles, and bidirectional attention over long sequences (flash-style tiling, not a dense `[L, L]` mask). | Medium to high |
| G6 | **MoE in prefill-only mode** | Already exercised by prefill. To confirm: EP/TP dispatch behaves at large token counts with no decode step. | Low (characterization) |
| G7 | **Vision inputs** | The decider takes images. The Gemma 4 vision tower exists; it needs wiring into G4 packing. | Low to medium |
| G8 | **API** | A `/v1/systemone`-compatible endpoint on top of vLLM pooling, or a thin adapter. | Low |
| G9 | **dtype** | The checkpoint is bf16; the platform forces fp16. Gemma's soft-caps and large activations make fp16 a known risk. Gate on agreement with `golden_vectors.jsonl`. | Validation |

**What changes where.**

| Repo | Change needed? |
|---|---|
| torch-spyre | **None expected.** No new kernels: G2 and G5 extend existing attention paths, and nothing needs GDN or a scan. M0 may still expose op gaps in Transformers' Gemma 4 code on the device, which would be fixed there. |
| spyre-inference | **One real feature: the prefix-bidirectional mask (G2).** G3 is config. G1 may be a checkpoint conversion. G4, G5 and G8 are serving work for multi-question requests, long context and the API. |

### 4.3 Serving design

**Phase A: one pass per request, exact.**

1. Each request becomes one sequence `[state | q₁ | … | qₙ]` with the G2 mask.
2. The pooling runner runs one prefill over it.
3. The readout is gathered at each question's last token.

This already gives "encode the state once": its cost is state tokens plus Σ question tokens, which
matches the card's 86 ms → 220 ms for 1 → 30 questions. No KV cache is involved.

**Phase B: persistent agent state, exact.**

Because state tokens never see questions (§2.3), the state's per-layer KV can be cached and reused
by later requests on the same state:

- **Agent loops:** the same state is asked new questions on every turn.
- **Growing state:** a turn appends to the state. Note that with a bidirectional state block,
  appending changes the KV of earlier state tokens, so only an *identical* state is reusable.
  Whether appended state can be reused needs a check against the reference (Q3).
- **Infrastructure:** the KV cache offload connector and host tier (`kvc-offload-m4`) hold the
  state across requests.

Size of one cached state, at all-full-width layers, with sliding layers holding K and V and full
layers sharing K = V:

```text
sliding layers: 25 × 2 × 8 × 256 × 2 B = 200 KB / token
full layers:     5 × 1 × 2 × 512 × 2 B =  10 KB / token
                                         ≈ 210 KB / token  →  ~0.6 GB for a 3K-token state
```

Recomputing a 3K-token state costs about 3K × 2 × 3.8B ≈ 23 TFLOP. Loading 0.6 GB from host memory
at about 25 GB/s takes about 25 ms, against roughly 0.1–0.2 s to recompute at realistic utilization.
So caching pays for states of a few thousand tokens or more. Below about 1K tokens, recomputing is
competitive. The crossover is a measurement deliverable (§5).

## 5. Deliverables and milestones

The first goal is concrete: **run Strands Decider 26B-A4B v2 on a Spyre card and reproduce its
published golden vectors.** Everything after that is performance and serving.

**Correctness yardstick.** The model repo ships `golden_vectors.jsonl`: 490 records, each with the
request (state and questions), the exact `state_ids` and `question_ids` token IDs, and the
reference probability per answer code. Feeding the IDs directly skips the prompt template, so a
Spyre run can be checked against the reference without the `strands-decider` package in the loop.

**Two ways onto Spyre, in order.** M0 is the quick proof with no changes to spyre-inference or
torch-spyre; M1 is the serving path.

| Path | How | Pros | Cons |
|---|---|---|---|
| **M0: reference runtime on torch-spyre** | `strands-decider` loads the model through Transformers (`backends/transformers.py`). Load on `device="spyre"`, `dtype="float16"` (its device table has no `spyre` entry, so dtype must be explicit), and compile the decoder with `torch.compile(backend="inductor")`. | No changes to spyre-inference or torch-spyre; same code as the reference | HF Gemma 4 MoE through torch-spyre is untested; ops may fall back to CPU; not a serving path |
| **M1: spyre-inference** | The existing Gemma 4 26B-A4B support, plus the gaps in §4.2 | Reuses MoE, TP, K = V layers and compile from the Gemma 26B work | Needs the prefix-bidirectional mask (G2) |

| Milestone | Scope | Exit criterion | Roadmap tie-in |
|---|---|---|---|
| **M0** | **Strands Decider 26B-A4B v2 on a Spyre card**, through the reference runtime on torch-spyre. Single question, text only, TP1: 26B-A4B in fp16 is about 50 GB, so it fits one 96 GB Spyre 1.5 card; E4B first if it doesn't run. A harness feeds the golden records' `state_ids`/`question_ids` and compares per-code probabilities. (Running the same harness once on CPU is only a check that the harness itself is right, not a milestone.) | All 490 golden records: same top answer on ≥ 99% of questions, per-code probability gap within a tolerance set from the published bf16 vectors; no `FallbackWarning` in the decoder | Exercises torch-spyre on the roadmap's Gemma 26B |
| **M1** | **Strands Decider on Spyre through spyre-inference** (G1–G4), one pass per request (Phase A) | Same criteria as M0, and equal to M0's outputs within fp16 rounding | Reuses Gemma 26B serving |
| M2 | Multi-question batches over one state, G5 long context, G8 API | Multi-question answers equal single-question answers; 32K context runs | — |
| M3 | Performance characterization: 1/8/30 questions × 200/1K/3K/32K tokens; TP/EP sweeps | Latency/throughput report vs the H100 reference (86 / 220 ms) | **Second Gemma 26B benchmark** (prefill-heavy, low latency) |
| M4 | Phase B: persistent state through the KV connector | Speedup on agent-loop traces; recompute-vs-load crossover measured | KV cache offloading deliverable |
| M5 | Optional: vision inputs (G7); 31B and E4B variants | Golden-vector agreement | — |

The work boundary: core deliverables stay on the roadmap; this adds research on top of them.

| Core deliverable (roadmap) | Complementary research (this proposal) |
|---|---|
| Gemma 26B performance | Decision-model performance characterization |
| EP / TP / DP execution | Multi-question, prefill-only execution |
| Runtime overhead reduction | Low-latency decision serving |
| Memory and buffer management | Persistent agent-state management |
| KV offload integration | Shared-state decision serving |
| Hardware design trade-offs | Compute vs memory bandwidth for System One workloads |

## 6. Open questions

- **Q1 (answered).** Mask inside a question block: bidirectional. Questions attend to the cached
  state and their own tokens with only a key-padding mask (`_question_pass`).
- **Q2 (answered).** Readout: `p = softmax(tanh(z / 30) · 30 / 1.502)` in fp32 over the question's
  own codes (`core/readout.py`).
- **Q2b. Does the reference runtime run on torch-spyre?** Its HF Gemma 4 path uses `index_put`-style
  writes into an output buffer (`out[:, :s] = ...`) and per-question Python loops, which may not
  compile cleanly. M0 finds out; if it doesn't, M1 is the path to Spyre. Any torch-spyre op gap M0
  hits is the only torch-spyre change this proposal expects.
- **Q3. Growing state:** can a state that grew by appended tokens reuse the cached KV of its old
  part? With a bidirectional state block it isn't exact. Measure how much accuracy drops.
- **Q4. Which checkpoint is the roadmap's "Gemma 26B"?** This proposal assumes Gemma 4 26B-A4B.
- **Q5. Precision:** fp16 vs the bf16 checkpoint. Gemma 4's soft-caps and residual scaling may need
  bf16 or extra fp32 sections. This depends on bf16 support on Spyre 1.5.
- **Q6. Serving interface:** a vLLM pooling task plus an adapter, or a `/v1/systemone` server in
  spyre-inference.

## 7. Positioning note

Suggested message to the runtime team lead:

> I found a connection between our 2027 Gemma performance goals and System One decision models.
> Several high-performing decision models are now based on Gemma 4, including Strands Decider v2,
> which has a 26B-A4B variant on the same base as the Gemma 26B we're optimizing. Much of our
> planned work — efficient Gemma execution, EP/TP, memory management, runtime overhead — would also
> benefit decision-model serving. Unlike the Qwen3.5-based decision models, these need no GDN
> kernel. Their prefix-bidirectional attention also makes it exact to encode an agent's state once
> and answer many decisions over it, which ties into our KV cache work. I see this as a
> complementary workload for the existing Gemma effort rather than a separate enablement project.

## References

- Strands Decider 26B-A4B v2: <https://huggingface.co/StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611>
- Gemma 4 support in spyre-inference: `spyre_inference/models/gemma4.py`, `docs/user_guide/configuration.md`
- Qwen3.5 / d3 analysis: [prefill-only-decision-models.md](prefill-only-decision-models.md) (branch `feat/spyre-gdn-kernel`)
