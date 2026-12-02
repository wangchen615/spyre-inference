# RFC: Serving vLLM-SR decision models on Spyre as a parallel-prefill engine

| Field | Value |
|---|---|
| Status | Draft (feasibility assessment) |
| Authors | Chen Wang ([@wangchen615](https://github.com/wangchen615)) |
| Created | 2026-12-02 |
| Related | [Upstream KV Connector port](upstream-connector-port.md); `kvc-offload-m4` branch; [vLLM-SR System One](https://app.vllm-sr.ai/) |

## 1. Summary

The vLLM Semantic Router decision models (d3 and vela3) are Qwen3.5 decoders that never generate
text. Each question is one forward pass over `system + state + question + options`. A 255-way
readout then scores the answer codes at the last position. Every token of every question can be
computed in parallel, so serving reduces to large batched GEMMs. That's the regime where Spyre's
compute advantage shows.

Conclusions:

1. **The workload fits Spyre well.** There's no sequential decode. A request with N questions is
   N × L tokens of parallel prefill. In the reference runtime, 8 questions go into each left-padded
   rectangular pass.
2. **The blocker is Gated DeltaNet (GDN).** 24 of d3-flash's 32 layers use it. vLLM v0.33 already
   ships Qwen3.5, but its GDN layer dispatches to Triton/FLA kernels on any platform that isn't
   CPU, XPU or ROCm, and Spyre registers as `OOT`. spyre-inference needs its own GDN implementation.
   The chunked form is mostly matmuls, so it maps onto Spyre reasonably well.
3. **As shipped, d3 runs its full-attention layers non-causally** (`attention_mode:
   noncausal_full_attention`). State tokens attend to question tokens, so the state's KV and hidden
   states depend on the question. **Prefix/KV reuse across questions isn't exact for d3 today.**
   Only the first three GDN layers before the first full-attention layer are reusable. The right
   engine for d3 as shipped is a **batched, stateless encoder engine**, which spyre-inference's
   pooling path already resembles. KV reuse becomes worthwhile only if vllm-sr adopts a
   reuse-friendly attention mask (§6).

## 2. The models

| Model | Size | Backbone | Extras |
|---|---|---|---|
| `vllm-sr/d3-flash` | 8.39B (incl. 0.46B vision) | Qwen3.5-9B (`Qwen3_5Model`) | 255-way readout; text, image and video input |
| `vllm-sr/vela3-flash` | 9B | d3-flash | Span head, gated per-question LoRA, grafted lm_head |
| `vllm-sr/d3-ultra` | 27B | Not named on the card (presumably Qwen3.5-27B) | As d3-flash |
| `vllm-sr/vela3-turbo` | 27B | d3-turbo | As vela3-flash |

From d3-flash's `decision_config.json`, `d3_runtime.py` and `d3_format.py`:

- **Prompt:** chat template with the system prompt, the state, the question, and one coded line per
  option (`A`, `B`, …, `AA`, …).
- **Output:** final-norm hidden state at the last prompt position (`pooling: last`), times
  `readout.safetensors` (`[255, hidden]`), in FP32, masked to the valid codes, then softmax.
- **Attention:** `noncausal_full_attention`. Full-attention layers get a key-padding mask only, so
  every query sees every prompt token. GDN layers keep their causal scan.
- **Batching:** `batch_size` questions per forward pass (default 8), left-padded to the longest
  prompt. No KV cache (`use_cache=False`).
- **Numerics:** BF16 backbone; the runtime refuses dtype casts. FP32 readout and softmax. GDN
  recurrent state in FP32 (`mamba_ssm_dtype: float32`).
- **Checkpoint contents:** `language_model.*` plus `visual.*`. No lm_head or MTP weights ship;
  the readout replaces the lm_head. GDN weights are split per projection (`in_proj_qkv`,
  `in_proj_z`, `in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `norm`, `out_proj`), so the
  vLLM loader must map them onto its fused `in_proj_qkvz` and `in_proj_ba`.

## 3. Qwen3.5 layer configuration

From `config.json` (`text_config`) of `Qwen/Qwen3.5-9B` (identical to d3-flash) and
`Qwen/Qwen3.5-27B`:

| Field | 9B (d3-flash) | 27B |
|---|---|---|
| `num_hidden_layers` | 32 | 64 |
| Layer pattern (`full_attention_interval`) | 3 × GDN, then 1 × full attention, repeated | Same |
| GDN / full-attention layers | 24 / 8 | 48 / 16 |
| `hidden_size` / `intermediate_size` | 4096 / 12288 (dense SwiGLU) | 5120 / 17408 |
| Full attention: q heads / kv heads / `head_dim` | 16 / 4 / 256 (GQA 4:1) | 24 / 4 / 256 |
| `attn_output_gate` | true (q_proj also emits a sigmoid gate on the output) | true |
| RoPE | `partial_rotary_factor` 0.25 (rotary dim 64 of 256), θ = 1e7, interleaved M-RoPE `[11, 11, 10]` | Same |
| GDN: key heads × dim / value heads × dim | 16 × 128 / 32 × 128 | 16 × 128 / 48 × 128 |
| GDN short conv (`linear_conv_kernel_dim`) | 4 (depthwise, causal) | 4 |
| GDN state dtype | float32 | float32 |
| Vision tower | 27 layers, hidden 1152, 16 heads, patch 16, spatial merge 2, temporal patch 2 | Same |
| Vocab | 248,320 (untied) | Same |

Per-layer data flow:

- **Full-attention layer:** RMSNorm → q (with gate), k, v projections → per-head q/k RMSNorm →
  partial M-RoPE → SDPA (non-causal in d3) → `out × sigmoid(gate)` → o_proj.
- **GDN layer:** RMSNorm → `in_proj_qkvz` (q, k, v, z) and `in_proj_ba` (β, α) → causal depthwise
  conv1d (k = 4) + SiLU on q, k, v → L2-normalize q, k → decay `g = −exp(A_log) · softplus(α +
  dt_bias)` and `β = sigmoid(b)` → **gated delta rule** over 128 × 128 per-head state → gated
  RMSNorm `norm(o) · silu(z)` → out_proj.
- **MLP:** SwiGLU. RMSNorms use the `(1 + weight)` form.

Derived sizes (fp16 weights and KV):

| Quantity | 9B | 27B |
|---|---|---|
| Weights | ~17 GB | ~54 GB |
| Full-attention KV per token (2 × kv_heads × 256 × 2 B × full layers) | 4 KB × 8 = **32 KB** | 4 KB × 16 = **64 KB** |
| GDN recurrent state per sequence (value heads × 128 × 128 × 4 B × GDN layers) | 2 MB × 24 = **48 MB** | 3 MB × 48 = **144 MB** |
| GDN conv state per sequence (3 × (2 × 2048 + value_dim) × 2 B × GDN layers) | ~1.2 MB | ~3.2 MB |
| Matmul FLOPs per token (≈ 2 × non-embedding params) | ~16 GFLOP | ~52 GFLOP |

## 4. Gap analysis for spyre-inference

### 4.1 What already works or exists nearby

| Component | Status | Pointer |
|---|---|---|
| vLLM model code | Present upstream in v0.33 (`qwen3_5.py`, `qwen3_next.py`, `layers/mamba/gdn/qwen_gdn_linear_attn.py`). spyre-inference pins `vllm>=0.33,<0.34`. | upstream |
| Full-attention head_dim 256 | A multiple of 64, so no padding needed | `custom_ops/head_pad.py` |
| Partial rotary | Handled; head padding already special-cases `partial_rotary_factor < 1` | `custom_ops/rotary_embedding.py`, `custom_ops/head_pad.py` |
| `(1 + weight)` RMSNorm | Gemma-style norm custom op exists | `custom_ops/gemma_rms_norm.py` |
| Bidirectional (encoder) attention, rectangular batches | Exists for pooling models and traces into the block graph | `v1/attention/backends/spyre_encoder_attn.py`, `v1/pool/` |
| Hybrid per-layer state sizing | The worker sizes Mamba-style state per layer | `v1/worker/spyre/worker.py` |
| Per-block compile of mixed layer types | Handles hybrid stacks | `v1/worker/compile_granularity.py` |
| GDN element-wise primitives in torch-spyre | `softplus` (custom op), `sigmoid`, `exp`, `silu`, `rsqrt`, `tril`/`triu`. `cumsum` is decomposed: fp16 as a triangular matmul, fp32 as a doubling scan, since there's no native scan (#3388). | `torch_spyre/_inductor/{customops,decompositions}.py` |
| Vision-tower pattern | CLIP, SigLIP, Pixtral, Gemma-4 | `models/_vision_encoder.py` |

### 4.2 Gaps

| # | Gap | Why | Effort |
|---|---|---|---|
| G1 | **No Spyre GDN kernel.** | `QwenGatedDeltaNetAttention` chooses `forward_cpu` only when `current_platform.is_cpu()`. Spyre's enum is `OOT`, so it falls to `forward_cuda`: Triton/FLA `chunk_gated_delta_rule` and `causal_conv1d_fn`. No triton exists on Spyre. The layer is a `PluggableLayer` (`"qwen_gated_delta_net_attention"`), so spyre-inference can register its own implementation without patching upstream. | **High.** The main work item. |
| G2 | Triangular solve inside chunked GDN | The chunked algorithm inverts `(I + A)` per 64-token chunk, with `A` strictly lower triangular (FLA's `solve_tril`). torch-spyre has no `triangular_solve`. Since `A` is nilpotent, `(I + A)⁻¹ = Π (I + (−A)^(2^k))` takes log₂(C) = 6 matmul squarings for C = 64, which is all matmul and suits Spyre. | Medium |
| G3 | Sequential inter-chunk recurrence | The state update runs once per chunk, so a 3K-token prompt needs 48 serial steps × 24 layers. Each step is a small matmul (`[B·32 heads, 64 × 128] × [128 × 128]`). It must live inside the compiled block graph, as an unrolled loop per length bucket, or dispatch overhead dominates. On a compute-rich chip, a **larger chunk** (128 or 256) trades extra intra-chunk FLOPs for fewer serial steps, which is likely the better point on Spyre than FLA's GPU-tuned 64. | Medium. Compile-time and bucket design. |
| G4 | FP32 GDN state and accumulation | `mamba_ssm_dtype: float32`. The platform forces fp16, and the d3 runtime fixes numerics at BF16 and refuses casts. fp32 matmul support and fp16 overflow in the state recurrence both need checking. | Medium. A quiet-accuracy risk. |
| G5 | Causal depthwise conv1d (k = 4) | No Spyre `causal_conv1d`. In a stateless prefill this is 4 shifted multiply-adds over 8192 channels, which is element-wise and easy, or `aten.convolution`, which torch-spyre lowers. | Low |
| G6 | `attn_output_gate`, per-head q/k norm, L2-norm, gated RMSNorm `norm(o)·silu(z)` | Element-wise and reductions, but each needs a check for silent CPU fallback (`FallbackWarning`). | Low |
| G7 | Interleaved M-RoPE (`[11, 11, 10]`) | For text, all three position streams are equal, so it reduces to standard partial RoPE. Images and video need the real 3-D positions. | Low for text, medium for vision |
| G8 | A d3 model class for the pooling runner | d3 isn't `Qwen3_5ForConditionalGeneration`. It's `Qwen3_5Model` plus a readout plus a non-causal mask. Needs a vLLM model that (a) marks the full-attention layers encoder-only (bidirectional), (b) runs GDN statelessly within the pass, (c) applies the `[255, hidden]` readout at the last token with FP32 softmax, and (d) loads a checkpoint with no lm_head or MTP weights. | Medium |
| G9 | Pooling-path shape limits | The default pooling body is capped at 2048 rows (`POOLING_FAST_BODY_ROWS`). d3 requests reach 8 × 3K = 24K tokens per pass, and 32K-token prompts are benchmarked. Larger declared rectangles are needed, plus GDN length buckets. | Medium |
| G10 | Vision tower (Qwen3.5-VL style, 27 layers) | Not implemented. Follow the `SpyreVisionEncoderMixin` pattern. | Medium |
| G11 | vela3 gated per-question LoRA and span head | LoRA raises `NotImplementedError` (`v1/worker/spyre/load.py`). Gating by token span isn't standard vLLM LoRA. | High |
| G12 | Prefix caching (only if §6 happens) | Force-disabled on pooling. Copy-on-write block copies are unsupported (#1240). Mamba "align"-mode kernels are listed in `UNSUPPORTED_KERNELS`. | Medium to high |

## 5. Why this workload suits Spyre: parallel prefill, not sequential decode

Spyre 1.5, per chip (Spyre knowledge base):

| Form factor | fp16 peak | FP8 peak | HBM bandwidth | fp16 break-even |
|---|---|---|---|---|
| Single-chip card (120W) | ~393 TFLOPS | ~786 TOPS | 1 TB/s | ~400 tokens per weight pass |
| Dual-chip card (500W) | ~393 TFLOPS | ~786 TOPS | 4.8 TB/s | ~80 tokens per weight pass |

The break-even column is how many tokens must share one read of the weights before compute, not
bandwidth, becomes the limit.

Using a decoder model doesn't force sequential output. d3 never produces a second token, so every
token of every question is available up front.

- **Size of a pass:** one request with 5 questions over a 3K-token state is 15K tokens, far beyond
  break-even. Each linear layer becomes an `[15K × 4096] × [4096 × N]` GEMM.
- **Compute:** about 15K × 16 GFLOP ≈ 240 TFLOP, or about 1.2 s at 50% of fp16 peak and about 0.6 s
  in FP8 on one single-chip card.
- **Attention is a small share:** at 3K tokens, the full-attention layers' score and value matmuls
  add about 1.2 TFLOP per question across 8 layers, under 3% of the linear-layer FLOPs.
- **Scaling out:** throughput grows with batch size and TP until the GDN serial chain (G3) dominates.

The only sequential element left is the GDN chunk recurrence. Choosing the chunk size per Spyre's
compute and bandwidth balance is the main kernel-design lever.

## 6. KV/prefix reuse: what d3's non-causal attention changes

**As shipped, reuse isn't exact.** In d3's full-attention layers, every token sees every other
token, including the question that comes after the state. The state's keys and values at the
first full-attention layer (layer 3) therefore depend on the question, and so does everything
after it. Only layers 0–2 (GDN, causal) produce question-independent state for a shared prefix,
about 9% of the compute. A conventional prefix cache would give *wrong* answers on layers 3 and up.

**What reuse would buy if the mask allowed it.** Take a reuse-friendly mask: a prefix-LM in which
state tokens attend bidirectionally within the state, while question tokens attend to the state
and to earlier question tokens. With that mask, the state's KV and GDN state no longer depend on
the question:

| Item | 9B, 3K-token state |
|---|---|
| Cached prefix size | 3K × 32 KB KV + 48 MB GDN state + ~1 MB conv ≈ **145 MB** |
| Cost to recompute the prefix | ~3K × 16 GFLOP ≈ 48 TFLOP ≈ **0.25 s** at 50% of peak |
| Cost to load the prefix from host memory (~25 GB/s) | ≈ **6 ms** |
| N questions | 1 state prefill + N short suffixes instead of N full prefills (≈ N× fewer FLOPs) |

On a compute-rich, bandwidth-poor chip, loading still beats recomputing by roughly 40×, even from
host memory. The bandwidth concern is about the *decode* weight stream, not prefix loads. Caveat:
the 48 MB fixed GDN state per prefix dominates short prefixes. Below roughly 1K tokens, recomputing
is competitive.

The mask is a model-training decision for the vllm-sr team. It needs an accuracy check against the
current non-causal checkpoints. Until then:

- **d3 as shipped:** a stateless batched encoder engine (Plan A below).
- **d3 with a prefix-LM mask:** a prefill-only engine plus a KV/GDN-state cache (Plan B), reusing
  the `kvc-offload-m4` host tier.

## 7. Proposed engine shapes

**Plan A: stateless parallel-prefill engine (d3 as shipped)**

1. Run on the pooling runner. No KV cache, no sampler, no decode buckets.
2. Expand each request into its N question rows and pack rows into declared rectangles. Pad on the
   right with a key mask; the reference runtime left-pads, but with a mask the result is the same.
3. Full-attention layers use the encoder-attention path (bidirectional). GDN layers run a Spyre
   chunked delta rule (G1–G3) with zero initial state.
4. Gather the last token per row, apply the readout, take the FP32 softmax over the valid codes,
   and return probabilities.

**Plan B: prefill-only with prefix reuse (needs a reuse-friendly mask)**

1. Prefill the state once. Cache full-attention KV pages plus GDN recurrent and conv state at the
   state boundary.
2. Fan out all questions as short suffixes against the cached state, batched together.
3. Tier the cache from HBM to host memory, and later Hillock memory, through the KV connector work.
4. Snapshot GDN state at block boundaries, which means implementing the "align"-mode Mamba
   prefix-cache kernels or an equivalent (G12).

## 8. Suggested milestones

| Milestone | Scope | Exit criterion |
|---|---|---|
| P0 | Spyre GDN `PluggableLayer`: chunked delta rule with matmul-only triangular inverse, conv1d, gates. Start eager with fp32 state. | Layer-level parity vs vLLM's CPU GDN path on random inputs at 1K–8K tokens |
| P1 | Qwen3.5-9B text backbone compiled per block on Spyre (causal, generate runner) | Prefill logits match CPU within fp16 tolerance; no `FallbackWarning` |
| P2 | d3 model class on the pooling runner: non-causal full attention, readout, larger rectangles | Decision agreement with the reference runtime (`d3_runtime.py`) on a held-out set |
| P3 | Performance: chunk-size sweep (64/128/256), FP8 linears, TP | Throughput and p99 at 200/1K/3K tokens vs the published MI325X numbers |
| P4 | Plan B if vllm-sr adopts a prefix-LM mask: prefix caching plus host tier | Speedup on many-questions-per-state and agent-loop traces |
| P5 | Vision tower, vela3 (span head, gated LoRA), 27B variants | Feature parity with `/v1/systemone` |

## 9. Open questions

- Will the vllm-sr team consider a prefix-LM mask (state bidirectional within itself, questions
  attending to the state) so that a state can be shared exactly across questions? What does it
  cost in accuracy?
- Is fp16 accurate enough for the backbone, and can the GDN state stay in fp32 on Spyre?
- What GDN chunk size is best on Spyre, given compute is plentiful and serial steps are expensive?
- Does torch-spyre have delta-rule, linear-attention or scan work in progress (#3388)? Ask in
  `#sig-spyre` before sizing P0.
- How should vela3's gated LoRA be expressed: in-graph gating in a custom model, or an upstream
  LoRA extension?
