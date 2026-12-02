# Design: serving Gemma 4 decision models in spyre-inference

| Field | Value |
|---|---|
| Status | Draft design spec |
| Authors | Chen Wang ([@wangchen615](https://github.com/wangchen615)) |
| Created | 2026-12-02 |
| Parent | [Gemma 4 decision models as a workload for the Gemma 26B performance work](gemma4-decision-models.md), milestones M1–M5 |
| Target model | `StrandsAgents/strands-decider-26B-A4B-gemma4-v2-2611`; the E2B, E4B, 12B and 31B variants follow |
| Pins | vLLM `>=0.33,<0.34`; torch-spyre `3d8a22ae` |

## 1. Goal

Serve Strands Decider v2 through spyre-inference with answers equal to the reference runtime
(`strands-decider` 0.4.0). Keep all model compute on the existing Gemma 4 26B-A4B path, and add:

1. a **prefix-bidirectional attention mask** in the encoder attention backend (the one new
   feature);
2. a **decision model class**: the Gemma 4 text backbone without its sliding window, plus the
   255-row readout;
3. a **request shape** that packs one state and all of its questions into one sequence, so the
   state is encoded once per request;
4. a **`/v1/systemone` front end** on top of vLLM's pooling API.

No torch-spyre changes are planned.

**Non-goals:**

- Decode and the paged KV cache.
- Cross-request state caching. That's M4 (§9), designed here but built later.
- Training, LoRA, and the v1 pointer head.

## 2. Reference semantics

From `strands-decider` 0.4.0 (`backends/transformers.py`, `backends/transformers_attention.py`,
`core/readout.py`) and the model's `decision_config.json`.

**Two-pass reference.**

- Pass 1 encodes the state `S` (tokens `0..s-1`) with no mask, so it is bidirectional over the
  state. Its per-layer K/V are kept.
- Pass 2 runs a batch of questions. Question `i` (tokens `s..s+qᵢ-1`, positions continuing from
  `s`) attends to the frozen state K/V plus its own tokens, with only a key-padding mask.

**One-pass equivalent.** For `[S | Q₁ | … | Qₙ]` packed into one sequence, the mask is:

| Query block | Attends to |
|---|---|
| `S` | `S` |
| `Qᵢ` | `S` ∪ `Qᵢ` |

There is no causal triangle anywhere, and no sliding window on any layer.

The two forms give the same values: the state's K/V never depend on a question, and each question
sees exactly the same keys either way. The one-pass form is what this spec builds, because it is a
single prefill.

**Positions.** The state uses positions `0..s-1`. Every question starts at position `s`, so all
questions share the same position range even though they're packed one after another. Under
packing, RoPE positions must reset per question; they must not run on through the packed sequence
(§5.3).

**Readout.** For question `i`, let `h` be the final-norm hidden state at its last token, and `R` the
`[255, 2816]` bf16 readout. Then `z = h · Rᵀ`, and `p = softmax(tanh(z / 30) · 30 / 1.502)` in fp32
over the first `kᵢ` entries, where `kᵢ` is the question's option count. `R` is not the LM head:
only 80 of its 255 rows equal the tied embedding rows.

**Tokens.** The golden records carry exact `state_ids` and `question_ids` per question, so the
prompt template (`core/prompt.py`) can be ported and checked token for token.

## 3. Architecture

```text
client ── POST /v1/systemone {state, questions, images?}
            │
            ▼
   DecisionIOProcessor  (vLLM IO-processor plugin, host)
     • render state + each question → token ids (strands-chat template)
     • pack:  ids = S ‖ Q₁ ‖ … ‖ Qₙ ,  layout = (s, [q₁..qₙ], [k₁..kₙ])
            │  PoolingParams.extra_kwargs["decision_layout"]
            ▼
   vLLM pooling engine (runner_type="pooling", attn_type ENCODER_ONLY)
            │
            ▼
   SpyreGemma4ForDecision  (spyre-inference)
     • Gemma 4 text backbone, sliding window off, layers built ENCODER_ONLY
     • SpyreEncoderAttention with the PREFIX_BIDIR mask  (§4)
     • RoPE positions reset per question                  (§5.3)
     • pooler: gather each question's last row → R → z   (§5.4)
            │  z: [n, 255] per request
            ▼
   DecisionIOProcessor.post_process
     • p = softmax(tanh(z/30)·30/T) over kᵢ, then choice / noul / score answers
```

Placement:

| Component | Where | New or existing |
|---|---|---|
| Prefix-bidir mask | `v1/attention/backends/spyre_encoder_attn.py` | New mode in an existing backend |
| `SpyreGemma4ForDecision` | `spyre_inference/models/gemma4_decision.py` | New model class over the existing `SpyreGemma4ForCausalLM` parts |
| Layout transport | `spyre_inference/models/_decision_layout.py` | New. Same pattern as `_token_type.py` |
| `DecisionPooler` | `spyre_inference/v1/pool/decision_pooler.py` | New pooler |
| `DecisionIOProcessor` | `spyre_inference/serving/decision_io.py` | New vLLM IO-processor plugin |
| Platform hooks | `platform.py` | Small: architecture detection, sliding-window override, encoder-only attention type |

## 4. Prefix-bidirectional mask (the new feature)

### 4.1 Where masks come from today

`spyre_encoder_attn.py` builds one additive mask per rectangle on the host
(`encoder_key_pad_mask`):

- **Bidirectional:** `[width, 1, 1, extent]`, depending only on the key column.
- **Causal:** `[width, 1, extent, extent]`.

It sends the mask to the device once per step, and publishes it through `EncoderGrid` so that the
traced block graph reads it as an input. The mask is computed on the host, not inside the graph,
so the compiled kernel doesn't change with mask contents, only with mask shape.

### 4.2 The new mode

Add a third mask form beside the two existing ones:

```python
def encoder_prefix_bidir_mask(
    extent: int,
    layouts: Sequence[DecisionLayout],   # per row: state_len, question_lens
    dtype: torch.dtype,
) -> torch.Tensor:                         # [width, 1, extent, extent], additive
    """Row r: block id 0 = state, i = question i, -1 = padding.
    attend[q, k] = (blk[k] == 0 or blk[k] == blk[q]) and blk[q] != -1 and blk[k] != -1
    Padding query rows attend to key 0 only, so no row is fully masked."""
```

- **Same shape as the causal mask** (`[width, 1, extent, extent]`) and the same fill
  (`finfo.min / 2`). Every kernel that takes the causal mask therefore takes this one unchanged:
  `_encoder_rect_kernel`, `_encoder_fused_kernel`, and the inline (traced) path.
- **Selected per encoder attention group** by a new metadata flag, `mask_mode ∈ {bidir, causal,
  prefix_bidir}`, replacing the boolean `apply_causal_mask` inside spyre-inference. vLLM's
  `apply_causal_mask` maps onto `bidir`/`causal`; `prefix_bidir` is set only by the decision
  model (§5.2). `plan_encoder_step` already refuses groups that mix mask kinds in one traced
  rectangle, and that rule extends to three kinds.
- **The layouts come from the step's requests** (§5.2). A request without a layout (a plain
  pooling request) gets the bidirectional mask, the same as today.

### 4.3 Cost and long sequences

A dense `[extent, extent]` mask is `extent² × 2 B` per row: 2 MB at 1K tokens, 32 MB at 4K,
2 GB at 32K. That's fine up to about 4K. Beyond that, the **block structure** is used instead of
a dense mask.

**M2, a block-sparse path.** Because the state block is only ever attended as a whole and every
question block is small, the attention for row `r` splits exactly into:

- `S`: one unmasked bidirectional call over `S × S`;
- `Q₁..Qₙ`: one call over `Q × (S ∪ Q)`, with a mask of `[Σqᵢ, s + Σqᵢ]` that is block-diagonal
  on the question part. That is small: `Σqᵢ` is hundreds of tokens.

This is the same split `strands-decider` uses (`prefix_split_attention.py`). It needs no new
kernel: two calls into the existing rectangular encoder kernel at two declared shapes. The state
call is the expensive one, and it runs with no mask.

**Interaction with `SPYRE_COMPILE_GRANULARITY`.** The split path issues two attention calls per
layer, so it can't be traced into the block graph as one rectangle. It uses the opaque attention
op, as the ragged path does, until a traced form is declared for `(state extent, question extent)`
pairs. That costs fusion, not correctness.

## 5. The decision model class

### 5.1 Construction

```python
class SpyreGemma4ForDecision(SpyreGemma4ForCausalLM):    # registered for the decider arch
    is_pooling_model = True
```

How it's selected:

- `Gemma4ForConditionalGeneration` checkpoints with a `decision_config.json` beside them (the
  `interface: strands-decider` key) are routed to it by the platform's `force_text_backbone`
  hook, which already rewrites Gemma 4 architectures.
- The vision tower is kept only when images are enabled (M5).

Config overrides, applied in `check_and_update_config`:

| Override | Value | Why |
|---|---|---|
| `sliding_window` | `≥ max_model_len` | Every layer runs full width. Don't touch `layer_types`: sliding and full layers differ in head dim (256 vs 512), KV heads (8 vs 2), RoPE and K = V, so retyping them would break weight loading |
| `is_causal` | `False` | Makes vLLM's `ModelConfig.attn_type` return `encoder_only` for this pooling model. That selects `SpyreEncoderAttentionBackend` (`get_attn_backend_cls`) and turns off chunked prefill and prefix caching, both required here |
| `runner` / `convert` | `pooling` | Use the pooling runner |
| `max_num_batched_tokens` | ≥ longest packed request | §6 |

**Attention type per layer.** vLLM's Gemma 4 builds `Attention(...)` with the default decoder type,
and `is_causal` is not read by Gemma 4's constructor (it is by Qwen3). The model class therefore
retypes each layer's attention to `ENCODER_ONLY` after construction, using the existing
`models/_retype.py` helper, so the encoder backend and its KV-cache-free path are used. A test pins
that every one of the 30 layers resolves to the encoder backend (§8).

### 5.2 Layout transport

The mask (§4.2), positions (§5.3) and pooler (§5.4) all need each request's
`(state_len, question_lens, option_counts)`. vLLM's `PoolingParams.extra_kwargs` reaches the
worker with each request, and that's where the layout goes. The model reads it the way
`_token_type.py` reads segment ids: the runner copies the step's layouts into a buffer owned by the
model before the forward, outside the traced graph.

The worker sees each request as one contiguous sequence. Rows on the rectangular grid map to
requests one to one, so the layout of row `r` is the layout of request `r`.

### 5.3 Positions

vLLM gives each sequence positions `0..L-1`. The decision model rewrites them per row, on the host,
before the forward:

```text
state tokens          : 0 .. s-1
question i, token j   : s + j          (every question restarts at s)
padding               : 0
```

Positions are an input tensor, so this changes no compiled shape. Gemma 4's per-layer RoPE
(θ = 1e4 on sliding layers, θ = 1e6 with 25% partial rotary on full layers) then sees exactly the
positions the reference uses.

### 5.4 Pooler and readout

`DecisionPooler` replaces the LM head:

1. **Gather.** From the row's layout, take each question's last real token: row index
   `s + Σ_{j≤i} qⱼ − 1`. That gives `[n, 2816]` per request, `[Σn, 2816]` per step. The existing
   `select_rows` helper does the gather without a new compile shape per total.
2. **Readout.** `z = h · Rᵀ`, a `[Σn, 2816] × [2816, 255]` matmul on the card. `R` is loaded from
   `readout.safetensors` as a non-persistent buffer and padded to 256 rows, a stick multiple; the
   pad row is ignored.
3. **Return raw `z`.** The soft-cap, temperature and per-question softmax over `kᵢ` codes are
   cheap, depend on per-question `kᵢ`, and run in fp32 on the host in the IO processor. That keeps
   the device graph free of per-question shapes.

**Alternative considered:** shipping `R` as a sequence-classification `score.weight` through
vLLM's `as_seq_cls_model`. It handles one readout row per request, not one per question, so it
doesn't fit packed questions.

### 5.5 Weights

- The checkpoint is the standard Gemma 4 layout, so `SpyreGemma4ForCausalLM`'s loader applies
  unchanged: MoE `experts.gate_up_proj`/`down_proj`, K = V layers, `layer_scalar`.
- `readout.safetensors` is loaded separately by the pooler.
- The tied LM head is not built.

## 6. Shapes and batching

**Sequence length.** A packed request is `s + Σqᵢ` tokens. Measured over the 490 golden records
(60 of them with images):

| Quantity | Min | Median | p95 | Max |
|---|---|---|---|---|
| State tokens | 12 | 64 | 15,895 | 32,662 |
| Question tokens | 58 | 79 | 471 | 2,597 |
| Questions per record | 1 | 3 | 3 | 4 |
| Options per question | 2 | 3 | 47 | 255 |
| Packed tokens | 108 | 333 | 16,157 | 32,924 |

Most requests are short (median packed length 333), with a long tail to 32K. The model card's
benchmark also goes up to 30 questions per state. So the default limits cover the bulk, and the
§4.3 split path is needed for the tail.

**Pooling limits.** `POOLING_FAST_BODY_ROWS = 2048` caps the body today. For decision models:

| Setting | Default | Reason |
|---|---|---|
| `max_model_len` | 8192 | Covers typical packed requests; up to 32768 needs §4.3's split path |
| `max_num_batched_tokens` | 8192 | One max-length request per step; smaller requests share it |
| Declared extents | `64 × 2^k` up to `max_model_len` (existing ladder) | Unchanged |
| Requests per step | `max_num_batched_tokens // extent` | Existing rectangle rule |

The 2048 cap is the measured throughput peak for small encoders. For a 3.8B-active MoE, prefill
throughput rises with tokens per step (each step reads every expert's weights), so a larger body is
expected to pay off. M3 measures the curve.

**Over-length requests** are rejected with HTTP 422 and never truncated, as the reference does.

## 7. Serving API

`DecisionIOProcessor` is a vLLM IO-processor plugin (`vllm/plugins/io_processors/interface.py`:
`parse_data`, `pre_process`, `merge_pooling_params`, `post_process`), registered through an entry
point like the platform plugin.

- **`parse_data`:** validates the `strands-decider` request schema: `state`, then `questions` as
  `{name: {type: choice | noul | score, instructions, criteria}}`, plus optional `images`.
- **`pre_process`:** renders with the ported `strands-chat` template, then packs `S ‖ Q₁ ‖ … ‖ Qₙ`
  and writes the layout into `PoolingParams.extra_kwargs`.
- **`post_process`:** computes `p` per question, then builds the answers:
  - **choice:** the argmax option plus its probabilities;
  - **noul:** a yes/no probability;
  - **score:** the expected value over ordered options.

  This matches `core/readout.py:answer`.

Routes:

- `POST /v1/systemone`: request and response bodies identical to the reference server.
- `/health`.

The IO processor is host Python and is tested on CPU against the reference renderer.

## 8. Testing

| Test | Checks | Where |
|---|---|---|
| `test_prefix_bidir_mask` | The mask matches a reference built from block ids. Padding rows aren't fully masked. Shape and fill match the causal mask | CPU |
| `test_prefix_bidir_equals_two_pass` | One packed pass equals the reference two-pass (state, then questions over its K/V) on a tiny random Gemma 4 config | CPU, then card |
| `test_question_independence` | A question's `z` is unchanged when other questions are added, removed or reordered | Card |
| `test_positions_reset` | Each question's positions start at `s` | CPU |
| `test_layers_are_encoder_only` | All 30 layers resolve to `SpyreEncoderAttentionBackend`; no KV cache groups are allocated | CPU (construct only) |
| `test_sliding_window_off` | No layer applies a window, at a packed length > 1024 | Card |
| `test_readout_pooler` | The gather picks each question's last token; `z` matches `h · Rᵀ` | CPU |
| `test_io_processor_tokens` | The rendered `state_ids`/`question_ids` equal the golden records' token for token | CPU |
| `test_golden_vectors` | All 490 records: top answer equal on ≥ 99%, per-code gap within the M0 tolerance; no `FallbackWarning` | Card, `model_quality` marker |
| `test_split_path_equals_dense` | §4.3's two-call split equals the dense prefix-bidir mask | Card |

The tiny-config tests use a randomly initialized Gemma 4 with the decider's structure: both layer
kinds, K = V, MoE with few experts. They run in seconds and isolate the mask and positions from the
26B weights.

## 9. Cross-request state caching (M4, designed here, built later)

Because state tokens never attend to questions, a state's per-layer K/V is a pure function of the
state's tokens, and so is reusable exactly across requests.

- **Key:** a hash of the state token ids, plus the image digests if images are present.
- **What's stored:** per layer, the state's K and V. That's 25 sliding-type layers × 8 KV heads ×
  256 dims × 2 (K, V), plus 5 full-type layers × 2 KV heads × 512 dims × 1 (K = V), about
  **210 KB/token** in fp16.
- **Where:** the KV connector's host-memory tier (`kvc-offload-m4`).
- **Use:** a hit skips the state block of the prefill. Only `Σqᵢ` question tokens run, and they
  attend to the loaded state K/V. This is exactly the reference's pass 2, so the serving path needs
  the §4.3 split anyway.
- **Not reusable:** a state that changed or grew. Its bidirectional block makes the old tokens' K/V
  depend on the new tokens. Agent loops that re-ask the same state hit the cache; loops that append
  don't.

This is the only part of the design that touches the KV cache. Everything before it is stateless,
with no prefix caching and no paged KV.

## 10. Milestones

| Step | Deliverable | Exit |
|---|---|---|
| S1 | Prefix-bidir mask mode plus CPU tests (§4.2) | Mask tests pass |
| S2 | `SpyreGemma4ForDecision`: overrides, encoder-only retype, positions, readout pooler; tiny-config tests | `test_prefix_bidir_equals_two_pass` passes on CPU |
| S3 | IO processor with the ported template | Golden token ids reproduced on CPU |
| S4 | 26B-A4B on the card, text only, `max_model_len` 8192 | `test_golden_vectors` passes on the text records that fit 8192 tokens (parent M1) |
| S5 | §4.3 split path; 32K context | Split equals dense; all text golden records pass, including the 32K tail (parent M2) |
| S5b | Vision inputs (60 golden records have images) | Image golden records pass (parent M5) |
| S6 | Performance: questions × length × TP/EP; body-size curve | Report vs the reference 86 / 220 ms on H100 (parent M3) |
| S7 | §9 state caching through the KV connector | Speedup on repeated-state traces (parent M4) |

## 11. Risks

| Risk | Mitigation |
|---|---|
| vLLM's Gemma 4 can't be retyped to `ENCODER_ONLY` cleanly (the attention type feeds KV-spec and backend selection at construction) | Override the attention type through the platform's `get_attn_backend_cls` hook and skip KV-spec registration for the decision class. A construct-only test pins it |
| fp16 vs the bf16 checkpoint: Gemma 4's large activations and soft-caps | Golden-vector gate. If it fails, try fp32 for the final norm and the readout first, then bf16 on Spyre 1.5 |
| Dense masks above about 4K tokens | §4.3 split path |
| Mixing decision and non-decision requests in one step | One model per engine; every request carries a layout |
| `extra_kwargs` not reaching the worker on this vLLM version | Fall back to packing the layout in a side buffer keyed by request id, as `_token_type.py` does |
