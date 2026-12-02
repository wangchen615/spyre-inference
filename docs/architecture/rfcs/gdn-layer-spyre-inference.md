# Design: Gated DeltaNet (GDN) layer in spyre-inference

| Field | Value |
|---|---|
| Status | Draft design spec |
| Authors | Chen Wang ([@wangchen615](https://github.com/wangchen615)) |
| Created | 2026-12-02 |
| Phase | **1 of 2.** Prototype the kernel in spyre-inference. Phase 2 moves it into torch-spyre as an extension of `spyre::linear_attention` (see the companion torch-spyre spec). |
| Parent | [Serving vLLM-SR decision models on Spyre](prefill-only-decision-models.md), milestone P0 |
| Pins | vLLM `>=0.33,<0.34`; torch-spyre `3d8a22ae` (2026-11-27) |

## 1. Goal and scope

Make vLLM's Qwen3.5 Gated DeltaNet layer run on Spyre, so that the Qwen3.5 backbone and then
`vllm-sr/d3-flash` can be served by spyre-inference.

**In scope (Phase 1)**

- A Spyre replacement for `QwenGatedDeltaNetAttention`, registered out-of-tree. No upstream vLLM
  patches.
- A chunked gated-delta-rule kernel written in plain torch on top of torch-spyre's `for_each_tile`,
  using only ops torch-spyre already lowers.
- **Stateless prefill only:** every sequence starts from a zero state and its final state is
  discarded. This is all d3 needs (§2).
- CPU parity tests that run anywhere, plus Spyre-gated tests that are identical apart from the
  device.

**Out of scope (Phase 1)**

- Decode, a recurrent state carried across steps, prefix caching, speculative decoding.
- Tensor parallelism above 1. The design keeps TP-sharded shapes, but only TP1 is validated.
- LoRA on the GDN projections.
- Moving the kernel into torch-spyre. That is Phase 2.

## 2. Why stateless prefill is enough

d3 answers each question in one forward pass with no KV cache (`use_cache=False` in
`d3_runtime.py`). Each layer's recurrent state starts at zero for every row and is never read again
after the row ends. So the Spyre GDN layer needs no state cache: no `MambaSpec` pages, conv state or
SSM state. That removes vLLM's whole state-management path (`attn_metadata`, `state_indices`,
`has_initial_state`, the "align"-mode kernels) from Phase 1.

When the layer later serves a generate-runner model, it will need a carried state. The kernel
already takes `initial_state` and returns `final_state` (§5), so that change stays inside the
layer.

## 3. Qwen3.5 GDN layer reference

Per layer, for the 9B model (d3-flash) and the 27B model:

| Quantity | 9B | 27B |
|---|---|---|
| `hidden_size` | 4096 | 5120 |
| Key heads × `head_k_dim` (`linear_num_key_heads` × `linear_key_head_dim`) | 16 × 128 | 16 × 128 |
| Value heads × `head_v_dim` | 32 × 128 | 48 × 128 |
| Value heads per key head | 2 | 3 |
| `conv_dim` = 2 × key_dim + value_dim | 8192 | 10240 |
| `linear_conv_kernel_dim` | 4 | 4 |
| GDN layers per model | 24 | 48 |

The math follows HF `Qwen3_5GatedDeltaNet.forward` and vLLM `QwenGatedDeltaNetAttention`. Shapes
are for T packed tokens:

```text
qkvz = in_proj_qkvz(x)            # [T, 2*key_dim + 2*value_dim]   (Qwen3.5: flat [q,k,v,z])
ba   = in_proj_ba(x)              # [T, 2*num_v_heads]             ([b, a])
qkv, z = split(qkvz)              # z: [T, Hv, Dv]
qkv  = silu(causal_depthwise_conv1d(qkv, w_conv[conv_dim, 4]))   # per sequence, left zero-pad 3
q, k, v = split(qkv)              # q,k: [T, Hk, Dk]; v: [T, Hv, Dv]
beta = sigmoid(b)                 # [T, Hv]
g    = -exp(A_log) * softplus(a + dt_bias)      # [T, Hv], fp32, g <= 0
q, k = l2norm(q), l2norm(k)       # eps 1e-6, fp32
q    = q * Dk**-0.5
o    = gated_delta_rule(q, k, v, g, beta)      # [T, Hv, Dv]   (repeat q,k to Hv heads)
o    = rmsnorm(o) * weight * silu(z)            # RMSNormGated, norm before gate
y    = out_proj(o.flatten(-2))                  # [T, hidden]
```

The recurrence per value head, with state `S ∈ R^{Dk×Dv}` starting at zero:

```text
S_t = exp(g_t) · S_{t-1}
S_t = S_t + k_t ⊗ β_t (v_t − S_tᵀ k_t)        # delta rule: write only the correction
o_t = S_tᵀ q_t
```

## 4. Integration with vLLM

### 4.1 Registration

`QwenGatedDeltaNetAttention` is a `PluggableLayer` registered as `"qwen_gated_delta_net_attention"`.
`PluggableLayer.__new__` looks up `op_registry_oot[cls.__name__]`, so the OOT key is the **class
name**, `"QwenGatedDeltaNetAttention"`, not the registered name:

```python
# spyre_inference/custom_ops/gdn.py
@QwenGatedDeltaNetAttention.register_oot(name="QwenGatedDeltaNetAttention")
class SpyreGatedDeltaNetAttention(CompileOutermost, QwenGatedDeltaNetAttention):
    ...
```

Imported from `custom_ops/__init__.py` like the other layers. Subclassing keeps upstream's
`__init__`, which matters for four reasons:

- **Weight loading is unchanged.** Upstream builds `in_proj_qkvz` and `in_proj_ba` as merged
  projections. `Qwen3_5Model`'s `stacked_params_mapping` folds the checkpoint's split
  `in_proj_qkv`/`in_proj_z` and `in_proj_b`/`in_proj_a` into them, and the `conv1d`, `A_log` and
  `dt_bias` loaders shard per TP rank. d3-flash's checkpoint uses the split names, so it loads
  without changes.
- **The projections are already Spyre layers.** `ColumnParallelLinear`, `RowParallelLinear` and
  `MergedColumnParallelLinear` resolve to spyre-inference's OOT linears (`custom_ops/linear.py`).
- **`RMSNormGated` is a `CustomOp`** with a `forward_native`. It gets an OOT override only if
  native trips a fallback (§8).
- **Upstream's `__init__` takes the `is_cpu()` branch on Spyre,** because `TorchSpyrePlatform`
  extends `CpuPlatform`. It sets `_forward_method = forward_cpu` and calls
  `register_cpu_gdn_attention_ops()`. The subclass ignores that: it overrides `forward`, so
  `_forward_method` is never called. The CPU op registration is harmless. If `is_cpu()` turns out
  to be False for Spyre, upstream picks `forward_cuda`, which the override bypasses just the same.
  The design doesn't depend on which branch upstream takes.

### 4.2 Forward

```python
def forward(self, hidden_states):            # [T, hidden], T = width * extent on the rect path
    if hidden_states.device.type != "spyre":
        return super().forward(hidden_states) # host: stay transparent (CPU tests, profile run)
    mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)
    qkv, z = mixed_qkvz.split([self.conv_dim // tp, self.value_dim // tp], dim=-1)
    b, a = ba.chunk(2, dim=-1)
    grid = current_encoder_grid()             # (extent, width, query_lens), §4.3
    core = spyre_gdn_prefill(qkv, b, a, conv_w, self.A_log, self.dt_bias, grid, ...)
    return self._output_projection(core, z.view(T, -1, self.head_v_dim))
```

`spyre_gdn_prefill` is the pure-torch kernel of §5, wrapped in `@maybe_compile`. Under
`STOCK_TORCH_COMPILE` the whole GDN layer is part of its block graph, as for the other layers.

### 4.3 Sequence layout: the rectangular grid

The kernel needs each sequence as a contiguous run of tokens, so that its conv1d and recurrence
don't cross into the next sequence. The pooling runner's rectangular path already lays tokens out
that way:

- **Layout:** `T = width × extent`. Row `r` holds sequence `r`'s tokens at
  `[r*extent, r*extent + query_len_r)`, followed by padding.
- **View:** `qkv.view(width, extent, conv_dim)` gives `[B, L, C]` with `B = width` and
  `L = extent` directly, with no gather.
- **Bounded shapes:** `extent` is `64 × 2^k` (`_align_up_pow2`), so the kernel sees a bounded set
  of `L` values and the chunk size divides every one of them.
- **Padding is exact for free.** Padding sits at the end of each row, and the recurrence is causal,
  so pad tokens can't affect real outputs; their outputs are dropped by `unpad_encoder_grid`. No
  masking is needed in the kernel. It also makes `B` a real batch dim: all rows run in one
  batched matmul per chunk step.

**The ragged path is rejected.** A GDN model is refused at config time if a step could fall back to
it (`check_and_update_config`: GDN layers present → require the rectangular path). The ragged
layout packs sequences without per-row boundaries, which would need varlen (`cu_seqlens`)
handling. A later phase can add that through per-sequence `Gather` tiles.

How the grid reaches the layer: the encoder attention backend already carries
`(extent, width, query_lens)` in its per-step plan (`EncoderRectPlan`). The design adds a
read-only accessor, `current_encoder_grid()`, that returns the active plan's grid from the forward
context. It returns `(extent, width)` only, as Python ints that are static per compiled shape, so
the compiled graph is specialized per rectangle exactly like encoder attention.

### 4.4 Hybrid model and config plumbing

- **KV cache spec.** `GatedDeltaNetAttention` is a `MambaBase`, so vLLM asks it for a `MambaSpec`.
  For a stateless pooling run the platform already forces prefix caching off for pooling models
  (`platform.py`). The worker's per-layer sizing (`worker.py`) handles Mamba-type specs. Phase 1
  asserts that the pooling path allocates no state pages, or allocates them unused, and adds a test
  for it.
- **Compile granularity.** `compile_granularity.py` already handles block lists that mix layer
  classes (hybrid Mamba stacks). GDN blocks and full-attention blocks compile as separate block
  graphs.
- **Unsupported kernels.** MRV2's `mamba_hybrid` and `mamba_utils` kernels stay in
  `UNSUPPORTED_KERNELS`. The stateless path never reaches them; a test asserts that.

## 5. The kernel: chunked gated delta rule

### 5.1 Algorithm

The input is `[B, H, L, D]` with `L` a multiple of the chunk size `C`, split into `N = L / C`
chunks. Within a chunk, with `γ` the inclusive cumulative sum of `g`, the WY / UT-transform form
(as in FLA and HF's `torch_chunk_gated_delta_rule`) is:

```text
Γ_ij  = exp(γ_i − γ_j)            for i ≥ j, else 0       # [C, C] pairwise decay
A     = ((β ⊙ K) Kᵀ) ⊙ Γ ⊙ strict_lower                   # [C, C]
T     = (I + A)⁻¹                                          # unit lower triangular
U     = T (β ⊙ V)                                          # [C, Dv]
W     = T (β ⊙ K ⊙ exp(γ))                                 # [C, Dk]
P     = (Q Kᵀ) ⊙ Γ                                         # [C, C] intra-chunk scores
Q̃     = Q ⊙ exp(γ);   K̃ = K ⊙ exp(γ_C − γ)
```

All of that is computed for every chunk at once as batched matmuls. Only this step is sequential,
over chunks `c = 1..N`, carrying state `S`:

```text
V′_c   = U_c − W_c S
O_c    = Q̃_c S + P_c V′_c
S      = exp(γ_C,c) · S + K̃_cᵀ V′_c
```

That's 4 matmuls per step, all `[C×128]·[128×128]` or `[C×C]·[C×128]`, batched over `B × Hv`.

### 5.2 Triangular inverse with matmuls only

torch-spyre has no `linalg.solve_triangular`. `A` is strictly lower triangular and therefore
nilpotent (`A^C = 0`), so:

```text
(I + A)⁻¹ = Σ_{k<C} (−A)^k = Π_{j=0}^{log₂C − 1} (I + (−A)^{2^j})
```

For `C = 64` that's 5 squarings and 6 multiplies of `[C×C]` matrices, computed once per chunk and
all chunks at once (batched over `B × Hv × N`). It's exact in exact arithmetic. Prototype result
(§9): it matches `torch.linalg.inv` to within fp32 rounding at `C = 64, 128, 256`.

### 5.3 Mapping onto `for_each_tile`

The chunk loop is one `for_each_tile` call:

- **Carry:** `S`, `[B, Hv, Dk, Dv]`.
- **Sliced operands along the chunk axis:** `U`, `W`, `P`, `Q̃`, `K̃`, plus the per-chunk decay
  `exp(γ_C)` (a `Slice` of extent 1 on a `[B, Hv, N, 1, 1]` table).
- **Output:** `out_dim` along `L`.

This is the structure torch-spyre's `chunkwise_linear_attention` already uses (#5765), with two
more sliced operands and one decay multiply. The traced graph holds one copy of the chunk body
whatever `N` is; the backend unrolls the counted loop.

The pre-loop work is outside the loop, as batched ops over the full `[B, Hv, N, C, ·]` tensors:
the conv, gates, L2 norms, `Γ`, `A`, `T`, `U`, `W`, `P`, `Q̃` and `K̃`. That keeps the loop body
small and the big matmuls big.

### 5.4 Shapes, layout and dtypes

| Tensor | Shape (9B, per rectangle) | dtype | Notes |
|---|---|---|---|
| `qkv` after conv | `[B, L, 8192]` | fp16 | Stick-aligned (8192 = 128 sticks) |
| `q`, `k` | `[B, Hk=16, L, 128]` → repeated to `Hv=32` | fp16 | Repeat is a `repeat_interleave` on heads, before the loop |
| `v`, `U`, outputs | `[B, 32, L, 128]` | fp16 | |
| `g`, `γ` | `[B, 32, N, C]` | **fp32** | Log-space cumulative sum. fp32 `cumsum` runs on device (doubling scan) |
| `Γ`, `A`, `T`, `P` | `[B, 32, N, C, C]` | fp16 | `C` is a multiple of 64, so every last dim is stick-aligned |
| `S` (carry) | `[B, 32, 128, 128]` | fp16 (Phase 1) | §5.5 |

- **Head size** (`Dk = Dv = 128`) is a multiple of 64, so no padding is needed.
- **GQA:** 16 key heads serve 32 value heads. Phase 1 repeats `q` and `k` to 32 heads before the
  loop: a 2× copy of `q` and `k` per layer, which is cheap next to the projections. Phase 2 can
  index key heads per value-head group instead.
- **The decay mask must be applied before `exp`.** Above the diagonal, `γ_i − γ_j > 0` and can
  overflow fp16. The kernel builds `Γ` as `exp(where(lower_incl, γ_i − γ_j, −inf))` in fp32, then
  casts. torch-spyre's own linear-attention op multiplies by a 0/1 mask and requires finite scores,
  which is why the `where` comes first.

### 5.5 Precision plan

- **Gates and decays in fp32:** `softplus`, `exp(A_log)`, `cumsum(g)` and `exp(γ)`. All are in
  `SPYRE_FP32_OPS` or have fp32 decompositions.
- **Matmuls in fp16 with fp32 accumulation,** which torch-spyre's matmul already does.
- **Carried state in fp16 between chunks** in Phase 1. That's torch-spyre's current behavior; its
  own TODO notes the error grows with the chunk count. The prototype (§9) measured no difference
  between fp16 and fp32 carries at 1K–4K tokens with Qwen3.5 sizes: both about 6e-4 relative
  error, dominated by fp16 inputs rather than the carry. An fp32 carry is a Phase 2 item, done only
  if on-card tests show drift.
- **The model runs in fp16.** The platform forces fp16; the checkpoint is BF16. That's the main
  accuracy risk, and P2 (decision agreement vs the reference runtime) is the gate for it.

### 5.6 Chunk size

`C` is a static config value, `SPYRE_GDN_CHUNK_SIZE`, with default 64 and allowed values
`{64, 128, 256}`. Every allowed value must divide every declared extent, so `C ≤ min(extent)`. The
platform clamps `C` to the smallest declared extent. Trade-off per layer at `L` tokens:

| C | Serial steps (L = 3072) | Pre-loop `[C×C]` work | Comment |
|---|---|---|---|
| 64 | 48 | Smallest | FLA's GPU choice |
| 128 | 24 | 2× | Likely better on Spyre: fewer serial steps, bigger matmuls |
| 256 | 12 | 4× | Highest arithmetic intensity, largest temporaries |

P3 runs the sweep. The default stays 64 until hardware data says otherwise.

### 5.7 Causal depthwise conv1d

The input is `qkv` as `[B, L, 8192]`, with kernel 4 and left zero-padding of 3 per row. Two
implementations, chosen after the on-card probe (§8):

1. `F.conv1d(x.transpose(1, 2), w, groups=8192, padding=3)[..., :L]`. torch-spyre has a depthwise
   conv1d path in `decompositions.py`.
2. Four shifted multiply-adds: `Σ_{j<4} w[:, j] ⊙ shift(x, 3 − j)`, where the shift is a padded
   narrow along `L`. These are element-wise only and stay in the `[B, L, C]` layout with no
   transpose.

Both pad per row. On the rectangular grid, row `r`'s left padding is zero, matching a fresh conv
state, so sequences never bleed into each other.

## 6. Code layout

| File | Contents |
|---|---|
| `spyre_inference/custom_ops/gdn.py` | `SpyreGatedDeltaNetAttention` (OOT layer); `spyre_gdn_prefill` (conv, gates, norm, kernel call) |
| `spyre_inference/v1/attention/ops/gated_delta.py` | `chunk_gated_delta_rule(q, k, v, g, beta, *, chunk_size, initial_state=None)` and `unit_lower_inverse`. Pure torch with `for_each_tile`; no vLLM imports, so it ports to torch-spyre unchanged in Phase 2. |
| `spyre_inference/v1/attention/backends/spyre_encoder_attn.py` | `current_encoder_grid()` accessor (§4.3) |
| `spyre_inference/platform.py` | Reject GDN models on the ragged path; clamp `SPYRE_GDN_CHUNK_SIZE`; leave prefix caching off |
| `spyre_inference/envs.py` | `SPYRE_GDN_CHUNK_SIZE` |
| `tests/custom_ops/test_gdn.py` | Layer tests (§7) |
| `tests/attention/test_gated_delta.py` | Kernel tests (§7) |
| `pyproject.toml` | `gdn` pytest marker |

`gated_delta.py` keeps the same function signature as FLA's `chunk_gated_delta_rule` (`q, k, v,
g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel`), minus `cu_seqlens`. Phase 2
then becomes a one-line switch to `torch.ops.spyre.gated_delta_rule`.

## 7. Test plan

Every test runs on CPU. Tests marked *card* run on Spyre too, through the same code with
`device="spyre"`, and skip unless `spyre_available()`.

**Kernel (`test_gated_delta.py`)**

| Test | What it checks | Card |
|---|---|---|
| `unit_lower_inverse` vs `torch.linalg.inv` | Exactness of the squaring inverse for `C ∈ {64, 128, 256}` | yes |
| Chunked vs token-by-token reference | fp64 recurrence reference; `L ∈ {64, 1000, 4096}` (one not a multiple of C); gate scales `{0.05, 1, 8}` (slow to fast forgetting); GQA 16 → 32 | yes |
| Chunk-size invariance | Same output for `C = 64, 128, 256` | yes |
| End-padding exactness | Padding rows after `L` changes no real output | yes |
| Batch independence | Row `r`'s output doesn't depend on the other rows | yes |
| `initial_state` threading | Two calls over halves equal one call (prepares for decode) | yes |
| One loop in the graph | The traced graph holds one scan whatever `N` is | no |
| No CPU fallback | Card run under `-W error::torch_spyre.ops.fallbacks.FallbackWarning` | yes |

**Layer (`test_gdn.py`)**

| Test | What it checks | Card |
|---|---|---|
| OOT dispatch | `QwenGatedDeltaNetAttention(...)` instantiates `SpyreGatedDeltaNetAttention` | no |
| Host transparency | On host tensors it matches upstream's `forward_cpu` | no |
| Layer parity vs HF | Layer-0 weights from Qwen3.5-0.8B (or random weights with 9B shapes) vs HF `Qwen3_5GatedDeltaNet` on the same rectangle | yes |
| Rectangle shapes | `(width, extent) ∈ {(1, 64), (4, 512), (2, 4096)}` with ragged `query_lens` inside | yes |
| Weight loading | The split checkpoint names (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`) load into the merged params | no |

**Tolerances.** Against the fp64 reference: fp32 relative error ≤ 1e-5 and fp16 ≤ 2e-3. The
prototype measured about 6e-4 for fp16 at `L = 4096`.

## 8. Risks and probes to run first on a card

| # | Risk | Probe | Fallback |
|---|---|---|---|
| R1 | `for_each_tile` with 6 operands plus a `Slice` table doesn't lower | Single-layer kernel at `L = 256` with `N = 4` | Lower `U` and `W` into one operand; split the decay into a separate invariant |
| R2 | Batched `[B, H, N, C, C]` matmuls hit a layout or work-division limit | Pre-loop block alone at 9B shapes | Fold `B × H × N` into one batch dim before the matmuls |
| R3 | fp32 `cumsum` or `exp` on `[B, H, N, C]` falls back to CPU | `FallbackWarning` as an error | fp16 cumsum (triangular matmul) on rescaled `g` |
| R4 | `RMSNormGated.forward_native` falls back | Same | OOT `RMSNormGated` built from `rms_norm` and `silu` |
| R5 | Depthwise conv1d with 8192 channels doesn't lower | Conv alone | Four shifted multiply-adds (§5.7) |
| R6 | Compile time per rectangle is too high | Time warmup with 24 GDN layers × the number of rectangles | Fewer declared extents for GDN models; larger chunks |
| R7 | fp16 overflow in `A` or `T` for long chunks | Max-abs check at `C = 256` on real activations | Smaller chunk, or scale `β ⊙ K` before squaring |

## 9. Prototype evidence (CPU)

A standalone prototype of §5 (matmul-only inverse, where-before-exp decay, fp32 gates) was compared
with the fp64 token-by-token recurrence at `B=1, H=4, L=1024, Dk=Dv=128`:

| Dtype | Chunk | Squaring-inverse output error | `linalg.inv` output error |
|---|---|---|---|
| fp32 | 64 / 128 / 256 | 2.5e-7 to 3.4e-6 | Identical to squaring |
| fp16 | 64 / 128 / 256 | 5.8e-4 to 7.5e-4 | — |

These hold across gate scales 0.05, 1 and 8. Carried-state dtype at `L = 4096`: fp16 and fp32
carries both gave about 6e-4 output error. At these sizes the carry is not the dominant error. This
needs repeating on hardware (BF16 on Spyre 1.5).

## 10. Milestones

| Step | Deliverable | Exit |
|---|---|---|
| 1a | `gated_delta.py` plus kernel tests on CPU | All kernel tests pass on CPU |
| 1b | `gdn.py` OOT layer plus layer tests on CPU | Parity with HF `Qwen3_5GatedDeltaNet` |
| 1c | Card probes R1–R5 | Each probe compiles with no `FallbackWarning` |
| 1d | Kernel and layer tests on the card | Tolerances in §7 met |
| 1e | Qwen3.5-0.8B (or 9B) backbone hidden states on the card vs CPU | Parent RFC milestone P1 |

After 1d, Phase 2 moves `gated_delta.py` into torch-spyre as an extension of `spyre::linear_attention`,
and `gdn.py` switches to calling the op.
