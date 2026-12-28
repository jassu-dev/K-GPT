# Architecture Documentation — 8-Layer 29.37M Modern Decoder-Only Transformer

A clean, modular, GPT-style causal decoder-only language model engineered in PyTorch for the **20–30M parameter** budget with **exactly 8 Transformer layers**, optimized for modern stability practices and consumer Blackwell GPUs (verified on **NVIDIA GeForce RTX 5050 Laptop GPU**, 7.53 GiB / 8.08 GB VRAM, CC 12.0, PyTorch `2.13.0+cu130`).

---

## 1. Architecture Overview & Diagram

```text
input_ids: (B, T) [int32/int64, 0 <= id < 16384, 1 <= T <= 2048]
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Token Embedding  (16,384 × 512)  [tied w/ lm_head]       │  8,388,608 params (28.56%)
└───────────────────────────┬──────────────────────────────┘
                            │  x: (B, T, 512)
                            │  RoPE cos, sin: (1|B, 1, T, 64) [shared, float32 cache]
                            ▼
        ╔══════════════════════════════════════════╗
        ║       TransformerBlock  (× 8 layers)     ║  2,622,592 / layer
        ║                                          ║  20,980,736 total (71.44%)
        ║   ┌──────────────────────────────────┐   ║
        ║   │ Pre-LN RMSNorm (dim=512, ε=1e-6) │   ║  512
        ║   └────────────────┬─────────────────┘   ║
        ║                    ▼                     ║
        ║   ┌──────────────────────────────────┐   ║
        ║   │ Grouped-Query Attention (8Q/2KV) │   ║
        ║   │ • q_proj: 512→512  (bias-free)   │   ║  262,144
        ║   │ • k_proj: 512→128  (bias-free)   │   ║   65,536
        ║   │ • v_proj: 512→128  (bias-free)   │   ║   65,536
        ║   │ • QK-Norm (per-head RMSNorm, 64) │   ║      128
        ║   │ • RoPE (split-half, d_rot=64)    │   ║        0
        ║   │ • Causal SDPA (cuDNN / Flash GQA)│   ║        0
        ║   │ • o_proj: 512→512  (res init)    │   ║  262,144
        ║   └────────────────┬─────────────────┘   ║
        ║                    ▼                     ║
        ║   (+) ◄────────────┘  residual stream    ║
        ║    │                                     ║
        ║    ▼                                     ║
        ║   ┌──────────────────────────────────┐   ║
        ║   │ Pre-LN RMSNorm (dim=512, ε=1e-6) │   ║  512
        ║   └────────────────┬─────────────────┘   ║
        ║                    ▼                     ║
        ║   ┌──────────────────────────────────┐   ║
        ║   │ SwiGLU FFN  (d_ff = 1280)        │   ║
        ║   │ • gate_proj: 512→1280 (bias-free)│   ║  655,360
        ║   │ • up_proj:   512→1280 (bias-free)│   ║  655,360
        ║   │ • SiLU(gate) ⊙ up                │   ║        0
        ║   │ • down_proj: 1280→512 (res init) │   ║  655,360
        ║   └────────────────┬─────────────────┘   ║
        ║                    ▼                     ║
        ║   (+) ◄────────────┘  residual stream    ║
        ╚════════════════════╤═════════════════════╝
                             ▼
┌──────────────────────────────────────────────────────────┐
│ Final RMSNorm (dim=512, ε=1e-6)                          │  512 params
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│ lm_head: Linear(512 → 16,384, bias=False) [weight tied]  │  0 extra params
└───────────────────────────┬──────────────────────────────┘
                            ▼
logits: (B, T, 16,384)
```

---

## 2. Configuration Specification

Source of truth: [`src/model/config.py`](src/model/config.py) (`ModelConfig`, frozen dataclass).

| Parameter | Value | Design Rationale |
| :--- | :---: | :--- |
| `n_layers` | `8` | Fixed architecture constraint |
| `d_model` | `512` | Aspect ratio `d/L = 64`; Tensor Core aligned |
| `n_heads` | `8` | `d_head = 64` (optimal SDPA/Flash/cuDNN head dim) |
| `n_kv_heads` | `2` | 4:1 GQA; 4× smaller KV-cache than MHA |
| `d_head` | `64` | `d_model // n_heads` |
| `d_ff` | `1280` | `2.5 × d_model`; largest multiple of 128/256 strictly ≤ 30M |
| `vocab_size` | `16,384` | Power of 2; balances BPE compression vs. embedding budget (28.6%) |
| `max_seq_len` | `2048` | Practical context window for 8 GB VRAM |
| `norm_eps` | `1e-6` | Numerical floor for BF16/FP32 RMSNorm |
| `qk_norm` | `True` | Per-head pre-RoPE RMSNorm on `Q`/`K` (1,024 params total) |
| `tie_word_embeddings` | `True` | Saves `8,388,608` params (untied would be `37.76M`) |
| `bias` | `False` | Bias-free linear projections everywhere |
| `dropout` | `0.0` | Pretraining default (configurable in `[0, 1)`) |
| `rope_base` | `10_000.0` | Standard base for 2048 context |
| `rotary_dim` | `None` (→ `64`) | Full-head RoPE; supports any even partial dim in `(0, d_head]` |
| `rope_scaling_type` | `"none"` | Also supports `"linear"` and `"ntk"` |
| `rope_scaling_factor` | `1.0` | Must be `>= 1.0` |

---

## 3. Parameter Breakdown & Budget Engineering

Computed analytically by [`src/model/params.py`](src/model/params.py) and verified exact against `TransformerLM`:

| Component | Formula | Count | Share |
| :--- | :--- | ---: | ---: |
| `embed_tokens` | $16384 \times 512$ | `8,388,608` | `28.56%` |
| `lm_head` | Tied to `embed_tokens` | `0` | `0.00%` |
| Attention projections (8×) | $8 \times (512^2 + 2 \cdot 512 \cdot 128 + 512^2)$ | `5,242,880` | `17.85%` |
| QK-Norm (8×) | $8 \times (2 \times 64)$ | `1,024` | `0.003%` |
| SwiGLU FFN (8×) | $8 \times (3 \times 512 \times 1280)$ | `15,728,640` | `53.55%` |
| Pre-LN RMSNorms (8×2) | $16 \times 512$ | `8,192` | `0.03%` |
| Final RMSNorm | $512$ | `512` | `0.002%` |
| **TOTAL** | **Unique trainable** | **`29,369,856`** | **`100.00%`** |

### Why This Configuration Won (vs. 8-Layer Alternatives)

| Status | Configuration | Total | Emb % | Attn % | FFN % |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **OK (selected)** | **GQA(8/2), `d=512`, `ff=1280`, `V=16k`** | **`29.370M`** | 28.6% | 17.9% | **53.6%** |
| OK | MHA(8/8), `d=512`, `ff=1024`, `V=16k` | `29.370M` | 28.6% | 28.6% | 42.8% |
| OK | GQA(8/4), `d=512`, `ff=1216`, `V=16k` | `29.632M` | 28.3% | 21.2% | 50.4% |
| OVER | GQA(8/4), `d=512`, `ff=1280`, `V=16k` | `30.418M` | 27.6% | 20.7% | 51.7% |
| OK | GQA(6/2), `d=384`, `ff=1024`, `V=32k` | `25.173M` | 50.0% | 12.5% | 37.5% |
| OVER | Untied primary | `37.758M` | 22.2% | 13.9% | 41.7% |

Compared to the exact-same-size MHA(8/8) config (`29,369,856` params), GQA(8/2) shifts `3.15M` params (`10.7%` of the model) from redundant KV heads into a `+25%` wider SwiGLU FFN and cuts KV-cache by 4× (`8.00 MB` vs. `32.00 MB` at `B=1, T=2048, BF16`).

---

## 4. Component Design & Mathematics

### 4.1 RMSNorm — [`src/model/norm.py`](src/model/norm.py)
$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot \gamma$$
- Implemented via PyTorch's fused `F.rms_norm` kernel (**4.6× faster** than eager RMSNorm, **1.6× faster** than `nn.LayerNorm(bias=False)`).
- Casts `weight` to `x.dtype` when mismatched so mixed-precision runs hit the fused kernel without silent `BF16 -> FP32` promotion.

### 4.2 Rotary Positional Embeddings (RoPE) — [`src/model/rope.py`](src/model/rope.py)
- Inverse frequencies (computed in `float32`): $\omega_i = \theta_{\text{eff}}^{-2i / d_{\text{rot}}}$, $i \in \{0, \dots, d_{\text{rot}}/2 - 1\}$.
- Split-half rotation (Llama/Qwen/OLMo-2 convention):
  $$\text{RoPE}(x, m) = x \odot \cos(m\omega) + \text{rotate\_half}(x) \odot \sin(m\omega), \quad \text{rotate\_half}([x_1, x_2]) = [-x_2, x_1]$$
- Cache stored in `float32` as **non-persistent buffers** (`persistent=False`). Rotation runs in `float32` and casts back to input dtype to preserve vector norms in BF16/FP16.
- Supports contiguous `offset`, 1D `position_ids` `(T,)`, 2D batched `position_ids` `(B, T)`, partial `rotary_dim`, dynamic cache growth past `max_seq_len`, `"linear"` position interpolation, and `"ntk"` base scaling ($\theta' = \theta \cdot s^{d_{\text{rot}}/(d_{\text{rot}}-2)}$).

### 4.3 Grouped-Query Attention + Pre-RoPE QK-Norm — [`src/model/attention.py`](src/model/attention.py)
$$Q = \text{RoPE}(\text{RMSNorm}_Q(x W_Q)), \quad K = \text{RoPE}(\text{RMSNorm}_K(x W_K)), \quad V = x W_V$$
$$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right) V$$
- Applies per-head `RMSNorm` to `Q` and `K` **before** RoPE (Qwen 3 convention) so rotational norm preservation is intact.
- Dispatches `F.scaled_dot_product_attention(..., enable_gqa=True)` for zero-copy KV heads on `CUDNN_ATTENTION` / `FLASH_ATTENTION`.
- **Fast causal path:** `is_causal=True` when `attention_mask is None` (no `T × T` mask allocated).
- **Left-padding NaN guard:** When a `(B, T)` padding mask leaves a query row with zero valid keys, `build_causal_padding_mask` unmasks that row before softmax and zeroes its output afterward (`valid_query_rows`), preventing `NaN` in both forward and backward passes.
- Includes `scaled_dot_product_attention_manual` (`float32` logits/softmax, `use_sdpa=False`) for parity testing and benchmarking.

### 4.4 SwiGLU Feed-Forward Network — [`src/model/ffn.py`](src/model/ffn.py)
$$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\big) W_{\text{down}}$$
- Separate bias-free projections (`gate_proj`, `up_proj`, `down_proj`) matching standard LLM naming and enabling clean per-matrix gradient diagnostics.
- Optional dropout is applied only after `down_proj` (skipped when `dropout=0.0` or eval mode).

### 4.5 Pre-LN Residual Block & Initialization — [`src/model/block.py`](src/model/block.py), [`src/model/transformer.py`](src/model/transformer.py)
$$h = x + \text{Attn}(\text{RMSNorm}(x)), \qquad y = h + \text{SwiGLU}(\text{RMSNorm}(h))$$
- **Weight initialization (`reset_parameters(init_std=0.02)`):**
  - `embed_tokens`, `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj`, untied `lm_head`: $\mathcal{N}(0, 0.02^2)$
  - Residual output projections (`o_proj`, `down_proj`): $\mathcal{N}(0, (0.02 / \sqrt{2L})^2) = \mathcal{N}(0, 0.005^2)$
  - All `RMSNorm` weights: `1.0`
- Weight tying pointer (`self.lm_head.weight = self.embed_tokens.weight`) is preserved across `reset_parameters()` and `state_dict()` save/reload.

---

## 5. Initialization & Gradient-Flow Diagnostics

Generated by [`scripts/analyze_gradients.py`](scripts/analyze_gradients.py) using [`src/model/diagnostics.py`](src/model/diagnostics.py) (single forward + cross-entropy backward pass, **no optimizer steps**, `B=4, T=128`).

![Phase 8 Gradient Flow Diagnostics](reports/gradient_flow.png)

| Configuration | Health (NaN / Van / Exp) | Loss Range | Mean `max/min` Layer Ratio | `embed` Grad Norm |
| :--- | :---: | :---: | :---: | :---: |
| **Depth-scaled FP32** | **5/5 Healthy** | `9.780–9.818` | **`3.154`** | `1.767–2.049` |
| Unscaled FP32 (`0.02` everywhere) | 5/5 Healthy | — | `4.055` | — |
| `qk_norm=False` FP32 (seed 0) | Healthy | `9.810` | `3.296` | — |
| **Depth-scaled CUDA BF16** | **5/5 Healthy** | `9.771–9.823` | **`3.079`** | `1.849–1.907` |

- **Initial loss & logits:** Theoretical $\ln(16384) = 9.7041$, logit std $\sqrt{512} \times 0.02 = 0.4525$; measured logit std `0.4528`, CE loss `9.8144`.
- **Activation RMS (`embed → L0..L7 → final_norm`, Seed 0):**
  - Depth-scaled: `[0.020, 0.031, 0.042, 0.053, 0.065, 0.077, 0.088, 0.100, 0.109, 1.000]`
  - Unscaled: `[0.020, 0.098, 0.158, 0.223, 0.288, 0.342, 0.394, 0.436, 0.478, 1.000]`
- **Why L0 → L7 gradients slope ~3.1× at step 0:** Because `embed_tokens` starts at `RMS = 0.020` and grows to `0.109` by `L7`, `RMSNorm` scales backward gradients inversely with residual RMS. Depth scaling reduces this slope vs. unscaled (`3.15×` vs. `4.06×`) and keeps residual growth 4.4× flatter. Zero dead, vanishing (`<1e-6`), exploding (`>100`), or non-finite parameters exist in any layer or submodule.

---

## 6. Performance & Memory Profile (RTX 5050 Laptop GPU)

Measured via [`scripts/profile_model.py`](scripts/profile_model.py) (raw data: [`reports/profile_metrics.json`](reports/profile_metrics.json)).

### Parameter & Estimated Optimizer Memory
- BF16 weights: **`56.02 MB`** | FP32 weights: **`112.04 MB`** | Est. mixed-precision AdamW state (~16 B/param): **`448.1 MB`**

### Forward/Backward Sweep (CUDA BF16)

| `B` | `T` | Fwd ms | Bwd ms | Total ms | tok/s | Act MB | Peak MB |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `512` | `3.64` | `7.46` | `11.11` | `46,102` | `167.8` | `279.9` |
| `2` | `512` | `5.32` | `14.53` | `19.86` | `51,568` | `387.1` | `499.2` |
| `1` | `1024` | `5.60` | `14.94` | `20.54` | `49,861` | `389.1` | `501.2` |
| `2` | `1024` | `11.76` | `33.12` | `44.88` | `45,629` | `771.8` | `883.8` |
| `1` | `2048` | `12.85` | `37.68` | `50.53` | `40,528` | `775.8` | `887.8` |
| `2` | `2048` | `25.34` | `82.65` | `107.98` | `37,932` | `1,523.0` | `1,635.1` |
| **`4`** | **`2048`** | `59.38` | `166.47` | `225.85` | `36,272` | `3,029.6` | **`3,141.6`** |

Recommended micro-batch ceiling on 7.53 GiB VRAM: **`B=4, T=2048`** (`~3.6 GB` total incl. AdamW state) with gradient accumulation for larger effective batches.

### Attention Backend Comparison (`B=2, T=1024, H=8/2, D=64, BF16`)

| Backend | Forward Latency | Peak Extra Mem |
| :--- | :---: | :---: |
| **`CUDNN (enable_gqa)`** | **`0.142 ms`** | **`2.00 MB`** |
| `EFFICIENT (repeat_kv)` | `0.233 ms` | `2.00 MB` |
| `FLASH (enable_gqa)` | `0.239 ms` | `2.06 MB` |
| `Manual FP32 softmax` | `3.824 ms` | `141.02 MB` |
| `MATH (enable_gqa)` | `4.234 ms` | `166.02 MB` |

### Component Forward Breakdown (`B=2, T=1024, BF16`)
- `attn_8x`: `3.866 ms` (**41.6%**) — pure SDPA is `~1.14 ms`; remaining `~2.73 ms` is projections, QK-Norm, and FP32 RoPE.
- `ffn_8x`: `3.135 ms` (**33.7%**)
- `lm_head`: `2.018 ms` (**21.7%**)
- `norms_17x`: `0.248 ms` (**2.7%**) | `embed_tokens`: `0.023 ms` (`0.2%`) | `rope`: `0.007 ms` (`0.1%`)

---

## 7. Repository Layout & Verification Status

```text
├── pyproject.toml                 # Minimal deps (torch>=2.1) & pytest config
├── src/model/
│   ├── __init__.py                # Public package exports
│   ├── config.py                  # Frozen ModelConfig + invariant validation
│   ├── rope.py                    # RotaryEmbedding & apply_rotary_pos_emb
│   ├── norm.py                    # Fused RMSNorm
│   ├── attention.py               # GroupedQueryAttention, masks, manual ref
│   ├── ffn.py                     # Bias-free SwiGLU
│   ├── block.py                   # Pre-LN TransformerBlock + depth-scaled init
│   ├── transformer.py             # Complete 8-layer TransformerLM
│   ├── params.py                  # Analytical parameter calculator & verifier
│   └── diagnostics.py             # Pure-PyTorch gradient-flow diagnostics
├── scripts/
│   ├── analyze_gradients.py       # Phase 8 multi-seed report & plot generator
│   └── profile_model.py           # Phase 10 RTX 5050 GPU profiler
├── reports/
│   ├── gradient_flow.png          # 4-panel Phase 8 visualization
│   └── profile_metrics.json       # Raw Phase 10 profiling output
└── tests/                         # 71/71 unit & integration tests passing
    ├── test_rope.py               # 15 tests
    ├── test_attention.py          # 11 tests
    ├── test_ffn.py                # 8 tests
    ├── test_block.py              # 6 tests
    ├── test_params.py             # 11 tests
    ├── test_diagnostics.py        # 3 tests
    ├── test_transformer.py        # 5 tests
    └── test_architecture.py       # 12 tests
```

---

## 8. Model Interface Contract (for Data / Training Teammate)

- **Input tensor:** `input_ids` — shape `(B, T)`, dtype `torch.long` (`int64`, or `int32`), values in `[0, 16383]`, `1 <= T <= 2048`.
- **Optional `attention_mask`:** shape `(B, T)`, `bool` or `0/1` (`True`/`1` = valid token, `False`/`0` = pad). Both right- and left-padding are NaN-safe. Pass `None` for unpadded/packed batches to use the fastest `is_causal=True` Flash/cuDNN path.
- **Optional `position_ids`:** shape `(T,)` or `(B, T)` integer positions (for packed sequences or decoding offsets).
- **Output tensor:** `logits` — shape `(B, T, 16384)`, matching model compute dtype.
- **Loss computation (caller side):**
  ```python
  logits = model(input_ids, attention_mask=attention_mask)
  loss = F.cross_entropy(
      logits[:, :-1, :].float().reshape(-1, config.vocab_size),
      labels[:, 1:].reshape(-1),
      ignore_index=pad_token_id,  # e.g. -100
  )
  ```
- **Reproducibility:** Call `torch.manual_seed(seed)` immediately before `TransformerLM(config)` for bitwise-identical initialization. *(Note: calling `reset_parameters()` alone uses a different RNG offset than `__init__` because `nn.Embedding`/`nn.Linear` advance the RNG during construction.)*

---

## 9. Known Limitations & Pending Items

- **Phase 11 (Dataset Pipeline Integration):** Interface contract is documented above, but formal synthetic-batch integration tests and finalized tokenizer `pad_token_id` / `bos_token_id` / `eos_token_id` constants are not yet implemented.
- **No KV cache yet:** `TransformerLM.forward()` supports `position_ids` and RoPE offsets, but incremental KV-cache decoding is not implemented (training-first scope).
- **Uncompiled eager throughput:** `torch.compile` and fused/chunked cross-entropy (to cut the `512 MB` FP32 logits copy at `B=4, T=2048`) have not been benchmarked yet.
- **Untrained:** No training loop or optimizer steps have been executed; all diagnostics reflect step-0 architecture behavior.
