from __future__ import annotations

import math

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from model.config import ModelConfig
from model.kernels import fused_apply_rotary_pos_emb
from model.norm import RMSNorm
from model.rope import apply_rotary_pos_emb

if TYPE_CHECKING:
    from model.kv_cache import KVCache


def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """Expand KV heads (B, H_kv, T, D) -> (B, H_kv * n_rep, T, D) without copying when n_rep == 1."""
    if n_rep == 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def build_causal_padding_mask(
    attention_mask: Tensor,
    q_len: int,
    k_len: int,
) -> tuple[Tensor, Tensor]:
    """Combine causal constraint with a (B, k_len) token-validity mask.

    Args:
        attention_mask: Boolean or 0/1 tensor of shape (B, k_len); True/1 = valid token.
        q_len: Number of query tokens (must be <= k_len).
        k_len: Number of key/value tokens.

    Returns:
        safe_mask: Boolean mask (B, 1, q_len, k_len) safe for softmax (no all-False rows).
        valid_query_rows: Boolean mask (B, 1, q_len, 1) marking rows with >= 1 valid key.
    """
    if attention_mask.ndim != 2 or attention_mask.shape[1] != k_len:
        raise ValueError(
            f"attention_mask must have shape (batch, {k_len}), got {tuple(attention_mask.shape)}"
        )
    if q_len > k_len:
        raise ValueError(f"q_len ({q_len}) cannot exceed k_len ({k_len})")

    device = attention_mask.device
    key_valid = attention_mask.to(torch.bool)[:, None, None, :]  # (B, 1, 1, k_len)
    # Offset allows incremental decoding (q_len < k_len) where queries sit at the tail.
    offset = k_len - q_len
    q_pos = torch.arange(offset, k_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    causal = (k_pos <= q_pos)[None, None, :, :]  # (1, 1, q_len, k_len)

    mask = causal & key_valid
    valid_query_rows = mask.any(dim=-1, keepdim=True)
    # Unmask fully-blocked rows (e.g. left padding) so softmax never yields NaN grads;
    # caller zeroes their outputs via valid_query_rows.
    safe_mask = mask | ~valid_query_rows
    return safe_mask, valid_query_rows


def scaled_dot_product_attention_manual(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    attn_mask: Tensor | None = None,
    is_causal: bool = False,
    dropout_p: float = 0.0,
    training: bool = False,
) -> Tensor:
    """Reference SDPA in float32 softmax precision for correctness & stability checks."""
    if is_causal and attn_mask is not None:
        raise ValueError("Pass either is_causal=True or attn_mask, not both")

    b, h_q, q_len, d_head = q.shape
    h_kv = k.shape[1]
    k_len = k.shape[2]
    if h_q % h_kv != 0:
        raise ValueError(f"n_heads ({h_q}) must be divisible by n_kv_heads ({h_kv})")

    k_rep = repeat_kv(k, h_q // h_kv)
    v_rep = repeat_kv(v, h_q // h_kv)

    scale = 1.0 / math.sqrt(d_head)
    scores = torch.matmul(q.to(torch.float32), k_rep.to(torch.float32).transpose(-2, -1)) * scale

    if is_causal:
        offset = k_len - q_len
        q_pos = torch.arange(offset, k_len, device=q.device)[:, None]
        k_pos = torch.arange(k_len, device=q.device)[None, :]
        causal = k_pos <= q_pos
        scores = scores.masked_fill(~causal, float("-inf"))
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask.to(torch.float32)

    probs = F.softmax(scores, dim=-1)
    if dropout_p > 0.0 and training:
        probs = F.dropout(probs, p=dropout_p, training=True)

    return torch.matmul(probs, v_rep.to(torch.float32)).to(q.dtype)


class GroupedQueryAttention(nn.Module):
    """Bias-free Grouped-Query Attention with optional pre-RoPE per-head QK-Norm."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_head = config.d_head
        self.use_gqa = self.n_kv_heads != self.n_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.d_head, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.d_head, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.d_head, bias=config.bias)
        self.o_proj = nn.Linear(config.n_heads * self.d_head, config.d_model, bias=config.bias)

        if config.qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.d_head, eps=config.norm_eps)
            self.k_norm: RMSNorm | None = RMSNorm(self.d_head, eps=config.norm_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(
        self,
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        attention_mask: Tensor | None = None,
        use_sdpa: bool = True,
        kv_cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> Tensor:
        """Compute causal self-attention over (batch, seq_len, d_model)."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected x of shape (batch, seq_len, {self.d_model}), got {tuple(x.shape)}"
            )

        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.d_head).transpose(1, 2)

        # Qwen-3 convention: per-head RMSNorm before RoPE so rotation norms stay preserved.
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = fused_apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(layer_idx, k, v)
        k_len = k.shape[2]

        dropout_p = self.dropout if self.training else 0.0
        valid_query_rows: Tensor | None = None

        if attention_mask is None:
            if k_len == t:
                # Standard prefill / training path: top-left causal masking matches.
                if use_sdpa:
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        is_causal=True,
                        dropout_p=dropout_p,
                        enable_gqa=self.use_gqa,
                    )
                else:
                    out = scaled_dot_product_attention_manual(
                        q, k, v, is_causal=True, dropout_p=dropout_p, training=self.training
                    )
            elif t == 1:
                # Single-token incremental decode: all cached keys are in the past.
                if use_sdpa:
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        is_causal=False,
                        dropout_p=dropout_p,
                        enable_gqa=self.use_gqa,
                    )
                else:
                    out = scaled_dot_product_attention_manual(
                        q, k, v, is_causal=False, dropout_p=dropout_p, training=self.training
                    )
            else:
                # Multi-token chunked decode (t > 1, k_len > t): bottom-right causal mask.
                offset = k_len - t
                q_pos = torch.arange(offset, k_len, device=q.device)[:, None]
                k_pos = torch.arange(k_len, device=q.device)[None, :]
                causal_mask = (k_pos <= q_pos)[None, None, :, :]
                if use_sdpa:
                    out = F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        attn_mask=causal_mask,
                        dropout_p=dropout_p,
                        enable_gqa=self.use_gqa,
                    )
                else:
                    out = scaled_dot_product_attention_manual(
                        q, k, v, attn_mask=causal_mask, dropout_p=dropout_p, training=self.training
                    )
        else:
            if attention_mask.shape[0] != b:
                raise ValueError(
                    f"attention_mask batch ({attention_mask.shape[0]}) != input batch ({b})"
                )
            safe_mask, valid_query_rows = build_causal_padding_mask(
                attention_mask, q_len=t, k_len=k_len
            )
            if use_sdpa:
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=safe_mask,
                    dropout_p=dropout_p,
                    enable_gqa=self.use_gqa,
                )
            else:
                out = scaled_dot_product_attention_manual(
                    q, k, v, attn_mask=safe_mask, dropout_p=dropout_p, training=self.training
                )

        if valid_query_rows is not None:
            out = out * valid_query_rows.to(out.dtype)

        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.o_proj(out)
