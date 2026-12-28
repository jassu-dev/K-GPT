from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from model.attention import GroupedQueryAttention
from model.config import ModelConfig
from model.ffn import SwiGLU
from model.norm import RMSNorm

if TYPE_CHECKING:
    from model.kv_cache import KVCache


class TransformerBlock(nn.Module):
    """Pre-LN Transformer decoder block: RMSNorm -> GQA -> Add -> RMSNorm -> SwiGLU -> Add."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.n_layers = config.n_layers
        self.dropout = config.dropout

        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def reset_parameters(self, init_std: float = 0.02) -> None:
        """Apply GPT-2/Megatron depth-scaled initialization to residual output projections."""
        if init_std <= 0:
            raise ValueError(f"init_std must be positive, got {init_std}")
        residual_std = init_std / math.sqrt(2.0 * self.n_layers)

        for linear in (
            self.attn.q_proj,
            self.attn.k_proj,
            self.attn.v_proj,
            self.ffn.gate_proj,
            self.ffn.up_proj,
        ):
            nn.init.normal_(linear.weight, mean=0.0, std=init_std)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

        for residual_linear in (self.attn.o_proj, self.ffn.down_proj):
            nn.init.normal_(residual_linear.weight, mean=0.0, std=residual_std)
            if residual_linear.bias is not None:
                nn.init.zeros_(residual_linear.bias)

        nn.init.ones_(self.attn_norm.weight)
        nn.init.ones_(self.ffn_norm.weight)
        if self.attn.q_norm is not None:
            nn.init.ones_(self.attn.q_norm.weight)
        if self.attn.k_norm is not None:
            nn.init.ones_(self.attn.k_norm.weight)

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
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected x of shape (batch, seq_len, {self.d_model}), got {tuple(x.shape)}"
            )
        attn_out = self.attn(
            self.attn_norm(x),
            cos,
            sin,
            attention_mask=attention_mask,
            use_sdpa=use_sdpa,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
        )
        if self.dropout > 0.0 and self.training:
            attn_out = F.dropout(attn_out, p=self.dropout, training=True)
        h = x + attn_out
        return h + self.ffn(self.ffn_norm(h))
