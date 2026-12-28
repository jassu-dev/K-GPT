import torch
import torch.nn.functional as F
from torch import Tensor, nn

from model.block import TransformerBlock
from model.config import ModelConfig
from model.kv_cache import KVCache
from model.norm import RMSNorm
from model.rope import RotaryEmbedding


class TransformerLM(nn.Module):
    """8-layer modern causal decoder-only Transformer language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(
            rotary_dim=config.resolved_rotary_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_base,
            scaling_type=config.rope_scaling_type,
            scaling_factor=config.rope_scaling_factor,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.reset_parameters()

    def reset_parameters(self, init_std: float = 0.02) -> None:
        """Initialize embeddings, depth-scaled transformer blocks, norms, and head."""
        if init_std <= 0:
            raise ValueError(f"init_std must be positive, got {init_std}")
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=init_std)
        for block in self.blocks:
            block.reset_parameters(init_std=init_std)
        nn.init.ones_(self.norm.weight)
        if not self.config.tie_word_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=init_std)

    def forward(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        use_sdpa: bool = True,
        kv_cache: KVCache | None = None,
        logits_to_keep: int | None = None,
        return_hidden: bool = False,
    ) -> Tensor:
        """Compute next-token logits of shape (batch, out_len, vocab_size).

        Args:
            input_ids: Integer token IDs of shape ``(batch, seq_len)``.
            attention_mask: Optional bool/0-1 token validity mask of shape
                ``(batch, k_len)`` where ``k_len = kv_cache.seq_len + seq_len``.
            position_ids: Optional 1D ``(seq_len,)`` or 2D ``(batch, seq_len)`` positions.
            use_sdpa: Use PyTorch fused SDPA when True, manual FP32 reference otherwise.
            kv_cache: Optional pre-allocated ``KVCache`` for incremental decoding.
            logits_to_keep: If set, project only the last ``logits_to_keep`` positions
                through ``lm_head`` (useful during prefill to avoid wasted compute).
        """
        if input_ids.ndim != 2:
            raise ValueError(
                f"Expected 2D input_ids (batch, seq_len), got {tuple(input_ids.shape)}"
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"input_ids must have integer dtype (int32 or int64), got {input_ids.dtype}"
            )
        _, seq_len = input_ids.shape
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if logits_to_keep is not None and logits_to_keep <= 0:
            raise ValueError(f"logits_to_keep must be positive, got {logits_to_keep}")

        start_pos = 0 if kv_cache is None else kv_cache.seq_len
        if kv_cache is not None and start_pos + seq_len > kv_cache.max_seq_len:
            raise ValueError(
                f"Total sequence length ({start_pos + seq_len}) exceeds kv_cache.max_seq_len "
                f"({kv_cache.max_seq_len})"
            )
        if (
            self.config.rope_scaling_type == "none"
            and position_ids is None
            and start_pos + seq_len > self.config.max_seq_len
        ):
            raise ValueError(
                f"seq_len ({start_pos + seq_len}) exceeds max_seq_len ({self.config.max_seq_len}) "
                "with rope_scaling_type='none'"
            )

        x = self.embed_tokens(input_ids)
        if self.config.dropout > 0.0 and self.training:
            x = F.dropout(x, p=self.config.dropout, training=True)

        if position_ids is not None:
            cos, sin = self.rope(seq_len, position_ids=position_ids)
        else:
            cos, sin = self.rope(seq_len, offset=start_pos)

        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                cos,
                sin,
                attention_mask=attention_mask,
                use_sdpa=use_sdpa,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
            )

        if kv_cache is not None:
            kv_cache.advance(seq_len)

        x = self.norm(x)
        if logits_to_keep is not None and logits_to_keep < x.shape[1]:
            x = x[:, -logits_to_keep:, :]
        if return_hidden:
            return x
        return self.lm_head(x)
