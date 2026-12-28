from dataclasses import dataclass

from torch import nn

from model.config import ModelConfig

DEFAULT_MIN_PARAMS = 20_000_000
DEFAULT_MAX_PARAMS = 30_000_000


@dataclass(frozen=True)
class ParameterBreakdown:
    """Exact component-wise parameter allocation for a TransformerLM config."""

    embed_tokens: int
    lm_head: int
    attn_projections_per_layer: int
    qk_norm_per_layer: int
    ffn_per_layer: int
    block_norms_per_layer: int
    n_layers: int
    final_norm: int

    @property
    def attn_per_layer(self) -> int:
        return self.attn_projections_per_layer + self.qk_norm_per_layer

    @property
    def per_layer(self) -> int:
        return self.attn_per_layer + self.ffn_per_layer + self.block_norms_per_layer

    @property
    def trunk(self) -> int:
        return self.n_layers * self.per_layer + self.final_norm

    @property
    def total(self) -> int:
        return self.embed_tokens + self.lm_head + self.trunk

    def in_budget(
        self,
        min_params: int = DEFAULT_MIN_PARAMS,
        max_params: int = DEFAULT_MAX_PARAMS,
    ) -> bool:
        return min_params <= self.total <= max_params

    def format_report(self) -> str:
        t = self.total
        pct = lambda n: 100.0 * n / t
        lines = [
            f"embed_tokens:   {self.embed_tokens:>10,} ({pct(self.embed_tokens):5.2f}%)",
            f"lm_head:        {self.lm_head:>10,} ({pct(self.lm_head):5.2f}%)",
            f"attn ({self.n_layers}x):     {self.n_layers * self.attn_per_layer:>10,} ({pct(self.n_layers * self.attn_per_layer):5.2f}%)"
            f"  [proj={self.attn_projections_per_layer:,}/L, qk_norm={self.qk_norm_per_layer:,}/L]",
            f"ffn  ({self.n_layers}x):     {self.n_layers * self.ffn_per_layer:>10,} ({pct(self.n_layers * self.ffn_per_layer):5.2f}%)"
            f"  [{self.ffn_per_layer:,}/L]",
            f"norms ({self.n_layers}x2+1): {self.n_layers * self.block_norms_per_layer + self.final_norm:>10,} "
            f"({pct(self.n_layers * self.block_norms_per_layer + self.final_norm):5.2f}%)",
            f"TOTAL:          {t:>10,} ({t / 1e6:.3f}M)",
        ]
        return "\n".join(lines)


def calculate_parameters(config: ModelConfig) -> ParameterBreakdown:
    """Compute exact unique trainable parameter counts from ModelConfig without allocation."""
    d = config.d_model
    d_h = config.d_head
    q_dim = config.n_heads * d_h
    kv_dim = config.n_kv_heads * d_h

    embed_tokens = config.vocab_size * d
    lm_head = 0 if config.tie_word_embeddings else config.vocab_size * d

    attn_proj = d * q_dim + 2 * d * kv_dim + q_dim * d
    if config.bias:
        attn_proj += q_dim + 2 * kv_dim + d
    qk_norm = 2 * d_h if config.qk_norm else 0

    ffn = 3 * d * config.d_ff
    if config.bias:
        ffn += 2 * config.d_ff + d

    block_norms = 2 * d
    final_norm = d

    return ParameterBreakdown(
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        attn_projections_per_layer=attn_proj,
        qk_norm_per_layer=qk_norm,
        ffn_per_layer=ffn,
        block_norms_per_layer=block_norms,
        n_layers=config.n_layers,
        final_norm=final_norm,
    )


def count_trainable_parameters(module: nn.Module) -> int:
    """Count unique trainable parameters (tied weights are counted once)."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def verify_parameter_count(model: nn.Module, config: ModelConfig) -> ParameterBreakdown:
    """Assert that a model's actual trainable parameter count equals the formula."""
    breakdown = calculate_parameters(config)
    actual = count_trainable_parameters(model)
    if actual != breakdown.total:
        raise ValueError(
            f"Parameter mismatch: actual trainable={actual:,} != analytical={breakdown.total:,}"
        )
    return breakdown
