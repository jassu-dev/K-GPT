from dataclasses import dataclass
from typing import Literal

RoPEScalingType = Literal["none", "linear", "ntk"]


@dataclass(frozen=True)
class ModelConfig:
    """Centralized configuration for the 8-layer 20-30M decoder Transformer."""

    vocab_size: int = 16_384
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1280
    max_seq_len: int = 2048
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_word_embeddings: bool = True
    bias: bool = False
    dropout: float = 0.0

    # RoPE settings
    rope_base: float = 10_000.0
    rotary_dim: int | None = None
    rope_scaling_type: RoPEScalingType = "none"
    rope_scaling_factor: float = 1.0

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")
        if self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("n_heads and n_kv_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.norm_eps <= 0:
            raise ValueError(f"norm_eps must be positive, got {self.norm_eps}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.rope_base <= 0:
            raise ValueError(f"rope_base must be positive, got {self.rope_base}")

        head_dim = self.d_model // self.n_heads
        rot_dim = head_dim if self.rotary_dim is None else self.rotary_dim
        if rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
            raise ValueError(
                f"rotary_dim ({rot_dim}) must be an even integer in (0, head_dim={head_dim}]"
            )
        if self.rope_scaling_type not in ("none", "linear", "ntk"):
            raise ValueError(f"Unknown rope_scaling_type: {self.rope_scaling_type!r}")
        if self.rope_scaling_factor < 1.0:
            raise ValueError(
                f"rope_scaling_factor must be >= 1.0, got {self.rope_scaling_factor}"
            )
        if self.rope_scaling_type == "ntk" and rot_dim <= 2:
            raise ValueError("NTK scaling requires rotary_dim > 2")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def resolved_rotary_dim(self) -> int:
        return self.d_head if self.rotary_dim is None else self.rotary_dim

    @property
    def kv_group_size(self) -> int:
        return self.n_heads // self.n_kv_heads
