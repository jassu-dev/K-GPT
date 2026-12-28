import torch
from torch import Tensor, nn

from model.config import RoPEScalingType


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the last dimension using the split-half convention: [-x2, x1]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply rotary embeddings to Q and K, supporting partial rotary dimensions.

    Expected shapes:
        q:   (batch, n_heads, seq_len, d_head)
        k:   (batch, n_kv_heads, seq_len, d_head)
        cos: broadcastable to (batch, 1, seq_len, rotary_dim)
        sin: broadcastable to (batch, 1, seq_len, rotary_dim)

    Rotation arithmetic runs in float32 to preserve vector norms in BF16/FP16.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D q and k tensors, got {q.ndim}D and {k.ndim}D")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(
            f"q and k must share d_head, got {q.shape[-1]} and {k.shape[-1]}"
        )
    if cos.shape != sin.shape:
        raise ValueError(f"cos and sin shape mismatch: {cos.shape} vs {sin.shape}")

    rot_dim = cos.shape[-1]
    d_head = q.shape[-1]
    if rot_dim % 2 != 0 or rot_dim <= 0 or rot_dim > d_head:
        raise ValueError(
            f"rotary_dim ({rot_dim}) must be an even integer in (0, d_head={d_head}]"
        )

    cos_f = cos.to(device=q.device, dtype=torch.float32)
    sin_f = sin.to(device=q.device, dtype=torch.float32)

    q_dtype, k_dtype = q.dtype, k.dtype
    if rot_dim == d_head:
        q_f = q.to(torch.float32)
        k_f = k.to(torch.float32)
        q_rot = (q_f * cos_f + rotate_half(q_f) * sin_f).to(q_dtype)
        k_rot = (k_f * cos_f + rotate_half(k_f) * sin_f).to(k_dtype)
        return q_rot, k_rot

    q_rot_part = q[..., :rot_dim].to(torch.float32)
    k_rot_part = k[..., :rot_dim].to(torch.float32)
    q_rot_part = (q_rot_part * cos_f + rotate_half(q_rot_part) * sin_f).to(q_dtype)
    k_rot_part = (k_rot_part * cos_f + rotate_half(k_rot_part) * sin_f).to(k_dtype)

    return (
        torch.cat((q_rot_part, q[..., rot_dim:]), dim=-1),
        torch.cat((k_rot_part, k[..., rot_dim:]), dim=-1),
    )


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (RoPE) with float32 cache.

    Supports:
    - Configurable rotary_dim (full or partial RoPE)
    - Contiguous offsets (e.g. KV-cache decoding) and arbitrary 1D/2D position_ids
    - Dynamic cache growth beyond max_seq_len
    - Optional linear position interpolation or NTK-aware base scaling
    """

    def __init__(
        self,
        rotary_dim: int,
        max_seq_len: int = 2048,
        base: float = 10_000.0,
        scaling_type: RoPEScalingType = "none",
        scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be a positive even integer, got {rotary_dim}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")
        if scaling_type not in ("none", "linear", "ntk"):
            raise ValueError(f"Unknown scaling_type: {scaling_type!r}")
        if scaling_factor < 1.0:
            raise ValueError(f"scaling_factor must be >= 1.0, got {scaling_factor}")
        if scaling_type == "ntk" and rotary_dim <= 2:
            raise ValueError("NTK scaling requires rotary_dim > 2")

        self.rotary_dim = rotary_dim
        self.max_seq_len = max_seq_len
        self.base = float(base)
        self.scaling_type = scaling_type
        self.scaling_factor = float(scaling_factor)

        effective_base = self.base
        if self.scaling_type == "ntk" and self.scaling_factor > 1.0:
            effective_base = self.base * (
                self.scaling_factor ** (rotary_dim / (rotary_dim - 2))
            )
        self.effective_base = effective_base

        inv_freq = 1.0 / (
            effective_base
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len)

    def _compute_cos_sin(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        pos = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        if self.scaling_type == "linear" and self.scaling_factor > 1.0:
            pos = pos / self.scaling_factor
        freqs = pos.unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        cos, sin = self._compute_cos_sin(positions)
        self.cos_cached = cos
        self.sin_cached = sin

    def forward(
        self,
        seq_len: int,
        *,
        offset: int = 0,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return (cos, sin) broadcastable to (batch, 1, seq_len, rotary_dim)."""
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        if position_ids is not None:
            if offset != 0:
                raise ValueError("Pass either offset or position_ids, not both")
            if position_ids.ndim == 1:
                if position_ids.shape[0] != seq_len:
                    raise ValueError(
                        f"1D position_ids length ({position_ids.shape[0]}) != seq_len ({seq_len})"
                    )
                cos, sin = self._compute_cos_sin(position_ids)
                return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
            if position_ids.ndim == 2:
                if position_ids.shape[1] != seq_len:
                    raise ValueError(
                        f"2D position_ids seq dim ({position_ids.shape[1]}) != seq_len ({seq_len})"
                    )
                cos, sin = self._compute_cos_sin(position_ids)
                return cos.unsqueeze(1), sin.unsqueeze(1)
            raise ValueError(
                f"position_ids must be 1D or 2D, got {position_ids.ndim}D"
            )

        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")

        end = offset + seq_len
        if end > self.cos_cached.shape[0]:
            self._build_cache(end)

        cos = self.cos_cached[offset:end].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[offset:end].unsqueeze(0).unsqueeze(0)
        return cos, sin
