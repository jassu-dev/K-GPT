from __future__ import annotations

import torch
from torch import Tensor

from model.config import ModelConfig


class KVCache:
    """Pre-allocated static key-value cache for incremental decoder inference.

    Each layer stores tensors of shape ``(batch_size, n_kv_heads, max_seq_len, d_head)``.
    The shared logical sequence cursor ``seq_len`` is advanced once per forward pass
    *after* all layers have written their slice, keeping layer states consistent.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        n_layers: int,
        n_kv_heads: int,
        max_seq_len: int,
        d_head: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {n_layers}")
        if n_kv_heads <= 0:
            raise ValueError(f"n_kv_heads must be positive, got {n_kv_heads}")
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
        if d_head <= 0:
            raise ValueError(f"d_head must be positive, got {d_head}")

        self.batch_size = batch_size
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len
        self.d_head = d_head
        self.device = torch.device(device)
        self.dtype = dtype

        cache_shape = (batch_size, n_kv_heads, max_seq_len, d_head)
        self.k_cache: list[Tensor] = [
            torch.zeros(cache_shape, device=self.device, dtype=self.dtype)
            for _ in range(n_layers)
        ]
        self.v_cache: list[Tensor] = [
            torch.zeros(cache_shape, device=self.device, dtype=self.dtype)
            for _ in range(n_layers)
        ]
        self._seq_len: int = 0

    @classmethod
    def from_config(
        cls,
        config: ModelConfig,
        batch_size: int,
        *,
        max_seq_len: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> KVCache:
        """Construct a cache matching a ``ModelConfig``."""
        return cls(
            batch_size=batch_size,
            n_layers=config.n_layers,
            n_kv_heads=config.n_kv_heads,
            max_seq_len=config.max_seq_len if max_seq_len is None else max_seq_len,
            d_head=config.d_head,
            device=device,
            dtype=dtype,
        )

    @property
    def seq_len(self) -> int:
        """Number of tokens currently committed to the cache."""
        return self._seq_len

    def reset(self) -> None:
        """Reset the logical sequence length to 0 without reallocating buffers."""
        self._seq_len = 0

    def advance(self, num_tokens: int) -> None:
        """Commit ``num_tokens`` newly written positions across all layers."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        new_len = self._seq_len + num_tokens
        if new_len > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: {self._seq_len} + {num_tokens} > max_seq_len ({self.max_seq_len})"
            )
        self._seq_len = new_len

    def update(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write new K/V tensors for ``layer_idx`` at ``self.seq_len`` and return full history.

        Args:
            layer_idx: Transformer layer index in ``[0, n_layers)``.
            k: New keys of shape ``(batch_size, n_kv_heads, t, d_head)``.
            v: New values of shape ``(batch_size, n_kv_heads, t, d_head)``.

        Returns:
            Tuple ``(k_all, v_all)`` sliced to ``[..., : self.seq_len + t, :]``.
        """
        if not (0 <= layer_idx < self.n_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.n_layers})")
        if k.shape != v.shape:
            raise ValueError(f"k and v shape mismatch: {tuple(k.shape)} vs {tuple(v.shape)}")
        if k.ndim != 4:
            raise ValueError(f"Expected 4D k/v tensors, got {k.ndim}D")

        b, h_kv, t, d = k.shape
        if b != self.batch_size or h_kv != self.n_kv_heads or d != self.d_head:
            raise ValueError(
                f"k/v shape {(b, h_kv, d)} does not match cache "
                f"({self.batch_size}, {self.n_kv_heads}, {self.d_head})"
            )

        start = self._seq_len
        end = start + t
        if end > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow at layer {layer_idx}: "
                f"start={start}, new_tokens={t}, max_seq_len={self.max_seq_len}"
            )

        k_buf = self.k_cache[layer_idx]
        v_buf = self.v_cache[layer_idx]
        k_buf[:, :, start:end, :] = k.to(device=k_buf.device, dtype=k_buf.dtype)
        v_buf[:, :, start:end, :] = v.to(device=v_buf.device, dtype=v_buf.dtype)

        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def memory_bytes(self) -> int:
        """Total buffer memory occupied by K and V caches in bytes."""
        return sum(t.numel() * t.element_size() for t in self.k_cache) + sum(
            t.numel() * t.element_size() for t in self.v_cache
        )
