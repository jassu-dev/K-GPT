from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class BinaryTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Memory-mapped binary token dataset (``uint16`` or ``uint32`` flat token IDs).

    Each item returns ``(x, y)`` where ``x = tokens[i : i + seq_len]`` and
    ``y = tokens[i + 1 : i + seq_len + 1]`` with dtype ``torch.long``.
    """

    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        *,
        dtype: Literal["uint16", "uint32"] = "uint16",
        mode: Literal["random", "sequential"] = "random",
        seed: int = 0,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if mode not in ("random", "sequential"):
            raise ValueError(f"Unknown mode: {mode!r}")

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Token binary file not found: {self.path}")

        self.seq_len = seq_len
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        self.mode = mode
        self.seed = seed

        # Determine token count without keeping the memmap open across forks.
        itemsize = np.dtype(self.np_dtype).itemsize
        file_bytes = self.path.stat().st_size
        if file_bytes % itemsize != 0:
            raise ValueError(
                f"File size ({file_bytes} B) is not divisible by {dtype} itemsize ({itemsize} B)"
            )
        self.num_tokens = file_bytes // itemsize
        if self.num_tokens <= seq_len:
            raise ValueError(
                f"Dataset ({self.num_tokens} tokens) must be larger than seq_len ({seq_len})"
            )

        self._memmap: np.memmap | None = None
        self._num_chunks = (self.num_tokens - 1) // self.seq_len

    def _get_data(self) -> np.memmap:
        if self._memmap is None:
            self._memmap = np.memmap(self.path, dtype=self.np_dtype, mode="r")
        return self._memmap

    def __len__(self) -> int:
        return self._num_chunks

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        data = self._get_data()
        max_start = self.num_tokens - self.seq_len - 1
        if self.mode == "random":
            start = int(torch.randint(0, max_start + 1, (1,)).item())
        else:
            start = min(index * self.seq_len, max_start)

        chunk = np.asarray(data[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class SyntheticTokenDataset(Dataset[tuple[Tensor, Tensor]]):
    """Deterministic in-memory token dataset for smoke tests and benchmarking."""

    def __init__(
        self,
        num_tokens: int,
        seq_len: int,
        vocab_size: int,
        *,
        seed: int = 0,
    ) -> None:
        if num_tokens <= seq_len:
            raise ValueError(
                f"num_tokens ({num_tokens}) must be greater than seq_len ({seq_len})"
            )
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")

        self.seq_len = seq_len
        self.vocab_size = vocab_size
        gen = torch.Generator().manual_seed(seed)
        self.tokens = torch.randint(0, vocab_size, (num_tokens,), dtype=torch.long, generator=gen)
        self._num_chunks = (num_tokens - 1) // seq_len

    def __len__(self) -> int:
        return self._num_chunks

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        max_start = self.tokens.numel() - self.seq_len - 1
        start = min(index * self.seq_len, max_start)
        chunk = self.tokens[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


def create_dataloader(
    dataset: Dataset[tuple[Tensor, Tensor]],
    *,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = True,
) -> DataLoader[tuple[Tensor, Tensor]]:
    """Create a configured PyTorch DataLoader for language modeling."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    # If dataset has fewer items than batch_size, avoid returning an empty loader.
    effective_drop_last = drop_last and len(dataset) >= batch_size
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=effective_drop_last,
    )
