from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

PrecisionDtype = Literal["bf16", "fp16", "fp32"]
LRSchedule = Literal["cosine", "constant", "wsd"]
DataDtype = Literal["uint16", "uint32"]
SamplingMode = Literal["random", "sequential"]


@dataclass
class TrainConfig:
    """Centralized configuration for training ``TransformerLM``."""

    # Data
    train_bin: str | None = None
    val_bin: str | None = None
    data_dtype: DataDtype = "uint16"
    sampling_mode: SamplingMode = "random"
    synthetic: bool = False
    synthetic_train_tokens: int = 200_000
    synthetic_val_tokens: int = 32_768
    num_workers: int = 2

    # Sequence & batching (RTX 5050 Laptop 8 GB safe default: B=4, T=1024 or 2048)
    seq_len: int = 1024
    micro_batch_size: int = 4
    grad_accum_steps: int = 8

    # Optimizer (AdamW)
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    use_fused_adamw: bool = True

    # LR Schedule
    max_steps: int = 10_000
    warmup_steps: int = 200
    lr_schedule: LRSchedule = "cosine"
    wsd_decay_fraction: float = 0.2

    # Precision & runtime
    dtype: PrecisionDtype = "bf16"
    compile_model: bool = False
    use_sdpa: bool = True
    use_chunked_ce: bool = False
    ce_chunk_size: int = 1024
    tf32: bool = True
    device: str = "auto"
    seed: int = 42

    # Logging / eval / checkpointing
    log_interval: int = 10
    eval_interval: int = 250
    eval_steps: int = 20
    save_interval: int = 500
    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    keep_last_k: int = 3

    def __post_init__(self) -> None:
        if not self.synthetic and not self.train_bin:
            raise ValueError("Set train_bin to a tokenized .bin path or enable synthetic=True")
        if self.data_dtype not in ("uint16", "uint32"):
            raise ValueError(f"Unsupported data_dtype: {self.data_dtype!r}")
        if self.sampling_mode not in ("random", "sequential"):
            raise ValueError(f"Unsupported sampling_mode: {self.sampling_mode!r}")
        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if self.micro_batch_size <= 0:
            raise ValueError(f"micro_batch_size must be positive, got {self.micro_batch_size}")
        if self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be positive, got {self.grad_accum_steps}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.min_lr < 0 or self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be in [0, learning_rate={self.learning_rate}]"
            )
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")
        if not (0.0 <= self.beta1 < 1.0) or not (0.0 <= self.beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if self.grad_clip < 0:
            raise ValueError(f"grad_clip must be non-negative, got {self.grad_clip}")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")
        if self.warmup_steps < 0 or self.warmup_steps > self.max_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be in [0, max_steps={self.max_steps}]"
            )
        if self.lr_schedule not in ("cosine", "constant", "wsd"):
            raise ValueError(f"Unknown lr_schedule: {self.lr_schedule!r}")
        if not (0.0 < self.wsd_decay_fraction < 1.0):
            raise ValueError(
                f"wsd_decay_fraction must be in (0, 1), got {self.wsd_decay_fraction}"
            )
        if self.dtype not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"Unknown dtype: {self.dtype!r}")
        if self.ce_chunk_size <= 0:
            raise ValueError(f"ce_chunk_size must be positive, got {self.ce_chunk_size}")
        if self.log_interval <= 0:
            raise ValueError(f"log_interval must be positive, got {self.log_interval}")
        if self.eval_interval <= 0:
            raise ValueError(f"eval_interval must be positive, got {self.eval_interval}")
        if self.eval_steps <= 0:
            raise ValueError(f"eval_steps must be positive, got {self.eval_steps}")
        if self.save_interval <= 0:
            raise ValueError(f"save_interval must be positive, got {self.save_interval}")
        if self.keep_last_k < 0:
            raise ValueError(f"keep_last_k must be non-negative, got {self.keep_last_k}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {self.num_workers}")

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrainConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> TrainConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
