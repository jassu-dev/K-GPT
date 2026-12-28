from __future__ import annotations

import inspect
import math

import torch
from torch import nn
from torch.optim import AdamW

from training.config import TrainConfig


def configure_optimizer(
    model: nn.Module,
    *,
    weight_decay: float,
    learning_rate: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    device_type: str = "cpu",
    use_fused: bool = True,
) -> AdamW:
    """Build AdamW with weight decay applied only to 2D+ unique trainable parameters.

    1D parameters (RMSNorm scales and biases) receive ``weight_decay = 0.0``.
    Tied weights are deduplicated automatically by ``named_parameters()``.
    """
    decay_params: list[nn.Parameter] = []
    nodecay_params: list[nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    fused_supported = (
        use_fused
        and device_type == "cuda"
        and "fused" in inspect.signature(AdamW).parameters
    )
    kwargs: dict = {
        "lr": learning_rate,
        "betas": betas,
        "eps": eps,
    }
    if fused_supported:
        kwargs["fused"] = True

    return AdamW(param_groups, **kwargs)


def get_lr(step: int, config: TrainConfig) -> float:
    """Compute the learning rate for 0-indexed optimizer ``step``.

    Supports:
    - ``"cosine"``: linear warmup -> cosine decay to ``min_lr``
    - ``"constant"``: linear warmup -> constant ``learning_rate``
    - ``"wsd"``: warmup -> stable plateau -> linear decay to ``min_lr``
    """
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")

    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * float(step + 1) / float(config.warmup_steps)

    if config.lr_schedule == "constant":
        return config.learning_rate

    if step >= config.max_steps:
        return config.min_lr

    if config.lr_schedule == "cosine":
        total_decay = max(1, config.max_steps - config.warmup_steps)
        progress = float(step - config.warmup_steps) / float(total_decay)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.min_lr + coeff * (config.learning_rate - config.min_lr)

    # Warmup-Stable-Decay (WSD)
    decay_steps = max(1, int(round(config.max_steps * config.wsd_decay_fraction)))
    decay_start = max(config.warmup_steps, config.max_steps - decay_steps)
    if step < decay_start:
        return config.learning_rate

    progress = float(step - decay_start) / float(max(1, config.max_steps - decay_start))
    return config.learning_rate + progress * (config.min_lr - config.learning_rate)
