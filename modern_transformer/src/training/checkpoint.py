from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer

from model.config import ModelConfig
from training.config import TrainConfig


def _strip_compile_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove ``_orig_mod.`` prefix added by ``torch.compile`` when saving."""
    prefix = "_orig_mod."
    if not any(k.startswith(prefix) for k in state_dict):
        return state_dict
    return {
        (k[len(prefix) :] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def _unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scaler: GradScaler | None = None,
    step: int,
    tokens_seen: int,
    model_config: ModelConfig,
    train_config: TrainConfig,
    metrics: dict[str, float] | None = None,
    save_rng: bool = True,
) -> Path:
    """Atomically save a self-describing training checkpoint.

    Writes to a sibling ``.tmp`` file first and replaces ``path`` via ``os.replace``
    so crashes mid-write never corrupt existing checkpoints.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    raw_model = _unwrap_model(model)
    payload: dict[str, Any] = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "model_state_dict": _strip_compile_prefix(raw_model.state_dict()),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "model_config": asdict(model_config),
        "train_config": train_config.to_dict(),
        "metrics": dict(metrics) if metrics is not None else {},
    }
    if save_rng:
        rng_state: dict[str, Any] = {"cpu": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng_state["cuda"] = torch.cuda.get_rng_state_all()
        payload["rng_state"] = rng_state

    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scaler: GradScaler | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load model (and optionally optimizer, scaler, and RNG states) from a checkpoint."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)

    raw_model = _unwrap_model(model)
    state_dict = _strip_compile_prefix(payload["model_state_dict"])
    raw_model.load_state_dict(state_dict, strict=True)

    # Ensure tied-weight pointer remains shared after load_state_dict.
    if getattr(raw_model, "config", None) is not None and raw_model.config.tie_word_embeddings:
        raw_model.lm_head.weight = raw_model.embed_tokens.weight

    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    if scaler is not None and payload.get("scaler_state_dict") is not None:
        scaler.load_state_dict(payload["scaler_state_dict"])

    if restore_rng and payload.get("rng_state") is not None:
        rng = payload["rng_state"]
        if "cpu" in rng:
            torch.set_rng_state(rng["cpu"].cpu())
        if "cuda" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])

    return {
        "step": int(payload.get("step", 0)),
        "tokens_seen": int(payload.get("tokens_seen", 0)),
        "metrics": payload.get("metrics", {}),
        "model_config": payload.get("model_config"),
        "train_config": payload.get("train_config"),
    }


def prune_checkpoints(checkpoint_dir: str | Path, keep_last_k: int) -> list[Path]:
    """Keep only the ``keep_last_k`` newest ``step_*.pt`` checkpoints.

    ``best.pt``, ``final.pt``, and ``interrupted_*.pt`` are never deleted.
    """
    if keep_last_k <= 0:
        return []
    directory = Path(checkpoint_dir)
    if not directory.exists():
        return []

    step_files = sorted(
        directory.glob("step_*.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    to_remove = step_files[:-keep_last_k] if len(step_files) > keep_last_k else []
    removed: list[Path] = []
    for path in to_remove:
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed
