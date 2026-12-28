from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from model.config import ModelConfig
from model.kernels import chunked_linear_cross_entropy
from model.params import count_trainable_parameters
from model.transformer import TransformerLM
from training.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from training.config import TrainConfig
from training.data import BinaryTokenDataset, SyntheticTokenDataset, create_dataloader
from training.optim import configure_optimizer, get_lr


@dataclass(frozen=True)
class TrainResult:
    """Summary returned when ``Trainer.train()`` completes."""

    final_step: int
    tokens_seen: int
    final_train_loss: float | None
    best_val_loss: float | None
    elapsed_sec: float
    checkpoint_dir: str


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _resolve_autocast_dtype(precision: str, device: torch.device) -> tuple[bool, torch.dtype]:
    if precision == "fp32":
        return False, torch.float32
    if device.type == "cuda":
        if precision == "bf16":
            if torch.cuda.is_bf16_supported():
                return True, torch.bfloat16
            return True, torch.float16
        return True, torch.float16
    if precision == "bf16":
        return True, torch.bfloat16
    # CPU autocast does not support fp16 broadly; fall back to fp32.
    return False, torch.float32


def _infinite_loader(loader: DataLoader[tuple[Tensor, Tensor]]) -> Iterator[tuple[Tensor, Tensor]]:
    while True:
        yield from loader


class Trainer:
    """Self-contained PyTorch training loop for ``TransformerLM``.

    Features:
    - Mixed-precision autocast (BF16 / FP16 with GradScaler / FP32)
    - Gradient accumulation with exact mean-loss scaling
    - Global gradient-norm clipping
    - Weight-decay parameter grouping & fused AdamW on CUDA
    - Cosine / constant / WSD learning rate schedules
    - Periodic validation (loss + perplexity) with best-checkpoint tracking
    - Atomic checkpoint saving, rotation, RNG-exact resume, and Ctrl-C recovery
    """

    def __init__(
        self,
        model_config: ModelConfig,
        train_config: TrainConfig,
        *,
        train_loader: DataLoader[tuple[Tensor, Tensor]] | None = None,
        val_loader: DataLoader[tuple[Tensor, Tensor]] | None = None,
        model: TransformerLM | None = None,
    ) -> None:
        self.model_config = model_config
        self.config = train_config
        self.device = _resolve_device(train_config.device)

        if self.config.tf32 and self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        torch.manual_seed(train_config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(train_config.seed)

        self.use_autocast, self.autocast_dtype = _resolve_autocast_dtype(
            train_config.dtype, self.device
        )
        self.use_scaler = (
            self.use_autocast
            and self.device.type == "cuda"
            and self.autocast_dtype == torch.float16
        )

        self.raw_model = (
            TransformerLM(model_config) if model is None else model
        ).to(self.device)
        self.model: nn.Module = self.raw_model
        if train_config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.raw_model)  # type: ignore[assignment]

        self.optimizer = configure_optimizer(
            self.raw_model,
            weight_decay=train_config.weight_decay,
            learning_rate=train_config.learning_rate,
            betas=(train_config.beta1, train_config.beta2),
            eps=train_config.eps,
            device_type=self.device.type,
            use_fused=train_config.use_fused_adamw,
        )
        self.scaler: GradScaler | None = (
            GradScaler("cuda", enabled=True) if self.use_scaler else None
        )

        if train_loader is None or (val_loader is None and self._has_val_source()):
            built_train, built_val = self._build_dataloaders()
            self.train_loader = built_train if train_loader is None else train_loader
            self.val_loader = built_val if val_loader is None else val_loader
        else:
            self.train_loader = train_loader
            self.val_loader = val_loader

        self.checkpoint_dir = Path(train_config.checkpoint_dir)
        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss: float | None = None

        if train_config.resume_from:
            meta = load_checkpoint(
                train_config.resume_from,
                model=self.raw_model,
                optimizer=self.optimizer,
                scaler=self.scaler,
                map_location=self.device,
                restore_rng=True,
            )
            self.step = meta["step"]
            self.tokens_seen = meta["tokens_seen"]
            if "val_loss" in meta["metrics"]:
                self.best_val_loss = float(meta["metrics"]["val_loss"])

    def _has_val_source(self) -> bool:
        return bool(self.config.synthetic or self.config.val_bin)

    def _build_dataloaders(
        self,
    ) -> tuple[DataLoader[tuple[Tensor, Tensor]], DataLoader[tuple[Tensor, Tensor]] | None]:
        cfg = self.config
        if cfg.synthetic:
            train_ds = SyntheticTokenDataset(
                cfg.synthetic_train_tokens,
                cfg.seq_len,
                self.model_config.vocab_size,
                seed=cfg.seed,
            )
            val_ds = SyntheticTokenDataset(
                cfg.synthetic_val_tokens,
                cfg.seq_len,
                self.model_config.vocab_size,
                seed=cfg.seed + 1,
            )
        else:
            assert cfg.train_bin is not None
            train_ds = BinaryTokenDataset(
                cfg.train_bin,
                cfg.seq_len,
                dtype=cfg.data_dtype,
                mode=cfg.sampling_mode,
                seed=cfg.seed,
            )
            val_ds = (
                BinaryTokenDataset(
                    cfg.val_bin,
                    cfg.seq_len,
                    dtype=cfg.data_dtype,
                    mode="sequential",
                    seed=cfg.seed + 1,
                )
                if cfg.val_bin
                else None
            )

        train_loader = create_dataloader(
            train_ds,
            batch_size=cfg.micro_batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=True,
        )
        val_loader = (
            create_dataloader(
                val_ds,
                batch_size=cfg.micro_batch_size,
                shuffle=False,
                num_workers=cfg.num_workers,
                pin_memory=self.device.type == "cuda",
                drop_last=False,
            )
            if val_ds is not None
            else None
        )
        return train_loader, val_loader

    def _compute_loss(self, x: Tensor, y: Tensor) -> Tensor:
        x = x.to(self.device, non_blocking=True)
        y = y.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.use_autocast,
        ):
            if self.config.use_chunked_ce:
                hidden = self.model(x, use_sdpa=self.config.use_sdpa, return_hidden=True)
                loss = chunked_linear_cross_entropy(
                    hidden,
                    self.raw_model.lm_head.weight,
                    y,
                    chunk_size=self.config.ce_chunk_size,
                )
            else:
                logits = self.model(x, use_sdpa=self.config.use_sdpa)
                # Compute cross-entropy in float32 for numerical stability.
                loss = F.cross_entropy(
                    logits.to(torch.float32).reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                )
        return loss

    @torch.inference_mode()
    def evaluate(self) -> dict[str, float]:
        """Run validation for up to ``config.eval_steps`` batches."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        losses: list[float] = []
        try:
            for i, (x, y) in enumerate(self.val_loader):
                if i >= self.config.eval_steps:
                    break
                loss = self._compute_loss(x, y)
                losses.append(float(loss.item()))
        finally:
            self.model.train()

        if not losses:
            return {}
        val_loss = sum(losses) / len(losses)
        return {
            "val_loss": val_loss,
            "val_ppl": math.exp(min(val_loss, 20.0)),
        }

    def _save(self, name: str, metrics: dict[str, float] | None = None) -> Path:
        return save_checkpoint(
            self.checkpoint_dir / name,
            model=self.raw_model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            step=self.step,
            tokens_seen=self.tokens_seen,
            model_config=self.model_config,
            train_config=self.config,
            metrics=metrics,
        )

    def train(self, *, verbose: bool = True) -> TrainResult:
        """Execute the full training loop up to ``config.max_steps``."""
        cfg = self.config
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_json(self.checkpoint_dir / "train_config.json")

        if verbose:
            n_params = count_trainable_parameters(self.raw_model)
            print(
                f"Training TransformerLM | params={n_params:,} | device={self.device} | "
                f"dtype={cfg.dtype} (autocast={self.autocast_dtype}) | "
                f"tokens/step={cfg.tokens_per_step:,} | max_steps={cfg.max_steps:,} | "
                f"start_step={self.step}"
            )

        data_iter = _infinite_loader(self.train_loader)
        self.model.train()

        start_time = time.perf_counter()
        last_log_time = start_time
        last_log_step = self.step
        last_train_loss: float | None = None
        last_grad_norm: float = 0.0

        try:
            while self.step < cfg.max_steps:
                step_lr = get_lr(self.step, cfg)
                for group in self.optimizer.param_groups:
                    group["lr"] = step_lr

                self.optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                step_tokens = 0

                for _ in range(cfg.grad_accum_steps):
                    x, y = next(data_iter)
                    step_tokens += int(x.numel())
                    loss = self._compute_loss(x, y) / cfg.grad_accum_steps
                    accum_loss += float(loss.item())

                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)

                if cfg.grad_clip > 0.0:
                    last_grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            self.raw_model.parameters(), cfg.grad_clip
                        ).item()
                    )
                else:
                    sq = 0.0
                    for p in self.raw_model.parameters():
                        if p.grad is not None:
                            g = p.grad.detach().to(torch.float32).norm().item()
                            sq += g * g
                    last_grad_norm = sq**0.5

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.step += 1
                self.tokens_seen += step_tokens
                last_train_loss = accum_loss

                if verbose and (self.step % cfg.log_interval == 0 or self.step == cfg.max_steps):
                    now = time.perf_counter()
                    dt = max(1e-6, now - last_log_time)
                    steps_done = max(1, self.step - last_log_step)
                    ms_per_step = (dt / steps_done) * 1000.0
                    tok_per_sec = (steps_done * cfg.tokens_per_step) / dt
                    vram_str = ""
                    if self.device.type == "cuda":
                        peak_mb = torch.cuda.max_memory_allocated(self.device) / (1024**2)
                        vram_str = f" | peak={peak_mb:.0f}MB"
                    print(
                        f"step {self.step:>6}/{cfg.max_steps} | "
                        f"loss={accum_loss:.4f} | lr={step_lr:.2e} | "
                        f"gnorm={last_grad_norm:.3f} | {ms_per_step:.1f}ms/step | "
                        f"{tok_per_sec:,.0f} tok/s{vram_str}",
                        flush=True,
                    )
                    last_log_time = now
                    last_log_step = self.step

                val_metrics: dict[str, float] = {}
                if self.val_loader is not None and self.step % cfg.eval_interval == 0:
                    val_metrics = self.evaluate()
                    if val_metrics:
                        val_loss = val_metrics["val_loss"]
                        is_best = self.best_val_loss is None or val_loss < self.best_val_loss
                        if is_best:
                            self.best_val_loss = val_loss
                            self._save(
                                "best.pt",
                                {"train_loss": accum_loss, **val_metrics},
                            )
                        if verbose:
                            marker = " *best*" if is_best else ""
                            print(
                                f"  [eval @ {self.step}] val_loss={val_loss:.4f} | "
                                f"val_ppl={val_metrics['val_ppl']:.2f}{marker}",
                                flush=True,
                            )

                if self.step % cfg.save_interval == 0:
                    metrics = {"train_loss": accum_loss, **val_metrics}
                    self._save(f"step_{self.step:06d}.pt", metrics)
                    if cfg.keep_last_k > 0:
                        prune_checkpoints(self.checkpoint_dir, cfg.keep_last_k)
        except KeyboardInterrupt:
            path = self._save(
                f"interrupted_step_{self.step:06d}.pt",
                {"train_loss": last_train_loss or float("nan")},
            )
            if verbose:
                print(f"\nInterrupted at step {self.step}; saved checkpoint to {path}")
            raise

        final_metrics: dict[str, float] = {}
        if last_train_loss is not None:
            final_metrics["train_loss"] = last_train_loss
        if self.best_val_loss is not None:
            final_metrics["best_val_loss"] = self.best_val_loss
        self._save("final.pt", final_metrics)

        elapsed = time.perf_counter() - start_time
        if verbose:
            print(
                f"Done! step={self.step} | tokens_seen={self.tokens_seen:,} | "
                f"elapsed={elapsed:.1f}s | saved={self.checkpoint_dir / 'final.pt'}"
            )

        return TrainResult(
            final_step=self.step,
            tokens_seen=self.tokens_seen,
            final_train_loss=last_train_loss,
            best_val_loss=self.best_val_loss,
            elapsed_sec=elapsed,
            checkpoint_dir=str(self.checkpoint_dir),
        )
