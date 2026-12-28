#!/usr/bin/env python3
"""Train the 8-layer modern decoder-only Transformer (TransformerLM).

Examples:
    # Fast synthetic smoke test
    python scripts/train.py --synthetic --seq-len 256 --micro-batch-size 2 --grad-accum-steps 2 --max-steps 20 --eval-interval 10

    # Train on prepared K-GPT binary token files (uint16)
    python scripts/train.py \\
        --train-bin ../data/train.bin \\
        --val-bin ../data/validation.bin \\
        --vocab-size 8000 \\
        --seq-len 1024 \\
        --micro-batch-size 4 \\
        --grad-accum-steps 8 \\
        --max-steps 10000 \\
        --dtype bf16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model.config import ModelConfig
from training.config import TrainConfig
from training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train TransformerLM")

    # Optional config JSON base
    p.add_argument("--config", type=str, default=None, help="Load TrainConfig from JSON file")

    # Model overrides
    p.add_argument("--vocab-size", type=int, default=16_384)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-kv-heads", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=1280)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--no-qk-norm", action="store_true")
    p.add_argument("--untied", action="store_true")

    # Data
    p.add_argument("--train-bin", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--data-dtype", choices=("uint16", "uint32"), default="uint16")
    p.add_argument("--sampling-mode", choices=("random", "sequential"), default="random")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)

    # Optimization
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=10_000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--lr-schedule", choices=("cosine", "constant", "wsd"), default="cosine")

    # Runtime & checkpointing
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--compile", action="store_true")
    p.add_argument(
        "--chunked-ce",
        action="store_true",
        help="Use chunked linear cross-entropy to save VRAM on large micro-batches",
    )
    p.add_argument("--ce-chunk-size", type=int, default=1024)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-steps", type=int, default=20)
    p.add_argument("--save-interval", type=int, default=500)
    p.add_argument("--checkpoint-dir", type=str, default=str(ROOT / "checkpoints"))
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--keep-last-k", type=int, default=3)

    return p.parse_args()


def main() -> None:
    args = parse_args()

    model_cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_seq_len=args.max_seq_len,
        qk_norm=not args.no_qk_norm,
        tie_word_embeddings=not args.untied,
        dropout=args.dropout,
    )

    if args.config:
        train_cfg = TrainConfig.load_json(args.config)
    else:
        train_cfg = TrainConfig(
            train_bin=args.train_bin,
            val_bin=args.val_bin,
            data_dtype=args.data_dtype,
            sampling_mode=args.sampling_mode,
            synthetic=args.synthetic,
            num_workers=args.num_workers,
            seq_len=args.seq_len,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            learning_rate=args.lr,
            min_lr=args.min_lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            lr_schedule=args.lr_schedule,
            dtype=args.dtype,
            compile_model=args.compile,
            use_chunked_ce=args.chunked_ce,
            ce_chunk_size=args.ce_chunk_size,
            device=args.device,
            seed=args.seed,
            log_interval=args.log_interval,
            eval_interval=args.eval_interval,
            eval_steps=args.eval_steps,
            save_interval=args.save_interval,
            checkpoint_dir=args.checkpoint_dir,
            resume_from=args.resume,
            keep_last_k=args.keep_last_k,
        )

    if train_cfg.seq_len > model_cfg.max_seq_len and model_cfg.rope_scaling_type == "none":
        raise ValueError(
            f"train seq_len ({train_cfg.seq_len}) exceeds model max_seq_len ({model_cfg.max_seq_len})"
        )

    trainer = Trainer(model_cfg, train_cfg)
    trainer.train(verbose=True)


if __name__ == "__main__":
    main()
