#!/usr/bin/env python3
"""Autoregressive KV-cache generation CLI for TransformerLM.

Examples:
    # Generate from a trained checkpoint with a tokenizer.json
    python scripts/generate.py \\
        --checkpoint checkpoints/best.pt \\
        --tokenizer ../tokenizer/tokenizer.json \\
        --prompt "Once upon a time" \\
        --max-new-tokens 128 \\
        --temperature 0.8 \\
        --top-p 0.9

    # Quick smoke test with raw token IDs and an untrained model
    python scripts/generate.py --untrained --prompt-ids "1,2,3,4" --max-new-tokens 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model.config import ModelConfig
from model.generate import GenerationConfig, generate_stream
from model.transformer import TransformerLM
from training.checkpoint import load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KV-cache generation for TransformerLM")
    p.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint .pt file")
    p.add_argument("--untrained", action="store_true", help="Use a freshly initialized model")
    p.add_argument("--tokenizer", type=str, default=None, help="Path to HuggingFace tokenizer.json")
    p.add_argument("--prompt", type=str, default="Hello", help="Text prompt (requires --tokenizer)")
    p.add_argument("--prompt-ids", type=str, default=None, help="Comma-separated integer token IDs")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--eos-token-id", type=int, default=None)
    p.add_argument("--no-kv-cache", action="store_true")
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def _resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    if dtype_str == "fp32":
        return torch.float32
    if dtype_str == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def main() -> None:
    args = parse_args()
    if not args.checkpoint and not args.untrained:
        raise ValueError("Pass either --checkpoint PATH or --untrained")

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg_dict = payload.get("model_config")
        if cfg_dict is None:
            raise ValueError("Checkpoint is missing 'model_config'")
        model_cfg = ModelConfig(**cfg_dict)
        model = TransformerLM(model_cfg)
        load_checkpoint(
            args.checkpoint,
            model=model,
            map_location="cpu",
            restore_rng=False,
        )
    else:
        model_cfg = ModelConfig()
        model = TransformerLM(model_cfg)

    model = model.to(device=device, dtype=dtype)
    model.eval()

    tokenizer = None
    eos_id = args.eos_token_id
    if args.prompt_ids is not None:
        ids = [int(tok.strip()) for tok in args.prompt_ids.split(",") if tok.strip()]
        prompt_ids = torch.tensor([ids], dtype=torch.long, device=device)
    else:
        if not args.tokenizer:
            raise ValueError("Pass --tokenizer PATH for text prompts, or use --prompt-ids")
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(args.tokenizer)
        encoded = tokenizer.encode(args.prompt)
        if not encoded.ids:
            raise ValueError("Prompt encoded to 0 tokens")
        prompt_ids = torch.tensor([encoded.ids], dtype=torch.long, device=device)
        if eos_id is None:
            for candidate in ("[EOS]", "<|endoftext|>", "</s>"):
                cid = tokenizer.token_to_id(candidate)
                if cid is not None:
                    eos_id = cid
                    break

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=eos_id,
        use_kv_cache=not args.no_kv_cache,
        seed=args.seed,
    )

    if tokenizer is not None:
        print(args.prompt, end="", flush=True)

    generated_ids: list[int] = []
    t0 = time.perf_counter()
    for next_tok in generate_stream(model, prompt_ids, gen_cfg):
        tok_id = int(next_tok[0].item())
        generated_ids.append(tok_id)
        if eos_id is not None and tok_id == eos_id:
            break
        if tokenizer is not None:
            print(tokenizer.decode([tok_id]), end="", flush=True)
        else:
            print(tok_id, end=" ", flush=True)

    elapsed = max(1e-6, time.perf_counter() - t0)
    print()
    print(
        f"\n[generated {len(generated_ids)} tokens in {elapsed:.3f}s "
        f"({len(generated_ids) / elapsed:.1f} tok/s, kv_cache={gen_cfg.use_kv_cache})]"
    )


if __name__ == "__main__":
    main()
