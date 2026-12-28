#!/usr/bin/env python3
"""Benchmark fused Triton/chunked kernels vs standard eager PyTorch on your GPU.

Example:
    python scripts/benchmark_kernels.py --batch-size 4 --seq-len 1024 --dtype bf16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from model.config import ModelConfig
from model.kernels import (
    chunked_linear_cross_entropy,
    fused_apply_rotary_pos_emb,
    fused_swiglu,
    triton_available,
)
from model.rope import RotaryEmbedding, apply_rotary_pos_emb
from model.transformer import TransformerLM


def _bench_cuda(fn, *, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / iters) * 1000.0


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark fused kernels vs eager PyTorch")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--chunk-size", type=int, default=1024)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to run GPU kernel benchmarks")

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    cfg = ModelConfig()
    b, t = args.batch_size, args.seq_len

    print(
        f"GPU: {torch.cuda.get_device_name(0)} | Triton: {triton_available()} | "
        f"B={b}, T={t}, dtype={args.dtype}\n"
    )

    # 1. SwiGLU
    gate = torch.randn(b, t, cfg.d_ff, device="cuda", dtype=dtype, requires_grad=True)
    up = torch.randn(b, t, cfg.d_ff, device="cuda", dtype=dtype, requires_grad=True)

    def swiglu_eager():
        out = F.silu(gate) * up
        out.sum().backward()
        gate.grad = up.grad = None

    def swiglu_fused():
        out = fused_swiglu(gate, up)
        out.sum().backward()
        gate.grad = up.grad = None

    ms_e = _bench_cuda(swiglu_eager)
    ms_f = _bench_cuda(swiglu_fused)
    print(f"SwiGLU fwd+bwd:        eager={ms_e:.3f}ms | fused={ms_f:.3f}ms | speedup={ms_e / ms_f:.2f}x")

    # 2. RoPE
    rope = RotaryEmbedding(cfg.d_head, max_seq_len=t).to("cuda")
    cos, sin = rope(t)
    q = torch.randn(b, cfg.n_heads, t, cfg.d_head, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(b, cfg.n_kv_heads, t, cfg.d_head, device="cuda", dtype=dtype, requires_grad=True)

    def rope_eager():
        qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
        (qr.sum() + kr.sum()).backward()
        q.grad = k.grad = None

    def rope_fused():
        qr, kr = fused_apply_rotary_pos_emb(q, k, cos, sin)
        (qr.sum() + kr.sum()).backward()
        q.grad = k.grad = None

    ms_e = _bench_cuda(rope_eager)
    ms_f = _bench_cuda(rope_fused)
    print(f"RoPE fwd+bwd:          eager={ms_e:.3f}ms | fused={ms_f:.3f}ms | speedup={ms_e / ms_f:.2f}x")

    # 3. Linear + Cross-Entropy (VRAM + speed)
    hidden = torch.randn(b * t, cfg.d_model, device="cuda", dtype=dtype, requires_grad=True)
    weight = torch.randn(cfg.vocab_size, cfg.d_model, device="cuda", dtype=dtype, requires_grad=True)
    targets = torch.randint(0, cfg.vocab_size, (b * t,), device="cuda")

    def ce_eager():
        logits = F.linear(hidden, weight).float()
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        hidden.grad = weight.grad = None

    def ce_chunked():
        loss = chunked_linear_cross_entropy(hidden, weight, targets, chunk_size=args.chunk_size)
        loss.backward()
        hidden.grad = weight.grad = None

    torch.cuda.reset_peak_memory_stats()
    ms_e = _bench_cuda(ce_eager)
    mem_e = torch.cuda.max_memory_allocated() / (1024**2)

    torch.cuda.reset_peak_memory_stats()
    ms_c = _bench_cuda(ce_chunked)
    mem_c = torch.cuda.max_memory_allocated() / (1024**2)

    print(
        f"Linear+CE fwd+bwd:     eager={ms_e:.3f}ms ({mem_e:.0f}MB) | "
        f"chunked={ms_c:.3f}ms ({mem_c:.0f}MB) | "
        f"speedup={ms_e / ms_c:.2f}x | vram_saved={mem_e - mem_c:.0f}MB"
    )

    # 4. Full model step (chunked CE vs full FP32 logits CE)
    model = TransformerLM(cfg).to(device="cuda", dtype=dtype)
    x = torch.randint(0, cfg.vocab_size, (b, t), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (b, t), device="cuda")

    def step_eager():
        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
        loss.backward()

    def step_chunked():
        model.zero_grad(set_to_none=True)
        h = model(x, return_hidden=True)
        loss = chunked_linear_cross_entropy(h, model.lm_head.weight, y, chunk_size=args.chunk_size)
        loss.backward()

    torch.cuda.reset_peak_memory_stats()
    ms_e = _bench_cuda(step_eager, warmup=5, iters=20)
    mem_e = torch.cuda.max_memory_allocated() / (1024**2)

    torch.cuda.reset_peak_memory_stats()
    ms_c = _bench_cuda(step_chunked, warmup=5, iters=20)
    mem_c = torch.cuda.max_memory_allocated() / (1024**2)

    tps_e = (b * t) / (ms_e / 1000.0)
    tps_c = (b * t) / (ms_c / 1000.0)
    print(
        f"\nFull step fwd+bwd:\n"
        f"  eager:   {ms_e:.2f}ms | {tps_e:,.0f} tok/s | peak={mem_e:.0f}MB\n"
        f"  chunked: {ms_c:.2f}ms | {tps_c:,.0f} tok/s | peak={mem_c:.0f}MB"
    )


if __name__ == "__main__":
    main()
