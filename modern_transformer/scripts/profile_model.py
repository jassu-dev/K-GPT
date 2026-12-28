"""Phase 10: Performance & Memory Profiling on target GPU (no optimizer steps)."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from model.attention import repeat_kv
from model.config import ModelConfig
from model.params import count_trainable_parameters
from model.transformer import TransformerLM


def _cuda_time_ms(fn, *, warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _profile_model_configs(cfg: ModelConfig) -> list[dict]:
    results = []
    cases = [
        (1, 512),
        (2, 512),
        (1, 1024),
        (2, 1024),
        (1, 2048),
        (2, 2048),
        (4, 2048),
    ]
    print("=== Forward/Backward Latency & Memory (CUDA BF16, no optimizer step) ===")
    print(f"  {'B':>2s} {'T':>4s} | {'Fwd ms':>7s} {'Bwd ms':>7s} {'Tot ms':>7s} | {'tok/s':>9s} | {'Act MB':>7s} {'Peak MB':>8s}")
    for b, t in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = TransformerLM(cfg).to(device="cuda", dtype=torch.bfloat16)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        ids = torch.randint(0, cfg.vocab_size, (b, t), device="cuda")

        try:
            fwd_ms = _cuda_time_ms(lambda: model(ids), warmup=3, iters=12)

            def fwd_bwd() -> None:
                model.zero_grad(set_to_none=True)
                logits = model(ids)
                loss = F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, cfg.vocab_size),
                    ids[:, 1:].reshape(-1),
                )
                loss.backward()

            torch.cuda.reset_peak_memory_stats()
            fwd_bwd()
            torch.cuda.synchronize()
            peak_bytes = torch.cuda.max_memory_allocated()
            grad_bytes = sum(
                p.grad.numel() * p.grad.element_size()
                for p in model.parameters()
                if p.grad is not None
            )
            act_mb = max(0, peak_bytes - param_bytes - grad_bytes) / (1024**2)
            peak_mb = peak_bytes / (1024**2)

            tot_ms = _cuda_time_ms(fwd_bwd, warmup=3, iters=10)
            bwd_ms = max(0.0, tot_ms - fwd_ms)
            tok_s = (b * t) / (tot_ms / 1000.0)
            print(
                f"  {b:2d} {t:4d} | {fwd_ms:7.2f} {bwd_ms:7.2f} {tot_ms:7.2f} | "
                f"{tok_s:9,.0f} | {act_mb:7.1f} {peak_mb:8.1f}"
            )
            results.append(
                {
                    "batch_size": b,
                    "seq_len": t,
                    "fwd_ms": round(fwd_ms, 3),
                    "bwd_ms": round(bwd_ms, 3),
                    "total_ms": round(tot_ms, 3),
                    "tokens_per_sec": round(tok_s, 1),
                    "activation_mb": round(act_mb, 2),
                    "peak_mb": round(peak_mb, 2),
                }
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  {b:2d} {t:4d} | OOM")
            results.append({"batch_size": b, "seq_len": t, "oom": True})
        finally:
            del model, ids
            torch.cuda.empty_cache()
    return results


def _compare_attention_backends(cfg: ModelConfig) -> list[dict]:
    b, t = 2, 1024
    h, h_kv, d = cfg.n_heads, cfg.n_kv_heads, cfg.d_head
    q = torch.randn(b, h, t, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h_kv, t, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, h_kv, t, d, device="cuda", dtype=torch.bfloat16)
    k_rep = repeat_kv(k, h // h_kv).contiguous()
    v_rep = repeat_kv(v, h // h_kv).contiguous()

    from model.attention import scaled_dot_product_attention_manual

    cases = [
        ("FLASH (enable_gqa)", lambda: _run_sdpa(SDPBackend.FLASH_ATTENTION, q, k, v, True)),
        ("CUDNN (enable_gqa)", lambda: _run_sdpa(SDPBackend.CUDNN_ATTENTION, q, k, v, True)),
        ("EFFICIENT (repeat_kv)", lambda: _run_sdpa(SDPBackend.EFFICIENT_ATTENTION, q, k_rep, v_rep, False)),
        ("MATH (enable_gqa)", lambda: _run_sdpa(SDPBackend.MATH, q, k, v, True)),
        ("Manual FP32 softmax", lambda: scaled_dot_product_attention_manual(q, k, v, is_causal=True)),
    ]
    print(f"\n=== Attention Backend Comparison (B={b}, T={t}, H={h}/{h_kv}, D={d}, BF16) ===")
    out = []
    for name, fn in cases:
        try:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            _ = fn()
            torch.cuda.synchronize()
            extra_mb = (torch.cuda.max_memory_allocated() - base) / (1024**2)
            ms = _cuda_time_ms(fn, warmup=10, iters=50)
            print(f"  {name:24s} {ms:6.3f} ms   peak_extra={extra_mb:6.2f} MB")
            out.append({"backend": name, "fwd_ms": round(ms, 4), "peak_extra_mb": round(extra_mb, 2)})
        except Exception as exc:
            print(f"  {name:24s} FAIL: {str(exc).splitlines()[0]}")
            out.append({"backend": name, "error": str(exc).splitlines()[0]})
    return out


def _run_sdpa(backend: SDPBackend, q, k, v, enable_gqa: bool):
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)


def _profile_component_breakdown(cfg: ModelConfig) -> dict[str, float]:
    b, t = 2, 1024
    model = TransformerLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, cfg.vocab_size, (b, t), device="cuda")
    x = torch.randn(b, t, cfg.d_model, device="cuda", dtype=torch.bfloat16)
    cos, sin = model.rope(t)
    blk = model.blocks[0]

    times = {
        "embed_tokens": _cuda_time_ms(lambda: model.embed_tokens(ids), warmup=5, iters=30),
        "rope": _cuda_time_ms(lambda: model.rope(t), warmup=5, iters=30),
        "attn_8x": 8 * _cuda_time_ms(lambda: blk.attn(x, cos, sin), warmup=5, iters=30),
        "ffn_8x": 8 * _cuda_time_ms(lambda: blk.ffn(x), warmup=5, iters=30),
        "norms_17x": 17 * _cuda_time_ms(lambda: blk.attn_norm(x), warmup=5, iters=30),
        "lm_head": _cuda_time_ms(lambda: model.lm_head(x), warmup=5, iters=30),
    }
    total_est = sum(times.values())
    print(f"\n=== Component Forward Breakdown (B={b}, T={t}, BF16) ===")
    for k, v in times.items():
        print(f"  {k:14s} {v:6.3f} ms ({100 * v / total_est:5.1f}%)")
    print(f"  {'SUM':14s} {total_est:6.3f} ms")
    return {k: round(v, 4) for k, v in times.items()}


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Phase 10 GPU profiling")

    cfg = ModelConfig()
    props = torch.cuda.get_device_properties(0)
    n_params = count_trainable_parameters(TransformerLM(cfg))
    bf16_mb = (n_params * 2) / (1024**2)
    fp32_mb = (n_params * 4) / (1024**2)
    # Standard mixed-precision AdamW: FP32 master + FP32 m + FP32 v + BF16 grads/weights ≈ 16 B/param
    adamw_mixed_mb = (n_params * 16) / (1024**2)

    print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB | CC: {props.major}.{props.minor} | PyTorch: {torch.__version__}")
    print(f"Params: {n_params:,} ({n_params / 1e6:.3f}M) | BF16 weights: {bf16_mb:.2f} MB | FP32 weights: {fp32_mb:.2f} MB | Est. mixed-prec AdamW state: {adamw_mixed_mb:.1f} MB\n")

    sweep = _profile_model_configs(cfg)
    backends = _compare_attention_backends(cfg)
    breakdown = _profile_component_breakdown(cfg)

    out_path = Path("reports/profile_metrics.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "gpu": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "pytorch": torch.__version__,
                "params": n_params,
                "param_memory_bf16_mb": round(bf16_mb, 2),
                "param_memory_fp32_mb": round(fp32_mb, 2),
                "estimated_adamw_mixed_mb": round(adamw_mixed_mb, 2),
                "sweep": sweep,
                "attention_backends": backends,
                "component_breakdown_ms": breakdown,
            },
            indent=2,
        )
    )
    print(f"\nSaved metrics to {out_path}")


if __name__ == "__main__":
    main()
