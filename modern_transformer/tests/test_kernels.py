import pytest
import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.kernels import (
    chunked_linear_cross_entropy,
    fused_apply_rotary_pos_emb,
    fused_swiglu,
    triton_available,
)
from model.rope import RotaryEmbedding, apply_rotary_pos_emb
from model.transformer import TransformerLM


def test_chunked_linear_cross_entropy_exact_parity() -> None:
    torch.manual_seed(0)
    b, t, d, v = 3, 17, 64, 128
    hidden_ref = torch.randn(b, t, d, requires_grad=True)
    weight_ref = torch.randn(v, d, requires_grad=True)
    targets = torch.randint(0, v, (b, t))
    targets[0, :5] = -100  # test ignore_index masking
    targets[2, :] = -100   # test fully-ignored row

    logits = F.linear(hidden_ref, weight_ref).float()
    loss_ref = F.cross_entropy(logits.reshape(-1, v), targets.reshape(-1), ignore_index=-100)
    loss_ref.backward()

    hidden_chk = hidden_ref.detach().clone().requires_grad_(True)
    weight_chk = weight_ref.detach().clone().requires_grad_(True)
    loss_chk = chunked_linear_cross_entropy(
        hidden_chk, weight_chk, targets, ignore_index=-100, chunk_size=11
    )
    loss_chk.backward()

    torch.testing.assert_close(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden_chk.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight_chk.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


def test_chunked_linear_cross_entropy_all_ignored() -> None:
    h = torch.randn(4, 16, requires_grad=True)
    w = torch.randn(32, 16, requires_grad=True)
    t = torch.full((4,), -100, dtype=torch.long)
    loss = chunked_linear_cross_entropy(h, w, t, ignore_index=-100, chunk_size=2)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(h.grad, torch.zeros_like(h))
    assert torch.equal(w.grad, torch.zeros_like(w))


def test_return_hidden_matches_lm_head_logits() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32)
    model = TransformerLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))

    hidden = model(x, return_hidden=True)
    logits = model(x)
    assert hidden.shape == (2, 12, cfg.d_model)
    torch.testing.assert_close(model.lm_head(hidden), logits, atol=1e-5, rtol=1e-5)

    loss_chunked = chunked_linear_cross_entropy(hidden, model.lm_head.weight, y, chunk_size=5)
    loss_ref = F.cross_entropy(logits.float().reshape(-1, cfg.vocab_size), y.reshape(-1))
    torch.testing.assert_close(loss_chunked, loss_ref, atol=1e-5, rtol=1e-5)


def test_fused_swiglu_and_rope_fallback_parity() -> None:
    torch.manual_seed(2)
    g = torch.randn(2, 16, 128, requires_grad=True)
    u = torch.randn(2, 16, 128, requires_grad=True)
    out = fused_swiglu(g, u)
    ref = F.silu(g) * u
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    rope = RotaryEmbedding(64, max_seq_len=32)
    cos, sin = rope(16)
    q = torch.randn(2, 4, 16, 64)
    k = torch.randn(2, 2, 16, 64)
    qf, kf = fused_apply_rotary_pos_emb(q, k, cos, sin)
    qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(qf, qr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(kf, kr, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not triton_available(), reason="CUDA + Triton unavailable")
def test_triton_cuda_kernels_forward_and_backward_parity() -> None:
    torch.manual_seed(3)
    # 1. SwiGLU
    g_ref = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u_ref = torch.randn(2, 64, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    (F.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16).sum().backward()

    g_f = g_ref.detach().clone().requires_grad_(True)
    u_f = u_ref.detach().clone().requires_grad_(True)
    out_f = fused_swiglu(g_f, u_f)
    out_f.sum().backward()
    torch.testing.assert_close(out_f, (F.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(g_f.grad, g_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(u_f.grad, u_ref.grad, atol=2e-2, rtol=2e-2)

    # 2. RoPE (full + partial)
    for rot_dim in (64, 32):
        rope = RotaryEmbedding(rot_dim, max_seq_len=64).to("cuda")
        cos, sin = rope(32)
        q_ref = torch.randn(2, 8, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k_ref = torch.randn(2, 2, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        qr, kr = apply_rotary_pos_emb(q_ref, k_ref, cos, sin)
        (qr.sum() + kr.sum()).backward()

        q_f = q_ref.detach().clone().requires_grad_(True)
        k_f = k_ref.detach().clone().requires_grad_(True)
        qf, kf = fused_apply_rotary_pos_emb(q_f, k_f, cos, sin)
        (qf.sum() + kf.sum()).backward()

        torch.testing.assert_close(qf, qr, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(kf, kr, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(q_f.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(k_f.grad, k_ref.grad, atol=2e-2, rtol=2e-2)
