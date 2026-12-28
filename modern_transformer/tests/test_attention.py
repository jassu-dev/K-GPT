import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from model.attention import (
    GroupedQueryAttention,
    build_causal_padding_mask,
    repeat_kv,
    scaled_dot_product_attention_manual,
)
from model.config import ModelConfig
from model.rope import RotaryEmbedding


def test_gqa_param_count_and_variants() -> None:
    cfg_gqa = ModelConfig()
    attn = GroupedQueryAttention(cfg_gqa)
    total = sum(p.numel() for p in attn.parameters())
    # Q(512*512) + K(512*128) + V(512*128) + O(512*512) + QK-Norm(2*64)
    assert total == 655_488

    attn_no_qk = GroupedQueryAttention(ModelConfig(qk_norm=False))
    assert sum(p.numel() for p in attn_no_qk.parameters()) == 655_360

    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=32)
    cos, sin = rope(16)
    x = torch.randn(2, 16, 512)
    for n_kv in (1, 2, 4, 8):  # MQA, GQA-4, GQA-2, MHA
        mod = GroupedQueryAttention(ModelConfig(n_kv_heads=n_kv))
        assert mod(x, cos, sin).shape == x.shape


def test_sdpa_matches_manual_reference_cpu() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    attn = GroupedQueryAttention(cfg)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=64)
    x = torch.randn(2, 33, cfg.d_model)
    cos, sin = rope(33)

    out_sdpa = attn(x, cos, sin, use_sdpa=True)
    out_manual = attn(x, cos, sin, use_sdpa=False)
    torch.testing.assert_close(out_sdpa, out_manual, atol=1e-5, rtol=1e-5)


def test_strict_causality_forward_and_backward() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig()
    attn = GroupedQueryAttention(cfg)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=64)
    t = 24
    cos, sin = rope(t)

    x1 = torch.randn(2, t, cfg.d_model)
    x2 = x1.clone()
    cutoff = 11
    x2[:, cutoff:, :] = torch.randn_like(x2[:, cutoff:, :])

    for use_sdpa in (True, False):
        y1 = attn(x1, cos, sin, use_sdpa=use_sdpa)
        y2 = attn(x2, cos, sin, use_sdpa=use_sdpa)
        torch.testing.assert_close(y1[:, :cutoff, :], y2[:, :cutoff, :], atol=1e-5, rtol=1e-5)
        assert not torch.allclose(y1[:, cutoff:, :], y2[:, cutoff:, :])

    # Backward: loss at token cutoff-1 must send zero gradient to tokens >= cutoff
    x = torch.randn(1, t, cfg.d_model, requires_grad=True)
    y = attn(x, cos, sin, use_sdpa=True)
    y[:, cutoff - 1, :].sum().backward()
    assert x.grad is not None
    assert x.grad[:, cutoff:, :].abs().max().item() == 0.0
    assert x.grad[:, :cutoff, :].abs().sum().item() > 0.0


def test_padding_mask_right_and_left_no_nan_grads() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig()
    attn = GroupedQueryAttention(cfg)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=32)
    t = 12
    cos, sin = rope(t)

    # Row 0 right-padded (last 4 masked); Row 1 left-padded (first 4 masked -> all-False rows!)
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    for use_sdpa in (True, False):
        x = torch.randn(2, t, cfg.d_model, requires_grad=True)
        y = attn(x, cos, sin, attention_mask=mask, use_sdpa=use_sdpa)
        assert torch.isfinite(y).all()
        # Left-padded prefix positions have zero valid keys -> exact zero output
        assert y[1, :4, :].abs().max().item() == 0.0
        # Valid tail tokens must match unpadded standalone pass (offset by 0 due to RoPE slice)
        y_alone = attn(x[1:2, 4:, :], cos[:, :, 4:, :], sin[:, :, 4:, :], use_sdpa=use_sdpa)
        torch.testing.assert_close(y[1:2, 4:, :], y_alone, atol=1e-5, rtol=1e-5)

        # Loss over valid tokens only: masked pad tokens (both right- and left-padded)
        # must receive exact zero gradient (no leakage through Q, K, or V).
        (y * mask.unsqueeze(-1).to(y.dtype)).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert x.grad[0, 8:, :].abs().max().item() == 0.0
        assert x.grad[1, :4, :].abs().max().item() == 0.0

        # Also verify backward through zeroed left-padded rows themselves stays NaN-free.
        x_l = x.detach().clone().requires_grad_(True)
        y_l = attn(x_l, cos, sin, attention_mask=mask, use_sdpa=use_sdpa)
        y_l[1, :4, :].sum().backward()
        assert x_l.grad is not None and torch.isfinite(x_l.grad).all()
        assert x_l.grad.abs().max().item() == 0.0


def test_qk_norm_stabilizes_extreme_scale_and_receives_grads() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig(qk_norm=True)
    attn = GroupedQueryAttention(cfg)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=32)
    cos, sin = rope(16)
    x = torch.randn(2, 16, cfg.d_model) * 100.0
    out = attn(x, cos, sin)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert attn.q_norm is not None and attn.k_norm is not None
    assert attn.q_norm.weight.grad is not None and attn.q_norm.weight.grad.abs().sum() > 0
    assert attn.k_norm.weight.grad is not None and attn.k_norm.weight.grad.abs().sum() > 0


def test_repeat_kv_and_manual_guards() -> None:
    x = torch.randn(2, 2, 5, 8)
    assert repeat_kv(x, 1).data_ptr() == x.data_ptr()
    assert repeat_kv(x, 4).shape == (2, 8, 5, 8)

    q = torch.randn(1, 8, 4, 64)
    k = torch.randn(1, 2, 4, 64)
    v = torch.randn(1, 2, 4, 64)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="either is_causal"):
        scaled_dot_product_attention_manual(q, k, v, attn_mask=mask, is_causal=True)

    with pytest.raises(ValueError, match="attention_mask must have shape"):
        build_causal_padding_mask(torch.ones(1, 3, dtype=torch.bool), q_len=4, k_len=4)

    attn = GroupedQueryAttention(ModelConfig())
    rope = RotaryEmbedding(64, max_seq_len=16)
    cos, sin = rope(4)
    with pytest.raises(ValueError, match="Expected x of shape"):
        attn(torch.randn(2, 4, 256), cos, sin)


@pytest.mark.parametrize("seq_len", [1, 7, 64, 512])
def test_variable_sequence_lengths_and_batch_sizes(seq_len: int) -> None:
    cfg = ModelConfig()
    attn = GroupedQueryAttention(cfg)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=512)
    cos, sin = rope(seq_len)
    x = torch.randn(2, seq_len, cfg.d_model)
    out = attn(x, cos, sin)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_bf16_flash_and_cudnn_sdpa_parity() -> None:
    torch.manual_seed(4)
    cfg = ModelConfig()
    attn = GroupedQueryAttention(cfg).to(device="cuda", dtype=torch.bfloat16)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=512).to("cuda")
    x = torch.randn(2, 256, cfg.d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos, sin = rope(256)

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out_flash = attn(x, cos, sin, use_sdpa=True)
    out_manual = attn(x, cos, sin, use_sdpa=False)
    torch.testing.assert_close(out_flash, out_manual, atol=2e-2, rtol=2e-2)

    out_flash.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Masked GQA executes cleanly on cuDNN / dispatcher without NaN even with left padding
    mask = torch.ones(2, 256, device="cuda", dtype=torch.bool)
    mask[1, :32] = False
    out_masked = attn(x.detach(), cos, sin, attention_mask=mask, use_sdpa=True)
    assert torch.isfinite(out_masked).all()
    assert out_masked[1, :32, :].abs().max().item() == 0.0
