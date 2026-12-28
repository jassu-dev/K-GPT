import math

import pytest
import torch

from model.block import TransformerBlock
from model.config import ModelConfig
from model.norm import RMSNorm
from model.rope import RotaryEmbedding


def test_rmsnorm_math_invariance_and_stability() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(512, eps=1e-6)
    x = torch.randn(4, 16, 512)
    y = norm(x)

    # Output RMS across last dim is ~1.0 when weight=1
    rms = y.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)

    # Scale invariance for positive scalar (when >> eps)
    y_scaled = norm(x * 37.0)
    torch.testing.assert_close(y_scaled, y, atol=1e-4, rtol=1e-4)

    # Unlike LayerNorm, RMSNorm preserves non-zero mean offset
    shifted = x + 5.0
    assert norm(shifted).mean(dim=-1).abs().min().item() > 0.5

    # Extreme magnitudes remain finite in BF16 (float32 variance reduction prevents overflow!)
    for scale in (1e-4, 1e4):
        x_ext = (x * scale).to(torch.bfloat16)
        out_ext = norm(x_ext)
        assert out_ext.dtype == torch.bfloat16
        assert torch.isfinite(out_ext).all()

    with pytest.raises(ValueError):
        RMSNorm(0)
    with pytest.raises(ValueError):
        RMSNorm(64, eps=0.0)


def test_block_param_count_and_residual_identity() -> None:
    cfg = ModelConfig()
    block = TransformerBlock(cfg)
    # Attn (655,488) + SwiGLU (1,966,080) + 2*RMSNorm (1,024) = 2,622,592
    assert sum(p.numel() for p in block.parameters()) == 2_622_592

    # When residual output projections are zero, Pre-LN block is exact identity
    with torch.no_grad():
        block.attn.o_proj.weight.zero_()
        block.ffn.down_proj.weight.zero_()
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=32)
    cos, sin = rope(16)
    x = torch.randn(2, 16, cfg.d_model)
    torch.testing.assert_close(block(x, cos, sin), x, atol=0.0, rtol=0.0)


def test_block_depth_scaled_init() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig()
    block = TransformerBlock(cfg)
    block.reset_parameters(init_std=0.02)

    expected_res_std = 0.02 / math.sqrt(2 * cfg.n_layers)  # 0.005
    assert abs(block.attn.q_proj.weight.std().item() - 0.02) < 0.001
    assert abs(block.ffn.gate_proj.weight.std().item() - 0.02) < 0.001
    assert abs(block.attn.o_proj.weight.std().item() - expected_res_std) < 0.0005
    assert abs(block.ffn.down_proj.weight.std().item() - expected_res_std) < 0.0005
    assert torch.all(block.attn_norm.weight == 1.0)
    assert torch.all(block.ffn_norm.weight == 1.0)


def test_eight_layer_residual_magnitudes_and_gradients() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig()
    blocks = torch.nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
    for blk in blocks:
        blk.reset_parameters(init_std=0.02)

    assert sum(p.numel() for p in blocks.parameters()) == 20_980_736

    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=64)
    cos, sin = rope(32)
    # Typical unit-norm-scaled input before first layer
    x = torch.randn(2, 32, cfg.d_model, requires_grad=True)

    h = x
    layer_rms = [h.detach().pow(2).mean().sqrt().item()]
    for blk in blocks:
        h = blk(h, cos, sin)
        layer_rms.append(h.detach().pow(2).mean().sqrt().item())

    # Residual RMS grows smoothly and stays bounded close to input scale
    assert all(0.5 < r < 2.0 for r in layer_rms), f"Unexpected layer RMS: {layer_rms}"

    loss = h.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for i, blk in enumerate(blocks):
        for name, p in blk.named_parameters():
            assert p.grad is not None, f"Layer {i} missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Layer {i} non-finite grad for {name}"
            assert p.grad.norm().item() > 0.0, f"Layer {i} zero grad for {name}"


def test_block_invalid_input_raises() -> None:
    block = TransformerBlock(ModelConfig())
    rope = RotaryEmbedding(64, max_seq_len=16)
    cos, sin = rope(4)
    with pytest.raises(ValueError, match="Expected x of shape"):
        block(torch.randn(2, 4, 128), cos, sin)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_eight_layer_cuda_bf16_roundtrip() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig()
    blocks = torch.nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
    for blk in blocks:
        blk.reset_parameters(init_std=0.02)
    blocks = blocks.to(device="cuda", dtype=torch.bfloat16)
    rope = RotaryEmbedding(cfg.resolved_rotary_dim, max_seq_len=256).to("cuda")

    x = torch.randn(2, 128, cfg.d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos, sin = rope(128)
    h = x
    for blk in blocks:
        h = blk(h, cos, sin)
    assert h.dtype == torch.bfloat16 and torch.isfinite(h).all()

    h.float().pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
