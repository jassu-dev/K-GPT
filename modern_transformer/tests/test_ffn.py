import pytest
import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.ffn import SwiGLU


def test_swiglu_param_count_and_bias_option() -> None:
    ffn = SwiGLU(ModelConfig())
    # 3 * 512 * 1280 = 1,966,080 (bias-free)
    assert sum(p.numel() for p in ffn.parameters()) == 1_966_080
    assert ffn.gate_proj.bias is None
    assert ffn.up_proj.bias is None
    assert ffn.down_proj.bias is None

    ffn_bias = SwiGLU(ModelConfig(bias=True))
    # + 2*1280 + 512 = 3,072
    assert sum(p.numel() for p in ffn_bias.parameters()) == 1_969_152


def test_swiglu_exact_formula_and_zero_input() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    ffn = SwiGLU(cfg)
    x = torch.randn(2, 16, cfg.d_model)

    out = ffn(x)
    expected = (
        F.silu(x @ ffn.gate_proj.weight.T) * (x @ ffn.up_proj.weight.T)
    ) @ ffn.down_proj.weight.T
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    # Bias-free SwiGLU maps exact zero to exact zero
    zeros = torch.zeros(1, 4, cfg.d_model)
    assert ffn(zeros).abs().max().item() == 0.0


def test_swiglu_gating_gradient_flow() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig()
    ffn = SwiGLU(cfg)
    x = torch.randn(2, 12, cfg.d_model, requires_grad=True)
    out = ffn(x)
    out.pow(2).mean().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in ffn.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.norm().item() > 0.0, f"Zero grad for {name}"


def test_swiglu_activation_distribution_with_scaled_init() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig()
    ffn = SwiGLU(cfg)
    with torch.no_grad():
        torch.nn.init.normal_(ffn.gate_proj.weight, std=0.02)
        torch.nn.init.normal_(ffn.up_proj.weight, std=0.02)
        torch.nn.init.normal_(ffn.down_proj.weight, std=0.02 / (2 * cfg.n_layers) ** 0.5)

    x = torch.randn(8, 64, cfg.d_model)
    out = ffn(x)
    assert torch.isfinite(out).all()
    assert abs(out.mean().item()) < 0.01
    # Variance stays well-bounded (far from exploding or vanishing)
    assert 0.005 < out.std().item() < 0.5


@pytest.mark.parametrize("shape", [(1, 1, 512), (3, 17, 512), (4, 512)])
def test_swiglu_variable_shapes_and_guard(shape: tuple[int, ...]) -> None:
    ffn = SwiGLU(ModelConfig())
    x = torch.randn(*shape)
    assert ffn(x).shape == shape

    with pytest.raises(ValueError, match="Expected x with last dim"):
        ffn(torch.randn(2, 4, 256))
    with pytest.raises(ValueError, match="ndim >= 2"):
        ffn(torch.randn(512))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_swiglu_cuda_bf16_roundtrip() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig()
    ffn = SwiGLU(cfg).to(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(2, 128, cfg.d_model, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = ffn(x)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
