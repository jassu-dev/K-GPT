import pytest
import torch

from model.config import ModelConfig
from model.diagnostics import inspect_gradient_flow
from model.transformer import TransformerLM


def test_gradient_flow_diagnostics_healthy_and_hooks_cleaned() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    model = TransformerLM(cfg)
    report = inspect_gradient_flow(model, batch_size=2, seq_len=64, seed=42)

    assert report.is_healthy, (
        f"non_finite={report.non_finite_params}, "
        f"vanishing={report.vanishing_params}, exploding={report.exploding_params}"
    )
    assert len(report.layer_grad_norms) == 8
    # Pre-LN with tied embed_std=0.02 produces a ~3x L0->L7 gradient slope because
    # residual RMS grows from 0.02 (embed) to ~0.11 (L7) before final_norm.
    assert report.layer_grad_ratio < 5.0
    assert set(report.activation_rms.keys()) == {"embed", *(f"L{i}" for i in range(8)), "final_norm"}
    # No lingering forward hooks or gradients left on the model
    assert all(len(m._forward_hooks) == 0 for m in model.modules())
    assert all(p.grad is None for p in model.parameters())


def test_gradient_flow_multi_seed_consistency() -> None:
    ratios = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        model = TransformerLM(ModelConfig())
        r = inspect_gradient_flow(model, batch_size=2, seq_len=32, seed=10 + seed)
        assert r.is_healthy
        ratios.append(r.layer_grad_ratio)
    assert max(ratios) < 5.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gradient_flow_cuda_bf16() -> None:
    torch.manual_seed(0)
    model = TransformerLM(ModelConfig()).to(device="cuda", dtype=torch.bfloat16)
    report = inspect_gradient_flow(model, batch_size=2, seq_len=64, seed=7)
    assert report.non_finite_params == []
    assert report.exploding_params == []
    assert len(report.layer_grad_norms) == 8
