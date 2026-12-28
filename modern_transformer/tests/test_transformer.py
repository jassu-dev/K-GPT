import math

import pytest
import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.transformer import TransformerLM


def test_total_param_count_and_weight_tying() -> None:
    cfg_tied = ModelConfig()
    model = TransformerLM(cfg_tied)
    total = sum(p.numel() for p in model.parameters())
    emb = model.embed_tokens.weight.numel()

    assert emb == 8_388_608
    assert total == 29_369_856
    assert 20_000_000 <= total <= 30_000_000
    assert model.lm_head.weight is model.embed_tokens.weight
    assert model.lm_head.bias is None

    # Re-initializing preserves tying
    model.reset_parameters()
    assert model.lm_head.weight is model.embed_tokens.weight

    # Untied adds V * d_model = 8,388,608 params
    cfg_untied = ModelConfig(tie_word_embeddings=False)
    untied = TransformerLM(cfg_untied)
    assert untied.lm_head.weight is not untied.embed_tokens.weight
    assert sum(p.numel() for p in untied.parameters()) == 37_758_464


def test_forward_shapes_initial_loss_and_causality() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    model = TransformerLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 32))

    logits = model(input_ids)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    # Untrained loss should start near ln(vocab_size) = 9.704
    loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, cfg.vocab_size),
        input_ids[:, 1:].reshape(-1),
    )
    expected_ce = math.log(cfg.vocab_size)
    assert abs(loss.item() - expected_ce) < 0.5

    # Perturbing future tokens must leave earlier logits unchanged
    perturbed = input_ids.clone()
    perturbed[:, 16:] = (perturbed[:, 16:] + 1) % cfg.vocab_size
    logits_p = model(perturbed)
    torch.testing.assert_close(logits[:, :16, :], logits_p[:, :16, :], atol=1e-5, rtol=1e-5)


def test_full_model_gradient_flow_with_tied_weights() -> None:
    torch.manual_seed(1)
    cfg = ModelConfig()
    model = TransformerLM(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 24))
    logits = model(input_ids)
    loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, cfg.vocab_size),
        input_ids[:, 1:].reshape(-1),
    )
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.norm().item() > 0.0, f"Zero grad for {name}"


def test_input_validation_guards() -> None:
    cfg = ModelConfig(max_seq_len=32)
    model = TransformerLM(cfg)
    with pytest.raises(ValueError, match="2D input_ids"):
        model(torch.randint(0, 100, (8,)))
    with pytest.raises(ValueError, match="integer dtype"):
        model(torch.randn(2, 8))
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(torch.randint(0, 100, (2, 40)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_full_model_cuda_bf16_roundtrip() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig()
    model = TransformerLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    assert model.lm_head.weight is model.embed_tokens.weight

    input_ids = torch.randint(0, cfg.vocab_size, (2, 128), device="cuda")
    logits = model(input_ids)
    assert logits.dtype == torch.bfloat16
    assert logits.shape == (2, 128, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    loss = F.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, cfg.vocab_size),
        input_ids[:, 1:].reshape(-1),
    )
    loss.backward()
    assert model.embed_tokens.weight.grad is not None
    assert torch.isfinite(model.embed_tokens.weight.grad).all()
