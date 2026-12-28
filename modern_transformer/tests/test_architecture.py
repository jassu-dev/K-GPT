"""Phase 9: End-to-end architecture tests closing gaps beyond unit-level modules."""

import io

import pytest
import torch
import torch.nn.functional as F

from model.config import ModelConfig
from model.norm import RMSNorm
from model.transformer import TransformerLM


def test_deterministic_initialization_and_seed_sensitivity() -> None:
    cfg = ModelConfig()

    torch.manual_seed(1234)
    m1 = TransformerLM(cfg)
    torch.manual_seed(1234)
    m2 = TransformerLM(cfg)
    torch.manual_seed(5678)
    m3 = TransformerLM(cfg)

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Mismatch for {n1}"

    assert not torch.equal(m1.embed_tokens.weight, m3.embed_tokens.weight)
    assert not torch.equal(m1.blocks[0].attn.q_proj.weight, m3.blocks[0].attn.q_proj.weight)

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        assert torch.equal(m1(ids), m2(ids))
        assert not torch.allclose(m1(ids), m3(ids))

    # Re-initializing with the same seed reproduces exact weights and preserves tying
    torch.manual_seed(1234)
    m1.reset_parameters()
    torch.manual_seed(1234)
    m3.reset_parameters()
    assert m3.lm_head.weight is m3.embed_tokens.weight
    for p1, p3 in zip(m1.parameters(), m3.parameters(), strict=True):
        assert torch.equal(p1, p3)


def test_full_model_batch_independence_and_sizes() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    model = TransformerLM(cfg).eval()

    ids_a = torch.randint(0, cfg.vocab_size, (1, 17))
    ids_b = torch.randint(0, cfg.vocab_size, (1, 17))
    ids_ab = torch.cat([ids_a, ids_b], dim=0)

    with torch.no_grad():
        out_a = model(ids_a)
        out_b = model(ids_b)
        out_ab = model(ids_ab)

    torch.testing.assert_close(out_ab[0:1], out_a, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_ab[1:2], out_b, atol=1e-5, rtol=1e-5)

    for b in (1, 3, 5):
        out = model(torch.randint(0, cfg.vocab_size, (b, 8)))
        assert out.shape == (b, 8, cfg.vocab_size)


@pytest.mark.parametrize("seq_len", [1, 2, 7, 63, 64, 256])
def test_full_model_variable_seq_lengths(seq_len: int) -> None:
    torch.manual_seed(1)
    cfg = ModelConfig()
    model = TransformerLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, seq_len))
    with torch.no_grad():
        logits = model(ids)
    assert logits.shape == (2, seq_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()


def test_full_model_sdpa_vs_manual_parity() -> None:
    torch.manual_seed(2)
    cfg = ModelConfig()
    model = TransformerLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 29))
    mask = torch.ones(2, 29, dtype=torch.bool)
    mask[0, 20:] = False
    mask[1, :5] = False  # left-padded edge case

    with torch.no_grad():
        out_sdpa = model(ids, attention_mask=mask, use_sdpa=True)
        out_manual = model(ids, attention_mask=mask, use_sdpa=False)
    torch.testing.assert_close(out_sdpa, out_manual, atol=1e-4, rtol=1e-4)
    assert torch.isfinite(out_sdpa).all()


def test_state_dict_roundtrip_preserves_tying_and_outputs() -> None:
    torch.manual_seed(3)
    cfg = ModelConfig()
    model = TransformerLM(cfg).eval()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)

    restored = TransformerLM(cfg).eval()
    restored.load_state_dict(torch.load(buf, weights_only=True))
    assert restored.lm_head.weight is restored.embed_tokens.weight

    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        assert torch.equal(model(ids), restored(ids))


def test_numerical_stability_repeated_tokens_and_rmsnorm_extreme_grads() -> None:
    torch.manual_seed(4)
    cfg = ModelConfig()
    model = TransformerLM(cfg)
    # Edge case: identical repeated token IDs (rank-1 input embeddings)
    ids = torch.full((2, 32), 42, dtype=torch.long)
    logits = model(ids)
    assert torch.isfinite(logits).all()
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"

    # RMSNorm backward stability across extreme input scales
    norm = RMSNorm(512, eps=1e-6)
    for scale in (1e-4, 1.0, 1e4):
        x = (torch.randn(2, 8, 512) * scale).requires_grad_(True)
        y = norm(x)
        y.sum().backward()
        assert torch.isfinite(y).all()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()
        norm.zero_grad(set_to_none=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_full_model_max_seq_len_cuda_bf16() -> None:
    torch.manual_seed(5)
    cfg = ModelConfig()
    model = TransformerLM(cfg).to(device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len), device="cuda")
    logits = model(ids)
    assert logits.shape == (1, cfg.max_seq_len, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    loss = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, cfg.vocab_size),
        ids[:, 1:].reshape(-1),
    )
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad CUDA grad for {name}"
