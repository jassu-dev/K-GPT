import pytest

from model.config import ModelConfig
from model.params import (
    calculate_parameters,
    count_trainable_parameters,
    verify_parameter_count,
)
from model.transformer import TransformerLM


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"tie_word_embeddings": False},
        {"bias": True},
        {"qk_norm": False},
        {"n_kv_heads": 1},
        {"n_kv_heads": 4},
        {"n_kv_heads": 8},
        {"vocab_size": 32_768, "d_model": 384, "n_heads": 6, "n_kv_heads": 2, "d_ff": 1024},
        {"vocab_size": 8_192, "d_ff": 1408},
    ],
)
def test_analytical_matches_actual_model_exactly(kwargs: dict) -> None:
    cfg = ModelConfig(**kwargs)
    model = TransformerLM(cfg)
    breakdown = verify_parameter_count(model, cfg)
    assert breakdown.total == count_trainable_parameters(model)


def test_primary_budget_and_report() -> None:
    cfg = ModelConfig()
    b = calculate_parameters(cfg)
    assert b.total == 29_369_856
    assert b.in_budget(20_000_000, 30_000_000)

    untied = calculate_parameters(ModelConfig(tie_word_embeddings=False))
    assert not untied.in_budget(20_000_000, 30_000_000)

    report = b.format_report()
    assert "29,369,856" in report
    assert "28.56%" in report


def test_count_trainable_and_mismatch_error() -> None:
    cfg = ModelConfig(d_model=64, n_heads=2, n_kv_heads=1, d_ff=128, n_layers=2, vocab_size=256)
    model = TransformerLM(cfg)
    full = count_trainable_parameters(model)
    model.embed_tokens.weight.requires_grad_(False)
    assert count_trainable_parameters(model) == full - 256 * 64

    with pytest.raises(ValueError, match="Parameter mismatch"):
        verify_parameter_count(model, cfg)
