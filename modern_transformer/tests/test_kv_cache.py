import pytest
import torch

from model.config import ModelConfig
from model.generate import GenerationConfig, generate, generate_stream, sample_next_token
from model.kv_cache import KVCache
from model.transformer import TransformerLM


def _tiny_config(**overrides) -> ModelConfig:
    defaults = dict(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def test_kv_cache_validation_and_reset() -> None:
    cfg = _tiny_config()
    cache = KVCache.from_config(cfg, batch_size=2, max_seq_len=16)
    assert cache.seq_len == 0
    assert cache.memory_bytes() == 2 * 2 * 2 * 2 * 16 * 16 * 4  # 2(KV) * L * B * H_kv * T * D * fp32

    k = torch.randn(2, 2, 10, 16)
    v = torch.randn(2, 2, 10, 16)
    k_all, v_all = cache.update(0, k, v)
    assert k_all.shape == (2, 2, 10, 16)
    assert v_all.shape == (2, 2, 10, 16)
    cache.advance(10)
    assert cache.seq_len == 10

    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, torch.randn(2, 2, 7, 16), torch.randn(2, 2, 7, 16))
    with pytest.raises(ValueError, match="overflow"):
        cache.advance(7)
    with pytest.raises(IndexError, match="out of range"):
        cache.update(5, k, v)
    with pytest.raises(ValueError, match="does not match cache"):
        cache.update(0, torch.randn(3, 2, 1, 16), torch.randn(3, 2, 1, 16))

    cache.reset()
    assert cache.seq_len == 0


def test_kv_cache_exact_parity_single_and_chunked_decode() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = TransformerLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 20))

    with torch.inference_mode():
        full_logits = model(ids)

        # Prefill 8 tokens, then decode 1 token at a time.
        cache_single = KVCache.from_config(cfg, batch_size=2)
        prefill_logits = model(ids[:, :8], kv_cache=cache_single)
        torch.testing.assert_close(prefill_logits, full_logits[:, :8, :], atol=1e-5, rtol=1e-5)

        step_logits = []
        for t in range(8, 20):
            out = model(ids[:, t : t + 1], kv_cache=cache_single)
            step_logits.append(out)
        cat_logits = torch.cat([prefill_logits, *step_logits], dim=1)
        torch.testing.assert_close(cat_logits, full_logits, atol=1e-5, rtol=1e-5)
        assert cache_single.seq_len == 20

        # Chunked prefill/decode: 7 + 5 + 8 tokens (tests bottom-right causal mask when t > 1).
        cache_chunk = KVCache.from_config(cfg, batch_size=2)
        c1 = model(ids[:, :7], kv_cache=cache_chunk)
        c2 = model(ids[:, 7:12], kv_cache=cache_chunk)
        c3 = model(ids[:, 12:20], kv_cache=cache_chunk)
        torch.testing.assert_close(torch.cat([c1, c2, c3], dim=1), full_logits, atol=1e-5, rtol=1e-5)


def test_logits_to_keep_matches_full_tail() -> None:
    torch.manual_seed(1)
    cfg = _tiny_config()
    model = TransformerLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 15))

    with torch.inference_mode():
        full = model(ids)
        last1 = model(ids, logits_to_keep=1)
        last4 = model(ids, logits_to_keep=4)

    torch.testing.assert_close(last1, full[:, -1:, :], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(last4, full[:, -4:, :], atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="logits_to_keep"):
        model(ids, logits_to_keep=0)


def test_generate_kv_cache_matches_no_cache_greedy() -> None:
    torch.manual_seed(2)
    cfg = _tiny_config()
    model = TransformerLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 10))

    cached = generate(
        model,
        prompt,
        GenerationConfig(max_new_tokens=12, temperature=0.0, use_kv_cache=True),
    )
    uncached = generate(
        model,
        prompt,
        GenerationConfig(max_new_tokens=12, temperature=0.0, use_kv_cache=False),
    )
    assert cached.shape == (2, 22)
    assert torch.equal(cached, uncached)


def test_generate_left_padded_batch_parity() -> None:
    torch.manual_seed(3)
    cfg = _tiny_config()
    model = TransformerLM(cfg).eval()

    # Row 0 has 3 left-pad tokens; row 1 has 0 pad tokens.
    prompt = torch.randint(1, cfg.vocab_size, (2, 8))
    prompt[0, :3] = 0
    mask = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )

    gen_cfg = GenerationConfig(max_new_tokens=6, temperature=0.0, use_kv_cache=True)
    batched_out = generate(model, prompt, gen_cfg, attention_mask=mask)
    solo_row0 = generate(model, prompt[0:1, 3:], gen_cfg)
    solo_row1 = generate(model, prompt[1:2], gen_cfg)

    assert torch.equal(batched_out[0, 8:], solo_row0[0, 5:])
    assert torch.equal(batched_out[1, 8:], solo_row1[0, 8:])

    # Also matches non-cached generation with the same left-padded mask.
    uncached = generate(
        model,
        prompt,
        GenerationConfig(max_new_tokens=6, temperature=0.0, use_kv_cache=False),
        attention_mask=mask,
    )
    assert torch.equal(batched_out, uncached)


def test_generate_eos_stopping_and_stream_and_sampling() -> None:
    torch.manual_seed(4)
    cfg = _tiny_config()
    model = TransformerLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 5))

    # Deterministic seeded sampling with top-k / top-p / repetition penalty.
    s1 = generate(
        model,
        prompt,
        GenerationConfig(
            max_new_tokens=10,
            temperature=0.9,
            top_k=16,
            top_p=0.9,
            repetition_penalty=1.1,
            seed=123,
        ),
    )
    s2 = generate(
        model,
        prompt,
        GenerationConfig(
            max_new_tokens=10,
            temperature=0.9,
            top_k=16,
            top_p=0.9,
            repetition_penalty=1.1,
            seed=123,
        ),
    )
    assert torch.equal(s1, s2)
    assert s1.shape == (2, 15)

    # Stream matches generate() output.
    streamed = list(
        generate_stream(
            model,
            prompt,
            GenerationConfig(max_new_tokens=8, temperature=0.0),
        )
    )
    streamed_full = torch.cat([prompt, torch.stack(streamed, dim=1)], dim=1)
    direct_full = generate(
        model,
        prompt,
        GenerationConfig(max_new_tokens=8, temperature=0.0),
    )
    assert torch.equal(streamed_full, direct_full)

    # Immediate EOS stopping emits only the EOS token.
    with torch.inference_mode():
        next_tok = int(model(prompt)[:, -1, :].argmax(dim=-1)[0].item())
    stopped = generate(
        model,
        prompt[0],  # 1D prompt supported
        GenerationConfig(max_new_tokens=10, temperature=0.0, eos_token_id=next_tok),
    )
    assert stopped.shape == (1, 6)
    assert int(stopped[0, -1].item()) == next_tok


def test_sample_next_token_guards_and_repetition_penalty() -> None:
    logits = torch.tensor([[1.0, 2.0, 0.5, -1.0]])
    g = GenerationConfig(temperature=0.0)
    assert int(sample_next_token(logits, g).item()) == 1

    # Strong repetition penalty on token 1 pushes argmax to token 0.
    penalized = sample_next_token(
        logits,
        GenerationConfig(temperature=0.0, repetition_penalty=5.0),
        generated_ids=torch.tensor([[1]]),
    )
    assert int(penalized.item()) == 0

    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=-0.1)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0.0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        GenerationConfig(repetition_penalty=0.5)
