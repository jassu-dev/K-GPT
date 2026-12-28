from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from model.kv_cache import KVCache
from model.transformer import TransformerLM


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling and stopping configuration for autoregressive decoding."""

    max_new_tokens: int = 128
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    eos_token_id: int | Sequence[int] | None = None
    pad_token_id: int = 0
    use_kv_cache: bool = True
    use_sdpa: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be non-negative, got {self.max_new_tokens}"
            )
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"top_k must be positive when set, got {self.top_k}")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1] when set, got {self.top_p}")
        if self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {self.repetition_penalty}"
            )

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        if self.eos_token_id is None:
            return ()
        if isinstance(self.eos_token_id, int):
            return (self.eos_token_id,)
        return tuple(int(tok) for tok in self.eos_token_id)


def _apply_repetition_penalty(
    logits: Tensor,
    generated_ids: Tensor,
    penalty: float,
) -> Tensor:
    """Apply sign-aware repetition penalty (Keskar et al. / HuggingFace convention)."""
    if penalty == 1.0 or generated_ids.numel() == 0:
        return logits
    out = logits.clone()
    for b in range(out.shape[0]):
        seen = torch.unique(generated_ids[b])
        scores = out[b, seen]
        out[b, seen] = torch.where(scores > 0, scores / penalty, scores * penalty)
    return out


def sample_next_token(
    logits: Tensor,
    config: GenerationConfig,
    *,
    generated_ids: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Select the next token ID for each batch row from ``logits`` of shape ``(B, V)``.

    Returns:
        Long tensor of shape ``(B,)``.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits (batch, vocab_size), got {tuple(logits.shape)}")

    scores = logits.to(torch.float32)
    if config.repetition_penalty != 1.0 and generated_ids is not None:
        scores = _apply_repetition_penalty(scores, generated_ids, config.repetition_penalty)

    if config.temperature == 0.0:
        return torch.argmax(scores, dim=-1)

    scores = scores / config.temperature
    vocab_size = scores.shape[-1]

    if config.top_k is not None and config.top_k < vocab_size:
        top_vals, _ = torch.topk(scores, k=config.top_k, dim=-1)
        cutoff = top_vals[:, -1].unsqueeze(-1)
        scores = scores.masked_fill(scores < cutoff, float("-inf"))

    if config.top_p is not None and config.top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_scores, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Shift right so the first token crossing top_p is always kept.
        remove_mask = cumulative_probs > config.top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False

        sorted_scores = sorted_scores.masked_fill(remove_mask, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(dim=-1, index=sorted_indices, src=sorted_scores)

    probs = F.softmax(scores, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _normalize_input_ids(input_ids: Tensor) -> Tensor:
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2:
        raise ValueError(
            f"Expected 1D (seq_len,) or 2D (batch, seq_len) input_ids, got {tuple(input_ids.shape)}"
        )
    if input_ids.shape[1] == 0:
        raise ValueError("input_ids must contain at least 1 prompt token")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"input_ids must have integer dtype (int32 or int64), got {input_ids.dtype}"
        )
    return input_ids.to(torch.long)


@torch.inference_mode()
def generate_stream(
    model: TransformerLM,
    input_ids: Tensor,
    config: GenerationConfig | None = None,
    *,
    attention_mask: Tensor | None = None,
) -> Generator[Tensor, None, None]:
    """Yield newly generated tokens of shape ``(batch,)`` one decoding step at a time.

    Supports both static KV-cache decoding (``use_kv_cache=True``) and full-recompute
    decoding (``use_kv_cache=False``), including left-padded batched prompts.
    """
    cfg = GenerationConfig() if config is None else config
    prompt_ids = _normalize_input_ids(input_ids)
    batch_size, prompt_len = prompt_ids.shape
    device = prompt_ids.device

    if cfg.max_new_tokens == 0:
        return

    model_dtype = model.embed_tokens.weight.dtype
    max_model_len = model.config.max_seq_len
    if model.config.rope_scaling_type == "none":
        max_total_len = max_model_len
        if prompt_len >= max_total_len:
            return
        max_steps = min(cfg.max_new_tokens, max_total_len - prompt_len)
    else:
        max_total_len = prompt_len + cfg.max_new_tokens
        max_steps = cfg.max_new_tokens

    cur_mask: Tensor | None = None
    prefill_pos_ids: Tensor | None = None
    next_pos_ids: Tensor | None = None
    if attention_mask is not None:
        if attention_mask.ndim != 2 or attention_mask.shape != (batch_size, prompt_len):
            raise ValueError(
                f"attention_mask must have shape {(batch_size, prompt_len)}, "
                f"got {tuple(attention_mask.shape)}"
            )
        cur_mask = attention_mask.to(device=device, dtype=torch.bool)
        prefill_pos_ids = (cur_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        next_pos_ids = prefill_pos_ids[:, -1:] + 1

    generator: torch.Generator | None = None
    if cfg.seed is not None:
        generator = torch.Generator(device=device).manual_seed(cfg.seed)

    eos_ids = cfg.eos_token_ids
    eos_tensor = (
        torch.tensor(eos_ids, device=device, dtype=torch.long) if eos_ids else None
    )
    finished = torch.zeros(batch_size, device=device, dtype=torch.bool)
    generated = prompt_ids

    was_training = model.training
    model.eval()
    try:
        kv_cache: KVCache | None = None
        if cfg.use_kv_cache:
            kv_cache = KVCache.from_config(
                model.config,
                batch_size=batch_size,
                max_seq_len=max_total_len,
                device=device,
                dtype=model_dtype,
            )
            # Prefill prompt in one pass; only project the final token through lm_head.
            logits = model(
                prompt_ids,
                attention_mask=cur_mask,
                position_ids=prefill_pos_ids,
                use_sdpa=cfg.use_sdpa,
                kv_cache=kv_cache,
                logits_to_keep=1,
            )[:, -1, :]
        else:
            logits = model(
                generated,
                attention_mask=cur_mask,
                position_ids=prefill_pos_ids,
                use_sdpa=cfg.use_sdpa,
                logits_to_keep=1,
            )[:, -1, :]

        for step in range(max_steps):
            next_token = sample_next_token(
                logits,
                cfg,
                generated_ids=generated if cfg.repetition_penalty != 1.0 else None,
                generator=generator,
            )
            if eos_tensor is not None:
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, cfg.pad_token_id),
                    next_token,
                )

            yield next_token

            generated = torch.cat((generated, next_token.unsqueeze(1)), dim=1)
            if eos_tensor is not None:
                hit_eos = torch.isin(next_token, eos_tensor)
                finished = finished | hit_eos
                if bool(finished.all().item()):
                    break

            if step + 1 >= max_steps:
                break

            if cur_mask is not None:
                cur_mask = torch.cat(
                    (cur_mask, torch.ones((batch_size, 1), device=device, dtype=torch.bool)),
                    dim=1,
                )

            if kv_cache is not None:
                step_pos_ids = next_pos_ids
                if next_pos_ids is not None:
                    next_pos_ids = next_pos_ids + 1
                logits = model(
                    next_token.unsqueeze(1),
                    attention_mask=cur_mask,
                    position_ids=step_pos_ids,
                    use_sdpa=cfg.use_sdpa,
                    kv_cache=kv_cache,
                )[:, -1, :]
            else:
                full_pos_ids: Tensor | None = None
                if cur_mask is not None:
                    full_pos_ids = (cur_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
                logits = model(
                    generated,
                    attention_mask=cur_mask,
                    position_ids=full_pos_ids,
                    use_sdpa=cfg.use_sdpa,
                    logits_to_keep=1,
                )[:, -1, :]
    finally:
        model.train(was_training)


@torch.inference_mode()
def generate(
    model: TransformerLM,
    input_ids: Tensor,
    config: GenerationConfig | None = None,
    *,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Autoregressively generate token continuations and return ``(batch, prompt + new)``."""
    prompt_ids = _normalize_input_ids(input_ids)
    new_tokens = list(
        generate_stream(
            model,
            prompt_ids,
            config=config,
            attention_mask=attention_mask,
        )
    )
    if not new_tokens:
        return prompt_ids
    return torch.cat((prompt_ids, torch.stack(new_tokens, dim=1)), dim=1)
