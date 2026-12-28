from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from model.transformer import TransformerLM


@dataclass(frozen=True)
class GradientReport:
    """Snapshot of initialization variance, activation RMS, and single-step gradients."""

    loss: float
    embed_grad_norm: float
    final_norm_grad_norm: float
    layer_grad_norms: list[float]
    submodule_grad_norms: dict[str, list[float]]
    activation_rms: dict[str, float]
    weight_stds: dict[str, float]
    non_finite_params: list[str]
    vanishing_params: list[str]
    exploding_params: list[str]

    @property
    def is_healthy(self) -> bool:
        return (
            not self.non_finite_params
            and not self.vanishing_params
            and not self.exploding_params
        )

    @property
    def layer_grad_ratio(self) -> float:
        lo = min(self.layer_grad_norms)
        hi = max(self.layer_grad_norms)
        return float("inf") if lo == 0.0 else hi / lo


def _tensor_rms(t: torch.Tensor) -> float:
    return t.detach().to(torch.float32).pow(2).mean().sqrt().item()


def inspect_gradient_flow(
    model: TransformerLM,
    *,
    batch_size: int = 4,
    seq_len: int = 128,
    seed: int = 0,
    vanishing_thresh: float = 1e-6,
    exploding_thresh: float = 100.0,
) -> GradientReport:
    """Run one synthetic forward+backward pass (no optimizer step) and record diagnostics."""
    device = model.embed_tokens.weight.device
    cfg = model.config

    model.zero_grad(set_to_none=True)
    was_training = model.training
    model.eval()

    activation_rms: dict[str, float] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(label: str):
        def _hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            activation_rms[label] = _tensor_rms(out)

        return _hook

    handles.append(model.embed_tokens.register_forward_hook(_make_hook("embed")))
    for i, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(_make_hook(f"L{i}")))
    handles.append(model.norm.register_forward_hook(_make_hook("final_norm")))

    try:
        gen = torch.Generator(device=device).manual_seed(seed)
        input_ids = torch.randint(
            0, cfg.vocab_size, (batch_size, seq_len), device=device, generator=gen
        )
        logits = model(input_ids)
        loss = F.cross_entropy(
            logits[:, :-1, :].to(torch.float32).reshape(-1, cfg.vocab_size),
            input_ids[:, 1:].reshape(-1),
        )
        loss.backward()
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    non_finite: list[str] = []
    vanishing: list[str] = []
    exploding: list[str] = []
    weight_stds: dict[str, float] = {}

    for name, p in model.named_parameters():
        weight_stds[name] = p.detach().to(torch.float32).std().item()
        g = p.grad
        if g is None or not torch.isfinite(g).all():
            non_finite.append(name)
            continue
        gnorm = g.detach().to(torch.float32).norm().item()
        if gnorm < vanishing_thresh:
            vanishing.append(name)
        elif gnorm > exploding_thresh:
            exploding.append(name)

    def _grad_norm(param: nn.Parameter | None) -> float:
        if param is None or param.grad is None:
            return float("nan")
        return param.grad.detach().to(torch.float32).norm().item()

    layer_grad_norms: list[float] = []
    sub_keys = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_norm",
        "k_norm",
        "gate_proj",
        "up_proj",
        "down_proj",
        "attn_norm",
        "ffn_norm",
    ]
    submodule_grad_norms: dict[str, list[float]] = {k: [] for k in sub_keys}

    for block in model.blocks:
        sq = 0.0
        for p in block.parameters():
            if p.grad is not None:
                gn = p.grad.detach().to(torch.float32).norm().item()
                sq += gn * gn
        layer_grad_norms.append(sq**0.5)

        submodule_grad_norms["q_proj"].append(_grad_norm(block.attn.q_proj.weight))
        submodule_grad_norms["k_proj"].append(_grad_norm(block.attn.k_proj.weight))
        submodule_grad_norms["v_proj"].append(_grad_norm(block.attn.v_proj.weight))
        submodule_grad_norms["o_proj"].append(_grad_norm(block.attn.o_proj.weight))
        submodule_grad_norms["q_norm"].append(
            _grad_norm(block.attn.q_norm.weight) if block.attn.q_norm is not None else float("nan")
        )
        submodule_grad_norms["k_norm"].append(
            _grad_norm(block.attn.k_norm.weight) if block.attn.k_norm is not None else float("nan")
        )
        submodule_grad_norms["gate_proj"].append(_grad_norm(block.ffn.gate_proj.weight))
        submodule_grad_norms["up_proj"].append(_grad_norm(block.ffn.up_proj.weight))
        submodule_grad_norms["down_proj"].append(_grad_norm(block.ffn.down_proj.weight))
        submodule_grad_norms["attn_norm"].append(_grad_norm(block.attn_norm.weight))
        submodule_grad_norms["ffn_norm"].append(_grad_norm(block.ffn_norm.weight))

    report = GradientReport(
        loss=loss.item(),
        embed_grad_norm=_grad_norm(model.embed_tokens.weight),
        final_norm_grad_norm=_grad_norm(model.norm.weight),
        layer_grad_norms=layer_grad_norms,
        submodule_grad_norms=submodule_grad_norms,
        activation_rms=activation_rms,
        weight_stds=weight_stds,
        non_finite_params=non_finite,
        vanishing_params=vanishing,
        exploding_params=exploding,
    )
    model.zero_grad(set_to_none=True)
    return report
