"""Phase 8: Initialization & Gradient Flow Analysis (no training / optimizer steps)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from model.config import ModelConfig
from model.diagnostics import GradientReport, inspect_gradient_flow
from model.transformer import TransformerLM


def _build_model(
    seed: int,
    *,
    init_std: float = 0.02,
    residual_scale: bool = True,
    qk_norm: bool = True,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> TransformerLM:
    torch.manual_seed(seed)
    cfg = ModelConfig(qk_norm=qk_norm)
    model = TransformerLM(cfg)
    model.reset_parameters(init_std=init_std)
    if not residual_scale:
        for block in model.blocks:
            nn.init.normal_(block.attn.o_proj.weight, std=init_std)
            nn.init.normal_(block.ffn.down_proj.weight, std=init_std)
    return model.to(device=device, dtype=dtype)


def main() -> None:
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2, 3, 4]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    scaled_reports: list[GradientReport] = []
    unscaled_reports: list[GradientReport] = []
    bf16_reports: list[GradientReport] = []

    print("=== Multi-Seed Gradient Flow (Depth-Scaled FP32) ===")
    for s in seeds:
        r = inspect_gradient_flow(_build_model(s, residual_scale=True), seed=100 + s)
        scaled_reports.append(r)
        print(
            f"  seed={s}  loss={r.loss:.4f}  healthy={r.is_healthy}  "
            f"ratio={r.layer_grad_ratio:.3f}  embed_g={r.embed_grad_norm:.4f}  "
            f"L0..L7={[round(v, 4) for v in r.layer_grad_norms]}"
        )
        if not r.is_healthy:
            print(f"    non_finite={r.non_finite_params} vanishing={r.vanishing_params} exploding={r.exploding_params}")

    print("\n=== Unscaled Init Ablation (0.02 everywhere, FP32) ===")
    for s in seeds:
        r = inspect_gradient_flow(_build_model(s, residual_scale=False), seed=100 + s)
        unscaled_reports.append(r)
    mean_unscaled = np.mean([r.layer_grad_norms for r in unscaled_reports], axis=0)
    print(f"  mean L0..L7: {[round(float(v), 4) for v in mean_unscaled]}")
    print(f"  mean ratio:  {np.mean([r.layer_grad_ratio for r in unscaled_reports]):.3f}")

    no_qk_report = inspect_gradient_flow(
        _build_model(0, residual_scale=True, qk_norm=False), seed=100
    )
    print(
        f"\n=== QK-Norm=False Ablation (seed=0) ===\n"
        f"  loss={no_qk_report.loss:.4f}  healthy={no_qk_report.is_healthy}  "
        f"ratio={no_qk_report.layer_grad_ratio:.3f}  "
        f"L0..L7={[round(v, 4) for v in no_qk_report.layer_grad_norms]}"
    )

    if device == "cuda":
        print("\n=== CUDA BF16 Multi-Seed Validation ===")
        for s in seeds:
            r = inspect_gradient_flow(
                _build_model(s, residual_scale=True, device="cuda", dtype=torch.bfloat16),
                seed=100 + s,
            )
            bf16_reports.append(r)
            print(
                f"  seed={s}  loss={r.loss:.4f}  healthy={r.is_healthy}  "
                f"ratio={r.layer_grad_ratio:.3f}  embed_g={r.embed_grad_norm:.4f}"
            )
            if r.vanishing_params or r.exploding_params or r.non_finite_params:
                print(
                    f"    non_finite={r.non_finite_params} "
                    f"vanishing={r.vanishing_params} exploding={r.exploding_params}"
                )

    print("\n=== Submodule Gradient Norms (Seed 0, Depth-Scaled FP32) ===")
    r0 = scaled_reports[0]
    for k, vals in r0.submodule_grad_norms.items():
        print(f"  {k:10s} L0..L7: {[round(v, 5) for v in vals]}")

    print("\n=== Activation RMS Across Depth (Seed 0) ===")
    act_keys = ["embed"] + [f"L{i}" for i in range(8)] + ["final_norm"]
    print("  Scaled  :", [round(r0.activation_rms[k], 5) for k in act_keys])
    print("  Unscaled:", [round(unscaled_reports[0].activation_rms[k], 5) for k in act_keys])
    print("  NoQKNorm:", [round(no_qk_report.activation_rms[k], 5) for k in act_keys])

    print("\n=== Initial Weight Std Verification (Seed 0) ===")
    for label, key in [
        ("embed_tokens", "embed_tokens.weight"),
        ("L0.q_proj", "blocks.0.attn.q_proj.weight"),
        ("L0.o_proj", "blocks.0.attn.o_proj.weight"),
        ("L0.gate_proj", "blocks.0.ffn.gate_proj.weight"),
        ("L0.down_proj", "blocks.0.ffn.down_proj.weight"),
        ("L7.o_proj", "blocks.7.attn.o_proj.weight"),
        ("L7.down_proj", "blocks.7.ffn.down_proj.weight"),
    ]:
        print(f"  {label:14s}: std={r0.weight_stds[key]:.6f}")

    # --- Visualization ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    layers = np.arange(8)

    # Panel 1: Per-layer grad norm across seeds
    ax = axes[0, 0]
    scaled_mat = np.array([r.layer_grad_norms for r in scaled_reports])
    unscaled_mat = np.array([r.layer_grad_norms for r in unscaled_reports])
    for i in range(len(seeds)):
        ax.plot(layers, scaled_mat[i], color="tab:blue", alpha=0.25, linewidth=1)
        ax.plot(layers, unscaled_mat[i], color="tab:orange", alpha=0.25, linewidth=1)
    ax.plot(layers, scaled_mat.mean(0), color="tab:blue", marker="o", linewidth=2, label="Depth-scaled FP32 (mean)")
    ax.plot(layers, unscaled_mat.mean(0), color="tab:orange", marker="s", linewidth=2, label="Unscaled FP32 (mean)")
    if bf16_reports:
        bf16_mat = np.array([r.layer_grad_norms for r in bf16_reports])
        ax.plot(layers, bf16_mat.mean(0), color="tab:green", marker="^", linestyle="--", linewidth=2, label="Depth-scaled CUDA BF16")
    ax.set_title("Per-Layer Total Gradient L2 Norm (5 Seeds)")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Gradient L2 Norm")
    ax.set_xticks(layers)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Log-scale submodule gradient heatmap (Seed 0, Depth-Scaled FP32)
    ax = axes[0, 1]
    sub_names = list(r0.submodule_grad_norms.keys())
    heat = np.array([r0.submodule_grad_norms[k] for k in sub_names], dtype=float)
    im = ax.imshow(np.log10(np.maximum(heat, 1e-12)), aspect="auto", cmap="viridis")
    ax.set_yticks(np.arange(len(sub_names)))
    ax.set_yticklabels(sub_names, fontsize=8)
    ax.set_xticks(layers)
    ax.set_xlabel("Layer Index")
    ax.set_title("Submodule log10(Grad L2 Norm) — Seed 0")
    fig.colorbar(im, ax=ax, label="log10(||g||_2)")

    # Panel 3: Activation RMS across depth
    ax = axes[1, 0]
    x_pos = np.arange(len(act_keys))
    ax.plot(x_pos, [r0.activation_rms[k] for k in act_keys], marker="o", label="Depth-scaled")
    ax.plot(x_pos, [unscaled_reports[0].activation_rms[k] for k in act_keys], marker="s", label="Unscaled")
    ax.plot(x_pos, [no_qk_report.activation_rms[k] for k in act_keys], marker="^", linestyle="--", label="No QK-Norm")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(act_keys, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Activation RMS")
    ax.set_title("Activation RMS Progression Across Depth")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Multi-seed max/min layer gradient ratio
    ax = axes[1, 1]
    x_s = np.arange(len(seeds))
    w = 0.25
    ax.bar(x_s - w, [r.layer_grad_ratio for r in scaled_reports], width=w, label="Depth-scaled FP32")
    ax.bar(x_s, [r.layer_grad_ratio for r in unscaled_reports], width=w, label="Unscaled FP32")
    if bf16_reports:
        ax.bar(x_s + w, [r.layer_grad_ratio for r in bf16_reports], width=w, label="Depth-scaled BF16")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(x_s)
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_ylabel("max / min Layer Grad Norm")
    ax.set_title("Layer Gradient Balance Across Seeds (1.0 = Ideal)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Phase 8: 8-Layer 29.37M Transformer — Init & Gradient Flow Diagnostics", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig_path = out_dir / "gradient_flow.png"
    fig.savefig(fig_path)
    print(f"\nSaved visualization to {fig_path}")


if __name__ == "__main__":
    main()
