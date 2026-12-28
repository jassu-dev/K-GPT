import torch.nn.functional as F
from torch import Tensor, nn

from model.config import ModelConfig
from model.kernels import fused_swiglu


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network: W_down(SiLU(W_gate(x)) * W_up(x))."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_ff = config.d_ff
        self.dropout = config.dropout

        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=config.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 2 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected x with last dim {self.d_model} and ndim >= 2, got {tuple(x.shape)}"
            )
        hidden = fused_swiglu(self.gate_proj(x), self.up_proj(x))
        out = self.down_proj(hidden)
        if self.dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout, training=True)
        return out
