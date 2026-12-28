"""Fused Triton kernels and memory-efficient autograd ops for TransformerLM.

Provides:
- ``fused_swiglu(gate, up)``: Single-launch Triton forward & backward for ``SiLU(gate) * up``
  on CUDA, with seamless PyTorch fallback on CPU or when Triton is unavailable.
- ``fused_apply_rotary_pos_emb(q, k, cos, sin)``: Single-launch Triton split-half RoPE
  forward & backward (FP32 trig arithmetic, outputs in input dtype) with GQA and partial
  ``rotary_dim`` support, plus seamless PyTorch fallback.
- ``chunked_linear_cross_entropy(hidden, weight, targets, ...)``: Exact cross-entropy
  loss and gradients over ``hidden @ weight.T`` computed in memory-bounded token chunks,
  avoiding the full ``(B * T, vocab_size)`` FP32 logits + grad allocation (~1 GB saved at
  ``B=4, T=2048, V=16384``). Works on both CUDA and CPU with zero extra dependencies.

Note on RMSNorm:
    ``torch.nn.functional.rms_norm`` is already a fused CUDA kernel in PyTorch >= 2.4
    (4.6x faster than eager PyTorch), so ``src/model/norm.py`` uses it directly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


def triton_available() -> bool:
    """Return True if Triton is importable and CUDA is available."""
    return _TRITON_AVAILABLE and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# 1. Fused SwiGLU kernel (forward + backward)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        out = (g * sig) * u
        tl.store(out_ptr + offsets, out, mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        grad_out_ptr,
        gate_ptr,
        up_ptr,
        d_gate_ptr,
        d_up_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        dy = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        sig = tl.sigmoid(g)
        silu_g = g * sig
        d_up = dy * silu_g
        d_silu = sig * (1.0 + g * (1.0 - sig))
        d_gate = dy * u * d_silu

        tl.store(d_gate_ptr + offsets, d_gate, mask=mask)
        tl.store(d_up_ptr + offsets, d_up, mask=mask)


class _FusedSwiGLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: Tensor, up: Tensor) -> Tensor:
        gate_c = gate.contiguous()
        up_c = up.contiguous()
        out = torch.empty_like(gate_c)
        n_elements = gate_c.numel()
        block_size = 4096
        grid = (triton.cdiv(n_elements, block_size),)
        _swiglu_fwd_kernel[grid](
            gate_c, up_c, out, n_elements, BLOCK_SIZE=block_size, num_warps=8
        )
        ctx.save_for_backward(gate_c, up_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor) -> tuple[Tensor, Tensor]:
        gate_c, up_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        d_gate = torch.empty_like(gate_c)
        d_up = torch.empty_like(up_c)
        n_elements = gate_c.numel()
        block_size = 4096
        grid = (triton.cdiv(n_elements, block_size),)
        _swiglu_bwd_kernel[grid](
            dy_c, gate_c, up_c, d_gate, d_up, n_elements, BLOCK_SIZE=block_size, num_warps=8
        )
        return d_gate, d_up


def fused_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Compute ``SiLU(gate) * up`` using a fused Triton kernel on CUDA when available."""
    if _TRITON_AVAILABLE and gate.is_cuda and up.is_cuda and gate.shape == up.shape:
        return _FusedSwiGLUFunction.apply(gate, up)
    return F.silu(gate) * up


# ---------------------------------------------------------------------------
# 2. Fused Split-Half RoPE kernel (forward + backward)
# ---------------------------------------------------------------------------

if _TRITON_AVAILABLE:

    @triton.jit
    def _rope_half_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        seq_len,
        n_heads,
        stride_xb,
        stride_xh,
        stride_xt,
        stride_cb,
        stride_ct,
        stride_ob,
        stride_oh,
        stride_ot,
        HALF_ROT: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TAIL_DIM: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BACKWARD: tl.constexpr,
    ) -> None:
        # Program grid: (batch * n_heads, seq_len)
        bh = tl.program_id(0)
        t = tl.program_id(1)
        b = bh // n_heads
        h = bh % n_heads

        x_base = x_ptr + b * stride_xb + h * stride_xh + t * stride_xt
        o_base = out_ptr + b * stride_ob + h * stride_oh + t * stride_ot
        c_base = cos_ptr + b * stride_cb + t * stride_ct
        s_base = sin_ptr + b * stride_cb + t * stride_ct

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_ROT

        x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + HALF_ROT + offs, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(c_base + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(s_base + offs, mask=mask, other=0.0).to(tl.float32)

        if BACKWARD:
            # Inverse rotation R^T: [x1*c + x2*s, x2*c - x1*s]
            y1 = x1 * c + x2 * s
            y2 = x2 * c - x1 * s
        else:
            # Forward rotation R: [x1*c - x2*s, x2*c + x1*s]
            y1 = x1 * c - x2 * s
            y2 = x2 * c + x1 * s

        tl.store(o_base + offs, y1, mask=mask)
        tl.store(o_base + HALF_ROT + offs, y2, mask=mask)

        # Copy unrotated tail when rotary_dim < d_head (partial RoPE).
        if TAIL_DIM > 0:
            rot_dim = HALF_ROT * 2
            for tail_start in range(0, TAIL_DIM, BLOCK_HALF):
                t_offs = rot_dim + tail_start + offs
                t_mask = t_offs < HEAD_DIM
                tv = tl.load(x_base + t_offs, mask=t_mask, other=0.0)
                tl.store(o_base + t_offs, tv, mask=t_mask)


def _launch_rope_triton(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    backward: bool,
) -> Tensor:
    b, h, t, d = x.shape
    rot_dim = cos.shape[-1]
    half_rot = rot_dim // 2
    block_half = triton.next_power_of_2(half_rot)

    x_c = x.contiguous()
    cos_f = cos.to(device=x.device, dtype=torch.float32).contiguous()
    sin_f = sin.to(device=x.device, dtype=torch.float32).contiguous()

    # cos/sin expected broadcastable to (B, 1, T, rot_dim)
    if cos_f.ndim == 2:
        cos_f = cos_f.unsqueeze(0).unsqueeze(0)
        sin_f = sin_f.unsqueeze(0).unsqueeze(0)
    elif cos_f.ndim == 3:
        cos_f = cos_f.unsqueeze(1)
        sin_f = sin_f.unsqueeze(1)

    stride_cb = 0 if cos_f.shape[0] == 1 else cos_f.stride(0)
    stride_ct = cos_f.stride(2)

    out = torch.empty_like(x_c)
    grid = (b * h, t)
    _rope_half_kernel[grid](
        x_c,
        cos_f,
        sin_f,
        out,
        t,
        h,
        x_c.stride(0),
        x_c.stride(1),
        x_c.stride(2),
        stride_cb,
        stride_ct,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HALF_ROT=half_rot,
        HEAD_DIM=d,
        TAIL_DIM=d - rot_dim,
        BLOCK_HALF=block_half,
        BACKWARD=backward,
    )
    return out


class _FusedRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        cos_s = cos.detach()
        sin_s = sin.detach()
        ctx.save_for_backward(cos_s, sin_s)
        return _launch_rope_triton(x, cos_s, sin_s, backward=False)

    @staticmethod
    def backward(ctx, grad_out: Tensor) -> tuple[Tensor, None, None]:
        cos_s, sin_s = ctx.saved_tensors
        dx = _launch_rope_triton(grad_out, cos_s, sin_s, backward=True)
        return dx, None, None


def fused_apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply split-half RoPE with Triton on CUDA when available, else exact PyTorch."""
    if _TRITON_AVAILABLE and q.is_cuda and k.is_cuda and q.ndim == 4 and k.ndim == 4:
        return (
            _FusedRoPEFunction.apply(q, cos, sin),
            _FusedRoPEFunction.apply(k, cos, sin),
        )

    # Pure-PyTorch fallback (FP32 rotation math)
    rot_dim = cos.shape[-1]
    d_head = q.shape[-1]
    cos_f = cos.to(device=q.device, dtype=torch.float32)
    sin_f = sin.to(device=q.device, dtype=torch.float32)
    q_dtype, k_dtype = q.dtype, k.dtype

    def _rot_half(t: Tensor) -> Tensor:
        half = t.shape[-1] // 2
        return torch.cat((-t[..., half:], t[..., :half]), dim=-1)

    if rot_dim == d_head:
        qf = q.to(torch.float32)
        kf = k.to(torch.float32)
        return (
            (qf * cos_f + _rot_half(qf) * sin_f).to(q_dtype),
            (kf * cos_f + _rot_half(kf) * sin_f).to(k_dtype),
        )

    qp = q[..., :rot_dim].to(torch.float32)
    kp = k[..., :rot_dim].to(torch.float32)
    qp = (qp * cos_f + _rot_half(qp) * sin_f).to(q_dtype)
    kp = (kp * cos_f + _rot_half(kp) * sin_f).to(k_dtype)
    return (
        torch.cat((qp, q[..., rot_dim:]), dim=-1),
        torch.cat((kp, k[..., rot_dim:]), dim=-1),
    )


# ---------------------------------------------------------------------------
# 3. Chunked Linear Cross-Entropy (exact math, ~8x lower logits VRAM)
# ---------------------------------------------------------------------------


class _ChunkedLinearCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        targets: Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> Tensor:
        # hidden: (N, D), weight: (V, D), targets: (N,)
        n_tokens = hidden.shape[0]
        valid_mask = targets != ignore_index
        num_valid = int(valid_mask.sum().item())

        if num_valid == 0:
            ctx.save_for_backward(hidden, weight, targets)
            ctx.ignore_index = ignore_index
            ctx.chunk_size = chunk_size
            ctx.num_valid = 0
            return hidden.new_zeros((), dtype=torch.float32)

        total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden[start:end]
            t_c = targets[start:end]
            logits_c = F.linear(h_c, weight).to(torch.float32)
            total_loss = total_loss + F.cross_entropy(
                logits_c, t_c, ignore_index=ignore_index, reduction="sum"
            )

        ctx.save_for_backward(hidden, weight, targets)
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.num_valid = num_valid
        return total_loss / float(num_valid)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> tuple[Tensor, Tensor, None, None, None]:
        hidden, weight, targets = ctx.saved_tensors
        ignore_index = ctx.ignore_index
        chunk_size = ctx.chunk_size
        num_valid = ctx.num_valid

        if num_valid == 0:
            return torch.zeros_like(hidden), torch.zeros_like(weight), None, None, None

        scale = grad_output.to(torch.float32) / float(num_valid)
        n_tokens = hidden.shape[0]
        d_hidden = torch.empty_like(hidden)
        # Accumulate weight gradient in float32 for precision across chunks.
        d_weight_acc = torch.zeros_like(weight, dtype=torch.float32)

        for start in range(0, n_tokens, chunk_size):
            end = min(start + chunk_size, n_tokens)
            h_c = hidden[start:end]
            t_c = targets[start:end]
            valid_c = t_c != ignore_index

            logits_c = F.linear(h_c, weight).to(torch.float32)
            probs_c = F.softmax(logits_c, dim=-1)

            if valid_c.any():
                row_idx = torch.nonzero(valid_c, as_tuple=False).squeeze(-1)
                probs_c[row_idx, t_c[row_idx]] -= 1.0
                probs_c = probs_c * valid_c.unsqueeze(-1).to(probs_c.dtype)
                dlogits_c = (probs_c * scale).to(hidden.dtype)
                d_hidden[start:end] = dlogits_c @ weight
                d_weight_acc.add_((dlogits_c.transpose(0, 1) @ h_c).to(torch.float32))
            else:
                d_hidden[start:end].zero_()

        return d_hidden, d_weight_acc.to(weight.dtype), None, None, None


def chunked_linear_cross_entropy(
    hidden_states: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 1024,
) -> Tensor:
    """Compute exact cross-entropy loss over ``hidden_states @ weight.T`` in chunks.

    Args:
        hidden_states: Normalized trunk outputs of shape ``(B, T, D)`` or ``(N, D)``.
        weight: LM-head projection matrix of shape ``(vocab_size, D)``.
        targets: Target token IDs of shape ``(B, T)`` or ``(N,)``.
        ignore_index: Target value excluded from loss (default ``-100``).
        chunk_size: Maximum number of tokens materialized in logits at once.

    Returns:
        Scalar mean cross-entropy loss in ``float32``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    hidden_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets_1d = targets.reshape(-1)
    if hidden_2d.shape[0] != targets_1d.shape[0]:
        raise ValueError(
            f"Token count mismatch: hidden={hidden_2d.shape[0]} vs targets={targets_1d.shape[0]}"
        )
    return _ChunkedLinearCrossEntropyFunction.apply(
        hidden_2d, weight, targets_1d, ignore_index, chunk_size
    )
