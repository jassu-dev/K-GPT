import pytest
import torch

from model.config import ModelConfig
from model.rope import RotaryEmbedding, apply_rotary_pos_emb, rotate_half


def _reference_complex_rope(x: torch.Tensor, positions: torch.Tensor, base: float) -> torch.Tensor:
    """Direct 2D rotation matrix reference on paired split-half dims (x_i, x_{i+d/2})."""
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    angles = positions.float().unsqueeze(-1) * inv_freq  # (..., half)
    cos = angles.cos()
    sin = angles.sin()
    x_f = x.float()
    x1 = x_f[..., :half]
    x2 = x_f[..., half:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat((out1, out2), dim=-1).to(x.dtype)


def test_config_validation_and_defaults() -> None:
    cfg = ModelConfig()
    assert cfg.d_head == 64
    assert cfg.resolved_rotary_dim == 64
    assert cfg.kv_group_size == 4

    with pytest.raises(ValueError, match="even integer"):
        ModelConfig(rotary_dim=31)
    with pytest.raises(ValueError, match="even integer"):
        ModelConfig(rotary_dim=128)
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(n_heads=8, n_kv_heads=3)


def test_matches_explicit_2d_rotation() -> None:
    torch.manual_seed(0)
    b, h, h_kv, t, d = 2, 8, 2, 17, 64
    base = 10_000.0
    rope = RotaryEmbedding(rotary_dim=d, max_seq_len=64, base=base)
    q = torch.randn(b, h, t, d)
    k = torch.randn(b, h_kv, t, d)
    cos, sin = rope(t)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

    pos = torch.arange(t)
    q_ref = _reference_complex_rope(q, pos.view(1, 1, t), base)
    k_ref = _reference_complex_rope(k, pos.view(1, 1, t), base)
    torch.testing.assert_close(q_rot, q_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_rot, k_ref, atol=1e-5, rtol=1e-5)


def test_relative_position_invariance() -> None:
    """Dot product <R(m)q, R(n)k> must depend only on (m - n)."""
    torch.manual_seed(1)
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=256)
    q = torch.randn(1, 4, 1, 64)
    k = torch.randn(1, 4, 1, 64)

    dots = []
    delta = 13
    for shift in (0, 5, 42, 150):
        cos_q, sin_q = rope(1, offset=shift + delta)
        cos_k, sin_k = rope(1, offset=shift)
        q_r, _ = apply_rotary_pos_emb(q, k, cos_q, sin_q)
        _, k_r = apply_rotary_pos_emb(q, k, cos_k, sin_k)
        dots.append((q_r * k_r).sum(dim=-1))

    for d in dots[1:]:
        torch.testing.assert_close(d, dots[0], atol=1e-4, rtol=1e-4)


def test_norm_preservation_and_zero_position_identity() -> None:
    torch.manual_seed(2)
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=128)
    q = torch.randn(2, 8, 32, 64)
    k = torch.randn(2, 2, 32, 64)
    cos, sin = rope(32)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5, rtol=1e-5)

    # At position 0, angle is 0 -> exact identity
    torch.testing.assert_close(q_rot[:, :, 0, :], q[:, :, 0, :], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_rot[:, :, 0, :], k[:, :, 0, :], atol=1e-6, rtol=1e-6)


def test_partial_rotary_dim_leaves_tail_unchanged() -> None:
    torch.manual_seed(3)
    d_head, rot_dim = 64, 32
    rope = RotaryEmbedding(rotary_dim=rot_dim, max_seq_len=64)
    q = torch.randn(2, 8, 12, d_head)
    k = torch.randn(2, 2, 12, d_head)
    cos, sin = rope(12)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    # Tail unrotated
    torch.testing.assert_close(q_rot[..., rot_dim:], q[..., rot_dim:], atol=0.0, rtol=0.0)
    torch.testing.assert_close(k_rot[..., rot_dim:], k[..., rot_dim:], atol=0.0, rtol=0.0)
    # Head rotated
    assert not torch.allclose(q_rot[..., :rot_dim], q[..., :rot_dim])
    assert not torch.allclose(k_rot[..., :rot_dim], k[..., :rot_dim])


def test_offsets_and_explicit_position_ids() -> None:
    torch.manual_seed(4)
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=64)
    q_full = torch.randn(2, 8, 20, 64)
    k_full = torch.randn(2, 2, 20, 64)
    cos_all, sin_all = rope(20)
    q_all, k_all = apply_rotary_pos_emb(q_full, k_full, cos_all, sin_all)

    # Contiguous offset slice matches full pass
    cos_off, sin_off = rope(7, offset=9)
    q_off, k_off = apply_rotary_pos_emb(
        q_full[:, :, 9:16, :], k_full[:, :, 9:16, :], cos_off, sin_off
    )
    torch.testing.assert_close(q_off, q_all[:, :, 9:16, :], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(k_off, k_all[:, :, 9:16, :], atol=1e-6, rtol=1e-6)

    # 1D position_ids
    pos_1d = torch.tensor([0, 5, 19])
    cos_1d, sin_1d = rope(3, position_ids=pos_1d)
    q_1d, _ = apply_rotary_pos_emb(
        q_full[:, :, pos_1d, :], k_full[:, :, pos_1d, :], cos_1d, sin_1d
    )
    torch.testing.assert_close(q_1d, q_all[:, :, pos_1d, :], atol=1e-6, rtol=1e-6)

    # 2D batched position_ids (e.g., packed sequences or left padding)
    pos_2d = torch.tensor([[0, 1, 2, 0, 1], [3, 4, 5, 6, 7]])
    cos_2d, sin_2d = rope(5, position_ids=pos_2d)
    assert cos_2d.shape == (2, 1, 5, 64)
    q_sub = q_full[:, :, :5, :]
    k_sub = k_full[:, :, :5, :]
    q_2d, _ = apply_rotary_pos_emb(q_sub, k_sub, cos_2d, sin_2d)
    # Row 0 positions 3,4 match positions 0,1
    cos_01, sin_01 = rope(2, offset=0)
    q_01, _ = apply_rotary_pos_emb(q_sub[0:1, :, 3:5, :], k_sub[0:1, :, 3:5, :], cos_01, sin_01)
    torch.testing.assert_close(q_2d[0:1, :, 3:5, :], q_01, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("seq_len", [1, 16, 128, 2048, 2300])
def test_variable_and_extended_sequence_lengths(seq_len: int) -> None:
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=128)
    cos, sin = rope(seq_len)
    assert cos.shape == (1, 1, seq_len, 64)
    assert sin.shape == (1, 1, seq_len, 64)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()


def test_scaling_modes() -> None:
    # Linear scaling by 2x means position 20 uses unscaled angle of position 10
    rope_none = RotaryEmbedding(rotary_dim=64, max_seq_len=64, scaling_type="none")
    rope_lin = RotaryEmbedding(
        rotary_dim=64, max_seq_len=64, scaling_type="linear", scaling_factor=2.0
    )
    cos_n, sin_n = rope_none(1, offset=10)
    cos_l, sin_l = rope_lin(1, offset=20)
    torch.testing.assert_close(cos_l, cos_n, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sin_l, sin_n, atol=1e-6, rtol=1e-6)

    # NTK scaling strictly increases base -> lowers frequencies
    rope_ntk = RotaryEmbedding(
        rotary_dim=64, max_seq_len=64, scaling_type="ntk", scaling_factor=4.0
    )
    assert rope_ntk.effective_base > rope_none.effective_base
    assert (rope_ntk.inv_freq <= rope_none.inv_freq).all()


def test_bf16_precision_and_gradient_flow() -> None:
    torch.manual_seed(5)
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=2048)
    q = torch.randn(2, 8, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 2, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    cos, sin = rope(64, offset=1000)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

    assert q_rot.dtype == torch.bfloat16
    assert k_rot.dtype == torch.bfloat16
    assert torch.isfinite(q_rot).all() and torch.isfinite(k_rot).all()
    torch.testing.assert_close(
        q_rot.float().norm(dim=-1), q.float().norm(dim=-1), atol=5e-2, rtol=2e-2
    )

    loss = (q_rot.float().pow(2).sum() + k_rot.float().pow(2).sum())
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()
    # Rotation is orthogonal -> gradient norm equals 2 * |x|
    torch.testing.assert_close(
        q.grad.float().norm(dim=-1), (2.0 * q.float()).norm(dim=-1), atol=1e-1, rtol=2e-2
    )


def test_invalid_inputs_raise() -> None:
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=32)
    with pytest.raises(ValueError):
        rope(0)
    with pytest.raises(ValueError):
        rope(4, offset=-1)
    with pytest.raises(ValueError):
        rope(4, offset=1, position_ids=torch.arange(4))
    with pytest.raises(ValueError):
        rope(4, position_ids=torch.arange(3))
    with pytest.raises(ValueError):
        RotaryEmbedding(rotary_dim=2, scaling_type="ntk", scaling_factor=2.0)

    q = torch.randn(1, 4, 4, 64)
    k = torch.randn(1, 4, 4, 32)
    cos, sin = rope(4)
    with pytest.raises(ValueError, match="share d_head"):
        apply_rotary_pos_emb(q, k, cos, sin)
    assert rotate_half(torch.tensor([1.0, 2.0, 3.0, 4.0])).tolist() == [-3.0, -4.0, 1.0, 2.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_bf16_roundtrip() -> None:
    rope = RotaryEmbedding(rotary_dim=64, max_seq_len=128).to("cuda")
    q = torch.randn(2, 8, 64, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 2, 64, 64, device="cuda", dtype=torch.bfloat16)
    cos, sin = rope(160, offset=0)
    q_rot, k_rot = apply_rotary_pos_emb(
        q, k, cos[:, :, :64, :], sin[:, :, :64, :]
    )
    assert q_rot.device.type == "cuda"
    assert torch.isfinite(q_rot).all() and torch.isfinite(k_rot).all()
    assert not any(True for _ in rope.state_dict())  # non-persistent buffers only
