from pathlib import Path

import numpy as np
import pytest
import torch

from model.config import ModelConfig
from model.transformer import TransformerLM
from training.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from training.config import TrainConfig
from training.data import BinaryTokenDataset, SyntheticTokenDataset, create_dataloader
from training.optim import configure_optimizer, get_lr
from training.trainer import Trainer


def _tiny_model_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
    )


def test_train_config_validation_and_roundtrip(tmp_path: Path) -> None:
    cfg = TrainConfig(synthetic=True, seq_len=16, micro_batch_size=2, grad_accum_steps=3)
    assert cfg.tokens_per_step == 96

    cfg_path = tmp_path / "cfg.json"
    cfg.save_json(cfg_path)
    loaded = TrainConfig.load_json(cfg_path)
    assert loaded == cfg

    with pytest.raises(ValueError, match="train_bin"):
        TrainConfig(synthetic=False, train_bin=None)
    with pytest.raises(ValueError, match="min_lr"):
        TrainConfig(synthetic=True, learning_rate=1e-3, min_lr=2e-3)


def test_lr_schedules() -> None:
    cosine = TrainConfig(
        synthetic=True,
        learning_rate=1.0,
        min_lr=0.1,
        warmup_steps=10,
        max_steps=100,
        lr_schedule="cosine",
    )
    assert get_lr(0, cosine) == pytest.approx(0.1)
    assert get_lr(9, cosine) == pytest.approx(1.0)
    assert get_lr(100, cosine) == pytest.approx(0.1)
    assert 0.1 < get_lr(55, cosine) < 1.0

    constant = TrainConfig(
        synthetic=True,
        learning_rate=1.0,
        min_lr=0.1,
        warmup_steps=5,
        max_steps=50,
        lr_schedule="constant",
    )
    assert get_lr(4, constant) == pytest.approx(1.0)
    assert get_lr(40, constant) == pytest.approx(1.0)

    wsd = TrainConfig(
        synthetic=True,
        learning_rate=1.0,
        min_lr=0.0,
        warmup_steps=10,
        max_steps=100,
        lr_schedule="wsd",
        wsd_decay_fraction=0.2,
    )
    assert get_lr(50, wsd) == pytest.approx(1.0)
    assert get_lr(90, wsd) == pytest.approx(0.5)
    assert get_lr(100, wsd) == pytest.approx(0.0)


def test_optimizer_weight_decay_grouping() -> None:
    model = TransformerLM(_tiny_model_cfg())
    opt = configure_optimizer(model, weight_decay=0.1, learning_rate=1e-3)
    decay_group, nodecay_group = opt.param_groups

    assert decay_group["weight_decay"] == 0.1
    assert nodecay_group["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in nodecay_group["params"])

    total_grouped = sum(p.numel() for g in opt.param_groups for p in g["params"])
    total_unique = sum(p.numel() for p in model.parameters())
    assert total_grouped == total_unique


@pytest.mark.parametrize("dtype_str,np_dtype", [("uint16", np.uint16), ("uint32", np.uint32)])
def test_binary_token_dataset(tmp_path: Path, dtype_str: str, np_dtype) -> None:
    tokens = np.arange(200, dtype=np_dtype) % 64
    bin_path = tmp_path / f"tokens_{dtype_str}.bin"
    tokens.tofile(bin_path)

    ds = BinaryTokenDataset(bin_path, seq_len=16, dtype=dtype_str, mode="sequential")
    assert len(ds) == (200 - 1) // 16
    x, y = ds[0]
    assert x.shape == (16,) and y.shape == (16,)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert torch.equal(x[1:], y[:-1])


def test_checkpoint_save_load_and_prune(tmp_path: Path) -> None:
    m_cfg = _tiny_model_cfg()
    t_cfg = TrainConfig(synthetic=True, seq_len=16, micro_batch_size=2, grad_accum_steps=1)
    model = TransformerLM(m_cfg)
    opt = configure_optimizer(model, weight_decay=0.1, learning_rate=1e-3)

    ckpt_path = tmp_path / "step_000010.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        step=10,
        tokens_seen=320,
        model_config=m_cfg,
        train_config=t_cfg,
        metrics={"val_loss": 2.5},
    )

    model2 = TransformerLM(m_cfg)
    opt2 = configure_optimizer(model2, weight_decay=0.1, learning_rate=1e-3)
    meta = load_checkpoint(ckpt_path, model=model2, optimizer=opt2, restore_rng=True)
    assert meta["step"] == 10
    assert meta["tokens_seen"] == 320
    assert meta["metrics"]["val_loss"] == 2.5
    assert model2.lm_head.weight is model2.embed_tokens.weight
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)

    # Prune keeps newest k step_*.pt and never touches best.pt / final.pt
    (tmp_path / "best.pt").write_bytes(b"best")
    (tmp_path / "final.pt").write_bytes(b"final")
    for s in (20, 30, 40):
        (tmp_path / f"step_{s:06d}.pt").write_bytes(b"x")
    removed = prune_checkpoints(tmp_path, keep_last_k=2)
    assert len(removed) == 2
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "final.pt").exists()
    assert len(list(tmp_path.glob("step_*.pt"))) == 2


def test_trainer_end_to_end_reduces_loss_and_resumes(tmp_path: Path) -> None:
    m_cfg = _tiny_model_cfg()
    # Tiny repeating dataset so loss must drop rapidly in a few steps.
    ds = SyntheticTokenDataset(num_tokens=64, seq_len=16, vocab_size=m_cfg.vocab_size, seed=7)
    loader = create_dataloader(ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False)

    t_cfg = TrainConfig(
        synthetic=True,
        seq_len=16,
        micro_batch_size=2,
        grad_accum_steps=1,
        learning_rate=5e-3,
        min_lr=5e-4,
        warmup_steps=2,
        max_steps=15,
        eval_interval=5,
        eval_steps=2,
        save_interval=10,
        log_interval=5,
        dtype="fp32",
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpts"),
        seed=0,
    )
    trainer = Trainer(m_cfg, t_cfg, train_loader=loader, val_loader=loader)
    init_val = trainer.evaluate()["val_loss"]
    res = trainer.train(verbose=False)
    assert res.final_step == 15
    assert res.best_val_loss is not None
    assert res.best_val_loss < init_val
    assert (tmp_path / "ckpts" / "best.pt").exists()
    assert (tmp_path / "ckpts" / "final.pt").exists()

    # Resume from step_000010.pt up to step 18.
    t_cfg_resume = TrainConfig(
        **{
            **t_cfg.to_dict(),
            "max_steps": 18,
            "resume_from": str(tmp_path / "ckpts" / "step_000010.pt"),
        }
    )
    trainer2 = Trainer(m_cfg, t_cfg_resume, train_loader=loader, val_loader=loader)
    assert trainer2.step == 10
    res2 = trainer2.train(verbose=False)
    assert res2.final_step == 18
