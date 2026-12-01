"""Smoke tests for Batched AlphaZero MCTS Self-Play RL (collector, buffer, trainer, resume)."""

from __future__ import annotations

import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np
import torch
import yaml

from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from rl.alphazero import (
    AlphaZeroConfig,
    AlphaZeroReplayBuffer,
    AlphaZeroTrainer,
    collect_alphazero_games,
)
from scripts.train_alphazero import train_alphazero


def _make_tiny_pv_ckpt(path: Path) -> None:
    cfg = ChessTransformerConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.1,
        policy_head_type="spatial",
        spatial_head_dim=32,
        use_value_head=True,
    )
    model = ChessTransformer(cfg)
    torch.save({"model_config": asdict(cfg), "model_state_dict": model.state_dict()}, path)


def test_batched_alphazero_and_buffer() -> None:
    device = torch.device("cpu")
    cfg = ChessTransformerConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1,
        policy_head_type="spatial", spatial_head_dim=32, use_value_head=True,
    )
    model = ChessTransformer(cfg).to(device)
    ref = ChessTransformer(cfg).to(device)
    ref.load_state_dict(model.state_dict())

    rng = random.Random(7)
    samples, stats = collect_alphazero_games(
        model=model,
        start_fens=[chess.STARTING_FEN, chess.STARTING_FEN],
        device=device,
        rng=rng,
        num_sims=8,
        max_plies=10,
        use_amp=False,
    )
    assert stats.total_samples == 20
    pi_sums = samples["pi_targets"].astype(np.float32).sum(axis=-1)
    assert np.allclose(pi_sums, 1.0, atol=1e-2)
    assert set(np.unique(samples["value_targets"]).tolist()).issubset({-1.0, 0.0, 1.0})

    # Test ring buffer wrap-around
    buf = AlphaZeroReplayBuffer(capacity=15)
    buf.add(samples)
    assert len(buf) == 15

    trainer = AlphaZeroTrainer(
        model=model,
        ref_model=ref,
        config=AlphaZeroConfig(lr=1e-4, kl_coef=0.02, minibatch_size=8, updates_per_iter=2, use_amp=False),
        device=device,
    )
    metrics = trainer.train_steps(buf, np.random.default_rng(42))
    assert metrics["policy_loss"] > 0.0
    assert next(model.parameters()).dtype == torch.float32
    for state in trainer.optimizer.state.values():
        if "exp_avg" in state:
            assert state["exp_avg"].dtype == torch.float32


def test_train_alphazero_end_to_end_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sft_ckpt = tmp / "sft_v3.pt"
        _make_tiny_pv_ckpt(sft_ckpt)

        cfg_path = tmp / "az.yaml"
        cfg = {
            "alphazero": {
                "fens_path": str(tmp / "missing.jsonl"),
                "total_iters": 2,
                "games_per_iter": 2,
                "move1_frac": 1.0,
                "num_sims": 6,
                "max_plies": 8,
                "buffer_capacity": 64,
                "eval_every": 1,
                "eval_positions": 2,
                "warmup_iters": 1,
                "checkpoint_dir": str(tmp / "ckpt"),
            },
            "trainer": {
                "lr": 5e-5,
                "value_loss_coef": 1.0,
                "kl_coef": 0.02,
                "minibatch_size": 8,
                "updates_per_iter": 2,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        res1 = train_alphazero(cfg_path, sft_ckpt, device_str="cpu")
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["latest_checkpoint"]).exists()

        res2 = train_alphazero(cfg_path, sft_ckpt, total_iters_override=3, device_str="cpu", resume=True)
        assert Path(res2["metrics_path"]).exists()


if __name__ == "__main__":
    test_batched_alphazero_and_buffer()
    test_train_alphazero_end_to_end_and_resume()
    print("ALL ALPHAZERO SELF-PLAY TESTS PASSED!")
