"""Smoke tests for Full-Game Self-Play GRPO (batched rollouts, league, AMP/FP32 master weights, resume)."""

from __future__ import annotations

import random
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
import yaml

from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from rl.grpo import GRPOConfig, GRPOTrainer
from rl.ppo import PPOConfig, PPOTrainer
from rl.selfplay import (
    OpponentLeague,
    collect_selfplay_rollouts,
    evaluate_vs_anchor,
    sample_start_positions,
)
from scripts.train_selfplay_rl import train_selfplay_grpo


def _make_tiny_ckpt(path: Path) -> None:
    cfg = ChessTransformerConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.0,
        policy_head_type="spatial",
        spatial_head_dim=32,
        use_value_head=False,
    )
    model = ChessTransformer(cfg)
    torch.save({"model_config": asdict(cfg), "model_state_dict": model.state_dict()}, path)


def test_batched_selfplay_and_grpo_update() -> None:
    device = torch.device("cpu")
    cfg = ChessTransformerConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1, policy_head_type="spatial", spatial_head_dim=32
    )
    learner = ChessTransformer(cfg).to(device)
    anchor = ChessTransformer(cfg).to(device)
    anchor.load_state_dict(learner.state_dict())
    league = OpponentLeague(anchor_model=anchor, max_snapshots=3)
    league.add_snapshot(learner, device)

    rng = random.Random(7)
    positions = sample_start_positions(rng, [], n_positions=2, move1_frac=1.0)
    batch, stats = collect_selfplay_rollouts(
        learner=learner,
        league=league,
        start_positions=positions,
        group_size=4,
        device=device,
        rng=rng,
        max_plies=16,
        learner_temperature=1.0,
        opponent_temperature=0.5,
        use_amp=False,
    )
    assert len(batch.episode_returns) == 8
    assert batch.num_groups == 2
    assert batch.actions.numel() > 0
    assert (stats.wins + stats.draws + stats.losses + stats.truncated) == 8

    # With lr=0 and identical weights, dropout must NOT cause spurious KL or clipping
    zero_lr_trainer = GRPOTrainer(learner, anchor, GRPOConfig(lr=0.0, kl_coef=0.05, grpo_epochs=1, minibatch_size=16), device=device)
    zero_metrics = zero_lr_trainer.update(batch)
    assert zero_metrics["kl"] < 1e-6, f"Expected ~0 KL with identical weights, got {zero_metrics['kl']}"
    assert zero_metrics["clip_frac"] == 0.0, f"Expected 0 clip_frac with lr=0, got {zero_metrics['clip_frac']}"

    trainer = GRPOTrainer(learner, anchor, GRPOConfig(lr=1e-4, kl_coef=0.05, minibatch_size=16), device=device)
    metrics = trainer.update(batch)
    assert "kl" in metrics and metrics["kl"] >= 0.0
    # Verify master weights & optimizer states stay in FP32
    assert next(learner.parameters()).dtype == torch.float32
    for state in trainer.optimizer.state.values():
        if "exp_avg" in state:
            assert state["exp_avg"].dtype == torch.float32

    eval_res = evaluate_vs_anchor(learner, anchor, ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"], device, max_plies=12, use_amp=False)
    assert eval_res["eval_games"] == 2.0


def test_train_selfplay_grpo_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sft_ckpt = tmp / "sft_base.pt"
        _make_tiny_ckpt(sft_ckpt)

        cfg_path = tmp / "rl.yaml"
        cfg = {
            "selfplay": {
                "fens_path": str(tmp / "missing.jsonl"),
                "total_steps": 2,
                "positions_per_step": 2,
                "group_size": 2,
                "max_plies": 12,
                "move1_frac": 1.0,
                "learner_temperature": 0.8,
                "opponent_temperature": 0.5,
                "opponent_update_every": 1,
                "eval_every": 1,
                "eval_positions": 2,
                "log_every": 1,
                "warmup_steps": 1,
                "checkpoint_dir": str(tmp / "ckpt"),
            },
            "grpo": {
                "lr": 2e-5,
                "kl_coef": 0.05,
                "grpo_epochs": 1,
                "minibatch_size": 16,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        res1 = train_selfplay_grpo(cfg_path, sft_ckpt, device_str="cpu")
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["latest_checkpoint"]).exists()

        # Resume for 1 more step
        res2 = train_selfplay_grpo(cfg_path, sft_ckpt, total_steps_override=3, device_str="cpu", resume=True)
        assert Path(res2["metrics_path"]).exists()


def test_train_selfplay_ppo_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg_m = ChessTransformerConfig(
            d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1,
            policy_head_type="spatial", spatial_head_dim=32, use_value_head=True,
        )
        model = ChessTransformer(cfg_m)
        sft_ckpt = tmp / "sft_v3.pt"
        torch.save({"model_config": asdict(cfg_m), "model_state_dict": model.state_dict()}, sft_ckpt)

        # Verify old_values are populated & lr=0 gives kl=0 even with dropout=0.1
        anchor = ChessTransformer(cfg_m)
        anchor.load_state_dict(model.state_dict())
        league = OpponentLeague(anchor_model=anchor, max_snapshots=2)
        batch, _ = collect_selfplay_rollouts(
            learner=model, league=league, start_positions=sample_start_positions(random.Random(3), [], 2, 1.0),
            group_size=2, device=torch.device("cpu"), rng=random.Random(3), max_plies=12,
            learner_temperature=1.0, opponent_temperature=0.5, use_amp=False,
        )
        assert batch.old_values.abs().sum().item() > 0.0, "Expected non-zero critic values in rollout!"
        z_ppo = PPOTrainer(
            model, anchor, PPOConfig(lr=0.0, kl_coef=0.03, value_anchor_coef=0.25, ppo_epochs=1, minibatch_size=16, use_amp=False),
            device=torch.device("cpu"),
        )
        zm = z_ppo.update(batch)
        assert zm["kl"] < 1e-6 and zm["clip_frac"] == 0.0

        cfg_path = tmp / "ppo.yaml"
        cfg = {
            "selfplay": {
                "fens_path": str(tmp / "missing.jsonl"),
                "total_steps": 2,
                "positions_per_step": 2,
                "group_size": 2,
                "max_plies": 12,
                "move1_frac": 1.0,
                "learner_temperature": 1.0,
                "opponent_temperature": 0.5,
                "opponent_update_every": 1,
                "eval_every": 1,
                "eval_positions": 2,
                "log_every": 1,
                "warmup_steps": 1,
                "checkpoint_dir": str(tmp / "ckpt"),
            },
            "ppo": {
                "lr": 2e-5,
                "gamma": 0.99,
                "gae_lambda": 0.90,
                "kl_coef": 0.03,
                "value_coef": 0.5,
                "value_anchor_coef": 0.25,
                "ppo_epochs": 1,
                "minibatch_size": 16,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        res1 = train_selfplay_grpo(cfg_path, sft_ckpt, algo="ppo", device_str="cpu")
        assert Path(res1["best_checkpoint"]).exists()
        res2 = train_selfplay_grpo(cfg_path, sft_ckpt, algo="ppo", total_steps_override=3, device_str="cpu", resume=True)
        assert Path(res2["metrics_path"]).exists()


if __name__ == "__main__":
    test_batched_selfplay_and_grpo_update()
    test_train_selfplay_grpo_and_resume()
    test_train_selfplay_ppo_and_resume()
    print("ALL SELF-PLAY GRPO & PPO TESTS PASSED!")
