"""
End-to-end verification tests for Plan 1: Tactical-Curriculum Full-Game Self-Play RLVR.

Verifies:
  1. Zero data leakage between `data/rl_tactical_fens.jsonl` and the 1,000 held-out
     Lichess validation puzzles (`data/val_puzzles_1k.jsonl`, `seed=42`).
  2. Exact curriculum rating-ceiling progression (`resolve_tactical_max_rating`) and
     50% tactical / 25% middlegame / 25% move-1 start-position sampling ratios.
  3. End-to-end 2-step Tactical-Curriculum Self-Play PPO+GAE run (with live puzzle eval,
     value-head anchoring, KL regularization, checkpoint save, and `--resume`).
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import chess
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.puzzles import load_puzzles_jsonl, split_puzzles
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from rl.selfplay import (
    _batched_sample_moves,
    load_start_fens,
    load_tactical_fens,
    resolve_tactical_max_rating,
    sample_start_positions,
)
from scripts.train_selfplay_rl import train_selfplay_grpo


def test_zero_leakage() -> None:
    tac_path = ROOT / "data" / "rl_tactical_fens.jsonl"
    val_path = ROOT / "data" / "val_puzzles_1k.jsonl"
    puz_path = ROOT / "data" / "puzzles_100k.jsonl"

    assert tac_path.exists(), f"Missing {tac_path}"
    assert val_path.exists(), f"Missing {val_path}"

    all_puzzles = load_puzzles_jsonl(puz_path)
    _, expected_val = split_puzzles(all_puzzles, val_size=1000, seed=42)
    val_puzzles = load_puzzles_jsonl(val_path)
    assert len(val_puzzles) == 1000
    assert [p.puzzle_id for p in val_puzzles] == [p.puzzle_id for p in expected_val]

    val_fens = {p.fen for p in val_puzzles}
    val_ids = {p.puzzle_id for p in val_puzzles}

    tac_count = 0
    with open(tac_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            assert row["puzzle_id"] not in val_ids, f"Leaked puzzle_id {row['puzzle_id']}"
            assert row["fen"] not in val_fens, f"Leaked FEN {row['fen']}"
            tac_count += 1
    assert tac_count > 200_000, f"Expected >200k tactical FENs, got {tac_count}"
    print(f"[PASS] Zero leakage verified across {tac_count:,} tactical FENs vs 1,000 val puzzles.")


def test_curriculum_sampling() -> None:
    stages = [[1, 1600], [41, 2000], [101, 4000]]
    assert resolve_tactical_max_rating(1, stages) == 1600
    assert resolve_tactical_max_rating(40, stages) == 1600
    assert resolve_tactical_max_rating(41, stages) == 2000
    assert resolve_tactical_max_rating(100, stages) == 2000
    assert resolve_tactical_max_rating(101, stages) == 4000

    game_fens = load_start_fens(ROOT / "data" / "rl_start_fens.jsonl")[:500]
    tac_pool = load_tactical_fens(ROOT / "data" / "rl_tactical_fens.jsonl")[:2000]
    tac_rating_by_fen = dict(tac_pool)
    game_set = set(game_fens)

    rng = random.Random(123)
    positions = sample_start_positions(
        rng=rng,
        fen_book=game_fens,
        n_positions=200,
        move1_frac=0.25,
        tactical_pool=tac_pool,
        tactical_frac=0.50,
        tactical_max_rating=1600,
    )
    assert len(positions) == 200
    n_m1 = sum(1 for fen, _ in positions if fen == chess.STARTING_FEN)
    n_tac = sum(1 for fen, _ in positions if fen in tac_rating_by_fen)
    n_game = sum(1 for fen, _ in positions if fen in game_set and fen != chess.STARTING_FEN)
    assert n_m1 == 50, f"Expected 50 move-1, got {n_m1}"
    assert n_tac == 100, f"Expected 100 tactical, got {n_tac}"
    assert n_game == 50, f"Expected 50 game, got {n_game}"

    for fen, learner_is_white in positions:
        if fen in tac_rating_by_fen:
            assert tac_rating_by_fen[fen] <= 1600, f"Rating exceeded cap: {tac_rating_by_fen[fen]}"
            assert learner_is_white == (fen.split()[1] == "w"), "Learner must be side to move on tactical FEN"

    print("[PASS] Curriculum stages & 50/25/25 start-position sampling verified.")


def test_end_to_end_tactical_ppo_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sft_ckpt = tmp_path / "tiny_sft_v4.pt"
        cfg_path = tmp_path / "tiny_ppo_tactical.yaml"
        ckpt_dir = tmp_path / "rl_ckpt"
        tiny_val_puz = tmp_path / "tiny_val_puz.jsonl"

        # Tiny 2-layer Policy+Value Spatial Transformer for fast smoke test
        model_cfg = ChessTransformerConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            dropout=0.1,
            policy_head_type="spatial",
            spatial_head_dim=32,
            use_value_head=True,
        )
        model = ChessTransformer(model_cfg)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model_cfg.__dict__,
                "step": 1,
            },
            sft_ckpt,
        )

        # Subset of 16 val puzzles for fast live puzzle eval check
        with open(ROOT / "data" / "val_puzzles_1k.jsonl", "r", encoding="utf-8") as fin, open(
            tiny_val_puz, "w", encoding="utf-8"
        ) as fout:
            for idx, line in enumerate(fin):
                if idx >= 16:
                    break
                fout.write(line)

        cfg = {
            "selfplay": {
                "fens_path": str(ROOT / "data" / "rl_start_fens.jsonl"),
                "tactical_fens_path": str(ROOT / "data" / "rl_tactical_fens.jsonl"),
                "tactical_frac": 0.50,
                "move1_frac": 0.25,
                "tactical_curriculum_stages": [[1, 1600], [2, 2000]],
                "total_steps": 2,
                "positions_per_step": 4,
                "group_size": 2,
                "max_plies": 24,  # short cap only for unit test speed
                "learner_temperature": 1.0,
                "opponent_temperature": 0.85,
                "truncation_material_scale": 0.0,
                "opponent_update_every": 1,
                "league_max_snapshots": 2,
                "eval_every": 1,
                "eval_positions": 4,
                "eval_temperature": 0.2,
                "eval_puzzles_path": str(tiny_val_puz),
                "eval_puzzles_size": 16,
                "log_every": 1,
                "warmup_steps": 1,
                "min_lr_ratio": 0.2,
                "seed": 42,
                "checkpoint_dir": str(ckpt_dir),
            },
            "ppo": {
                "lr": 2.0e-4,
                "weight_decay": 0.01,
                "gamma": 0.99,
                "gae_lambda": 0.90,
                "clip_eps": 0.20,
                "value_coef": 0.50,
                "value_anchor_coef": 0.25,
                "entropy_coef": 0.005,
                "kl_coef": 0.03,
                "ppo_epochs": 1,
                "minibatch_size": 64,
                "grad_clip": 1.0,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        # Step 1 run
        res1 = train_selfplay_grpo(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            algo="ppo",
            total_steps_override=1,
            device_str="cpu",
            resume=False,
        )
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["latest_checkpoint"]).exists()

        # Step 2 --resume run
        res2 = train_selfplay_grpo(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            algo="ppo",
            total_steps_override=2,
            device_str="cpu",
            resume=True,
        )
        with open(res2["metrics_path"], "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert len(hist) == 2, f"Expected 2 history entries after resume, got {len(hist)}"
        for row in hist:
            assert "eval_score_pct" in row
            assert "puz_eval_solve_rate" in row
            assert "value_loss" in row
            assert row["kl"] >= 0.0
    print("[PASS] End-to-end 2-step Tactical-Curriculum PPO+GAE + live puzzle eval + --resume verified.")


def test_opponent_topk_and_kl_free_stage2() -> None:
    torch.manual_seed(0)
    model_cfg = ChessTransformerConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.0,
        policy_head_type="spatial",
        spatial_head_dim=32,
        use_value_head=True,
    )
    model = ChessTransformer(model_cfg)
    model.eval()

    # Board 0: startpos (20 legal moves -> top-5 must strictly pick from top-5 logits)
    # Board 1: check position with only 2 legal moves (must never unmask illegal moves)
    b0 = chess.Board()
    b1 = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")  # White in check, few legal moves
    assert b1.legal_moves.count() < 5

    from data.encoding import encode_board, encode_legal_mask, index_to_move

    sq0, meta0 = encode_board(b0)
    mask0 = encode_legal_mask(b0)
    with torch.inference_mode():
        logits0, _ = model(
            torch.from_numpy(sq0).unsqueeze(0).long(),
            torch.from_numpy(meta0).unsqueeze(0).float(),
            torch.from_numpy(mask0).unsqueeze(0).bool(),
        )
    top5_set = set(torch.topk(logits0[0], k=5).indices.tolist())

    boards = [b0] * 32 + [b1] * 16
    with torch.inference_mode():
        chosen, _, _, _, _, _ = _batched_sample_moves(
            model=model,
            boards=boards,
            indices=list(range(len(boards))),
            device=torch.device("cpu"),
            temperature=0.85,
            use_amp=False,
            amp_dtype=torch.float32,
            return_tensors=False,
            top_k=5,
        )
    for idx in chosen[:32]:
        assert int(idx) in top5_set, f"top_k=5 sampled move {idx} outside top-5 {top5_set}"
    for idx in chosen[32:]:
        mv = index_to_move(int(idx), b1.turn)
        assert mv in b1.legal_moves, f"top_k=5 sampled illegal move {mv} when <5 legal moves"

    # End-to-end Stage-2 test: kl_coef=0.0, entropy_coef=0.01, opponent_top_k=5, --init-ckpt
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sft_ckpt = tmp_path / "sft.pt"
        init_ckpt = tmp_path / "s1_best.pt"
        cfg_path = tmp_path / "s2.yaml"
        ckpt_dir = tmp_path / "s2_ckpt"
        torch.save({"model_state_dict": model.state_dict(), "model_config": model_cfg.__dict__, "step": 1}, sft_ckpt)
        torch.save({"model_state_dict": model.state_dict(), "model_config": model_cfg.__dict__, "step": 100}, init_ckpt)

        cfg = {
            "selfplay": {
                "fens_path": str(ROOT / "data" / "rl_start_fens.jsonl"),
                "tactical_fens_path": str(ROOT / "data" / "rl_tactical_fens.jsonl"),
                "tactical_frac": 0.50,
                "move1_frac": 0.25,
                "tactical_curriculum_stages": [[1, 2000]],
                "total_steps": 1,
                "positions_per_step": 4,
                "group_size": 2,
                "max_plies": 20,
                "learner_temperature": 1.0,
                "opponent_temperature": 0.85,
                "opponent_top_k": 5,
                "opponent_update_every": 1,
                "opponent_promote_score_pct": 50.0,
                "opponent_promote_window": 1,
                "opponent_promote_min_steps": 1,
                "eval_every": 1,
                "eval_positions": 4,
                "eval_temperature": 0.2,
                "log_every": 1,
                "warmup_steps": 1,
                "min_lr_ratio": 0.2,
                "seed": 42,
                "checkpoint_dir": str(ckpt_dir),
            },
            "ppo": {
                "lr": 1.5e-4,
                "weight_decay": 0.01,
                "gamma": 0.99,
                "gae_lambda": 0.90,
                "clip_eps": 0.20,
                "value_coef": 0.50,
                "value_anchor_coef": 0.25,
                "entropy_coef": 0.01,
                "kl_coef": 0.0,
                "ppo_epochs": 1,
                "minibatch_size": 64,
                "grad_clip": 1.0,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        res = train_selfplay_grpo(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            init_ckpt=init_ckpt,
            algo="ppo",
            total_steps_override=1,
            device_str="cpu",
            resume=False,
        )
        assert Path(res["best_checkpoint"]).exists()
    print("[PASS] Opponent top-k=5 sampling + KL-free Stage-2 (--init-ckpt) verified.")


def test_dense_stockfish_critic_ppo() -> None:
    import numpy as np
    from data.rl_positions import material_balance
    from rl.ppo import PPOConfig, PPOTrainer
    from rl.selfplay import OpponentLeague, collect_selfplay_rollouts
    from rl.stockfish_critic import cp_to_value

    assert abs(cp_to_value(0.0)) < 1e-6
    assert abs(cp_to_value(300.0) + cp_to_value(-300.0)) < 1e-6
    assert 0.45 < cp_to_value(300.0) < 0.60

    class DummyMaterialCritic:
        """Fast deterministic stand-in for StockfishCritic when Stockfish binary is not installed locally."""
        def evaluate_transitions(self, before_fens, after_fens):
            vb = np.zeros(len(before_fens), dtype=np.float32)
            sd = np.zeros(len(before_fens), dtype=np.float32)
            for i, (bf, af) in enumerate(zip(before_fens, after_fens)):
                b1 = chess.Board(bf)
                b2 = chess.Board(af)
                m1 = material_balance(b1) * (1.0 if b1.turn == chess.WHITE else -1.0)
                m2 = material_balance(b2) * (1.0 if b2.turn == chess.WHITE else -1.0)
                v1 = cp_to_value(m1 * 100.0)
                v2 = -cp_to_value(m2 * 100.0)
                vb[i] = v1
                sd[i] = max(-1.5, min(0.5, v2 - v1))
            return vb, sd

    torch.manual_seed(7)
    model_cfg = ChessTransformerConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.1,
        policy_head_type="spatial",
        spatial_head_dim=32,
        use_value_head=True,
    )
    model = ChessTransformer(model_cfg)
    anchor = ChessTransformer(model_cfg)
    anchor.load_state_dict(model.state_dict())

    league = OpponentLeague(anchor_model=anchor)
    batch, stats = collect_selfplay_rollouts(
        learner=model,
        league=league,
        start_positions=[(chess.STARTING_FEN, True), (chess.STARTING_FEN, False)],
        group_size=2,
        device=torch.device("cpu"),
        rng=random.Random(42),
        max_plies=16,
        learner_temperature=1.0,
        opponent_temperature=0.85,
        opponent_top_k=5,
        use_amp=False,
        sf_critic=DummyMaterialCritic(),
    )
    assert batch.sf_advantages is not None and batch.sf_values is not None
    assert batch.sf_advantages.shape == batch.actions.shape
    assert batch.sf_values.shape == batch.actions.shape
    assert stats.sf_eval_sec >= 0.0

    trainer = PPOTrainer(
        model=model,
        ref_model=anchor,
        config=PPOConfig(
            lr=1e-4,
            sf_adv_weight=0.70,
            sf_val_weight=0.50,
            value_anchor_coef=0.25,
            entropy_coef=0.01,
            kl_coef=0.02,
            ppo_epochs=2,
            minibatch_size=32,
            use_amp=False,
        ),
        device=torch.device("cpu"),
    )
    metrics = trainer.update(batch)
    assert all(np.isfinite(v) for v in metrics.values()), f"Non-finite metrics: {metrics}"
    print(f"[PASS] Dense Stockfish-Critic PPO verified (moves={len(batch.actions)}, blund={stats.blunder_rate*100:.1f}%).")


if __name__ == "__main__":
    test_zero_leakage()
    test_curriculum_sampling()
    test_end_to_end_tactical_ppo_and_resume()
    test_opponent_topk_and_kl_free_stage2()
    test_dense_stockfish_critic_ppo()
    print("\nALL TACTICAL RLVR TESTS PASSED!")
