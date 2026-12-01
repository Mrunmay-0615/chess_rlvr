"""Phase 3 RLVR smoke test: verifies PPO, GRPO, and DAPO end-to-end from a shared sft_base.pt."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import chess
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.puzzles import ChessPuzzle, parse_lichess_puzzle_row
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from scripts.train_rl import train_rl


def _create_synthetic_puzzles(path: Path) -> None:
    """Create valid 1-move and 2-move tactical puzzles (mate-in-1 and mate-in-2 positions)."""
    raw_rows = [
        # Mate in 1: White Qf7# (after Black setup move ...Nc6)
        {
            "PuzzleId": "p_m1_1",
            "FEN": "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 2 3",
            "Moves": "g8f6 h5f7",
            "Rating": "900",
            "Themes": "mateIn1",
        },
        # Mate in 1: Back-rank mate Re8#
        {
            "PuzzleId": "p_m1_2",
            "FEN": "6k1/5ppp/8/8/8/8/5PPP/4R1K1 b - - 0 1",
            "Moves": "g8h8 e1e8",
            "Rating": "1000",
            "Themes": "mateIn1 backRankMate",
        },
        # Mate in 1 for Black: ...Qh4# (Fool's mate)
        {
            "PuzzleId": "p_m1_3",
            "FEN": "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 0 2",
            "Moves": "a2a3 d8h4",
            "Rating": "1300",
            "Themes": "mateIn1",
        },
        # 2-move tactical line: White plays Qe2+ then Qxe5
        {
            "PuzzleId": "p_m2_1",
            "FEN": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
            "Moves": "g8f6 g1f3 f6e4 f3e5",
            "Rating": "1700",
            "Themes": "short",
        },
    ]

    puzzles = []
    for i in range(10):
        for r in raw_rows:
            row = dict(r)
            row["PuzzleId"] = f"{r['PuzzleId']}_{i}"
            p = parse_lichess_puzzle_row(row)
            assert p is not None, f"Failed to parse synthetic puzzle: {row}"
            puzzles.append(p)

    with open(path, "w", encoding="utf-8") as f:
        for p in puzzles:
            f.write(json.dumps(asdict(p)) + "\n")


def _create_dummy_sft_checkpoint(path: Path) -> None:
    cfg = ChessTransformerConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0, use_value_head=True
    )
    model = ChessTransformer(cfg)
    torch.save(
        {
            "model_config": asdict(cfg),
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def test_phase3_all_three_algos() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        puzzles_path = tmp_path / "puzzles.jsonl"
        sft_ckpt = tmp_path / "sft_base.pt"
        _create_synthetic_puzzles(puzzles_path)
        _create_dummy_sft_checkpoint(sft_ckpt)

        algo_configs = {
            "ppo": {
                "rl": {
                    "total_steps": 3,
                    "puzzles_per_step": 6,
                    "group_size": 2,
                    "temperature": 1.0,
                    "eval_every": 2,
                    "val_size": 8,
                    "checkpoint_dir": str(tmp_path / "ppo"),
                },
                "ppo": {
                    "lr": 1e-3,
                    "ppo_epochs": 2,
                    "minibatch_size": 16,
                    "kl_coef": 0.02,
                },
            },
            "grpo": {
                "rl": {
                    "total_steps": 3,
                    "puzzles_per_step": 4,
                    "group_size": 4,
                    "temperature": 1.0,
                    "eval_every": 2,
                    "val_size": 8,
                    "checkpoint_dir": str(tmp_path / "grpo"),
                },
                "grpo": {
                    "lr": 1e-3,
                    "grpo_epochs": 2,
                    "minibatch_size": 16,
                    "kl_coef": 0.04,
                },
            },
            "dapo": {
                "rl": {
                    "total_steps": 3,
                    "puzzles_per_step": 4,
                    "group_size": 4,
                    "temperature": 1.0,
                    "eval_every": 2,
                    "val_size": 8,
                    "max_dynamic_rounds": 2,
                    "checkpoint_dir": str(tmp_path / "dapo"),
                },
                "dapo": {
                    "lr": 1e-3,
                    "clip_eps_low": 0.20,
                    "clip_eps_high": 0.28,
                    "dynamic_sampling": True,
                    "dapo_epochs": 2,
                    "minibatch_size": 16,
                },
            },
        }

        for algo, cfg in algo_configs.items():
            cfg_path = tmp_path / f"{algo}.yaml"
            with open(cfg_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f)

            res = train_rl(
                algo=algo,
                config_path=cfg_path,
                sft_ckpt=sft_ckpt,
                puzzles_path=puzzles_path,
                device_str="cpu",
                seed=42,
            )
            assert Path(res["best_checkpoint"]).exists()
            assert Path(res["latest_checkpoint"]).exists()
            assert len(res["history"]) == 4  # step 0 + 3 steps
            print(f"[PASS] {algo.upper()} end-to-end verified! best_eval_solve={res['best_eval_solve']*100:.1f}%")


if __name__ == "__main__":
    test_phase3_all_three_algos()
