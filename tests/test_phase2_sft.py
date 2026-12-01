"""Phase 2 smoke test: PGN -> memmap SFT dataset -> train_sft (2 epochs) -> resume (1 epoch)."""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

import chess
import chess.pgn
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.lichess_sft import ChessSFTDataset, build_sft_dataset
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from scripts.train_sft import train_sft


def _write_synthetic_pgn(path: Path, num_games: int = 25, seed: int = 7) -> None:
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(num_games):
            game = chess.pgn.Game()
            game.headers["Event"] = "Synthetic Test"
            game.headers["WhiteElo"] = "2050"
            game.headers["BlackElo"] = "2100"
            game.headers["TimeControl"] = "300+0"
            game.headers["Result"] = "1-0" if i % 2 == 0 else "0-1"

            board = chess.Board()
            node = game
            for _ in range(36):
                if board.is_game_over():
                    break
                # Pick first legal move with 70% prob so SFT has a clear learnable signal
                legal = list(board.legal_moves)
                move = legal[0] if rng.random() < 0.7 else rng.choice(legal)
                node = node.add_variation(move)
                board.push(move)

            print(game, file=f)
            print("", file=f)


def test_phase2_sft_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        pgn_path = tmp_path / "sample.pgn"
        data_dir = tmp_path / "sft_data"
        ckpt_dir = tmp_path / "ckpts"
        cfg_path = tmp_path / "tiny_sft.yaml"

        _write_synthetic_pgn(pgn_path, num_games=25)

        meta = build_sft_dataset(
            source=str(pgn_path),
            output_dir=data_dir,
            max_positions=1000,
            min_elo=1800,
            min_base_time=180,
            min_plies=20,
            sample_prob=1.0,
        )
        assert meta["num_positions"] > 200, f"Too few positions parsed: {meta}"

        ds = ChessSFTDataset(data_dir)
        sq, m, mask, tgt = ds[0]
        assert sq.shape == (64,) and m.shape == (14,) and mask.shape == (1880,)
        assert bool(mask[tgt.item()]) is True, "Target move must be marked legal in mask!"

        tiny_cfg = {
            "model": {
                "d_model": 64,
                "n_heads": 4,
                "n_layers": 2,
                "d_ff": 128,
                "dropout": 0.0,
                "use_value_head": True,
            },
            "sft": {
                "batch_size": 32,
                "lr": 3e-3,
                "weight_decay": 0.01,
                "epochs": 2,
                "warmup_steps": 5,
                "grad_clip": 1.0,
                "checkpoint_dir": str(ckpt_dir),
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(tiny_cfg, f)

        # Train for 2 epochs
        res1 = train_sft(
            config_path=cfg_path,
            data_dir=data_dir,
            checkpoint_dir=ckpt_dir,
            num_workers=0,
            val_fraction=0.15,
            device_str="cpu",
            resume=False,
        )
        assert len(res1["history"]) == 2
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["latest_checkpoint"]).exists()

        # Resume for 1 more epoch (total 3)
        res2 = train_sft(
            config_path=cfg_path,
            data_dir=data_dir,
            checkpoint_dir=ckpt_dir,
            epochs_override=3,
            num_workers=0,
            val_fraction=0.15,
            device_str="cpu",
            resume=True,
        )
        assert len(res2["history"]) == 3
        assert res2["history"][-1]["train_loss"] < res2["history"][0]["train_loss"], "Training loss should decrease!"

        # Reload best checkpoint and verify inference
        ckpt = torch.load(res2["best_checkpoint"], map_location="cpu", weights_only=False)
        model = ChessTransformer(ChessTransformerConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model_state_dict"])
        pred = model.predict_move(chess.Board(), device="cpu")
        assert pred["move"] in chess.Board().legal_moves

        print(
            f"[PASS] Phase 2 SFT pipeline verified! "
            f"Positions={meta['num_positions']}, "
            f"loss: {res2['history'][0]['train_loss']:.3f} -> {res2['history'][-1]['train_loss']:.3f}, "
            f"val_top1={res2['history'][-1]['val_top1']*100:.1f}%"
        )


if __name__ == "__main__":
    test_phase2_sft_pipeline()
