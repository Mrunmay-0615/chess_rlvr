"""Tests for Stockfish eval SFT v3 dataset, Policy+Value SFT trainer, and Batched PUCT MCTS."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import chess
import torch
import yaml

from data.lichess_eval_sft import build_eval_sft_dataset, cp_to_value, parse_eval_record
from data.lichess_sft import ChessSFTDataset
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from scripts.train_sft import train_sft
from search.mcts import MCTSEngine


def test_parse_eval_record_signs() -> None:
    # White to move, +300 cp -> positive value
    r_w = {
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
        "evals": [{"depth": 22, "pvs": [{"cp": 300, "line": "d2d4"}]}],
    }
    parsed_w = parse_eval_record(r_w, min_depth=18)
    assert parsed_w is not None
    _, mv_w, val_w = parsed_w
    assert mv_w.uci() == "d2d4"
    assert val_w > 0.45

    # Black to move, +300 cp (White winning) -> NEGATIVE value from Black's canonical perspective!
    r_b = {
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
        "evals": [{"depth": 22, "pvs": [{"cp": 300, "line": "e7e5"}]}],
    }
    parsed_b = parse_eval_record(r_b, min_depth=18)
    assert parsed_b is not None
    _, mv_b, val_b = parsed_b
    assert mv_b.uci() == "e7e5"
    assert abs(val_b + val_w) < 1e-6 and val_b < -0.45

    # Mate sign flip: Black to move, mate: -2 (Black mates in 2) -> +1.0 for Black!
    r_m = {
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -",
        "evals": [{"depth": 20, "pvs": [{"mate": -2, "line": "e7e5"}]}],
    }
    parsed_m = parse_eval_record(r_m, min_depth=18)
    assert parsed_m is not None and parsed_m[2] == 1.0


def test_eval_sft_pipeline_and_warmstart() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        jsonl_path = tmp / "evals.jsonl"
        rows = [
            {
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "evals": [{"depth": 24, "pvs": [{"cp": 30, "line": "e2e4 e7e5"}]}],
            },
            {
                "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                "evals": [{"depth": 24, "pvs": [{"cp": 25, "line": "c7c5 g1f3"}]}],
            },
        ] * 12
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        data_dir = tmp / "sft_v3"
        meta = build_eval_sft_dataset(str(jsonl_path), data_dir, max_positions=24, min_depth=18)
        assert meta["num_positions"] == 24
        assert meta["has_values"] is True

        ds = ChessSFTDataset(data_dir, preload_ram=True, return_packed_mask=True)
        assert ds.has_values
        item = ds[0]
        assert len(item) == 5

        # Create a warm-start checkpoint WITHOUT value_head (like SFT v2)
        v2_cfg = ChessTransformerConfig(
            d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0,
            policy_head_type="spatial", spatial_head_dim=32, use_value_head=False,
        )
        v2_model = ChessTransformer(v2_cfg)
        init_ckpt = tmp / "sft_v2.pt"
        torch.save({"model_config": asdict(v2_cfg), "model_state_dict": v2_model.state_dict()}, init_ckpt)

        # Train SFT v3 WITH value_head warm-started from v2
        cfg_path = tmp / "sft_v3.yaml"
        v3_cfg = {
            "model": {**asdict(v2_cfg), "use_value_head": True},
            "sft": {
                "batch_size": 8,
                "lr": 1e-3,
                "epochs": 1,
                "warmup_steps": 1,
                "value_loss_coef": 1.0,
                "checkpoint_dir": str(tmp / "ckpt"),
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(v3_cfg, f)

        res = train_sft(
            config_path=cfg_path,
            data_dir=data_dir,
            init_ckpt=init_ckpt,
            num_workers=0,
            val_fraction=0.2,
            device_str="cpu",
        )
        assert "val_v_mae" in res["history"][-1]
        assert Path(res["best_checkpoint"]).exists()


def test_mcts_finds_forced_mate_in_1() -> None:
    cfg = ChessTransformerConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0,
        policy_head_type="spatial", spatial_head_dim=32, use_value_head=True,
    )
    model = ChessTransformer(cfg)
    engine = MCTSEngine(model, device=torch.device("cpu"), c_puct=1.5, batch_size=4)

    # Classic mate-in-1: White Qh5 + Bc4 -> Qxf7# (Scholar's mate)
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    res = engine.search(board, num_sims=80, temperature=0.0, top_k=3)
    assert res["move"].uci() == "h5f7", f"Expected Qxf7# mate-in-1, got {res['move'].uci()}"
    assert res["value"] > 0.5, f"Expected winning root value, got {res['value']}"


if __name__ == "__main__":
    test_parse_eval_record_signs()
    test_eval_sft_pipeline_and_warmstart()
    test_mcts_finds_forced_mate_in_1()
    print("ALL MCTS & SFT V3 TESTS PASSED!")
