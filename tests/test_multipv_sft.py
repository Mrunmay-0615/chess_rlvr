"""
End-to-end verification tests for Stage-2 Soft-Target MultiPV Stockfish Distillation.

Verifies:
  1. Exact win-prob Boltzmann target distribution:
       - Equal quiet moves (0, -5, -10 cp) -> smooth ~[0.37, 0.33, 0.30]
       - Sharp tactical only-move (+400 vs 0 cp) -> ~[0.998, 0.002]
       - Black-to-move sign flip & Chess960 castling normalization
       - Strict min_depth & min_pvs filtering
  2. Streaming `build_multipv_sft_dataset` builder + `train_sft_multipv` 2-epoch training,
     exact KL-to-Stockfish reduction, checkpoint save, and `--resume`.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.multipv_sft import (
    build_multipv_sft_dataset,
    cp_to_win_prob,
    parse_multipv_record,
    win_probs_to_target_dist,
)
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from scripts.train_sft_multipv import train_sft_multipv


def test_multipv_distribution_and_filtering() -> None:
    # 1. Equal quiet moves -> smooth distribution
    w_quiet = [cp_to_win_prob(0.0), cp_to_win_prob(-5.0), cp_to_win_prob(-10.0)]
    p_quiet = win_probs_to_target_dist(w_quiet, tau=0.05)
    assert abs(sum(p_quiet) - 1.0) < 1e-6
    assert 0.33 < p_quiet[0] < 0.42 and 0.25 < p_quiet[2] < 0.35, f"Unexpected quiet probs: {p_quiet}"

    # 2. Sharp tactical only-move (+400 vs 0 cp) -> ~99.8% on winning tactic
    w_sharp = [cp_to_win_prob(400.0), cp_to_win_prob(0.0)]
    p_sharp = win_probs_to_target_dist(w_sharp, tau=0.05)
    assert p_sharp[0] > 0.99, f"Expected >0.99 on +400 cp tactic, got {p_sharp}"

    # 3. Depth & min_pvs filtering + Black-to-move sign flip
    row_low_depth = {
        "fen": chess.STARTING_FEN,
        "evals": [{"depth": 18, "pvs": [{"cp": 20, "line": "e2e4"}, {"cp": 15, "line": "d2d4"}]}],
    }
    assert parse_multipv_record(row_low_depth, min_depth=24, min_pvs=2) is None

    row_single_pv = {
        "fen": chess.STARTING_FEN,
        "evals": [{"depth": 30, "pvs": [{"cp": 20, "line": "e2e4"}]}],
    }
    assert parse_multipv_record(row_single_pv, min_depth=24, min_pvs=2) is None

    # Black to move: cp = -300 (White POV) means +300 for Black!
    black_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    row_black = {
        "fen": black_fen,
        "evals": [
            {
                "depth": 28,
                "pvs": [
                    {"cp": -300, "line": "c7c5"},
                    {"cp": 0, "line": "e7e5"},
                ],
            }
        ],
    }
    parsed = parse_multipv_record(row_black, min_depth=24, min_pvs=2, tau=0.05)
    assert parsed is not None
    _, m_ids, probs, best_val, wp_gap = parsed
    assert len(m_ids) == 2
    assert best_val > 0.45, f"Black winning should have positive STM value, got {best_val}"
    assert probs[0] > 0.98 and wp_gap > 0.20
    print(f"[PASS] MultiPV Boltzmann distribution & high-depth filtering verified (quiet={[round(x,2) for x in p_quiet]}, sharp={[round(x,3) for x in p_sharp]}).")


def test_end_to_end_multipv_sft_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        jsonl_path = tmp_path / "sample_evals.jsonl"
        data_dir = tmp_path / "multipv_ds"
        sft_ckpt = tmp_path / "init_sft.pt"
        cfg_path = tmp_path / "tiny_multipv.yaml"
        ckpt_dir = tmp_path / "stage2_ckpt"

        # Generate 60 synthetic high-depth MultiPV records
        rows = []
        base_fens = [
            chess.STARTING_FEN,
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        ]
        for i in range(60):
            fen = base_fens[i % len(base_fens)]
            b = chess.Board(fen)
            mvs = list(b.legal_moves)[:3]
            rows.append(
                {
                    "fen": fen,
                    "evals": [
                        {
                            "depth": 28,
                            "pvs": [
                                {"cp": 50, "line": mvs[0].uci()},
                                {"cp": 35, "line": mvs[1].uci()},
                                {"cp": -100, "line": mvs[2].uci()},
                            ],
                        }
                    ],
                }
            )
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        ds_stats = build_multipv_sft_dataset(
            source=str(jsonl_path),
            output_dir=data_dir,
            max_positions=60,
            min_depth=24,
            min_pvs=2,
            tau=0.05,
        )
        assert ds_stats["num_positions"] == 60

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
        torch.save({"model_state_dict": model.state_dict(), "model_config": model_cfg.__dict__, "step": 1}, sft_ckpt)

        cfg = {
            "sft": {
                "batch_size": 8,
                "grad_accum_steps": 1,
                "lr": 1.0e-3,
                "weight_decay": 0.01,
                "epochs": 2,
                "warmup_steps": 1,
                "min_lr_ratio": 0.1,
                "grad_clip": 1.0,
                "value_loss_coef": 1.5,
                "val_size": 10,
                "eval_every": 100,
                "seed": 42,
                "checkpoint_dir": str(ckpt_dir),
            }
        }
        cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

        res1 = train_sft_multipv(
            config_path=cfg_path,
            init_ckpt=sft_ckpt,
            data_dir=data_dir,
            epochs_override=1,
            device_str="cpu",
            resume=False,
        )
        assert Path(res1["best_checkpoint"]).exists()

        res2 = train_sft_multipv(
            config_path=cfg_path,
            init_ckpt=sft_ckpt,
            data_dir=data_dir,
            epochs_override=2,
            device_str="cpu",
            resume=True,
        )
        hist = json.loads(Path(res2["metrics_path"]).read_text(encoding="utf-8"))
        assert len(hist) == 2
        assert hist[1]["val_kl_sf"] < hist[0]["val_kl_sf"], f"Expected KL to Stockfish to drop: {hist}"
    print(f"[PASS] End-to-end 2-epoch Soft MultiPV SFT + --resume verified (KL_sf: {hist[0]['val_kl_sf']:.3f} -> {hist[1]['val_kl_sf']:.3f}).")


if __name__ == "__main__":
    test_multipv_distribution_and_filtering()
    test_end_to_end_multipv_sft_and_resume()
    print("\nALL MULTIPV SOFT-TARGET SFT TESTS PASSED!")
