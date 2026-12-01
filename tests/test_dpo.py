"""
End-to-end verification tests for Iterative DPO on On-Policy Chess Blunder Pairs.

Verifies:
  1. On-policy puzzle blunder harvesting (`chosen != rejected`, both strictly legal).
  2. DPOTrainer updates reduce loss, raise preference margin, and preserve finite value anchoring.
  3. End-to-end 2-round `train_iterative_dpo` with live 256-style H2H eval, puzzle eval,
     checkpoint save, and `--resume`.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.puzzles import load_puzzles_jsonl
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from rl.dpo import DPOConfig, DPOTrainer, harvest_puzzle_blunders
from scripts.train_dpo import train_iterative_dpo


def test_harvest_and_dpo_update() -> None:
    torch.manual_seed(0)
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
    ref = ChessTransformer(model_cfg)
    ref.load_state_dict(model.state_dict())

    puzzles = load_puzzles_jsonl(ROOT / "data" / "val_puzzles_1k.jsonl")[:24]
    batch, stats = harvest_puzzle_blunders(
        model=model,
        puzzles=puzzles,
        device=torch.device("cpu"),
        batch_size=16,
        use_amp=False,
    )
    assert len(batch) > 0, "Untrained model should miss puzzles and harvest blunder pairs"
    assert np.all(batch.chosen_actions != batch.rejected_actions)
    for i in range(len(batch)):
        assert batch.legal_mask[i, batch.chosen_actions[i]]
        assert batch.legal_mask[i, batch.rejected_actions[i]]

    trainer = DPOTrainer(
        model=model,
        ref_model=ref,
        config=DPOConfig(lr=5e-4, beta=0.15, nll_coef=0.05, value_anchor_coef=0.5, dpo_epochs=3, batch_size=16, use_amp=False),
        device=torch.device("cpu"),
    )
    m1 = trainer.update(batch)
    m2 = trainer.update(batch)
    assert all(np.isfinite(v) for v in m2.values())
    assert m2["dpo_loss"] < m1["dpo_loss"], f"Expected DPO loss to decrease: {m1['dpo_loss']} -> {m2['dpo_loss']}"
    assert m2["margin"] > m1["margin"], f"Expected DPO margin to increase: {m1['margin']} -> {m2['margin']}"
    print(f"[PASS] Blunder harvesting ({len(batch)} pairs) & DPO margin lift ({m1['margin']:.3f} -> {m2['margin']:.3f}) verified.")


def test_end_to_end_iterative_dpo_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sft_ckpt = tmp_path / "tiny_sft.pt"
        cfg_path = tmp_path / "tiny_dpo.yaml"
        ckpt_dir = tmp_path / "dpo_ckpt"
        tiny_puz = tmp_path / "tiny_puz.jsonl"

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
            {"model_state_dict": model.state_dict(), "model_config": model_cfg.__dict__, "step": 1},
            sft_ckpt,
        )

        # 40 puzzles (30 train + 10 val) for fast smoke test
        with open(ROOT / "data" / "val_puzzles_1k.jsonl", "r", encoding="utf-8") as fin, open(
            tiny_puz, "w", encoding="utf-8"
        ) as fout:
            for idx, line in enumerate(fin):
                if idx >= 40:
                    break
                fout.write(line)

        cfg = {
            "iterative_dpo": {
                "puzzles_path": str(tiny_puz),
                "fens_path": str(ROOT / "data" / "rl_start_fens.jsonl"),
                "val_puzzles_size": 10,
                "total_rounds": 2,
                "puzzles_per_round": 20,
                "sf_samples_per_round": 0,
                "eval_every": 1,
                "eval_positions": 4,
                "eval_temperature": 0.20,
                "warmup_rounds": 1,
                "min_lr_ratio": 0.2,
                "seed": 42,
                "checkpoint_dir": str(ckpt_dir),
            },
            "dpo": {
                "lr": 2.0e-4,
                "weight_decay": 0.01,
                "beta": 0.15,
                "nll_coef": 0.05,
                "value_anchor_coef": 0.50,
                "dpo_epochs": 1,
                "batch_size": 16,
                "grad_clip": 1.0,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        res1 = train_iterative_dpo(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            rounds_override=1,
            device_str="cpu",
            resume=False,
        )
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["latest_checkpoint"]).exists()

        res2 = train_iterative_dpo(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            rounds_override=2,
            device_str="cpu",
            resume=True,
        )
        with open(res2["metrics_path"], "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert len(hist) == 2
        for row in hist:
            assert np.isfinite(row["dpo_loss"])
            assert "eval_score_pct" in row
            assert "puz_eval_solve_rate" in row
    print("[PASS] End-to-end 2-round Iterative DPO + dual eval + --resume verified.")


if __name__ == "__main__":
    test_harvest_and_dpo_update()
    test_end_to_end_iterative_dpo_and_resume()
    print("\nALL ITERATIVE DPO TESTS PASSED!")
