"""
End-to-end verification tests for Off-Policy Pretrained Dueling Double-DQN (Negamax TD).

Verifies:
  1. Step-0 exact calibration of `dueling_q_values`: Q(s, a*) == V(s), Q(s, a) <= V(s),
     argmax_a Q(s, a) == argmax_a logits(s, a), and illegal moves strictly masked to -1e9.
  2. Bit-packed `ChessReplayBuffer` wraparound & exact mask round-trip.
  3. End-to-end 2-step `train_dqn` with warmup buffer fill, Negamax Double-DQN updates,
     live `[EVAL] vs SFT` + puzzle eval, checkpoint save, and `--resume`.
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

from data.encoding import MOVE_VOCAB_SIZE
from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from rl.dqn import ChessReplayBuffer, dueling_q_values, pack_mask, unpack_masks
from scripts.train_dqn import train_dqn


def test_dueling_q_step0_calibration() -> None:
    B = 4
    logits = torch.randn(B, MOVE_VOCAB_SIZE)
    mask = torch.zeros(B, MOVE_VOCAB_SIZE, dtype=torch.bool)
    mask[:, :20] = True
    logits = torch.where(mask, logits, torch.full_like(logits, -1e9))
    values = torch.tensor([-0.6, 0.0, 0.25, 0.85], dtype=torch.float32)

    q = dueling_q_values(logits, values, mask, adv_scale=0.25)
    assert q.shape == logits.shape
    # Argmax must match SFT logits identically
    assert torch.equal(q.argmax(dim=-1), logits.argmax(dim=-1))
    # Max Q(s, a*) must equal V(s) exactly
    max_q = q.max(dim=-1).values
    assert torch.allclose(max_q, values, atol=1e-4), f"Expected {values}, got {max_q}"
    # Illegal moves must stay -1e9
    assert (q[~mask] < -1e8).all()
    # Legal Q-values bounded strictly in [-1, 1]
    assert (q[mask] >= -1.0).all() and (q[mask] <= 1.0).all()
    print("[PASS] Dueling Q Step-0 calibration & argmax equivalence verified.")


def test_replay_buffer_pack_and_wrap() -> None:
    buf = ChessReplayBuffer(capacity=10)
    rng = np.random.default_rng(42)
    masks = rng.random((14, MOVE_VOCAB_SIZE)) < 0.05
    masks[:, 0] = True
    packed = np.stack([pack_mask(m) for m in masks])
    unpacked = unpack_masks(packed)
    assert np.array_equal(masks, unpacked)

    buf.add_batch(
        sq=np.zeros((7, 64), dtype=np.uint8),
        meta=np.zeros((7, 14), dtype=np.float32),
        mask_p=packed[:7],
        next_sq=np.zeros((7, 64), dtype=np.uint8),
        next_meta=np.zeros((7, 14), dtype=np.float32),
        next_mask_p=packed[:7],
        actions=np.arange(7, dtype=np.uint16),
        rewards=np.zeros(7, dtype=np.float32),
        mc_returns=np.zeros(7, dtype=np.float32),
        dones=np.zeros(7, dtype=np.bool_),
    )
    assert len(buf) == 7
    buf.add_batch(
        sq=np.ones((7, 64), dtype=np.uint8),
        meta=np.zeros((7, 14), dtype=np.float32),
        mask_p=packed[7:],
        next_sq=np.ones((7, 64), dtype=np.uint8),
        next_meta=np.zeros((7, 14), dtype=np.float32),
        next_mask_p=packed[7:],
        actions=np.arange(7, 14, dtype=np.uint16),
        rewards=np.zeros(7, dtype=np.float32),
        mc_returns=np.zeros(7, dtype=np.float32),
        dones=np.zeros(7, dtype=np.bool_),
    )
    assert len(buf) == 10
    sample = buf.sample(4, torch.device("cpu"))
    assert sample["mask"].shape == (4, MOVE_VOCAB_SIZE)
    assert sample["next_mask"].shape == (4, MOVE_VOCAB_SIZE)
    print("[PASS] Bit-packed ChessReplayBuffer wraparound & round-trip verified.")


def test_end_to_end_dqn_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sft_ckpt = tmp_path / "tiny_sft.pt"
        cfg_path = tmp_path / "tiny_dqn.yaml"
        ckpt_dir = tmp_path / "dqn_ckpt"
        tiny_val_puz = tmp_path / "tiny_val_puz.jsonl"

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

        with open(ROOT / "data" / "val_puzzles_1k.jsonl", "r", encoding="utf-8") as fin, open(
            tiny_val_puz, "w", encoding="utf-8"
        ) as fout:
            for idx, line in enumerate(fin):
                if idx >= 12:
                    break
                fout.write(line)

        cfg = {
            "selfplay": {
                "fens_path": str(ROOT / "data" / "rl_start_fens.jsonl"),
                "tactical_fens_path": str(ROOT / "data" / "rl_tactical_fens.jsonl"),
                "tactical_frac": 0.50,
                "move1_frac": 0.25,
                "tactical_curriculum_stages": [[1, 1600]],
                "total_steps": 2,
                "games_per_step": 4,
                "buffer_capacity": 2000,
                "min_buffer_size": 32,
                "max_plies": 16,
                "explore_temperature": 0.75,
                "epsilon_start": 0.15,
                "epsilon_end": 0.05,
                "explore_top_k": 8,
                "eval_every": 1,
                "eval_positions": 4,
                "eval_temperature": 0.20,
                "eval_puzzles_path": str(tiny_val_puz),
                "eval_puzzles_size": 12,
                "log_every": 1,
                "warmup_steps": 1,
                "min_lr_ratio": 0.2,
                "seed": 42,
                "checkpoint_dir": str(ckpt_dir),
            },
            "dqn": {
                "lr": 2.0e-4,
                "weight_decay": 0.01,
                "gamma": 0.99,
                "adv_scale": 0.25,
                "mc_weight": 0.25,
                "value_coef": 0.50,
                "value_anchor_coef": 0.25,
                "kl_coef": 0.01,
                "target_tau": 0.01,
                "batch_size": 32,
                "updates_per_step": 4,
                "grad_clip": 1.0,
                "use_amp": False,
            },
        }
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f)

        res1 = train_dqn(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            total_steps_override=1,
            device_str="cpu",
            resume=False,
        )
        assert Path(res1["best_checkpoint"]).exists()
        assert Path(res1["latest_checkpoint"]).exists()

        res2 = train_dqn(
            config_path=cfg_path,
            sft_ckpt=sft_ckpt,
            total_steps_override=2,
            device_str="cpu",
            resume=True,
        )
        with open(res2["metrics_path"], "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert len(hist) == 2
        for row in hist:
            assert np.isfinite(row["q_loss"])
            assert np.isfinite(row["td_mae"])
            assert "eval_score_pct" in row
            assert "puz_eval_solve_rate" in row
    print("[PASS] End-to-end 2-step Dueling Double-DQN + live eval + --resume verified.")


if __name__ == "__main__":
    test_dueling_q_step0_calibration()
    test_replay_buffer_pack_and_wrap()
    test_end_to_end_dqn_and_resume()
    print("\nALL DUELING DOUBLE-DQN TESTS PASSED!")
