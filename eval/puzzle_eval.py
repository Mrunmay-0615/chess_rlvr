"""ELO-bucketed Lichess Puzzle benchmark across all trained checkpoints (SFT, PPO, GRPO, DAPO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch

from data.puzzles import load_puzzles_jsonl, split_puzzles
from rl.common import load_model_from_checkpoint
from rl.rollout import evaluate_puzzles


def benchmark_checkpoints_on_puzzles(
    checkpoints: Dict[str, str | Path],
    puzzles_path: str | Path,
    val_size: int = 1000,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    dev = torch.device(device)
    all_puzzles = load_puzzles_jsonl(puzzles_path)
    _, val_puzzles = split_puzzles(all_puzzles, val_size=val_size, seed=seed)

    results: Dict[str, Dict[str, float]] = {}
    for name, ckpt_path in checkpoints.items():
        model = load_model_from_checkpoint(ckpt_path, device=dev, use_value_head=None)
        metrics = evaluate_puzzles(model, val_puzzles, device=dev)
        results[name] = {k: round(v * 100.0, 2) for k, v in metrics.items()}
    return results
