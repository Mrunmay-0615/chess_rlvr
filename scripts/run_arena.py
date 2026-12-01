"""
CLI runner for Round-Robin Arena Tournament & ELO-bucketed Puzzle Evaluation.

Example:
  python scripts/run_arena.py \
      --agents SFT=checkpoints/sft_base.pt PPO=checkpoints/ppo_best.pt \
               GRPO=checkpoints/grpo_best.pt DAPO=checkpoints/dapo_best.pt \
      --games-per-pair 16 --output web/backend/arena_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.puzzle_eval import benchmark_checkpoints_on_puzzles
from eval.tournament import ArenaAgent, run_round_robin
from rl.common import load_model_from_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chess RLVR Round-Robin Arena & Puzzle Eval.")
    parser.add_argument(
        "--agents",
        nargs="+",
        required=True,
        help="List of NAME=CHECKPOINT_PATH pairs (e.g. SFT=sft_base.pt DAPO=dapo_best.pt)",
    )
    parser.add_argument("--games-per-pair", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--puzzles-path", type=str, default=None)
    parser.add_argument("--output", type=str, default=str(ROOT / "web/backend/arena_results.json"))
    parser.add_argument("--include-random", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    agents: List[ArenaAgent] = []
    ckpt_map: Dict[str, str] = {}

    for spec in args.agents:
        name, ckpt_path = spec.split("=", 1)
        model = load_model_from_checkpoint(ckpt_path, device=device, use_value_head=None)
        agents.append(ArenaAgent(name=name, model=model, device=device, temperature=args.temperature))
        ckpt_map[name] = ckpt_path

    if args.include_random:
        agents.append(ArenaAgent(name="Random", model=None))

    results = run_round_robin(agents, games_per_pair=args.games_per_pair, anchor_name="SFT", anchor_elo=1200.0)

    if args.puzzles_path:
        results["puzzle_benchmark"] = benchmark_checkpoints_on_puzzles(
            ckpt_map, puzzles_path=args.puzzles_path, device=device
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results["leaderboard"], indent=2))
    print(f"Saved arena results to {out_path}")


if __name__ == "__main__":
    main()
