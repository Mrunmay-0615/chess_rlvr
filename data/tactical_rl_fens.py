"""
Build a leak-free tactical starting-FEN pool for Tactical-Curriculum Full-Game Self-Play RLVR.

Uses ONLY the training split of `data/puzzles_100k.jsonl` (strictly excluding the 1,000 held-out
validation puzzles selected by `split_puzzles(..., val_size=1000, seed=42)` by both puzzle_id
and exact FEN) so the 1k Lichess puzzle benchmark remains 100% leak-free.

Each entry stores the post-setup FEN (where the learner is the side to move with a winning
tactic), its Lichess puzzle rating (for difficulty curriculum scheduling), and themes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import asdict
from data.puzzles import load_puzzles_jsonl, split_puzzles


def build_tactical_rl_fens(
    puzzles_path: str | Path = "data/puzzles_100k.jsonl",
    output_path: str | Path = "data/rl_tactical_fens.jsonl",
    val_output_path: str | Path | None = "data/val_puzzles_1k.jsonl",
    val_size: int = 1000,
    seed: int = 42,
) -> Dict[str, object]:
    all_puzzles = load_puzzles_jsonl(puzzles_path)
    train_puzzles, val_puzzles = split_puzzles(all_puzzles, val_size=val_size, seed=seed)

    if val_output_path is not None:
        val_out = Path(val_output_path)
        val_out.parent.mkdir(parents=True, exist_ok=True)
        with open(val_out, "w", encoding="utf-8") as vf:
            for p in val_puzzles:
                vf.write(json.dumps(asdict(p)) + "\n")

    val_ids = {p.puzzle_id for p in val_puzzles}
    val_fens = {p.fen for p in val_puzzles}

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    seen_fens = set()
    rows: List[Dict[str, object]] = []
    bucket_counts: Counter[str] = Counter()
    skipped_leak = 0
    skipped_terminal = 0

    for p in train_puzzles:
        if p.puzzle_id in val_ids or p.fen in val_fens:
            skipped_leak += 1
            continue
        if p.fen in seen_fens:
            continue
        board = chess.Board(p.fen)
        if board.is_game_over():
            skipped_terminal += 1
            continue
        seen_fens.add(p.fen)
        bucket_counts[p.elo_bucket()] += 1
        rows.append(
            {
                "fen": p.fen,
                "rating": int(p.rating),
                "puzzle_id": p.puzzle_id,
                "themes": p.themes,
            }
        )

    rng = random.Random(seed)
    rng.shuffle(rows)

    with open(out, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row) + "\n")

    return {
        "output_path": str(out),
        "num_tactical_fens": len(rows),
        "val_puzzles_excluded": len(val_puzzles),
        "skipped_leak": skipped_leak,
        "skipped_terminal": skipped_terminal,
        "buckets": dict(bucket_counts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free tactical FEN pool for Self-Play RL.")
    parser.add_argument("--puzzles-path", type=str, default="data/puzzles_100k.jsonl")
    parser.add_argument("--output", type=str, default="data/rl_tactical_fens.jsonl")
    parser.add_argument("--val-output", type=str, default="data/val_puzzles_1k.jsonl")
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_tactical_rl_fens(
        puzzles_path=args.puzzles_path,
        output_path=args.output,
        val_output_path=args.val_output,
        val_size=args.val_size,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
