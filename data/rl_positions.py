"""
Build a diverse book of balanced opening / middlegame / endgame starting FENs
for Full-Game Self-Play RLVR (PPO, GRPO, DAPO).

Starting rollouts from real, balanced human positions (plies 6..40, |material_diff| <= 2)
gives:
  - Vastly higher position diversity than always starting from move 1
  - Shorter, higher-signal self-play episodes (faster convergence)
  - Ideal group-relative comparison for GRPO/DAPO (G full-game rollouts from the same FEN)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.lichess_sft import DEFAULT_LICHESS_URL, _passes_game_filter, open_pgn_text_stream

PIECE_VALS = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def material_balance(board: chess.Board) -> int:
    """White material minus Black material in pawn units."""
    score = 0
    for pt, val in PIECE_VALS.items():
        score += val * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
    return score


def build_rl_start_fens(
    source: str,
    output_path: str | Path,
    max_fens: int = 50_000,
    min_elo: int = 2000,
    min_base_time: int = 180,
    min_ply: int = 6,
    max_ply: int = 44,
    max_material_diff: int = 2,
    fens_per_game: int = 2,
    seed: int = 42,
) -> Dict[str, int]:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    written = 0
    games_used = 0
    seen_fens = set()

    with open_pgn_text_stream(source) as stream, open(out, "w", encoding="utf-8") as fout:
        while written < max_fens:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            if not _passes_game_filter(game.headers, min_elo=min_elo, min_base_time=min_base_time):
                continue

            moves = list(game.mainline_moves())
            if len(moves) < min_ply + 10:
                continue

            games_used += 1
            board = game.board()
            candidates: List[Dict[str, object]] = []

            for ply, mv in enumerate(moves):
                if ply > max_ply:
                    break
                if ply >= min_ply and not board.is_game_over():
                    mat = material_balance(board)
                    if abs(mat) <= max_material_diff:
                        fen = board.fen()
                        if fen not in seen_fens:
                            candidates.append({"fen": fen, "ply": ply, "material_diff": mat})
                board.push(mv)

            if not candidates:
                continue

            chosen = rng.sample(candidates, min(fens_per_game, len(candidates)))
            for item in chosen:
                if written >= max_fens:
                    break
                seen_fens.add(item["fen"])
                fout.write(json.dumps(item) + "\n")
                written += 1
                if written % 10_000 == 0:
                    print(f"[RL FENs] Collected {written:,}/{max_fens:,} balanced positions...", flush=True)

    return {"num_fens": written, "games_used": games_used}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced starting FENs for Self-Play RLVR.")
    parser.add_argument("--source", type=str, default=DEFAULT_LICHESS_URL)
    parser.add_argument("--output", type=str, default="data/rl_start_fens.jsonl")
    parser.add_argument("--max-fens", type=int, default=50_000)
    parser.add_argument("--min-elo", type=int, default=2000)
    parser.add_argument("--max-material-diff", type=int, default=2)
    args = parser.parse_args()

    stats = build_rl_start_fens(
        source=args.source,
        output_path=args.output,
        max_fens=args.max_fens,
        min_elo=args.min_elo,
        max_material_diff=args.max_material_diff,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
