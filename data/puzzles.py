"""
Lichess Tactical Puzzle dataset loader, streaming builder, and ELO-bucketed splits.

Lichess puzzle CSV format (https://database.lichess.org/#puzzles):
    PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl,OpeningTags

Important Lichess convention:
    - `FEN` is the board state BEFORE the opponent's setup move.
    - `Moves[0]` is the opponent's setup move.
    - `Moves[1], Moves[3], ...` are the agent's required solution moves.
    - `Moves[2], Moves[4], ...` are the opponent's forced replies.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import chess

DEFAULT_PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"


@dataclass
class ChessPuzzle:
    puzzle_id: str
    fen: str               # Board state AFTER opponent's setup move (agent to move)
    moves: List[str]       # Remaining UCI moves: [agent_0, opp_0, agent_1, opp_1, ...]
    rating: int
    themes: List[str]

    @property
    def num_agent_moves(self) -> int:
        return (len(self.moves) + 1) // 2

    def elo_bucket(self) -> str:
        if self.rating < 1200:
            return "<1200"
        if self.rating < 1600:
            return "1200-1599"
        if self.rating < 2000:
            return "1600-1999"
        return "2000+"


@contextmanager
def open_puzzle_csv_stream(source: str) -> Iterator[io.TextIOBase]:
    """Open local `.csv`, local `.csv.zst`, or remote `http(s)://...csv.zst` as a text stream."""
    is_url = source.startswith("http://") or source.startswith("https://")
    is_zst = source.endswith(".zst")

    if is_zst:
        try:
            import zstandard as zstd
        except ImportError as exc:
            raise ImportError(
                "Reading .csv.zst requires `zstandard`. Install via `pip install zstandard`."
            ) from exc

        if is_url:
            req = urllib.request.Request(
                source, headers={"User-Agent": "chess-rlvr-puzzle-loader/1.0"}
            )
            raw = urllib.request.urlopen(req, timeout=60)
        else:
            raw = open(source, "rb")

        try:
            dctx = zstd.ZstdDecompressor()
            reader = dctx.stream_reader(raw)
            text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace", newline="")
            try:
                yield text
            finally:
                text.close()
                reader.close()
        finally:
            raw.close()
    else:
        if is_url:
            req = urllib.request.Request(
                source, headers={"User-Agent": "chess-rlvr-puzzle-loader/1.0"}
            )
            raw = urllib.request.urlopen(req, timeout=60)
            try:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                try:
                    yield text
                finally:
                    text.close()
            finally:
                raw.close()
        else:
            with open(source, "r", encoding="utf-8", errors="replace", newline="") as f:
                yield f


def parse_lichess_puzzle_row(row: Dict[str, str], max_agent_moves: int = 4) -> Optional[ChessPuzzle]:
    """Convert a Lichess puzzle CSV dict row into a ready-to-play ChessPuzzle (after setup move)."""
    try:
        raw_moves = row["Moves"].strip().split()
        if len(raw_moves) < 2 or ((len(raw_moves)) // 2) > max_agent_moves:
            return None
        puzzle_id = row["PuzzleId"]
        raw_fen = row["FEN"]
        rating = int(row["Rating"])
        themes = row.get("Themes", "").strip().split()
    except (KeyError, ValueError):
        return None

    board = chess.Board(raw_fen)
    try:
        setup_move = chess.Move.from_uci(raw_moves[0])
    except ValueError:
        return None
    if not board.is_legal(setup_move):
        return None

    board.push(setup_move)
    return ChessPuzzle(
        puzzle_id=puzzle_id,
        fen=board.fen(),
        moves=raw_moves[1:],
        rating=rating,
        themes=themes,
    )


def build_puzzle_cache(
    source: str,
    output_path: str | Path,
    max_puzzles: int = 100_000,
    min_rating: int = 800,
    max_rating: int = 2200,
    min_popularity: int = 50,
    max_agent_moves: int = 4,
) -> int:
    """Stream Lichess puzzles from `source` and cache filtered puzzles as JSONL."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with open_puzzle_csv_stream(source) as stream, open(out, "w", encoding="utf-8") as fout:
        reader = csv.DictReader(stream)
        for row in reader:
            if written >= max_puzzles:
                break
            try:
                rating = int(row["Rating"])
                popularity = int(row.get("Popularity", 100))
            except (KeyError, ValueError):
                continue

            if rating < min_rating or rating > max_rating or popularity < min_popularity:
                continue

            puzzle = parse_lichess_puzzle_row(row, max_agent_moves=max_agent_moves)
            if puzzle is None:
                continue

            fout.write(json.dumps(asdict(puzzle)) + "\n")
            written += 1
            if written % 25_000 == 0:
                print(f"[Puzzles] Cached {written:,}/{max_puzzles:,}...", flush=True)

    return written


def load_puzzles_jsonl(path: str | Path, max_puzzles: Optional[int] = None) -> List[ChessPuzzle]:
    """Load cached puzzles from a JSONL file."""
    puzzles: List[ChessPuzzle] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            puzzles.append(ChessPuzzle(**d))
            if max_puzzles is not None and len(puzzles) >= max_puzzles:
                break
    return puzzles


def split_puzzles(
    puzzles: List[ChessPuzzle],
    val_size: int = 1000,
    seed: int = 42,
) -> Tuple[List[ChessPuzzle], List[ChessPuzzle]]:
    """Deterministic train/val split of puzzles."""
    rng = random.Random(seed)
    shuffled = list(puzzles)
    rng.shuffle(shuffled)
    n_val = min(val_size, max(1, len(shuffled) // 5))
    return shuffled[n_val:], shuffled[:n_val]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cached Lichess tactical puzzle JSONL.")
    parser.add_argument("--source", type=str, default=DEFAULT_PUZZLE_URL)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max-puzzles", type=int, default=100_000)
    parser.add_argument("--min-rating", type=int, default=800)
    parser.add_argument("--max-rating", type=int, default=2200)
    parser.add_argument("--min-popularity", type=int, default=50)
    parser.add_argument("--max-agent-moves", type=int, default=4)
    args = parser.parse_args()

    n = build_puzzle_cache(
        source=args.source,
        output_path=args.output,
        max_puzzles=args.max_puzzles,
        min_rating=args.min_rating,
        max_rating=args.max_rating,
        min_popularity=args.min_popularity,
        max_agent_moves=args.max_agent_moves,
    )
    print(f"Cached {n:,} puzzles to {args.output}")


if __name__ == "__main__":
    main()
