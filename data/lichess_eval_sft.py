"""
Streaming Lichess Stockfish Eval DB -> Policy + Value SFT v3 dataset builder.

Reads Lichess's official Stockfish evaluation database (`lichess_db_eval.jsonl.zst`,
depth 20-40+ evaluations) and writes compact memory-mapped NumPy arrays:
  - squares.npy      : (N, 64)  uint8   canonical board square tokens
  - meta.npy         : (N, 14)  float32 canonical castling/ep/halfmove features
  - legal_packed.npy : (N, 235) uint8   bit-packed legal move mask
  - targets.npy      : (N,)     uint16  Stockfish best move (pvs[0]) vocab index
  - values.npy       : (N,)     float32 side-to-move win probability in [-1, +1]
  - metadata.json    : dataset build metadata

Note on evaluation sign:
  Lichess `lichess_db_eval.jsonl.zst` stores `cp` and `mate` from WHITE's perspective.
  This builder converts every evaluation to the canonical SIDE-TO-MOVE perspective so it
  matches `ChessTransformer`'s canonical board encoding.

Example:
  curl -L -C - --retry 5 -o /tmp/lichess_eval.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
  python data/lichess_eval_sft.py --source /tmp/lichess_eval.jsonl.zst --output-dir data/sft_v3_eval --max-positions 3000000
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional

import chess
import numpy as np

try:
    import zstandard as zstd
except ImportError:
    zstd = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.encoding import (
    MOVE_VOCAB_SIZE,
    encode_board,
    encode_legal_mask,
    move_to_index,
)

PACKED_MASK_BYTES = (MOVE_VOCAB_SIZE + 7) // 8

DEFAULT_EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
# Lichess official win-probability scaling constant: W = 1 / (1 + exp(-0.00368208 * cp))
LICHESS_CP_SCALE = 0.00368208


def cp_to_value(cp_stm: float) -> float:
    """Convert side-to-move centipawns to win-expectation scalar in [-1.0, +1.0]."""
    clamped = max(-3000.0, min(3000.0, cp_stm))
    win_prob = 1.0 / (1.0 + math.exp(-LICHESS_CP_SCALE * clamped))
    return 2.0 * win_prob - 1.0


def mate_to_value(mate_white: int, turn: bool) -> float:
    """Convert White-perspective mate-in-N to side-to-move value in {-1.0, +1.0}."""
    if mate_white == 0:
        return 0.0
    white_wins = mate_white > 0
    return 1.0 if (white_wins == (turn == chess.WHITE)) else -1.0


@contextmanager
def open_jsonl_text_stream(source: str) -> Iterator[io.TextIOBase]:
    """Open local or remote .jsonl / .jsonl.zst as a streaming UTF-8 text handle."""
    is_url = source.startswith("http://") or source.startswith("https://")
    is_zst = source.endswith(".zst")

    if is_url:
        req = urllib.request.Request(source, headers={"User-Agent": "ChessRLVR/2.0"})
        raw_stream = urllib.request.urlopen(req, timeout=60)
    else:
        raw_stream = open(source, "rb")

    try:
        if is_zst:
            if zstd is None:
                raise ImportError("zstandard is required to stream .zst files: pip install zstandard")
            dctx = zstd.ZstdDecompressor()
            reader = dctx.stream_reader(raw_stream)
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
            try:
                yield text_stream
            finally:
                text_stream.close()
        else:
            text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="ignore")
            try:
                yield text_stream
            finally:
                text_stream.close()
    finally:
        raw_stream.close()


def parse_eval_record(row: Dict[str, object], min_depth: int = 18) -> Optional[tuple[chess.Board, chess.Move, float]]:
    """
    Extract (board, best_move, stm_value) from a Lichess eval JSON object.
    Returns None if depth < min_depth, no legal PV move exists, or board is terminal.
    """
    fen = row.get("fen")
    evals = row.get("evals")
    if not isinstance(fen, str) or not isinstance(evals, list) or not evals:
        return None

    # Pick deepest evaluation entry with valid PVs
    best_eval = None
    best_depth = -1
    for ev in evals:
        if not isinstance(ev, dict):
            continue
        depth = int(ev.get("depth", 0))
        pvs = ev.get("pvs")
        if depth >= min_depth and depth > best_depth and isinstance(pvs, list) and pvs:
            best_eval = ev
            best_depth = depth
    if best_eval is None:
        return None

    pv0 = best_eval["pvs"][0]
    if not isinstance(pv0, dict):
        return None
    line = pv0.get("line", "")
    if not isinstance(line, str) or not line.strip():
        return None
    best_uci = line.strip().split()[0]

    # Lichess eval FENs sometimes omit halfmove/fullmove clocks (4 fields)
    parts = fen.split()
    if len(parts) == 4:
        fen = fen + " 0 1"

    try:
        board = chess.Board(fen)
        # Use board.parse_uci so Chess960-style castling (e1h1/e1a1/e8h8/e8a8) in
        # Lichess eval DB is normalized to standard UCI (e1g1/e1c1/e8g8/e8c8).
        move = board.parse_uci(best_uci)
    except ValueError:
        return None

    if board.is_game_over() or move not in board.legal_moves:
        return None

    if "mate" in pv0 and pv0["mate"] is not None:
        val = mate_to_value(int(pv0["mate"]), board.turn)
    elif "cp" in pv0 and pv0["cp"] is not None:
        cp_white = float(pv0["cp"])
        cp_stm = cp_white if board.turn == chess.WHITE else -cp_white
        val = cp_to_value(cp_stm)
    else:
        return None

    return board, move, val


def build_eval_sft_dataset(
    source: str,
    output_dir: str | Path,
    max_positions: int = 3_000_000,
    min_depth: int = 18,
    max_abs_cp_keep_prob: float = 0.25,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Build a Policy + Value SFT v3 dataset from Lichess Stockfish evals.

    Down-samples completely lopsided positions (|value| > 0.98) with probability
    `max_abs_cp_keep_prob` so the value head sees rich balanced & tactical positions
    instead of mostly dead-winning endgames.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    squares_mm = np.lib.format.open_memmap(out / "squares.npy", mode="w+", dtype=np.uint8, shape=(max_positions, 64))
    meta_mm = np.lib.format.open_memmap(out / "meta.npy", mode="w+", dtype=np.float32, shape=(max_positions, 14))
    mask_mm = np.lib.format.open_memmap(
        out / "legal_packed.npy", mode="w+", dtype=np.uint8, shape=(max_positions, PACKED_MASK_BYTES)
    )
    targets_mm = np.lib.format.open_memmap(out / "targets.npy", mode="w+", dtype=np.uint16, shape=(max_positions,))
    values_mm = np.lib.format.open_memmap(out / "values.npy", mode="w+", dtype=np.float32, shape=(max_positions,))

    count = 0
    lines_seen = 0

    with open_jsonl_text_stream(source) as stream:
        for line in stream:
            if count >= max_positions:
                break
            lines_seen += 1
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            parsed = parse_eval_record(row, min_depth=min_depth)
            if parsed is None:
                continue
            board, move, val = parsed

            if abs(val) > 0.98 and rng.random() > max_abs_cp_keep_prob:
                continue

            try:
                target_idx = move_to_index(move, board.turn)
            except KeyError:
                continue

            sq, meta = encode_board(board)
            mask_packed = np.packbits(encode_legal_mask(board))

            squares_mm[count] = sq
            meta_mm[count] = meta
            mask_mm[count] = mask_packed
            targets_mm[count] = target_idx
            values_mm[count] = val
            count += 1

            if count % 250_000 == 0:
                print(f"[Eval-SFT] Collected {count:,}/{max_positions:,} positions (scanned {lines_seen:,} lines)...", flush=True)

    squares_mm.flush()
    meta_mm.flush()
    mask_mm.flush()
    targets_mm.flush()
    values_mm.flush()
    del squares_mm, meta_mm, mask_mm, targets_mm, values_mm

    if count < max_positions:
        for fname in ("squares.npy", "meta.npy", "legal_packed.npy", "targets.npy", "values.npy"):
            path = out / fname
            arr = np.load(path)[:count].copy()
            np.save(path, arr)

    metadata: Dict[str, object] = {
        "num_positions": count,
        "lines_scanned": lines_seen,
        "source": source,
        "min_depth": min_depth,
        "has_values": True,
        "move_vocab_size": MOVE_VOCAB_SIZE,
        "packed_mask_bytes": PACKED_MASK_BYTES,
    }
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Policy + Value SFT v3 dataset from Lichess Stockfish evals.")
    parser.add_argument("--source", type=str, default=DEFAULT_EVAL_URL)
    parser.add_argument("--output-dir", type=str, default="data/sft_v3_eval")
    parser.add_argument("--max-positions", type=int, default=3_000_000)
    parser.add_argument("--min-depth", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = build_eval_sft_dataset(
        source=args.source,
        output_dir=args.output_dir,
        max_positions=args.max_positions,
        min_depth=args.min_depth,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
