"""
Streaming High-Depth MultiPV Stockfish Dataset Builder for Stage-2 Soft-Target SFT.

Streams `lichess_db_eval.jsonl.zst` and strictly filters for:
  - High search depth (`depth >= 24` by default)
  - Genuine MultiPV annotations (`len(pvs) >= 2`, up to `max_pvs = 5` candidate moves)
  - Non-trivial positions (down-samples dead-crushed `|val| > 0.96` positions unless forced mate / sharp)

Converts each PV's Stockfish evaluation (cp/mate, canonical side-to-move) into win probability
w_i in [0, 1] using Lichess's exact sigmoid (0.00368208), then builds a soft target probability
distribution via Boltzmann softmax with temperature `tau` (default 0.05):
    p_i = exp((w_i - max_j w_j) / tau) / sum_j exp((w_j - max_j w_j) / tau)

Properties at tau = 0.05:
  - Equal quiet moves (0.00, -0.05, -0.10 cp)  -> smooth [0.37, 0.33, 0.30] (rewards all good moves!)
  - Mild preference (+0.80 vs +0.20 cp)        -> [0.75, 0.25]
  - Sharp tactical only-move (+4.00 vs 0.00)   -> [0.998, 0.002] (laser-focuses on the tactic!)

Outputs compact NumPy arrays:
  - squares.npy      : (N, 64)  uint8
  - meta.npy         : (N, 14)  float32
  - legal_packed.npy : (N, 235) uint8
  - pv_moves.npy     : (N, K)   uint16  (K=5 canonical move indices, 0-padded)
  - pv_probs.npy     : (N, K)   float32 (target probability distribution summing to 1.0)
  - values.npy       : (N,)     float32 (best PV side-to-move value 2*w_1 - 1 in [-1, +1])
  - metadata.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.encoding import MOVE_VOCAB_SIZE, encode_board, encode_legal_mask, move_to_index
from data.lichess_eval_sft import (
    DEFAULT_EVAL_URL,
    LICHESS_CP_SCALE,
    PACKED_MASK_BYTES,
    open_jsonl_text_stream,
)

MAX_PVS = 5


def cp_to_win_prob(cp_stm: float) -> float:
    """Convert side-to-move centipawns to win probability in [0.0, 1.0]."""
    clamped = max(-3000.0, min(3000.0, float(cp_stm)))
    return 1.0 / (1.0 + math.exp(-LICHESS_CP_SCALE * clamped))


def mate_to_win_prob(mate_white: int, turn: bool) -> float:
    """Convert White-perspective mate-in-N to side-to-move win probability in {0.0, 0.5, 1.0}."""
    if mate_white == 0:
        return 0.5
    white_wins = mate_white > 0
    return 1.0 if (white_wins == (turn == chess.WHITE)) else 0.0


def win_probs_to_target_dist(win_probs: List[float], tau: float = 0.05) -> List[float]:
    """Boltzmann softmax over side-to-move win probabilities w_i in [0, 1]."""
    assert len(win_probs) >= 1 and tau > 0.0
    max_w = max(win_probs)
    exps = [math.exp(max(-60.0, (w - max_w) / tau)) for w in win_probs]
    total = sum(exps)
    return [e / total for e in exps]


def parse_multipv_record(
    row: Dict[str, object],
    min_depth: int = 24,
    min_pvs: int = 2,
    max_pvs: int = MAX_PVS,
    tau: float = 0.05,
) -> Optional[Tuple[chess.Board, List[int], List[float], float, float]]:
    """
    Extract `(board, move_indices, target_probs, best_value_stm, win_prob_gap)` from a
    Lichess eval DB JSON row. Returns None if depth < min_depth or fewer than `min_pvs`
    distinct legal PVs exist.
    """
    fen = row.get("fen")
    evals = row.get("evals")
    if not isinstance(fen, str) or not isinstance(evals, list) or not evals:
        return None

    # Pick the deepest evaluation that has at least `min_pvs` PVs
    best_eval = None
    best_depth = -1
    for ev in evals:
        if not isinstance(ev, dict):
            continue
        depth = int(ev.get("depth", 0))
        pvs = ev.get("pvs")
        if depth >= min_depth and depth > best_depth and isinstance(pvs, list) and len(pvs) >= min_pvs:
            best_eval = ev
            best_depth = depth
    if best_eval is None:
        return None

    parts = fen.split()
    if len(parts) == 4:
        fen = fen + " 0 1"
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    if board.is_game_over():
        return None

    seen_moves = set()
    move_indices: List[int] = []
    win_probs: List[float] = []

    for pv in best_eval["pvs"][:max_pvs]:
        if not isinstance(pv, dict):
            continue
        line = pv.get("line", "")
        if not isinstance(line, str) or not line.strip():
            continue
        uci = line.strip().split()[0]
        try:
            mv = board.parse_uci(uci)
        except ValueError:
            continue
        if mv not in board.legal_moves:
            continue
        m_idx = move_to_index(mv, board.turn)
        if m_idx is None or m_idx in seen_moves:
            continue

        if "mate" in pv and pv["mate"] is not None:
            wp = mate_to_win_prob(int(pv["mate"]), board.turn)
        elif "cp" in pv and pv["cp"] is not None:
            cp_w = float(pv["cp"])
            cp_stm = cp_w if board.turn == chess.WHITE else -cp_w
            wp = cp_to_win_prob(cp_stm)
        else:
            continue

        seen_moves.add(m_idx)
        move_indices.append(int(m_idx))
        win_probs.append(float(wp))

    if len(move_indices) < min_pvs:
        return None

    # Sort descending by win probability so index 0 is always the strongest PV
    order = sorted(range(len(win_probs)), key=lambda i: win_probs[i], reverse=True)
    move_indices = [move_indices[i] for i in order]
    win_probs = [win_probs[i] for i in order]

    target_probs = win_probs_to_target_dist(win_probs, tau=tau)
    best_val_stm = 2.0 * win_probs[0] - 1.0  # [-1, +1]
    wp_gap = win_probs[0] - win_probs[1] if len(win_probs) >= 2 else 0.0
    return board, move_indices, target_probs, best_val_stm, wp_gap


def build_multipv_sft_dataset(
    source: str,
    output_dir: str | Path,
    max_positions: int = 1_500_000,
    min_depth: int = 24,
    min_pvs: int = 2,
    max_pvs: int = MAX_PVS,
    tau: float = 0.05,
    lopsided_keep_prob: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Stream `lichess_db_eval.jsonl.zst` and write a high-depth MultiPV soft-target dataset.
    Down-samples dead-crushed positions (|val| > 0.96 and wp_gap < 0.15) with probability
    `lopsided_keep_prob` so the dataset concentrates on sharp middlegames, tactics & endgames.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    squares = np.lib.format.open_memmap(out / "squares.npy", mode="w+", dtype=np.uint8, shape=(max_positions, 64))
    meta = np.lib.format.open_memmap(out / "meta.npy", mode="w+", dtype=np.float32, shape=(max_positions, 14))
    legal_packed = np.lib.format.open_memmap(
        out / "legal_packed.npy", mode="w+", dtype=np.uint8, shape=(max_positions, PACKED_MASK_BYTES)
    )
    pv_moves = np.lib.format.open_memmap(out / "pv_moves.npy", mode="w+", dtype=np.uint16, shape=(max_positions, max_pvs))
    pv_probs = np.lib.format.open_memmap(out / "pv_probs.npy", mode="w+", dtype=np.float32, shape=(max_positions, max_pvs))
    values = np.lib.format.open_memmap(out / "values.npy", mode="w+", dtype=np.float32, shape=(max_positions,))

    count = 0
    lines_scanned = 0
    endgames = middlegames = openings = sharp_positions = 0
    pv_count_sum = 0

    with open_jsonl_text_stream(source) as stream:
        for line in stream:
            if count >= max_positions:
                break
            lines_scanned += 1
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            parsed = parse_multipv_record(row, min_depth=min_depth, min_pvs=min_pvs, max_pvs=max_pvs, tau=tau)
            if parsed is None:
                continue
            board, m_indices, probs, val_stm, wp_gap = parsed

            # Down-sample dead-decided positions unless they have a sharp only-move gap
            if abs(val_stm) > 0.96 and wp_gap < 0.15 and rng.random() > lopsided_keep_prob:
                continue

            sq_arr, meta_arr = encode_board(board)
            mask_arr = encode_legal_mask(board)

            squares[count] = sq_arr
            meta[count] = meta_arr
            legal_packed[count] = np.packbits(mask_arr.astype(np.uint8), bitorder="little")

            m_pad = np.zeros(max_pvs, dtype=np.uint16)
            p_pad = np.zeros(max_pvs, dtype=np.float32)
            k = len(m_indices)
            m_pad[:k] = m_indices
            p_pad[:k] = probs
            pv_moves[count] = m_pad
            pv_probs[count] = p_pad
            values[count] = val_stm

            pc = int((sq_arr > 0).sum())
            if pc <= 10:
                endgames += 1
            elif pc <= 24:
                middlegames += 1
            else:
                openings += 1
            if wp_gap >= 0.12:
                sharp_positions += 1
            pv_count_sum += k
            count += 1

            if count % 100_000 == 0:
                print(
                    f"[MultiPV-SFT] Collected {count:,}/{max_positions:,} (scanned {lines_scanned:,}) | "
                    f"end={endgames:,} mid={middlegames:,} opn={openings:,} sharp={sharp_positions:,} "
                    f"avg_pvs={pv_count_sum/count:.2f}",
                    flush=True,
                )

    for mm in (squares, meta, legal_packed, pv_moves, pv_probs, values):
        mm.flush()

    if count < max_positions:
        # Trim arrays cleanly if source stream ended early
        for fname in ("squares.npy", "meta.npy", "legal_packed.npy", "pv_moves.npy", "pv_probs.npy", "values.npy"):
            arr = np.load(out / fname, mmap_mode="r")
            trimmed = np.array(arr[:count])
            del arr
            np.save(out / fname, trimmed)

    summary: Dict[str, object] = {
        "num_positions": count,
        "lines_scanned": lines_scanned,
        "source": str(source),
        "min_depth": min_depth,
        "min_pvs": min_pvs,
        "max_pvs": max_pvs,
        "tau": tau,
        "avg_pvs": round(pv_count_sum / max(1, count), 3),
        "endgames_le10": endgames,
        "middlegames_11_24": middlegames,
        "openings_ge25": openings,
        "sharp_positions_gap_ge_012": sharp_positions,
        "move_vocab_size": MOVE_VOCAB_SIZE,
        "packed_mask_bytes": PACKED_MASK_BYTES,
    }
    (out / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build high-depth MultiPV Soft-Target SFT dataset.")
    parser.add_argument("--source", type=str, default=DEFAULT_EVAL_URL)
    parser.add_argument("--output-dir", type=str, default="data/sft_v4_multipv")
    parser.add_argument("--max-positions", type=int, default=1_500_000)
    parser.add_argument("--min-depth", type=int, default=24)
    parser.add_argument("--min-pvs", type=int, default=2)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--lopsided-keep-prob", type=float, default=0.15)
    args = parser.parse_args()

    stats = build_multipv_sft_dataset(
        source=args.source,
        output_dir=args.output_dir,
        max_positions=args.max_positions,
        min_depth=args.min_depth,
        min_pvs=args.min_pvs,
        tau=args.tau,
        lopsided_keep_prob=args.lopsided_keep_prob,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
