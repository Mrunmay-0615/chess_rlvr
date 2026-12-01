"""
Fast parallel Stockfish Critic for Dense Per-Move Advantage RLVR (Pathway 2).

Evaluates unique (before_fen, after_fen) board states in parallel across persistent
Stockfish UCI worker processes (zero per-step process-spawn overhead) and returns:
  - v_before : Stockfish side-to-move win expectation V_SF(s_t) in [-1.0, +1.0]
  - sf_delta : Clipped per-move win-expectation delta V_after - V_before in [-1.5, +0.5]
               (~0.0 for best move; -0.5 to -1.0 for missed tactics / blunders)

Uses Lichess's exact win-probability sigmoid (0.00368208) so value targets match
`sft_v3_eval` / `SFT v4` calibration identically.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import shutil
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import chess.engine
import numpy as np

LICHESS_CP_SCALE = 0.00368208

_WORKER_ENGINE: Optional[chess.engine.SimpleEngine] = None
_WORKER_LIMIT: Optional[chess.engine.Limit] = None


def cp_to_value(cp_stm: float) -> float:
    clamped = max(-3000.0, min(3000.0, float(cp_stm)))
    win_prob = 1.0 / (1.0 + math.exp(-LICHESS_CP_SCALE * clamped))
    return 2.0 * win_prob - 1.0


def resolve_stockfish_binary(requested: str = "auto") -> str:
    if requested and requested != "auto":
        if os.path.isfile(requested) and os.access(requested, os.X_OK):
            return requested
        found = shutil.which(requested)
        if found:
            return found
        raise FileNotFoundError(f"Stockfish binary not found at '{requested}'")

    candidates = [
        os.environ.get("STOCKFISH_PATH", ""),
        shutil.which("stockfish") or "",
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/opt/homebrew/bin/stockfish",
    ]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "Stockfish binary not found. Install via `apt-get install -y stockfish` (Colab/Linux) "
        "or `brew install stockfish` (macOS), or pass --stockfish-path."
    )


def _init_worker(binary_path: str, depth: int, nodes: int, hash_mb: int) -> None:
    global _WORKER_ENGINE, _WORKER_LIMIT
    engine = chess.engine.SimpleEngine.popen_uci(binary_path)
    try:
        engine.configure({"Threads": 1, "Hash": hash_mb})
    except Exception:
        pass
    _WORKER_ENGINE = engine
    if nodes > 0:
        _WORKER_LIMIT = chess.engine.Limit(nodes=nodes)
    else:
        _WORKER_LIMIT = chess.engine.Limit(depth=depth)


def _eval_fen_chunk(fens: List[str]) -> List[Tuple[str, float]]:
    global _WORKER_ENGINE, _WORKER_LIMIT
    assert _WORKER_ENGINE is not None and _WORKER_LIMIT is not None
    out: List[Tuple[str, float]] = []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_game_over(claim_draw=False):
            outcome = board.outcome(claim_draw=False)
            if outcome is not None and outcome.winner is not None:
                val = 1.0 if outcome.winner == board.turn else -1.0
            else:
                val = 0.0
            out.append((fen, val))
            continue

        info = _WORKER_ENGINE.analyse(board, _WORKER_LIMIT)
        score = info["score"].pov(board.turn)
        if score.is_mate():
            mate = score.mate()
            if mate is None or mate == 0:
                val = 0.0
            else:
                val = 1.0 if mate > 0 else -1.0
        else:
            cp = score.score(mate_score=3000)
            val = cp_to_value(float(cp if cp is not None else 0))
        out.append((fen, val))
    return out


class StockfishCritic:
    """Persistent multiprocessing Stockfish critic for dense per-move RLVR advantages."""

    def __init__(
        self,
        stockfish_path: str = "auto",
        depth: int = 6,
        nodes: int = 0,
        num_workers: int = 0,
        hash_mb: int = 16,
        delta_min: float = -1.5,
        delta_max: float = 0.5,
    ) -> None:
        self.binary_path = resolve_stockfish_binary(stockfish_path)
        self.depth = int(depth)
        self.nodes = int(nodes)
        self.num_workers = int(num_workers) if num_workers > 0 else min(4, max(1, os.cpu_count() or 2))
        self.hash_mb = int(hash_mb)
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self._pool: Optional[mp.pool.Pool] = None

    def _ensure_pool(self) -> mp.pool.Pool:
        if self._pool is None:
            ctx = mp.get_context("spawn")
            self._pool = ctx.Pool(
                processes=self.num_workers,
                initializer=_init_worker,
                initargs=(self.binary_path, self.depth, self.nodes, self.hash_mb),
            )
        return self._pool

    def evaluate_fens(self, fens: Sequence[str]) -> Dict[str, float]:
        """Evaluate a list of FENs (deduplicated) returning {fen: stm_value in [-1, +1]}."""
        unique = list(dict.fromkeys(fens))
        if not unique:
            return {}
        pool = self._ensure_pool()
        n_chunks = min(len(unique), self.num_workers * 4)
        chunks: List[List[str]] = [[] for _ in range(n_chunks)]
        for idx, fen in enumerate(unique):
            chunks[idx % n_chunks].append(fen)

        result: Dict[str, float] = {}
        for pairs in pool.map(_eval_fen_chunk, chunks):
            for fen, val in pairs:
                result[fen] = val
        return result

    def evaluate_transitions(
        self,
        before_fens: Sequence[str],
        after_fens: Sequence[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute (v_before, sf_delta) for each learner transition (s_t -> s'_t).

        - `v_before`: V_SF(s_t) from learner's side-to-move perspective in [-1, +1]
        - `sf_delta`: clip((-V_SF(s'_t)) - V_SF(s_t), delta_min, delta_max)
        """
        assert len(before_fens) == len(after_fens)
        if not before_fens:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        val_map = self.evaluate_fens(list(before_fens) + list(after_fens))
        v_before = np.empty(len(before_fens), dtype=np.float32)
        sf_delta = np.empty(len(before_fens), dtype=np.float32)

        for i, (bf, af) in enumerate(zip(before_fens, after_fens)):
            vb = val_map[bf]
            va = -val_map[af]  # opponent is to move in after_fen -> negate for learner POV
            delta = max(self.delta_min, min(self.delta_max, va - vb))
            v_before[i] = vb
            sf_delta[i] = delta

        return v_before, sf_delta

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> "StockfishCritic":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
