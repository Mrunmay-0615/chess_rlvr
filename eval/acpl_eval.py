"""Stockfish Average Centipawn Loss (ACPL) and Blunder Rate evaluator."""

from __future__ import annotations

import shutil
from typing import Dict, Optional, Sequence

import chess
import chess.engine
import torch

from models.chess_transformer import ChessTransformer


@torch.no_grad()
def evaluate_acpl(
    model: ChessTransformer,
    fens: Sequence[str],
    device: torch.device | str = "cpu",
    stockfish_path: Optional[str] = None,
    depth: int = 10,
    blunder_cp_threshold: float = 200.0,
) -> Dict[str, float]:
    """
    Measure objective move quality via Stockfish ACPL and Blunder Rate (>200 cp loss).
    """
    resolved = stockfish_path or shutil.which("stockfish")
    if not resolved:
        raise FileNotFoundError(
            "Stockfish not found. Install via `brew install stockfish` or `apt-get install stockfish`."
        )

    dev = torch.device(device)
    engine = chess.engine.SimpleEngine.popen_uci(resolved)
    cp_losses = []
    blunders = 0

    try:
        for fen in fens:
            board = chess.Board(fen)
            if board.is_game_over():
                continue
            perspective = board.turn

            info_best = engine.analyse(board, chess.engine.Limit(depth=depth))
            best_cp = info_best["score"].pov(perspective).score(mate_score=10000)

            pred = model.predict_move(board, temperature=0.0, top_k=1, device=dev)
            board.push(pred["move"])
            info_played = engine.analyse(board, chess.engine.Limit(depth=depth))
            played_cp = info_played["score"].pov(perspective).score(mate_score=10000)

            loss = max(0.0, min(1000.0, float(best_cp - played_cp)))
            cp_losses.append(loss)
            if loss >= blunder_cp_threshold:
                blunders += 1
    finally:
        engine.quit()

    n = max(1, len(cp_losses))
    return {
        "acpl": round(sum(cp_losses) / n, 2),
        "blunder_rate_pct": round(100.0 * blunders / n, 2),
        "positions_evaluated": float(len(cp_losses)),
    }
