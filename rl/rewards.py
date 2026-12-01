"""
Verifiable reward wrappers for Chess RLVR:
  1. PuzzleRewardVerifier: exact tactical solution verifier (with alternative checkmate acceptance
     and optional partial credit).
  2. StockfishRewardWrapper: optional dense centipawn -> win-probability delta reward using a local
     Stockfish binary via python-chess UCI.
"""

from __future__ import annotations

import math
import shutil
from typing import Optional, Tuple

import chess
import chess.engine


class PuzzleRewardVerifier:
    """
    Verifies an agent move against a Lichess tactical puzzle line.

    Returns (reward, done, solved, is_correct_step):
      - If move delivers checkmate: immediate solve (+1.0, done=True, solved=True)
      - If move matches expected UCI:
          - If final move of puzzle: (+1.0, done=True, solved=True)
          - Otherwise: (0.0, done=False, solved=False)
      - If move is wrong:
          - (-1.0 + partial_credit * (step_idx / total_agent_moves), done=True, solved=False)
    """

    def __init__(self, partial_credit: float = 0.0) -> None:
        self.partial_credit = float(partial_credit)

    def verify_move(
        self,
        board: chess.Board,
        move: chess.Move,
        expected_uci: str,
        step_idx: int,
        total_agent_moves: int,
        is_last_agent_move: bool,
    ) -> Tuple[float, bool, bool, bool]:
        board.push(move)

        # Any legal checkmate immediately solves the puzzle (standard Lichess rule)
        if board.is_checkmate():
            return 1.0, True, True, True

        if move.uci() == expected_uci:
            if is_last_agent_move:
                return 1.0, True, True, True
            return 0.0, False, False, True

        # Wrong move terminates the puzzle episode
        fail_reward = -1.0
        if self.partial_credit > 0.0 and total_agent_moves > 0:
            fail_reward = -1.0 + self.partial_credit * (step_idx / total_agent_moves)
        return fail_reward, True, False, False


def centipawns_to_win_prob(cp: float) -> float:
    """Lichess logistic win-probability mapping from centipawns -> [-1, 1]."""
    return 2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0


class StockfishRewardWrapper:
    """Optional Stockfish centipawn win-probability delta reward wrapper."""

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        depth: int = 8,
        threads: int = 1,
        hash_mb: int = 32,
    ) -> None:
        resolved = stockfish_path or shutil.which("stockfish")
        if not resolved:
            raise FileNotFoundError(
                "Stockfish binary not found. Install via `brew install stockfish` (macOS) "
                "or `apt-get install stockfish` (Linux/Kaggle)."
            )
        self.depth = depth
        self.engine = chess.engine.SimpleEngine.popen_uci(resolved)
        self.engine.configure({"Threads": threads, "Hash": hash_mb})

    def evaluate_win_prob(self, board: chess.Board, perspective: bool) -> float:
        info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
        score = info["score"].pov(perspective)
        if score.is_mate():
            return 1.0 if score.mate() > 0 else -1.0
        cp = float(score.score(mate_score=10000))
        return centipawns_to_win_prob(cp)

    def move_reward(self, board_before: chess.Board, move: chess.Move) -> float:
        """Compute bounded win-probability delta in [-1, 1] for playing `move`."""
        perspective = board_before.turn
        w_before = self.evaluate_win_prob(board_before, perspective)
        board_after = board_before.copy(stack=False)
        board_after.push(move)
        w_after = self.evaluate_win_prob(board_after, perspective)
        return max(-1.0, min(1.0, w_after - w_before))

    def close(self) -> None:
        self.engine.quit()

    def __enter__(self) -> "StockfishRewardWrapper":
        return self

    def __exit__(self, *args) -> None:
        self.close()
