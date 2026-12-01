"""
Round-robin Head-to-Head Chess Arena & Bradley-Terry ELO Rating Computation.

Plays balanced opening pairs (each pair of agents plays both White and Black from the same
opening FENs) and computes MLE Bradley-Terry ELO ratings anchored to a reference agent.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch

from models.chess_transformer import ChessTransformer
from rl.common import load_model_from_checkpoint


# Standard balanced opening positions (after 2-4 plies) to ensure diverse games
OPENING_FENS: List[str] = [
    chess.STARTING_FEN,
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",          # 1. e4 e5
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",          # Sicilian
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",          # 1. d4 d5
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",          # Indian
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",          # French
    "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",          # Caro-Kann
    "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",            # English
]


class ArenaAgent:
    """Wrapper around a ChessTransformer (or random policy) for Arena play."""

    def __init__(
        self,
        name: str,
        model: Optional[ChessTransformer] = None,
        device: torch.device | str = "cpu",
        temperature: float = 0.2,
    ) -> None:
        self.name = name
        self.model = model
        self.device = torch.device(device)
        self.temperature = temperature
        self._rng = random.Random(42)

    def select_move(self, board: chess.Board) -> chess.Move:
        if self.model is None:
            return self._rng.choice(list(board.legal_moves))
        pred = self.model.predict_move(
            board, temperature=self.temperature, top_k=1, device=self.device
        )
        return pred["move"]


def play_game(
    white: ArenaAgent,
    black: ArenaAgent,
    start_fen: str = chess.STARTING_FEN,
    max_plies: int = 160,
) -> Tuple[float, str, int]:
    """
    Play a single game between `white` and `black`.
    Returns (white_score in {1.0, 0.5, 0.0}, result_str, num_plies).
    """
    board = chess.Board(start_fen)
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        agent = white if board.turn == chess.WHITE else black
        move = agent.select_move(board)
        if move not in board.legal_moves:
            move = next(iter(board.legal_moves))
        board.push(move)
        plies += 1

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5, "1/2-1/2", plies
    if outcome.winner == chess.WHITE:
        return 1.0, "1-0", plies
    return 0.0, "0-1", plies


def compute_bradley_terry_elo(
    agent_names: Sequence[str],
    match_scores: Dict[Tuple[str, str], Tuple[float, int]],
    anchor_name: Optional[str] = None,
    anchor_elo: float = 1200.0,
    max_iters: int = 200,
) -> Dict[str, float]:
    """
    Compute MLE Bradley-Terry ELO ratings using MM iterations.

    `match_scores[(a, b)] = (points_for_a_against_b, num_games)` (undirected or directed).
    """
    names = list(agent_names)
    n = len(names)
    if n == 0:
        return {}
    if n == 1:
        return {names[0]: anchor_elo}

    idx = {name: i for i, name in enumerate(names)}
    wins = np.zeros((n, n), dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)

    for (a, b), (pts, ng) in match_scores.items():
        if a not in idx or b not in idx or ng <= 0:
            continue
        i, j = idx[a], idx[b]
        wins[i, j] += pts
        wins[j, i] += (ng - pts)
        games[i, j] += ng
        games[j, i] += ng

    # Small Laplace smoothing (0.5 draw) prevents infinite ELO when an agent wins 100%
    for i in range(n):
        for j in range(i + 1, n):
            if games[i, j] > 0:
                wins[i, j] += 0.25
                wins[j, i] += 0.25
                games[i, j] += 0.5
                games[j, i] += 0.5

    p = np.ones(n, dtype=np.float64)
    total_wins = wins.sum(axis=1)

    for _ in range(max_iters):
        denom = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j and games[i, j] > 0:
                    denom[i] += games[i, j] / (p[i] + p[j])
        new_p = np.where(denom > 0, total_wins / np.maximum(denom, 1e-12), p)
        new_p = new_p / np.exp(np.mean(np.log(np.maximum(new_p, 1e-12))))
        if np.max(np.abs(new_p - p)) < 1e-7:
            p = new_p
            break
        p = new_p

    raw_elo = 400.0 * np.log10(np.maximum(p, 1e-12))
    if anchor_name and anchor_name in idx:
        shift = anchor_elo - raw_elo[idx[anchor_name]]
    else:
        shift = anchor_elo - float(np.mean(raw_elo))

    return {name: round(float(raw_elo[idx[name]] + shift), 1) for name in names}


def run_round_robin(
    agents: Sequence[ArenaAgent],
    games_per_pair: int = 8,
    max_plies: int = 160,
    anchor_name: Optional[str] = "SFT",
    anchor_elo: float = 1200.0,
) -> Dict[str, object]:
    """
    Run a full round-robin tournament where every pair plays `games_per_pair` games
    (alternating White/Black across `OPENING_FENS`).
    """
    names = [a.name for a in agents]
    match_scores: Dict[Tuple[str, str], Tuple[float, int]] = {}
    records: Dict[str, Dict[str, float]] = {
        n: {"wins": 0, "draws": 0, "losses": 0, "games": 0, "points": 0.0} for n in names
    }
    head_to_head: Dict[str, Dict[str, Dict[str, float]]] = {n: {} for n in names}

    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a, b = agents[i], agents[j]
            pts_a = 0.0
            w_a, d_a, l_a = 0, 0, 0

            for g in range(games_per_pair):
                fen = OPENING_FENS[(g // 2) % len(OPENING_FENS)]
                if g % 2 == 0:
                    score_w, _, _ = play_game(a, b, start_fen=fen, max_plies=max_plies)
                    score_a = score_w
                else:
                    score_w, _, _ = play_game(b, a, start_fen=fen, max_plies=max_plies)
                    score_a = 1.0 - score_w

                pts_a += score_a
                if score_a == 1.0:
                    w_a += 1
                elif score_a == 0.5:
                    d_a += 1
                else:
                    l_a += 1

            match_scores[(a.name, b.name)] = (pts_a, games_per_pair)
            pts_b = games_per_pair - pts_a

            records[a.name]["wins"] += w_a
            records[a.name]["draws"] += d_a
            records[a.name]["losses"] += l_a
            records[a.name]["games"] += games_per_pair
            records[a.name]["points"] += pts_a

            records[b.name]["wins"] += l_a
            records[b.name]["draws"] += d_a
            records[b.name]["losses"] += w_a
            records[b.name]["games"] += games_per_pair
            records[b.name]["points"] += pts_b

            head_to_head[a.name][b.name] = {"wins": w_a, "draws": d_a, "losses": l_a, "points": pts_a}
            head_to_head[b.name][a.name] = {"wins": l_a, "draws": d_a, "losses": w_a, "points": pts_b}

    elos = compute_bradley_terry_elo(
        names, match_scores, anchor_name=anchor_name, anchor_elo=anchor_elo
    )

    leaderboard = []
    for name in sorted(names, key=lambda k: elos[k], reverse=True):
        rec = records[name]
        win_rate = rec["points"] / max(1, rec["games"])
        leaderboard.append(
            {
                "agent": name,
                "elo": elos[name],
                "wins": int(rec["wins"]),
                "draws": int(rec["draws"]),
                "losses": int(rec["losses"]),
                "games": int(rec["games"]),
                "score_pct": round(win_rate * 100.0, 1),
            }
        )

    return {
        "leaderboard": leaderboard,
        "head_to_head": head_to_head,
        "games_per_pair": games_per_pair,
    }
