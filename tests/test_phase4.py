"""Phase 4 verification: Bradley-Terry ELO math, mini round-robin arena, and FastAPI backend logic."""

from __future__ import annotations

import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.tournament import ArenaAgent, compute_bradley_terry_elo, run_round_robin
from models.chess_transformer import ChessTransformer, ChessTransformerConfig


def test_bradley_terry_elo() -> None:
    scores = {
        ("DAPO", "GRPO"): (6.5, 10),
        ("DAPO", "SFT"): (8.5, 10),
        ("GRPO", "SFT"): (7.0, 10),
    }
    elos = compute_bradley_terry_elo(["SFT", "GRPO", "DAPO"], scores, anchor_name="SFT", anchor_elo=1200.0)
    assert elos["SFT"] == 1200.0
    assert elos["DAPO"] > elos["GRPO"] > elos["SFT"], f"Unexpected ELO ordering: {elos}"
    print(f"[PASS] Bradley-Terry ELO verified: {elos}")


def test_mini_round_robin() -> None:
    cfg = ChessTransformerConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.0)
    m1 = ChessTransformer(cfg)
    a1 = ArenaAgent(name="SFT", model=m1, device="cpu", temperature=0.5)
    a2 = ArenaAgent(name="Random", model=None)
    res = run_round_robin([a1, a2], games_per_pair=2, max_plies=40, anchor_name="SFT", anchor_elo=1200.0)
    assert len(res["leaderboard"]) == 2
    assert sum(r["games"] for r in res["leaderboard"]) == 4
    print(f"[PASS] Round-robin arena verified: {res['leaderboard']}")


def test_web_backend_endpoints() -> None:
    try:
        from web.backend.app import (
            AgentMoveRequest,
            ApplyMoveRequest,
            FenRequest,
            agent_move,
            apply_human_move,
            get_leaderboard,
            get_legal_moves,
            list_models,
        )
    except ImportError as exc:
        print(f"[SKIP] FastAPI not installed locally ({exc}); skipping backend endpoint check.")
        return

    models = list_models()
    assert len(models["agents"]) >= 1
    first_agent = models["agents"][0]["name"]

    legal = get_legal_moves(FenRequest(fen=chess.STARTING_FEN))
    assert len(legal["legal_moves"]) == 20

    after_e4 = apply_human_move(ApplyMoveRequest(fen=chess.STARTING_FEN, uci="e2e4"))
    assert after_e4["played_san"] == "e4"
    assert after_e4["turn"] == "b"

    reply = agent_move(AgentMoveRequest(fen=after_e4["fen"], agent=first_agent, temperature=0.2, top_k=5))
    assert reply["turn"] == "w"
    assert len(reply["top_moves"]) == 5
    assert reply["latency_ms"] >= 0.0

    lb = get_leaderboard()
    assert "loaded_agents" in lb
    print(
        f"[PASS] FastAPI backend verified! Agent='{first_agent}' replied '{reply['played_san']}' "
        f"in {reply['latency_ms']} ms (H={reply['entropy']})"
    )


if __name__ == "__main__":
    test_bradley_terry_elo()
    test_mini_round_robin()
    test_web_backend_endpoints()
