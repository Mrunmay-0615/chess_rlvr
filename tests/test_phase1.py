"""Phase 1 unit tests: canonical encoding, legal-move masking, Transformer forward/backward, and CPU latency."""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chess
import torch
import torch.nn.functional as F

from data.encoding import (
    MOVE_VOCAB_SIZE,
    encode_board,
    encode_board_tensors,
    encode_legal_mask,
    index_to_move,
    move_to_index,
)
from models.chess_transformer import ChessTransformer, ChessTransformerConfig


def test_canonical_move_roundtrip() -> None:
    """Verify every legal move across random games + edge cases (castling, ep, promotions) round-trips."""
    edge_fens = [
        # Castling rights for both sides
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
        # En-passant for White and Black
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "rnbqkbnr/pppp1ppp/8/8/3PpP2/8/PPP1P1PP/RNBQKBNR b KQkq d3 0 3",
        # Promotions (captures + push, White and Black)
        "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1",
        "1n2k3/P7/8/8/8/8/7p/4K1N1 b - - 0 1",
    ]

    for fen in edge_fens:
        board = chess.Board(fen)
        mask = encode_legal_mask(board)
        legal_moves = list(board.legal_moves)
        assert mask.sum() == len(legal_moves), f"Mask count mismatch for {fen}"
        for move in legal_moves:
            idx = move_to_index(move, board.turn)
            assert mask[idx], f"Legal move {move.uci()} not masked True"
            recovered = index_to_move(idx, board.turn)
            assert recovered == move, f"Round-trip failed: {move} -> {idx} -> {recovered}"

    # Random games stress test
    rng = random.Random(42)
    total_checked = 0
    for _ in range(15):
        board = chess.Board()
        for _ in range(80):
            if board.is_game_over():
                break
            legal = list(board.legal_moves)
            mask = encode_legal_mask(board)
            assert mask.sum() == len(legal)
            for m in legal:
                idx = move_to_index(m, board.turn)
                assert index_to_move(idx, board.turn) == m
                total_checked += 1
            board.push(rng.choice(legal))

    print(f"[PASS] Canonical move vocab ({MOVE_VOCAB_SIZE} moves) round-trip verified on {total_checked} legal moves + edge FENs.")


def test_model_forward_backward_and_latency() -> None:
    cfg = ChessTransformerConfig(d_model=256, n_heads=8, n_layers=6, d_ff=1024, use_value_head=True)
    model = ChessTransformer(cfg)
    n_params = model.num_parameters()
    print(f"[INFO] ChessTransformer params: {n_params:,}")

    # Batched forward + backward check
    boards = [
        chess.Board(),
        chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
        chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1"),
        chess.Board("1n2k3/P7/8/8/8/8/7p/4K1N1 b - - 0 1"),
    ]
    sqs, metas, masks, targets = [], [], [], []
    for b in boards:
        s, m = encode_board(b)
        mk = encode_legal_mask(b)
        sqs.append(torch.from_numpy(s))
        metas.append(torch.from_numpy(m))
        masks.append(torch.from_numpy(mk))
        targets.append(move_to_index(next(iter(b.legal_moves)), b.turn))

    sq_t = torch.stack(sqs)
    meta_t = torch.stack(metas)
    mask_t = torch.stack(masks)
    target_t = torch.tensor(targets, dtype=torch.long)

    logits, values = model(sq_t, meta_t, mask_t)
    assert logits.shape == (len(boards), MOVE_VOCAB_SIZE)
    assert values is not None and values.shape == (len(boards),)
    assert torch.all((values >= -1.0) & (values <= 1.0))

    # Illegal moves must have ~0 probability
    probs = F.softmax(logits, dim=-1)
    illegal_prob_sum = probs[~mask_t].sum().item()
    assert illegal_prob_sum < 1e-6, f"Illegal move probability leaked: {illegal_prob_sum}"

    loss = F.cross_entropy(logits, target_t) + F.mse_loss(values, torch.zeros_like(values))
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)

    # Inference helper + CPU latency benchmark
    board = chess.Board()
    pred = model.predict_move(board, temperature=0.0, top_k=5, device="cpu")
    assert pred["move"] in board.legal_moves
    assert len(pred["top_moves"]) == 5

    # Warmup + time 20 single-move CPU inferences
    for _ in range(3):
        model.predict_move(board, device="cpu")
    t0 = time.perf_counter()
    n_runs = 20
    for _ in range(n_runs):
        model.predict_move(board, device="cpu")
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    print(f"[PASS] Forward/backward, legal-masking, and predict_move verified. Avg CPU latency: {avg_ms:.2f} ms/move.")


if __name__ == "__main__":
    test_canonical_move_roundtrip()
    test_model_forward_backward_and_latency()
