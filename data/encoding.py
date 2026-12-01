"""
Board state encoding and canonical UCI move vocabulary for Chess RLVR.

All board states and moves are normalized to the side-to-move's perspective
(White at bottom, advancing from rank 1 -> rank 8). When it is Black's turn,
we mirror the board vertically and swap piece colors via `board.mirror()`, and
mirror moves vertically when converting between canonical and real-board UCI.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import chess
import numpy as np
import torch


# 0 = empty, 1..6 = own (White in canonical view), 7..12 = opponent (Black in canonical view)
PIECE_TO_ID: Dict[Tuple[int, bool], int] = {
    (chess.PAWN, chess.WHITE): 1,
    (chess.KNIGHT, chess.WHITE): 2,
    (chess.BISHOP, chess.WHITE): 3,
    (chess.ROOK, chess.WHITE): 4,
    (chess.QUEEN, chess.WHITE): 5,
    (chess.KING, chess.WHITE): 6,
    (chess.PAWN, chess.BLACK): 7,
    (chess.KNIGHT, chess.BLACK): 8,
    (chess.BISHOP, chess.BLACK): 9,
    (chess.ROOK, chess.BLACK): 10,
    (chess.QUEEN, chess.BLACK): 11,
    (chess.KING, chess.BLACK): 12,
}

NUM_PIECE_TOKENS = 13
NUM_SQUARES = 64
META_DIM = 14  # 4 castling bits + 9 ep-file one-hot (none + a..h) + 1 normalized halfmove clock


def _build_canonical_move_vocab() -> Tuple[List[str], Dict[str, int]]:
    """Build deterministic list of all geometrically valid UCI moves in canonical (White-to-move) view."""
    moves: List[str] = []

    queen_dirs = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]
    knight_dirs = [
        (2, 1), (2, -1), (-2, 1), (-2, -1),
        (1, 2), (1, -2), (-1, 2), (-1, -2),
    ]
    promo_pieces = ["q", "r", "b", "n"]

    for sq in range(64):
        f = chess.square_file(sq)
        r = chess.square_rank(sq)
        from_name = chess.square_name(sq)

        # Queen-like sliding moves (includes rook, bishop, king, castling, pawn pushes/captures)
        for df, dr in queen_dirs:
            for dist in range(1, 8):
                nf, nr = f + df * dist, r + dr * dist
                if 0 <= nf < 8 and 0 <= nr < 8:
                    to_name = chess.square_name(chess.square(nf, nr))
                    moves.append(from_name + to_name)
                else:
                    break

        # Knight moves
        for df, dr in knight_dirs:
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                to_name = chess.square_name(chess.square(nf, nr))
                moves.append(from_name + to_name)

        # Promotions (only rank 7 -> rank 8 in canonical White-to-move perspective)
        if r == 6:
            for df in (-1, 0, 1):
                nf = f + df
                if 0 <= nf < 8:
                    to_name = chess.square_name(chess.square(nf, 7))
                    for p in promo_pieces:
                        moves.append(from_name + to_name + p)

    # Sort for 100% deterministic indexing across Python runs
    moves = sorted(set(moves))
    move_to_idx = {m: i for i, m in enumerate(moves)}
    return moves, move_to_idx


IDX_TO_MOVE, MOVE_TO_IDX = _build_canonical_move_vocab()
MOVE_VOCAB_SIZE = len(IDX_TO_MOVE)

_PROMO_TO_ID = {"q": 1, "r": 2, "b": 3, "n": 4}
MOVE_FROM_SQ = np.array([chess.parse_square(m[:2]) for m in IDX_TO_MOVE], dtype=np.int64)
MOVE_TO_SQ = np.array([chess.parse_square(m[2:4]) for m in IDX_TO_MOVE], dtype=np.int64)
MOVE_PROMO_ID = np.array([_PROMO_TO_ID[m[4]] if len(m) == 5 else 0 for m in IDX_TO_MOVE], dtype=np.int64)


def canonicalize_board(board: chess.Board) -> chess.Board:
    """Return board from side-to-move's perspective (always White to move)."""
    return board if board.turn == chess.WHITE else board.mirror()


def move_to_canonical(move: chess.Move, turn: bool) -> chess.Move:
    """Convert a real-board move into canonical (White-to-move) coordinates."""
    if turn == chess.WHITE:
        return move
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def move_from_canonical(move: chess.Move, turn: bool) -> chess.Move:
    """Convert a canonical (White-to-move) move back to real-board coordinates."""
    return move_to_canonical(move, turn)  # vertical mirror is its own inverse


def move_to_index(move: chess.Move, turn: bool) -> int:
    """Map a real-board chess.Move to its canonical vocabulary index."""
    canon = move_to_canonical(move, turn)
    return MOVE_TO_IDX[canon.uci()]


def index_to_move(idx: int, turn: bool) -> chess.Move:
    """Map a canonical vocabulary index back to a real-board chess.Move."""
    canon = chess.Move.from_uci(IDX_TO_MOVE[idx])
    return move_from_canonical(canon, turn)


def encode_board(board: chess.Board) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encode a chess.Board into canonical (square_tokens, meta_features).

    Returns:
        square_tokens: int64 array of shape (64,) with values in [0, 12]
        meta_features: float32 array of shape (14,)
    """
    cboard = canonicalize_board(board)

    squares = np.zeros(NUM_SQUARES, dtype=np.int64)
    for sq, piece in cboard.piece_map().items():
        squares[sq] = PIECE_TO_ID[(piece.piece_type, piece.color)]

    meta = np.zeros(META_DIM, dtype=np.float32)
    meta[0] = float(cboard.has_kingside_castling_rights(chess.WHITE))
    meta[1] = float(cboard.has_queenside_castling_rights(chess.WHITE))
    meta[2] = float(cboard.has_kingside_castling_rights(chess.BLACK))
    meta[3] = float(cboard.has_queenside_castling_rights(chess.BLACK))

    if cboard.ep_square is None:
        meta[4] = 1.0
    else:
        meta[5 + chess.square_file(cboard.ep_square)] = 1.0

    meta[13] = min(cboard.halfmove_clock, 100) / 100.0
    return squares, meta


def encode_legal_mask(board: chess.Board) -> np.ndarray:
    """Return boolean legal-move mask of shape (MOVE_VOCAB_SIZE,) in canonical view."""
    mask = np.zeros(MOVE_VOCAB_SIZE, dtype=np.bool_)
    turn = board.turn
    for move in board.legal_moves:
        mask[move_to_index(move, turn)] = True
    return mask


def encode_board_tensors(
    board: chess.Board,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convenience helper returning batched (1, ...) tensors on `device`."""
    sq, meta = encode_board(board)
    mask = encode_legal_mask(board)
    return (
        torch.from_numpy(sq).unsqueeze(0).to(device),
        torch.from_numpy(meta).unsqueeze(0).to(device),
        torch.from_numpy(mask).unsqueeze(0).to(device),
    )
