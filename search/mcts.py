"""
Batched PUCT Monte Carlo Tree Search (AlphaZero / Leela-style) for ChessTransformer.

Uses:
  - Policy head priors P(s, a) to focus search on top candidate moves
  - Value head V(s) in [-1, +1] to evaluate leaf positions (falls back to 0.0 if critic-free)
  - Virtual-loss batched leaf evaluation (default batch_size=8) for fast CPU/GPU search
  - Exact FIDE termination rules (checkmate, stalemate, insufficient material, 3-fold, 50-move)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

from data.encoding import encode_board, encode_legal_mask, index_to_move
from models.chess_transformer import ChessTransformer
from rl.selfplay import _is_fide_game_over


class _MCTSNode:
    __slots__ = ("prior", "visit_count", "value_sum", "virtual_loss", "children", "expanded", "terminal_value")

    def __init__(self, prior: float = 0.0) -> None:
        self.prior: float = prior
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.virtual_loss: int = 0
        self.children: Dict[chess.Move, _MCTSNode] = {}
        self.expanded: bool = False
        self.terminal_value: Optional[float] = None  # from side-to-move's perspective

    @property
    def q_value(self) -> float:
        denom = self.visit_count + self.virtual_loss
        if denom == 0:
            return 0.0
        # Add virtual_loss in child's own perspective so `-child.q_value` (parent's view)
        # is penalized while a batch simulation is in flight, spreading batch exploration.
        return (self.value_sum + self.virtual_loss) / denom


def _terminal_value_stm(board: chess.Board) -> Optional[float]:
    """Return exact FIDE terminal value from side-to-move's perspective, or None if non-terminal."""
    if not _is_fide_game_over(board):
        return None
    outcome = board.outcome(claim_draw=False)
    if outcome is not None and outcome.winner is not None:
        return 1.0 if outcome.winner == board.turn else -1.0
    return 0.0


class MCTSEngine:
    """Batched PUCT MCTS engine wrapping a Policy + Value ChessTransformer."""

    def __init__(
        self,
        model: ChessTransformer,
        device: torch.device = torch.device("cpu"),
        c_puct: float = 1.5,
        batch_size: int = 8,
        value_model: Optional[ChessTransformer] = None,
    ) -> None:
        self.model = model
        self.value_model = value_model
        self.device = device
        self.c_puct = c_puct
        self.batch_size = max(1, batch_size)

    @torch.inference_mode()
    def _eval_batch(self, boards: List[chess.Board]) -> Tuple[List[Dict[chess.Move, float]], List[float]]:
        """Run one batched neural-net evaluation returning (move_priors_list, values_list)."""
        self.model.eval()
        if self.value_model is not None:
            self.value_model.eval()
        sq_list: List[np.ndarray] = []
        meta_list: List[np.ndarray] = []
        mask_list: List[np.ndarray] = []

        for b in boards:
            sq, meta = encode_board(b)
            mask = encode_legal_mask(b)
            sq_list.append(sq)
            meta_list.append(meta)
            mask_list.append(mask)

        sq_t = torch.from_numpy(np.stack(sq_list)).long().to(self.device)
        meta_t = torch.from_numpy(np.stack(meta_list)).float().to(self.device)
        mask_t = torch.from_numpy(np.stack(mask_list)).bool().to(self.device)

        logits, values = self.model(sq_t, meta_t, mask_t)
        if self.value_model is not None:
            _, values = self.value_model(sq_t, meta_t, mask_t)
        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
        if values is not None:
            vals = values.float().cpu().numpy().tolist()
        else:
            vals = [0.0] * len(boards)

        priors_out: List[Dict[chess.Move, float]] = []
        for i, b in enumerate(boards):
            p_row = probs[i]
            legal_priors: Dict[chess.Move, float] = {}
            total_p = 0.0
            # Gather probability for every legal move
            legal_indices = np.flatnonzero(mask_list[i])
            for idx in legal_indices:
                mv = index_to_move(int(idx), b.turn)
                if mv in b.legal_moves:
                    p = float(p_row[idx])
                    legal_priors[mv] = p
                    total_p += p
            if total_p > 0.0:
                inv = 1.0 / total_p
                for mv in legal_priors:
                    legal_priors[mv] *= inv
            else:
                legal_list = list(b.legal_moves)
                u = 1.0 / max(1, len(legal_list))
                legal_priors = {mv: u for mv in legal_list}
            priors_out.append(legal_priors)

        return priors_out, vals

    def _select_child(self, node: _MCTSNode) -> Tuple[chess.Move, _MCTSNode]:
        sqrt_n = math.sqrt(max(1, node.visit_count + node.virtual_loss))
        best_score = -1e9
        best_move = None
        best_child = None
        c = self.c_puct

        for mv, child in node.children.items():
            # Child's q_value is from child's side-to-move, so negate for parent!
            q = -child.q_value
            u = c * child.prior * sqrt_n / (1 + child.visit_count + child.virtual_loss)
            score = q + u
            if score > best_score:
                best_score = score
                best_move = mv
                best_child = child

        assert best_move is not None and best_child is not None
        return best_move, best_child

    def _expand_node(self, node: _MCTSNode, priors: Dict[chess.Move, float]) -> None:
        if node.expanded:
            return
        for mv, p in priors.items():
            node.children[mv] = _MCTSNode(prior=p)
        node.expanded = True

    def _backup(self, path: List[_MCTSNode], leaf_value: float, undo_virtual_loss: bool = True) -> None:
        v = leaf_value
        for node in reversed(path):
            if undo_virtual_loss and node.virtual_loss > 0:
                node.virtual_loss -= 1
            node.visit_count += 1
            node.value_sum += v
            v = -v

    def search(
        self,
        board: chess.Board,
        num_sims: int = 100,
        temperature: float = 0.0,
        top_k: int = 5,
    ) -> Dict[str, object]:
        """
        Run `num_sims` PUCT MCTS simulations from `board`.
        Returns dict compatible with `ChessTransformer.predict_move(...)`:
          move, top_moves, entropy, value, sims
        """
        root = _MCTSNode(prior=1.0)
        root_term = _terminal_value_stm(board)
        if root_term is not None:
            raise ValueError("Cannot run MCTS on an already-terminal board.")

        # Expand root with a single forward pass
        priors_list, vals_list = self._eval_batch([board])
        self._expand_node(root, priors_list[0])
        root.visit_count = 1
        root.value_sum = vals_list[0]

        # Fast path: only 1 legal move
        if len(root.children) == 1:
            only_mv = next(iter(root.children))
            return {
                "move": only_mv,
                "top_moves": [{"uci": only_mv.uci(), "prob": 1.0}],
                "entropy": 0.0,
                "value": float(vals_list[0]),
                "sims": 1,
            }

        sims_done = 1
        while sims_done < num_sims:
            batch_target = min(self.batch_size, num_sims - sims_done)
            pending_paths: List[List[_MCTSNode]] = []
            pending_boards: List[chess.Board] = []

            for _ in range(batch_target):
                sim_board = board.copy(stack=True)
                node = root
                path: List[_MCTSNode] = [node]
                node.virtual_loss += 1

                while node.expanded and node.children:
                    mv, child = self._select_child(node)
                    sim_board.push(mv)
                    node = child
                    node.virtual_loss += 1
                    path.append(node)

                if node.terminal_value is not None:
                    self._backup(path, node.terminal_value, undo_virtual_loss=True)
                    sims_done += 1
                else:
                    tv = _terminal_value_stm(sim_board)
                    if tv is not None:
                        node.terminal_value = tv
                        self._backup(path, tv, undo_virtual_loss=True)
                        sims_done += 1
                    else:
                        pending_paths.append(path)
                        pending_boards.append(sim_board)

            if pending_boards:
                p_list, v_list = self._eval_batch(pending_boards)
                for path, priors, val in zip(pending_paths, p_list, v_list):
                    leaf = path[-1]
                    self._expand_node(leaf, priors)
                    self._backup(path, val, undo_virtual_loss=True)
                    sims_done += 1

        # Build visit-count distribution at root
        moves = list(root.children.keys())
        visits = np.array([root.children[m].visit_count for m in moves], dtype=np.float64)
        total_v = visits.sum()
        if total_v <= 0:
            probs = np.array([root.children[m].prior for m in moves], dtype=np.float64)
            probs /= max(1e-12, probs.sum())
        else:
            probs = visits / total_v

        if temperature <= 1e-4:
            best_idx = int(np.argmax(visits))
        else:
            scaled = np.power(np.maximum(visits, 1e-12), 1.0 / temperature)
            scaled /= scaled.sum()
            best_idx = int(np.random.choice(len(moves), p=scaled))

        chosen_move = moves[best_idx]
        order = np.argsort(-probs)[:top_k]
        top_moves = [{"uci": moves[i].uci(), "prob": float(probs[i])} for i in order]
        entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
        chosen_child = root.children[chosen_move]
        root_val = (
            float(-chosen_child.q_value)
            if chosen_child.visit_count > 0
            else float(root.value_sum / max(1, root.visit_count))
        )

        return {
            "move": chosen_move,
            "top_moves": top_moves,
            "entropy": entropy,
            "value": root_val,
            "sims": sims_done,
        }
