"""
Cross-Game Batched AlphaZero Self-Play Engine, Replay Buffer, and Trainer.

Key design for high GPU utilization on a single T4:
  - Runs `games_per_iter` (e.g., 64) full games in parallel lockstep.
  - Every MCTS simulation step evaluates 1 leaf per active game in a SINGLE batched
    GPU forward pass (`torch.inference_mode()` + FP16/BF16 AMP).
  - Exact FIDE termination (`_is_fide_game_over`: checkmate, stalemate, insufficient
    material, actual 3-fold repetition, actual 50-move rule).
  - Trains Policy Head via cross-entropy to MCTS root visit distribution `pi_MCTS`,
    Value Head via Smooth-L1 to real FIDE game outcome `z in {-1, 0, +1}`, plus
    optional gentle KL anchor to the frozen SFT v3 prior.
  - Model master weights & AdamW optimizer states stay strictly in FP32.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.encoding import MOVE_VOCAB_SIZE, encode_board, encode_legal_mask, index_to_move, move_to_index
from models.chess_transformer import ChessTransformer
from rl.grpo import resolve_amp_dtype
from rl.selfplay import _is_fide_game_over
from scripts.train_sft import unpack_legal_mask_tensor
from search.mcts import _MCTSNode, _terminal_value_stm

PACKED_MASK_BYTES = (MOVE_VOCAB_SIZE + 7) // 8


@torch.inference_mode()
def _batched_nn_eval(
    model: ChessTransformer,
    boards: List[chess.Board],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[List[Dict[chess.Move, float]], List[float]]:
    """Run one batched GPU forward pass returning (legal_move_priors_list, values_list)."""
    sq_list: List[np.ndarray] = []
    meta_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    legal_pairs_list: List[List[Tuple[chess.Move, int]]] = []

    for b in boards:
        sq, meta = encode_board(b)
        mask = np.zeros(MOVE_VOCAB_SIZE, dtype=np.bool_)
        pairs: List[Tuple[chess.Move, int]] = []
        turn = b.turn
        # Single pass over b.legal_moves (avoids 35x redundant legal move generation!)
        for mv in b.legal_moves:
            try:
                idx = move_to_index(mv, turn)
                mask[idx] = True
                pairs.append((mv, idx))
            except KeyError:
                continue
        sq_list.append(sq)
        meta_list.append(meta)
        mask_list.append(mask)
        legal_pairs_list.append(pairs)

    nb = device.type == "cuda"
    sq_t = torch.from_numpy(np.stack(sq_list)).long().to(device, non_blocking=nb)
    meta_t = torch.from_numpy(np.stack(meta_list)).float().to(device, non_blocking=nb)
    mask_t = torch.from_numpy(np.stack(mask_list)).bool().to(device, non_blocking=nb)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits, values = model(sq_t, meta_t, mask_t)

    probs = F.softmax(logits.float(), dim=-1).cpu().numpy()
    vals = values.float().cpu().numpy().tolist() if values is not None else [0.0] * len(boards)

    priors_out: List[Dict[chess.Move, float]] = []
    for i, pairs in enumerate(legal_pairs_list):
        p_row = probs[i]
        legal_priors: Dict[chess.Move, float] = {}
        total_p = 0.0
        for mv, idx in pairs:
            p = float(p_row[idx])
            legal_priors[mv] = p
            total_p += p
        if total_p > 0.0:
            inv = 1.0 / total_p
            for mv in legal_priors:
                legal_priors[mv] *= inv
        elif pairs:
            u = 1.0 / len(pairs)
            legal_priors = {mv: u for mv, _ in pairs}
        priors_out.append(legal_priors)

    return priors_out, vals


def _select_child_puct(node: _MCTSNode, c_puct: float) -> Tuple[chess.Move, _MCTSNode]:
    sqrt_n = math.sqrt(max(1, node.visit_count))
    best_score = -1e9
    best_move = None
    best_child = None
    for mv, child in node.children.items():
        q = -(child.value_sum / child.visit_count) if child.visit_count > 0 else 0.0
        u = c_puct * child.prior * sqrt_n / (1 + child.visit_count)
        score = q + u
        if score > best_score:
            best_score = score
            best_move = mv
            best_child = child
    assert best_move is not None and best_child is not None
    return best_move, best_child


def _expand_root_with_noise(
    root: _MCTSNode,
    priors: Dict[chess.Move, float],
    np_rng: np.random.Generator,
    dirichlet_alpha: float,
    dirichlet_eps: float,
) -> None:
    moves = list(priors.keys())
    if dirichlet_eps > 0.0 and len(moves) > 1:
        noise = np_rng.dirichlet([dirichlet_alpha] * len(moves))
        for mv, n_val in zip(moves, noise):
            p = (1.0 - dirichlet_eps) * priors[mv] + dirichlet_eps * float(n_val)
            root.children[mv] = _MCTSNode(prior=p)
    else:
        for mv in moves:
            root.children[mv] = _MCTSNode(prior=priors[mv])
    root.expanded = True


@dataclass
class AlphaZeroGameStats:
    white_wins: int = 0
    draws: int = 0
    black_wins: int = 0
    total_plies: int = 0
    total_samples: int = 0

    def to_dict(self) -> Dict[str, float]:
        n = max(1, self.white_wins + self.draws + self.black_wins)
        return {
            "games": float(n),
            "white_win_rate": self.white_wins / n,
            "draw_rate": self.draws / n,
            "black_win_rate": self.black_wins / n,
            "avg_plies": self.total_plies / n,
            "samples": float(self.total_samples),
        }


@torch.inference_mode()
def collect_alphazero_games(
    model: ChessTransformer,
    start_fens: Sequence[str],
    device: torch.device,
    rng: random.Random,
    num_sims: int = 48,
    c_puct: float = 1.5,
    dirichlet_alpha: float = 0.3,
    dirichlet_eps: float = 0.25,
    temp_opening_plies: int = 12,
    temp_opening: float = 1.0,
    temp_play: float = 0.25,
    max_plies: int = 0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[Dict[str, np.ndarray], AlphaZeroGameStats]:
    """
    Play `len(start_fens)` full AlphaZero self-play games in lockstep batched MCTS.

    Returns:
      - samples dict with numpy arrays:
          squares (M, 64) uint8
          meta (M, 14) float32
          legal_packed (M, 235) uint8
          pi_targets (M, 1880) float16
          value_targets (M,) float32
      - AlphaZeroGameStats
    """
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    np_rng = np.random.default_rng(rng.randrange(1, 2**31 - 1))

    n_games = len(start_fens)
    boards: List[chess.Board] = [chess.Board(fen) for fen in start_fens]
    active: List[bool] = [True] * n_games
    plies: List[int] = [0] * n_games

    # Per-game trajectory buffers: list of (sq, meta, mask_packed, pi_f16, stm_is_white)
    game_trajs: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]]] = [[] for _ in range(n_games)]
    # Subtree reuse across plies (standard AlphaZero optimization)
    game_roots: List[Optional[_MCTSNode]] = [None] * n_games
    stats = AlphaZeroGameStats()
    ply_loop = 0

    while any(active):
        ply_loop += 1
        act_ids = [i for i in range(n_games) if active[i]]

        # 1. Batched root expansion only for games without an expanded reused subtree
        roots: List[_MCTSNode] = []
        need_expand_idx: List[int] = []
        need_expand_boards: List[chess.Board] = []
        for k, g_idx in enumerate(act_ids):
            r_node = game_roots[g_idx]
            if r_node is None or not r_node.expanded:
                r_node = _MCTSNode(prior=1.0)
                need_expand_idx.append(k)
                need_expand_boards.append(boards[g_idx])
            roots.append(r_node)

        if need_expand_boards:
            root_priors, root_vals = _batched_nn_eval(model, need_expand_boards, device, amp_enabled, amp_dtype)
            for idx_in_batch, k in enumerate(need_expand_idx):
                _expand_root_with_noise(roots[k], root_priors[idx_in_batch], np_rng, dirichlet_alpha, dirichlet_eps)
                roots[k].visit_count = 1
                roots[k].value_sum = root_vals[idx_in_batch]
        else:
            # Add fresh Dirichlet noise to reused roots
            for root in roots:
                if dirichlet_eps > 0.0 and len(root.children) > 1:
                    moves_r = list(root.children.keys())
                    noise = np_rng.dirichlet([dirichlet_alpha] * len(moves_r))
                    for mv, n_val in zip(moves_r, noise):
                        root.children[mv].prior = (1.0 - dirichlet_eps) * root.children[mv].prior + dirichlet_eps * float(n_val)

        # 2. Run (num_sims - 1) batched MCTS simulations across all active games
        for _ in range(max(0, num_sims - 1)):
            pending_paths: List[List[_MCTSNode]] = []
            pending_boards: List[chess.Board] = []

            for k, g_idx in enumerate(act_ids):
                root = roots[k]
                if len(root.children) <= 1:
                    continue
                # stack=False is ~10x faster than stack=True inside tree simulations
                sim_b = boards[g_idx].copy(stack=False)
                node = root
                path: List[_MCTSNode] = [node]

                while node.expanded and node.children:
                    mv, child = _select_child_puct(node, c_puct)
                    sim_b.push(mv)
                    node = child
                    path.append(node)

                if node.terminal_value is not None:
                    v = node.terminal_value
                    for nd in reversed(path):
                        nd.visit_count += 1
                        nd.value_sum += v
                        v = -v
                else:
                    # Fast terminal check inside tree (checkmate/stalemate/insuff-mat/75-move)
                    out_sim = sim_b.outcome(claim_draw=False)
                    if out_sim is not None:
                        tv = 0.0 if out_sim.winner is None else (1.0 if out_sim.winner == sim_b.turn else -1.0)
                        node.terminal_value = tv
                        v = tv
                        for nd in reversed(path):
                            nd.visit_count += 1
                            nd.value_sum += v
                            v = -v
                    else:
                        pending_paths.append(path)
                        pending_boards.append(sim_b)

            if pending_boards:
                p_list, v_list = _batched_nn_eval(model, pending_boards, device, amp_enabled, amp_dtype)
                for path, priors, val in zip(pending_paths, p_list, v_list):
                    leaf = path[-1]
                    if not leaf.expanded:
                        for mv, p in priors.items():
                            leaf.children[mv] = _MCTSNode(prior=p)
                        leaf.expanded = True
                    v = val
                    for nd in reversed(path):
                        nd.visit_count += 1
                        nd.value_sum += v
                        v = -v

        # 3. Record MCTS policy target pi_MCTS & play sampled move for each active game
        for k, g_idx in enumerate(act_ids):
            b = boards[g_idx]
            root = roots[k]
            moves = list(root.children.keys())
            visits = np.array([root.children[m].visit_count for m in moves], dtype=np.float64)
            v_sum = visits.sum()
            if v_sum > 0:
                probs = visits / v_sum
            else:
                probs = np.array([root.children[m].prior for m in moves], dtype=np.float64)
                probs /= max(1e-12, probs.sum())

            # Build canonical pi target vector (float16)
            pi_vec = np.zeros(MOVE_VOCAB_SIZE, dtype=np.float16)
            for mv, p in zip(moves, probs):
                try:
                    pi_vec[move_to_index(mv, b.turn)] = np.float16(p)
                except KeyError:
                    continue

            sq, meta = encode_board(b)
            mask_packed = np.packbits(encode_legal_mask(b))
            game_trajs[g_idx].append((sq, meta, mask_packed, pi_vec, b.turn == chess.WHITE))

            # Sample move with opening temperature vs sharp play temperature
            temp = temp_opening if plies[g_idx] < temp_opening_plies else temp_play
            if temp <= 1e-4 or len(moves) == 1:
                chosen_mv = moves[int(np.argmax(visits))]
            else:
                scaled = np.power(np.maximum(probs, 1e-12), 1.0 / temp)
                scaled /= scaled.sum()
                chosen_mv = moves[int(np_rng.choice(len(moves), p=scaled))]

            b.push(chosen_mv)
            plies[g_idx] += 1
            # Reuse subtree for next ply!
            game_roots[g_idx] = root.children.get(chosen_mv)

            hit_cap = (max_plies > 0) and (plies[g_idx] >= max_plies)
            if hit_cap or _is_fide_game_over(b):
                active[g_idx] = False
                game_roots[g_idx] = None
                stats.total_plies += plies[g_idx]

    # 4. Assign exact FIDE terminal outcomes z in {-1, 0, +1} to every transition
    all_sq: List[np.ndarray] = []
    all_meta: List[np.ndarray] = []
    all_mask: List[np.ndarray] = []
    all_pi: List[np.ndarray] = []
    all_val: List[float] = []

    for g_idx in range(n_games):
        b = boards[g_idx]
        outcome = b.outcome(claim_draw=False)
        if outcome is not None and outcome.winner is not None:
            white_z = 1.0 if outcome.winner == chess.WHITE else -1.0
            if white_z > 0:
                stats.white_wins += 1
            else:
                stats.black_wins += 1
        else:
            white_z = 0.0
            stats.draws += 1

        for sq, meta, mask_p, pi_v, stm_white in game_trajs[g_idx]:
            z_stm = white_z if stm_white else -white_z
            all_sq.append(sq)
            all_meta.append(meta)
            all_mask.append(mask_p)
            all_pi.append(pi_v)
            all_val.append(z_stm)

    stats.total_samples = len(all_val)
    samples = {
        "squares": np.stack(all_sq).astype(np.uint8),
        "meta": np.stack(all_meta).astype(np.float32),
        "legal_packed": np.stack(all_mask).astype(np.uint8),
        "pi_targets": np.stack(all_pi).astype(np.float16),
        "value_targets": np.array(all_val, dtype=np.float32),
    }
    return samples, stats


class AlphaZeroReplayBuffer:
    """Fixed-capacity ring buffer storing recent MCTS self-play transitions in CPU RAM."""

    def __init__(self, capacity: int = 100_000) -> None:
        self.capacity = capacity
        self.squares = np.zeros((capacity, 64), dtype=np.uint8)
        self.meta = np.zeros((capacity, 14), dtype=np.float32)
        self.legal_packed = np.zeros((capacity, PACKED_MASK_BYTES), dtype=np.uint8)
        self.pi_targets = np.zeros((capacity, MOVE_VOCAB_SIZE), dtype=np.float16)
        self.value_targets = np.zeros((capacity,), dtype=np.float32)
        self.size = 0
        self.cursor = 0

    def __len__(self) -> int:
        return self.size

    def add(self, samples: Dict[str, np.ndarray]) -> None:
        n = len(samples["value_targets"])
        if n == 0:
            return
        if n >= self.capacity:
            # Keep the most recent `capacity` entries
            sl = slice(n - self.capacity, n)
            self.squares[:] = samples["squares"][sl]
            self.meta[:] = samples["meta"][sl]
            self.legal_packed[:] = samples["legal_packed"][sl]
            self.pi_targets[:] = samples["pi_targets"][sl]
            self.value_targets[:] = samples["value_targets"][sl]
            self.size = self.capacity
            self.cursor = 0
            return

        end = self.cursor + n
        if end <= self.capacity:
            sl = slice(self.cursor, end)
            self.squares[sl] = samples["squares"]
            self.meta[sl] = samples["meta"]
            self.legal_packed[sl] = samples["legal_packed"]
            self.pi_targets[sl] = samples["pi_targets"]
            self.value_targets[sl] = samples["value_targets"]
        else:
            first = self.capacity - self.cursor
            second = n - first
            self.squares[self.cursor :] = samples["squares"][:first]
            self.meta[self.cursor :] = samples["meta"][:first]
            self.legal_packed[self.cursor :] = samples["legal_packed"][:first]
            self.pi_targets[self.cursor :] = samples["pi_targets"][:first]
            self.value_targets[self.cursor :] = samples["value_targets"][:first]

            self.squares[:second] = samples["squares"][first:]
            self.meta[:second] = samples["meta"][first:]
            self.legal_packed[:second] = samples["legal_packed"][first:]
            self.pi_targets[:second] = samples["pi_targets"][first:]
            self.value_targets[:second] = samples["value_targets"][first:]

        self.cursor = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample_batch(self, batch_size: int, np_rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        idx = np_rng.integers(0, self.size, size=min(batch_size, self.size))
        return {
            "squares": torch.from_numpy(self.squares[idx].astype(np.int64)),
            "meta": torch.from_numpy(self.meta[idx].copy()),
            "legal_packed": torch.from_numpy(self.legal_packed[idx].copy()),
            "pi_targets": torch.from_numpy(self.pi_targets[idx].astype(np.float32)),
            "value_targets": torch.from_numpy(self.value_targets[idx].copy()),
        }


@dataclass
class AlphaZeroConfig:
    lr: float = 5e-5
    weight_decay: float = 0.01
    value_loss_coef: float = 1.0
    kl_coef: float = 0.02
    minibatch_size: int = 512
    updates_per_iter: int = 40
    grad_clip: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "auto"


class AlphaZeroTrainer:
    """AlphaZero Policy (CE to pi_MCTS) + Value (SmoothL1 to z) + optional SFT KL trainer."""

    def __init__(
        self,
        model: ChessTransformer,
        ref_model: Optional[ChessTransformer],
        config: AlphaZeroConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        if self.ref_model is not None:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        self.cfg = config
        self.device = device
        self.bit_shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
        self.use_amp, self.amp_dtype = (
            resolve_amp_dtype(config.amp_dtype, device) if config.use_amp else (False, torch.float32)
        )
        self.scaler = torch.amp.GradScaler(
            device.type if device.type == "cuda" else "cpu",
            enabled=(self.use_amp and self.amp_dtype == torch.float16),
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )

    def train_steps(
        self,
        buffer: AlphaZeroReplayBuffer,
        np_rng: np.random.Generator,
        num_updates: Optional[int] = None,
    ) -> Dict[str, float]:
        self.model.train()
        n_upd = num_updates or self.cfg.updates_per_iter

        tot_p = 0.0
        tot_v = 0.0
        tot_kl = 0.0
        tot_ent = 0.0
        tot_v_mae = 0.0

        for _ in range(n_upd):
            mb = buffer.sample_batch(self.cfg.minibatch_size, np_rng)
            sq = mb["squares"].to(self.device, non_blocking=True)
            meta = mb["meta"].to(self.device, non_blocking=True)
            mask = unpack_legal_mask_tensor(mb["legal_packed"].to(self.device, non_blocking=True), self.bit_shifts)
            pi_tgt = mb["pi_targets"].to(self.device, non_blocking=True)
            v_tgt = mb["value_targets"].to(self.device, non_blocking=True)

            # Renormalize pi_tgt cleanly in FP32
            pi_tgt = (pi_tgt * mask.float())
            pi_tgt = pi_tgt / pi_tgt.sum(dim=-1, keepdim=True).clamp_min(1e-8)

            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                logits, values = self.model(sq, meta, mask)

            logits_f = logits.float()
            log_probs = F.log_softmax(logits_f, dim=-1)
            probs = log_probs.exp()
            safe_lp = torch.where(mask, log_probs, torch.zeros_like(log_probs))

            # Policy cross-entropy: -sum(pi_MCTS * log_prob)
            policy_loss = -(pi_tgt * safe_lp).sum(dim=-1).mean()
            entropy = -(probs * safe_lp).sum(dim=-1).mean()

            # Value loss to FIDE terminal outcome z
            if values is not None:
                v_pred = values.float()
                value_loss = F.smooth_l1_loss(v_pred, v_tgt)
                v_mae = (v_pred - v_tgt).abs().mean().item()
            else:
                value_loss = torch.tensor(0.0, device=self.device)
                v_mae = 0.0

            # Gentle KL anchor to frozen SFT v3 (prevents forgetting opening/endgame knowledge)
            kl_loss = torch.tensor(0.0, device=self.device)
            if self.ref_model is not None and self.cfg.kl_coef > 0.0:
                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        ref_logits, _ = self.ref_model(sq, meta, mask)
                    ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
                    safe_ref_lp = torch.where(mask, ref_lp, torch.zeros_like(ref_lp))
                kl_loss = (probs * (safe_lp - safe_ref_lp)).sum(dim=-1).mean()

            loss = policy_loss + self.cfg.value_loss_coef * value_loss + self.cfg.kl_coef * kl_loss

            self.optimizer.zero_grad(set_to_none=True)
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

            tot_p += policy_loss.item()
            tot_v += value_loss.item()
            tot_kl += kl_loss.item()
            tot_ent += entropy.item()
            tot_v_mae += v_mae

        denom = max(1, n_upd)
        return {
            "policy_loss": tot_p / denom,
            "value_loss": tot_v / denom,
            "v_mae": tot_v_mae / denom,
            "kl": tot_kl / denom,
            "entropy": tot_ent / denom,
        }
