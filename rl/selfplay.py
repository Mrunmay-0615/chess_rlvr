"""
Full-game batched Self-Play rollout collector, Opponent League, and fast Anchor Evaluator
for Chess RLVR (GRPO / PPO / DAPO).

Key optimizations for fast GPU rollouts:
  - Inference-only (`torch.inference_mode()`) + AMP (`bf16` on Ampere+, `fp16` on T4)
  - All active games step in lockstep via batched GPU forward passes (grouped by opponent)
  - Only the learner's moves are stored in `RolloutBatch` (gradient flows only through learner)
  - Rollout length is capped (`max_plies`) so drawn/shuffling games never stall a batch
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

from data.encoding import encode_board, encode_legal_mask, index_to_move
from data.rl_positions import material_balance
from models.chess_transformer import ChessTransformer
from rl.rollout import RolloutBatch


def load_start_fens(path: str | Path) -> List[str]:
    """Load balanced starting FENs from a JSONL file built by `data/rl_positions.py`."""
    fens: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            fen = row["fen"] if isinstance(row, dict) else str(row)
            fens.append(fen)
    return fens


def load_tactical_fens(path: str | Path) -> List[Tuple[str, int]]:
    """Load (fen, rating) tuples from a JSONL file built by `data/tactical_rl_fens.py`."""
    items: List[Tuple[str, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                items.append((str(row["fen"]), int(row.get("rating", 1500))))
            else:
                items.append((str(row), 1500))
    return items


def resolve_tactical_max_rating(
    step: int,
    stages: Optional[Sequence[Sequence[int]]] = None,
) -> Optional[int]:
    """Return the active puzzle rating ceiling for `step` from sorted `[start_step, max_rating]` stages."""
    if not stages:
        return None
    max_rating: Optional[int] = None
    for start_step, cap in sorted(stages, key=lambda pair: int(pair[0])):
        if step >= int(start_step):
            max_rating = int(cap)
    return max_rating


def sample_start_positions(
    rng: random.Random,
    fen_book: Sequence[str],
    n_positions: int,
    move1_frac: float = 0.30,
    tactical_pool: Optional[Sequence[Tuple[str, int]]] = None,
    tactical_frac: float = 0.0,
    tactical_max_rating: Optional[int] = None,
) -> List[Tuple[str, bool]]:
    """
    Sample `n_positions` tuples of (fen, learner_is_white).

    - `move1_frac` of positions start from chess.STARTING_FEN, alternating White/Black.
    - When `tactical_pool` is provided with `tactical_frac > 0`, `tactical_frac` of positions
      are sampled from tactical puzzle FENs (filtered by `tactical_max_rating` if set), with
      the learner playing the side to move (the side with the winning tactic).
    - The rest are sampled from `fen_book` (balanced middlegames), learner as side to move.
    """
    positions: List[Tuple[str, bool]] = []
    has_any_book = bool(fen_book) or (bool(tactical_pool) and tactical_frac > 0.0)
    n_move1 = int(round(n_positions * move1_frac)) if has_any_book else n_positions
    for i in range(n_move1):
        positions.append((chess.STARTING_FEN, (i % 2 == 0)))

    n_tactical = 0
    if tactical_pool and tactical_frac > 0.0:
        n_tactical = min(n_positions - len(positions), int(round(n_positions * tactical_frac)))
        if n_tactical > 0:
            if tactical_max_rating is not None:
                eligible = [fen for fen, rating in tactical_pool if rating <= tactical_max_rating]
                if not eligible:
                    eligible = [fen for fen, _ in tactical_pool]
            else:
                eligible = [fen for fen, _ in tactical_pool]
            chosen_tac = (
                rng.sample(eligible, n_tactical)
                if len(eligible) >= n_tactical
                else [rng.choice(eligible) for _ in range(n_tactical)]
            )
            for fen in chosen_tac:
                parts = fen.split()
                learner_is_white = (len(parts) < 2 or parts[1] == "w")
                positions.append((fen, learner_is_white))

    n_book = n_positions - len(positions)
    if n_book > 0 and fen_book:
        chosen = rng.sample(fen_book, n_book) if len(fen_book) >= n_book else [rng.choice(fen_book) for _ in range(n_book)]
        for fen in chosen:
            # Side to move in FEN is the 2nd space-separated field ('w' or 'b')
            parts = fen.split()
            learner_is_white = (len(parts) < 2 or parts[1] == "w")
            positions.append((fen, learner_is_white))

    rng.shuffle(positions)
    return positions


class OpponentLeague:
    """
    Frozen opponent pool to prevent cyclic forgetting in self-play RL.

    Always retains the frozen SFT anchor plus up to `max_snapshots` historical
    learner snapshots. Sampling mixture defaults to:
      50% latest snapshot | 30% older snapshot | 20% frozen SFT anchor
    """

    def __init__(
        self,
        anchor_model: ChessTransformer,
        max_snapshots: int = 5,
        latest_prob: float = 0.50,
        older_prob: float = 0.30,
        anchor_prob: float = 0.20,
    ) -> None:
        self.anchor = anchor_model
        self.anchor.eval()
        for p in self.anchor.parameters():
            p.requires_grad_(False)

        self.max_snapshots = max(1, max_snapshots)
        self.latest_prob = latest_prob
        self.older_prob = older_prob
        self.anchor_prob = anchor_prob
        self.snapshots: List[ChessTransformer] = []

    def add_snapshot(self, model: ChessTransformer, device: torch.device) -> None:
        """Deep-copy current learner weights into a frozen eval snapshot."""
        snap = copy.deepcopy(model).to(device)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

    def sample_opponent(self, rng: random.Random) -> Tuple[int, ChessTransformer]:
        """Return (opponent_id, frozen_model). ID 0 is always the SFT anchor."""
        if not self.snapshots:
            return 0, self.anchor

        r = rng.random()
        if r < self.anchor_prob:
            return 0, self.anchor
        if r < self.anchor_prob + self.latest_prob or len(self.snapshots) == 1:
            idx = len(self.snapshots) - 1
            return idx + 1, self.snapshots[idx]
        # Older snapshot
        idx = rng.randrange(0, len(self.snapshots) - 1)
        return idx + 1, self.snapshots[idx]


def _is_fide_game_over(board: chess.Board) -> bool:
    """
    Fast, exact FIDE game-over check:
      - Checkmate, stalemate, insufficient material, 75-move, 5-fold (automatic)
      - Actual 50-move rule (`is_fifty_moves()`, halfmove_clock >= 100)
      - Actual 3-fold repetition (`is_repetition(3)`, non-consecutive)
    Unlike `claim_draw=True`, this does NOT prematurely end the game when a player
    merely has a legal move that *would* repeat while intending to play a winning move.
    """
    if board.is_game_over(claim_draw=False):
        return True
    if board.halfmove_clock >= 100 and board.is_fifty_moves():
        return True
    if board.halfmove_clock >= 8 and board.is_repetition(3):
        return True
    return False


def _score_terminal_or_truncated(
    board: chess.Board,
    learner_is_white: bool,
    truncation_material_scale: float = 0.0,
) -> Tuple[float, bool, str]:
    """
    Score a finished or max-ply-truncated game from the learner's perspective.
    Returns (reward, learner_won, outcome_tag in {'win', 'draw', 'loss', 'trunc'}).
    """
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0, False, "draw"
        if outcome.winner == learner_is_white:
            return 1.0, True, "win"
        return -1.0, False, "loss"

    if (board.halfmove_clock >= 100 and board.is_fifty_moves()) or (
        board.halfmove_clock >= 8 and board.is_repetition(3)
    ):
        return 0.0, False, "draw"

    # Truncated at max_plies
    if truncation_material_scale > 0.0:
        mat = material_balance(board)
        signed_mat = mat if learner_is_white else -mat
        shaped = truncation_material_scale * math.tanh(signed_mat / 6.0)
        return float(shaped), False, "trunc"
    return 0.0, False, "trunc"


def _batched_sample_moves(
    model: ChessTransformer,
    boards: List[chess.Board],
    indices: List[int],
    device: torch.device,
    temperature: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
    return_tensors: bool = False,
    top_k: int = 0,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[List[np.ndarray]],
    Optional[List[np.ndarray]],
    Optional[List[np.ndarray]],
]:
    """
    Encode `boards[i]` for `i in indices`, run one batched inference forward pass,
    and sample legal move indices + log-probs + state values (in float32).
    """
    sq_list: List[np.ndarray] = []
    meta_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []

    for idx in indices:
        sq, meta = encode_board(boards[idx])
        mask = encode_legal_mask(boards[idx])
        sq_list.append(sq)
        meta_list.append(meta)
        mask_list.append(mask)

    nb = device.type == "cuda"
    sq_t = torch.from_numpy(np.stack(sq_list)).long().to(device, non_blocking=nb)
    meta_t = torch.from_numpy(np.stack(meta_list)).float().to(device, non_blocking=nb)
    mask_t = torch.from_numpy(np.stack(mask_list)).bool().to(device, non_blocking=nb)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        logits, values = model(sq_t, meta_t, mask_t)

    logits_f = logits.float()
    log_probs_policy = F.log_softmax(logits_f, dim=-1)

    if temperature <= 0.0:
        chosen = logits_f.argmax(dim=-1)
    else:
        logits_cpu = logits_f.cpu()
        mask_cpu = torch.from_numpy(np.stack(mask_list)).bool()
        if temperature != 1.0:
            sampling_logits = torch.where(mask_cpu, logits_cpu / temperature, torch.full_like(logits_cpu, -1e9))
        else:
            sampling_logits = torch.where(mask_cpu, logits_cpu, torch.full_like(logits_cpu, -1e9))
        if top_k > 0:
            k = min(top_k, sampling_logits.size(-1))
            topk_vals, _ = torch.topk(sampling_logits, k=k, dim=-1)
            kth_val = topk_vals[:, -1:].clamp_min(-1e8)
            sampling_logits = torch.where(
                mask_cpu & (sampling_logits >= kth_val),
                sampling_logits,
                torch.full_like(sampling_logits, -1e9),
            )
        probs_cpu = F.softmax(sampling_logits, dim=-1).clamp_min(0.0)
        chosen = torch.multinomial(probs_cpu, num_samples=1).squeeze(-1).to(device)

    # Store un-tempered policy log_prob for exact importance ratio
    chosen_logp = log_probs_policy.gather(1, chosen.unsqueeze(-1)).squeeze(-1)

    chosen_np = chosen.cpu().numpy()
    logp_np = chosen_logp.cpu().numpy()
    if values is not None:
        vals_np = values.float().cpu().numpy()
    else:
        vals_np = np.zeros(len(indices), dtype=np.float32)

    if return_tensors:
        return chosen_np, logp_np, vals_np, sq_list, meta_list, mask_list
    return chosen_np, logp_np, vals_np, None, None, None


@dataclass
class SelfPlayStats:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    truncated: int = 0
    total_plies: int = 0
    learner_moves: int = 0
    mean_sf_delta: float = 0.0
    blunder_rate: float = 0.0
    sf_eval_sec: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        n = max(1, self.wins + self.draws + self.losses + self.truncated)
        out = {
            "win_rate": self.wins / n,
            "draw_rate": (self.draws + self.truncated) / n,
            "loss_rate": self.losses / n,
            "trunc_rate": self.truncated / n,
            "score_pct": 100.0 * (self.wins + 0.5 * (self.draws + self.truncated)) / n,
            "avg_plies": self.total_plies / n,
            "avg_learner_moves": self.learner_moves / n,
        }
        if self.sf_eval_sec > 0.0 or self.mean_sf_delta != 0.0 or self.blunder_rate != 0.0:
            out["mean_sf_delta"] = self.mean_sf_delta
            out["blunder_rate"] = self.blunder_rate
            out["sf_eval_sec"] = self.sf_eval_sec
        return out


@torch.inference_mode()
def collect_selfplay_rollouts(
    learner: ChessTransformer,
    league: OpponentLeague,
    start_positions: Sequence[Tuple[str, bool]],
    group_size: int,
    device: torch.device,
    rng: random.Random,
    max_plies: int = 0,
    learner_temperature: float = 0.8,
    opponent_temperature: float = 0.5,
    opponent_top_k: int = 0,
    truncation_material_scale: float = 0.0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    group_id_offset: int = 0,
    episode_id_offset: int = 0,
    sf_critic: Optional[object] = None,
) -> Tuple[RolloutBatch, SelfPlayStats]:
    """
    Collect `len(start_positions) * group_size` full self-play games in batched GPU passes.

    All `group_size` rollouts in a group start from the exact same FEN, play the same color,
    and face the same sampled frozen opponent so GRPO's group-relative advantage compares
    apples-to-apples trajectories.
    """
    learner.eval()
    n_groups = len(start_positions)
    n_episodes = n_groups * group_size

    boards: List[chess.Board] = []
    learner_colors: List[bool] = []
    ep_groups: List[int] = []
    opp_ids: List[int] = []
    opp_models: Dict[int, ChessTransformer] = {}
    plies_played: List[int] = [0] * n_episodes
    active: List[bool] = [True] * n_episodes
    ep_returns: List[float] = [0.0] * n_episodes
    ep_won: List[bool] = [False] * n_episodes

    for g_idx, (fen, learner_is_white) in enumerate(start_positions):
        opp_id, opp_model = league.sample_opponent(rng)
        opp_models[opp_id] = opp_model
        base_board = chess.Board(fen)
        for _ in range(group_size):
            boards.append(base_board.copy(stack=True))
            learner_colors.append(learner_is_white)
            ep_groups.append(group_id_offset + g_idx)
            opp_ids.append(opp_id)

    step_sq: List[np.ndarray] = []
    step_meta: List[np.ndarray] = []
    step_mask: List[np.ndarray] = []
    step_actions: List[int] = []
    step_logp: List[float] = []
    step_vals: List[float] = []
    step_ep_ids: List[int] = []
    step_grp_ids: List[int] = []
    step_before_fens: List[str] = []
    step_after_fens: List[str] = []

    stats = SelfPlayStats()
    amp_enabled = use_amp and device.type == "cuda"

    while any(active):
        learner_indices: List[int] = []
        opp_buckets: Dict[int, List[int]] = {}

        for i in range(n_episodes):
            if not active[i]:
                continue
            if boards[i].turn == learner_colors[i]:
                learner_indices.append(i)
            else:
                oid = opp_ids[i]
                opp_buckets.setdefault(oid, []).append(i)

        # 1. Batched learner forward pass
        if learner_indices:
            chosen_np, logp_np, vals_np, sq_l, meta_l, mask_l = _batched_sample_moves(
                model=learner,
                boards=boards,
                indices=learner_indices,
                device=device,
                temperature=learner_temperature,
                use_amp=amp_enabled,
                amp_dtype=amp_dtype,
                return_tensors=True,
            )
            assert sq_l is not None and meta_l is not None and mask_l is not None
            for k, ep_idx in enumerate(learner_indices):
                act_idx = int(chosen_np[k])
                board = boards[ep_idx]
                move = index_to_move(act_idx, board.turn)
                if move not in board.legal_moves:
                    move = next(iter(board.legal_moves))

                step_sq.append(sq_l[k])
                step_meta.append(meta_l[k])
                step_mask.append(mask_l[k])
                step_actions.append(act_idx)
                step_logp.append(float(logp_np[k]))
                step_vals.append(float(vals_np[k]))
                step_ep_ids.append(episode_id_offset + ep_idx)
                step_grp_ids.append(ep_groups[ep_idx])
                stats.learner_moves += 1

                if sf_critic is not None:
                    step_before_fens.append(board.fen())
                board.push(move)
                if sf_critic is not None:
                    step_after_fens.append(board.fen())
                plies_played[ep_idx] += 1

        # 2. Batched opponent forward passes (one per distinct opponent snapshot active)
        for oid, o_indices in opp_buckets.items():
            chosen_np, _, _, _, _, _ = _batched_sample_moves(
                model=opp_models[oid],
                boards=boards,
                indices=o_indices,
                device=device,
                temperature=opponent_temperature,
                use_amp=amp_enabled,
                amp_dtype=amp_dtype,
                return_tensors=False,
                top_k=opponent_top_k,
            )
            for k, ep_idx in enumerate(o_indices):
                board = boards[ep_idx]
                move = index_to_move(int(chosen_np[k]), board.turn)
                if move not in board.legal_moves:
                    move = next(iter(board.legal_moves))
                board.push(move)
                plies_played[ep_idx] += 1

        # 3. Check termination (FIDE rules: checkmate, stalemate, insufficient material,
        #    3-fold repetition, 50-move rule) or optional max_plies cap if > 0
        for i in range(n_episodes):
            if not active[i]:
                continue
            board = boards[i]
            hit_cap = (max_plies > 0) and (plies_played[i] >= max_plies)
            if hit_cap or _is_fide_game_over(board):
                rew, won, tag = _score_terminal_or_truncated(
                    board, learner_colors[i], truncation_material_scale=truncation_material_scale
                )
                ep_returns[i] = rew
                ep_won[i] = won
                active[i] = False
                stats.total_plies += plies_played[i]
                if tag == "win":
                    stats.wins += 1
                elif tag == "loss":
                    stats.losses += 1
                elif tag == "draw":
                    stats.draws += 1
                else:
                    stats.truncated += 1

    n_steps = len(step_actions)
    # Assign terminal reward to the last learner move of each episode (used by PPO; GRPO uses episode_returns)
    step_rewards = np.zeros(n_steps, dtype=np.float32)
    step_dones = np.zeros(n_steps, dtype=bool)
    last_step_for_ep: Dict[int, int] = {}
    for s_idx, eid in enumerate(step_ep_ids):
        last_step_for_ep[eid] = s_idx
    for ep_idx in range(n_episodes):
        eid = episode_id_offset + ep_idx
        if eid in last_step_for_ep:
            s_idx = last_step_for_ep[eid]
            step_rewards[s_idx] = ep_returns[ep_idx]
            step_dones[s_idx] = True

    sf_values_t: Optional[torch.Tensor] = None
    sf_advantages_t: Optional[torch.Tensor] = None
    if sf_critic is not None and step_before_fens:
        import time as _time
        t_sf = _time.perf_counter()
        v_before, sf_delta = sf_critic.evaluate_transitions(step_before_fens, step_after_fens)
        stats.sf_eval_sec = _time.perf_counter() - t_sf
        stats.mean_sf_delta = float(np.mean(sf_delta))
        stats.blunder_rate = float(np.mean(sf_delta < -0.25))
        sf_values_t = torch.from_numpy(v_before)
        sf_advantages_t = torch.from_numpy(sf_delta)

    batch = RolloutBatch(
        square_tokens=torch.from_numpy(np.stack(step_sq)).long(),
        meta_features=torch.from_numpy(np.stack(step_meta)).float(),
        legal_mask=torch.from_numpy(np.stack(step_mask)).bool(),
        actions=torch.tensor(step_actions, dtype=torch.long),
        old_log_probs=torch.tensor(step_logp, dtype=torch.float32),
        old_values=torch.tensor(step_vals, dtype=torch.float32),
        rewards=torch.from_numpy(step_rewards),
        dones=torch.from_numpy(step_dones),
        episode_ids=torch.tensor(step_ep_ids, dtype=torch.long),
        group_ids=torch.tensor(step_grp_ids, dtype=torch.long),
        episode_returns=torch.tensor(ep_returns, dtype=torch.float32),
        episode_solved=torch.tensor(ep_won, dtype=torch.bool),
        episode_groups=torch.tensor(ep_groups, dtype=torch.long),
        num_groups=n_groups,
        group_size=group_size,
        sf_advantages=sf_advantages_t,
        sf_values=sf_values_t,
    )
    return batch, stats


@torch.inference_mode()
def evaluate_vs_anchor(
    learner: ChessTransformer,
    anchor: ChessTransformer,
    eval_fens: Sequence[str],
    device: torch.device,
    temperature: float = 0.2,
    max_plies: int = 0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> Dict[str, float]:
    """
    Fast batched head-to-head match: plays every FEN twice (learner as White and as Black)
    against the frozen SFT anchor. Returns win/draw/loss rates, score_pct, and Elo delta.
    """
    learner.eval()
    anchor.eval()
    amp_enabled = use_amp and device.type == "cuda"

    boards: List[chess.Board] = []
    learner_colors: List[bool] = []
    for fen in eval_fens:
        b = chess.Board(fen)
        boards.append(b.copy(stack=True))
        learner_colors.append(True)
        boards.append(b.copy(stack=True))
        learner_colors.append(False)

    n_games = len(boards)
    active = [True] * n_games
    plies = [0] * n_games
    wins = draws = losses = truncs = 0

    while any(active):
        l_idx = [i for i in range(n_games) if active[i] and boards[i].turn == learner_colors[i]]
        a_idx = [i for i in range(n_games) if active[i] and boards[i].turn != learner_colors[i]]

        if l_idx:
            chosen, _, _, _, _, _ = _batched_sample_moves(
                learner, boards, l_idx, device, temperature, amp_enabled, amp_dtype, return_tensors=False
            )
            for k, i in enumerate(l_idx):
                mv = index_to_move(int(chosen[k]), boards[i].turn)
                if mv not in boards[i].legal_moves:
                    mv = next(iter(boards[i].legal_moves))
                boards[i].push(mv)
                plies[i] += 1

        if a_idx:
            chosen, _, _, _, _, _ = _batched_sample_moves(
                anchor, boards, a_idx, device, temperature, amp_enabled, amp_dtype, return_tensors=False
            )
            for k, i in enumerate(a_idx):
                mv = index_to_move(int(chosen[k]), boards[i].turn)
                if mv not in boards[i].legal_moves:
                    mv = next(iter(boards[i].legal_moves))
                boards[i].push(mv)
                plies[i] += 1

        for i in range(n_games):
            if not active[i]:
                continue
            hit_cap = (max_plies > 0) and (plies[i] >= max_plies)
            if hit_cap or _is_fide_game_over(boards[i]):
                _, _, tag = _score_terminal_or_truncated(boards[i], learner_colors[i], 0.0)
                active[i] = False
                if tag == "win":
                    wins += 1
                elif tag == "loss":
                    losses += 1
                elif tag == "draw":
                    draws += 1
                else:
                    truncs += 1

    score = (wins + 0.5 * (draws + truncs)) / max(1, n_games)
    clamped = min(max(score, 0.01), 0.99)
    elo_delta = -400.0 * math.log10(1.0 / clamped - 1.0)
    return {
        "eval_games": float(n_games),
        "eval_win_rate": wins / max(1, n_games),
        "eval_draw_rate": (draws + truncs) / max(1, n_games),
        "eval_loss_rate": losses / max(1, n_games),
        "eval_trunc_rate": truncs / max(1, n_games),
        "eval_score_pct": 100.0 * score,
        "eval_elo_delta": elo_delta,
    }
