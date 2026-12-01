"""
Batched multi-move puzzle rollout collector and ELO-bucketed puzzle evaluator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import chess
import numpy as np
import torch
import torch.nn.functional as F

from data.encoding import encode_board, encode_legal_mask, index_to_move
from data.puzzles import ChessPuzzle
from models.chess_transformer import ChessTransformer
from rl.rewards import PuzzleRewardVerifier


@dataclass
class RolloutBatch:
    """Flat step-level rollout tensors plus episode/group metadata for PPO, GRPO, and DAPO."""

    square_tokens: torch.Tensor   # (N_steps, 64) int64
    meta_features: torch.Tensor   # (N_steps, 14) float32
    legal_mask: torch.Tensor      # (N_steps, V) bool
    actions: torch.Tensor         # (N_steps,) int64
    old_log_probs: torch.Tensor   # (N_steps,) float32
    old_values: torch.Tensor      # (N_steps,) float32 (zeros if critic-free)
    rewards: torch.Tensor         # (N_steps,) float32
    dones: torch.Tensor           # (N_steps,) bool
    episode_ids: torch.Tensor     # (N_steps,) int64
    group_ids: torch.Tensor       # (N_steps,) int64

    episode_returns: torch.Tensor # (N_episodes,) float32
    episode_solved: torch.Tensor  # (N_episodes,) bool
    episode_groups: torch.Tensor  # (N_episodes,) int64
    num_groups: int
    group_size: int
    sf_advantages: Optional[torch.Tensor] = None  # (N_steps,) float32 dense Stockfish ΔV_SF
    sf_values: Optional[torch.Tensor] = None      # (N_steps,) float32 Stockfish V_SF(s_t)


@torch.no_grad()
def collect_puzzle_rollouts(
    model: ChessTransformer,
    puzzles: Sequence[ChessPuzzle],
    group_size: int,
    device: torch.device,
    temperature: float = 1.0,
    verifier: Optional[PuzzleRewardVerifier] = None,
    group_id_offset: int = 0,
    episode_id_offset: int = 0,
) -> RolloutBatch:
    """
    Collect `len(puzzles) * group_size` multi-move puzzle trajectories in batched GPU forward passes.
    Each puzzle forms one group of `group_size` rollouts starting from the exact same board state.
    """
    model.eval()
    verifier = verifier or PuzzleRewardVerifier(partial_credit=0.0)

    n_groups = len(puzzles)
    n_episodes = n_groups * group_size

    boards: List[chess.Board] = []
    puzzle_refs: List[ChessPuzzle] = []
    ep_groups: List[int] = []
    move_cursors: List[int] = []
    agent_step_counts: List[int] = []
    active: List[bool] = []
    ep_returns: List[float] = [0.0] * n_episodes
    ep_solved: List[bool] = [False] * n_episodes

    for g_idx, puzzle in enumerate(puzzles):
        base_board = chess.Board(puzzle.fen)
        for _ in range(group_size):
            boards.append(base_board.copy(stack=False))
            puzzle_refs.append(puzzle)
            ep_groups.append(group_id_offset + g_idx)
            move_cursors.append(0)
            agent_step_counts.append(0)
            active.append(True)

    step_sq: List[np.ndarray] = []
    step_meta: List[np.ndarray] = []
    step_mask: List[np.ndarray] = []
    step_actions: List[int] = []
    step_logp: List[float] = []
    step_vals: List[float] = []
    step_rewards: List[float] = []
    step_dones: List[bool] = []
    step_ep_ids: List[int] = []
    step_grp_ids: List[int] = []

    while any(active):
        active_indices = [i for i, is_act in enumerate(active) if is_act]
        sq_list = []
        meta_list = []
        mask_list = []
        for idx in active_indices:
            sq, meta = encode_board(boards[idx])
            mask = encode_legal_mask(boards[idx])
            sq_list.append(sq)
            meta_list.append(meta)
            mask_list.append(mask)

        sq_t = torch.from_numpy(np.stack(sq_list)).to(device)
        meta_t = torch.from_numpy(np.stack(meta_list)).to(device)
        mask_t = torch.from_numpy(np.stack(mask_list)).to(device)

        logits, values = model(sq_t, meta_t, mask_t)
        logits_f = logits.float()
        if temperature > 0.0 and temperature != 1.0:
            sampling_logits = logits_f / temperature
        else:
            sampling_logits = logits_f

        probs = F.softmax(sampling_logits, dim=-1)
        if temperature <= 0.0:
            chosen = logits_f.argmax(dim=-1)
        else:
            chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)

        # Record log-prob under the policy distribution (untempered or tempered consistently)
        log_probs_all = F.log_softmax(logits_f, dim=-1)
        chosen_logp = log_probs_all.gather(1, chosen.unsqueeze(-1)).squeeze(-1)

        chosen_cpu = chosen.cpu().tolist()
        logp_cpu = chosen_logp.cpu().tolist()
        vals_cpu = (
            values.float().cpu().tolist() if values is not None else [0.0] * len(active_indices)
        )

        for local_i, ep_idx in enumerate(active_indices):
            board = boards[ep_idx]
            puzzle = puzzle_refs[ep_idx]
            cursor = move_cursors[ep_idx]
            expected_uci = puzzle.moves[cursor]
            is_last_agent = (cursor + 1) >= len(puzzle.moves)

            act_idx = chosen_cpu[local_i]
            move = index_to_move(act_idx, board.turn)

            reward, done, solved, _ = verifier.verify_move(
                board=board,
                move=move,
                expected_uci=expected_uci,
                step_idx=agent_step_counts[ep_idx],
                total_agent_moves=puzzle.num_agent_moves,
                is_last_agent_move=is_last_agent,
            )

            step_sq.append(sq_list[local_i])
            step_meta.append(meta_list[local_i])
            step_mask.append(mask_list[local_i])
            step_actions.append(act_idx)
            step_logp.append(logp_cpu[local_i])
            step_vals.append(vals_cpu[local_i])
            step_rewards.append(reward)
            step_dones.append(done)
            step_ep_ids.append(episode_id_offset + ep_idx)
            step_grp_ids.append(ep_groups[ep_idx])

            ep_returns[ep_idx] += reward
            agent_step_counts[ep_idx] += 1

            if done:
                active[ep_idx] = False
                ep_solved[ep_idx] = solved
            else:
                # Apply opponent's forced reply
                opp_uci = puzzle.moves[cursor + 1]
                opp_move = chess.Move.from_uci(opp_uci)
                if opp_move in board.legal_moves:
                    board.push(opp_move)
                    move_cursors[ep_idx] = cursor + 2
                    if move_cursors[ep_idx] >= len(puzzle.moves):
                        active[ep_idx] = False
                        ep_solved[ep_idx] = True
                else:
                    active[ep_idx] = False

    return RolloutBatch(
        square_tokens=torch.from_numpy(np.stack(step_sq)).long(),
        meta_features=torch.from_numpy(np.stack(step_meta)).float(),
        legal_mask=torch.from_numpy(np.stack(step_mask)).bool(),
        actions=torch.tensor(step_actions, dtype=torch.long),
        old_log_probs=torch.tensor(step_logp, dtype=torch.float32),
        old_values=torch.tensor(step_vals, dtype=torch.float32),
        rewards=torch.tensor(step_rewards, dtype=torch.float32),
        dones=torch.tensor(step_dones, dtype=torch.bool),
        episode_ids=torch.tensor(step_ep_ids, dtype=torch.long),
        group_ids=torch.tensor(step_grp_ids, dtype=torch.long),
        episode_returns=torch.tensor(ep_returns, dtype=torch.float32),
        episode_solved=torch.tensor(ep_solved, dtype=torch.bool),
        episode_groups=torch.tensor(ep_groups, dtype=torch.long),
        num_groups=n_groups,
        group_size=group_size,
    )


def concat_rollout_batches(batches: Sequence[RolloutBatch]) -> RolloutBatch:
    """Concatenate multiple RolloutBatches (used by DAPO Dynamic Sampling)."""
    assert len(batches) > 0
    return RolloutBatch(
        square_tokens=torch.cat([b.square_tokens for b in batches], dim=0),
        meta_features=torch.cat([b.meta_features for b in batches], dim=0),
        legal_mask=torch.cat([b.legal_mask for b in batches], dim=0),
        actions=torch.cat([b.actions for b in batches], dim=0),
        old_log_probs=torch.cat([b.old_log_probs for b in batches], dim=0),
        old_values=torch.cat([b.old_values for b in batches], dim=0),
        rewards=torch.cat([b.rewards for b in batches], dim=0),
        dones=torch.cat([b.dones for b in batches], dim=0),
        episode_ids=torch.cat([b.episode_ids for b in batches], dim=0),
        group_ids=torch.cat([b.group_ids for b in batches], dim=0),
        episode_returns=torch.cat([b.episode_returns for b in batches], dim=0),
        episode_solved=torch.cat([b.episode_solved for b in batches], dim=0),
        episode_groups=torch.cat([b.episode_groups for b in batches], dim=0),
        num_groups=sum(b.num_groups for b in batches),
        group_size=batches[0].group_size,
    )


@torch.no_grad()
def evaluate_puzzles(
    model: ChessTransformer,
    puzzles: Sequence[ChessPuzzle],
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, float]:
    """Greedy puzzle evaluation returning overall and ELO-bucketed solve rates."""
    model.eval()
    total_solved = 0
    bucket_solved: Dict[str, int] = {}
    bucket_total: Dict[str, int] = {}

    for start in range(0, len(puzzles), batch_size):
        chunk = puzzles[start : start + batch_size]
        rollout = collect_puzzle_rollouts(
            model=model,
            puzzles=chunk,
            group_size=1,
            device=device,
            temperature=0.0,
        )
        solved_list = rollout.episode_solved.tolist()
        for puzzle, is_solved in zip(chunk, solved_list):
            bkt = puzzle.elo_bucket()
            bucket_total[bkt] = bucket_total.get(bkt, 0) + 1
            if is_solved:
                total_solved += 1
                bucket_solved[bkt] = bucket_solved.get(bkt, 0) + 1

    metrics: Dict[str, float] = {
        "eval_solve_rate": total_solved / max(1, len(puzzles)),
    }
    for bkt in ("<1200", "1200-1599", "1600-1999", "2000+"):
        if bucket_total.get(bkt, 0) > 0:
            metrics[f"eval_solve_{bkt}"] = bucket_solved.get(bkt, 0) / bucket_total[bkt]
    return metrics
