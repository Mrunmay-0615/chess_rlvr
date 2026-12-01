"""
DAPO (Decoupled Clip & Dynamic Sampling Policy Optimization) trainer for Chess RLVR.

Implements the 4 core DAPO improvements over GRPO:
  1. Clip-Higher: asymmetric clipping (eps_low=0.20, eps_high=0.28) to prevent entropy collapse.
  2. Dynamic Sampling: filters out zero-variance groups (where all G rollouts solved or all failed)
     so every gradient step carries genuine learning signal.
  3. Move/Token-Level Loss: averages loss across all moves in the active batch rather than
     averaging per-episode first (removes length bias on multi-move puzzles).
  4. KL Removal: beta_KL = 0.0 (no KL anchor to `sft_base`, allowing larger policy improvements).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from models.chess_transformer import ChessTransformer
from rl.common import evaluate_actions
from rl.rollout import RolloutBatch


@dataclass
class DAPOConfig:
    lr: float = 1e-4
    weight_decay: float = 0.01
    clip_eps_low: float = 0.20
    clip_eps_high: float = 0.28
    dynamic_sampling: bool = True
    entropy_coef: float = 0.0
    dapo_epochs: int = 2
    minibatch_size: int = 256
    grad_clip: float = 1.0


def filter_active_groups_and_advantages(
    batch: RolloutBatch,
    dynamic_sampling: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute group-relative advantages and return (active_step_mask, step_advantages, zero_grad_group_frac).
    When `dynamic_sampling=True`, zero-variance groups are masked out from the gradient step.
    """
    grp_to_ep_indices: Dict[int, List[int]] = defaultdict(list)
    for ep_idx, g_id in enumerate(batch.episode_groups.tolist()):
        grp_to_ep_indices[g_id].append(ep_idx)

    n_eps = len(batch.episode_returns)
    ep_adv = torch.zeros(n_eps, dtype=torch.float32)
    ep_active = torch.ones(n_eps, dtype=torch.bool)
    zero_var_groups = 0

    for ep_indices in grp_to_ep_indices.values():
        r = batch.episode_returns[ep_indices]
        std = r.std(unbiased=False)
        if std.item() < 1e-6:
            zero_var_groups += 1
            ep_adv[ep_indices] = 0.0
            if dynamic_sampling:
                ep_active[ep_indices] = False
        else:
            ep_adv[ep_indices] = (r - r.mean()) / (std + 1e-8)

    zero_grad_group_frac = zero_var_groups / max(1, len(grp_to_ep_indices))

    ep_id_offset = int(batch.episode_ids.min().item())
    local_ep_ids = batch.episode_ids - ep_id_offset
    step_adv = ep_adv[local_ep_ids]
    step_active = ep_active[local_ep_ids]

    return step_active, step_adv, zero_grad_group_frac


class DAPOTrainer:
    """Critic-free DAPO trainer (Clip-Higher + Dynamic Sampling + Move-Level Loss + KL Removal)."""

    def __init__(
        self,
        model: ChessTransformer,
        config: DAPOConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cfg = config
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )

    def update(self, batch: RolloutBatch) -> Dict[str, float]:
        self.model.train()
        step_active, step_adv, zero_grad_group_frac = filter_active_groups_and_advantages(
            batch, dynamic_sampling=self.cfg.dynamic_sampling
        )

        active_indices = torch.nonzero(step_active, as_tuple=False).squeeze(-1)
        if active_indices.numel() == 0:
            # All sampled groups had zero variance; skip update cleanly without NaN
            return {
                "mean_reward": batch.episode_returns.mean().item(),
                "solve_rate": batch.episode_solved.float().mean().item(),
                "policy_loss": 0.0,
                "entropy": 0.0,
                "clip_frac_low": 0.0,
                "clip_frac_high": 0.0,
                "zero_grad_group_frac": zero_grad_group_frac,
                "active_steps": 0.0,
                "skipped_update": 1.0,
            }

        sq = batch.square_tokens[active_indices].to(self.device)
        meta = batch.meta_features[active_indices].to(self.device)
        mask = batch.legal_mask[active_indices].to(self.device)
        actions = batch.actions[active_indices].to(self.device)
        old_log_probs = batch.old_log_probs[active_indices].to(self.device)
        adv = step_adv[active_indices].to(self.device)

        n_steps = actions.size(0)
        mb_size = min(self.cfg.minibatch_size, n_steps)

        tot_pg_loss = 0.0
        tot_ent = 0.0
        tot_clip_low = 0.0
        tot_clip_high = 0.0
        n_updates = 0

        low_bound = 1.0 - self.cfg.clip_eps_low
        high_bound = 1.0 + self.cfg.clip_eps_high

        for _ in range(self.cfg.dapo_epochs):
            perm = torch.randperm(n_steps, device=self.device)
            for start in range(0, n_steps, mb_size):
                idx = perm[start : start + mb_size]
                new_logp, entropy, _ = evaluate_actions(
                    self.model, sq[idx], meta[idx], mask[idx], actions[idx]
                )

                log_ratio = (new_logp - old_log_probs[idx]).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                adv_mb = adv[idx]

                # Clip-Higher + Move-Level Loss (direct mean across all active moves)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, low_bound, high_bound) * adv_mb
                pg_loss = -torch.min(surr1, surr2).mean()

                ent_mean = entropy.mean()
                loss = pg_loss - self.cfg.entropy_coef * ent_mean

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()

                tot_pg_loss += pg_loss.item()
                tot_ent += ent_mean.item()
                tot_clip_low += (ratio < low_bound).float().mean().item()
                tot_clip_high += (ratio > high_bound).float().mean().item()
                n_updates += 1

        denom = max(1, n_updates)
        return {
            "mean_reward": batch.episode_returns.mean().item(),
            "solve_rate": batch.episode_solved.float().mean().item(),
            "policy_loss": tot_pg_loss / denom,
            "entropy": tot_ent / denom,
            "clip_frac_low": tot_clip_low / denom,
            "clip_frac_high": tot_clip_high / denom,
            "zero_grad_group_frac": zero_grad_group_frac,
            "active_steps": float(n_steps),
            "skipped_update": 0.0,
        }
