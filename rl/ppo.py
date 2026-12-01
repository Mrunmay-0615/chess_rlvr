"""
PPO (Proximal Policy Optimization) trainer for Chess RLVR.

Features:
  - Learned Value Head + Generalized Advantage Estimation (GAE) per episode
  - Symmetric ratio clipping (eps = 0.2)
  - Value loss + entropy bonus + optional KL penalty to frozen `sft_base`
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chess_transformer import ChessTransformer
from rl.common import evaluate_actions, schulman_kl_approx
from rl.grpo import resolve_amp_dtype
from rl.rollout import RolloutBatch


@dataclass
class PPOConfig:
    lr: float = 1e-4
    weight_decay: float = 0.01
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    value_anchor_coef: float = 0.0  # Optional Smooth-L1 anchor to frozen SFT v3 value head
    sf_adv_weight: float = 0.0      # Blend weight [0, 1] for Stockfish per-move dense advantage ΔV_SF
    sf_val_weight: float = 0.0      # Blend weight [0, 1] for Stockfish value target V_SF(s_t)
    entropy_coef: float = 0.01
    kl_coef: float = 0.02
    ppo_epochs: int = 4
    minibatch_size: int = 256
    grad_clip: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "auto"


def compute_gae(
    batch: RolloutBatch,
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-step GAE advantages and value targets grouped cleanly by episode_id."""
    n_steps = batch.rewards.size(0)
    advantages = torch.zeros(n_steps, dtype=torch.float32)
    returns = torch.zeros(n_steps, dtype=torch.float32)

    ep_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, ep_id in enumerate(batch.episode_ids.tolist()):
        ep_to_indices[ep_id].append(idx)

    rewards = batch.rewards
    values = batch.old_values
    dones = batch.dones

    for indices in ep_to_indices.values():
        gae = 0.0
        next_value = 0.0
        for step_idx in reversed(indices):
            not_done = 0.0 if bool(dones[step_idx]) else 1.0
            delta = float(rewards[step_idx]) + gamma * next_value * not_done - float(values[step_idx])
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[step_idx] = gae
            returns[step_idx] = gae + float(values[step_idx])
            next_value = float(values[step_idx])

    return advantages, returns


class PPOTrainer:
    """Actor-Critic PPO trainer sharing the same rollout & logging interface as GRPO and DAPO."""

    def __init__(
        self,
        model: ChessTransformer,
        ref_model: Optional[ChessTransformer],
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        assert model.value_head is not None, "PPO requires ChessTransformer(use_value_head=True)"
        self.model = model
        self.ref_model = ref_model
        if self.ref_model is not None:
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        self.cfg = config
        self.device = device
        # Master weights and AdamW states stay in FP32; autocast accelerates forward pass only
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

    def update(self, batch: RolloutBatch) -> Dict[str, float]:
        # Keep model in eval() during RL updates to disable dropout noise in ratios & KL
        self.model.eval()
        advantages, returns = compute_gae(batch, gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        if batch.sf_advantages is not None and self.cfg.sf_adv_weight > 0.0:
            w_adv = max(0.0, min(1.0, float(self.cfg.sf_adv_weight)))
            sf_adv = batch.sf_advantages.float()
            sf_adv = (sf_adv - sf_adv.mean()) / (sf_adv.std() + 1e-8)
            advantages = (1.0 - w_adv) * advantages + w_adv * sf_adv
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        if batch.sf_values is not None and self.cfg.sf_val_weight > 0.0:
            w_val = max(0.0, min(1.0, float(self.cfg.sf_val_weight)))
            returns = (1.0 - w_val) * returns + w_val * batch.sf_values.float()

        sq = batch.square_tokens.to(self.device)
        meta = batch.meta_features.to(self.device)
        mask = batch.legal_mask.to(self.device)
        actions = batch.actions.to(self.device)
        old_log_probs = batch.old_log_probs.to(self.device)
        advantages = advantages.to(self.device)
        returns = returns.to(self.device)

        n_steps = actions.size(0)
        mb_size = min(self.cfg.minibatch_size, n_steps)

        # Minibatched frozen reference pass for policy KL and optional value anchoring
        ref_log_probs: Optional[torch.Tensor] = None
        ref_values: Optional[torch.Tensor] = None
        need_ref_kl = self.ref_model is not None and self.cfg.kl_coef > 0.0
        need_ref_val = (
            self.ref_model is not None
            and self.ref_model.value_head is not None
            and self.cfg.value_anchor_coef > 0.0
        )
        if need_ref_kl or need_ref_val:
            lp_chunks: List[torch.Tensor] = []
            val_chunks: List[torch.Tensor] = []
            ref_bs = max(mb_size, 512)
            with torch.no_grad():
                for start in range(0, n_steps, ref_bs):
                    end = start + ref_bs
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        lp, _, rv = evaluate_actions(
                            self.ref_model, sq[start:end], meta[start:end], mask[start:end], actions[start:end]
                        )
                    lp_chunks.append(lp.float())
                    if rv is not None:
                        val_chunks.append(rv.float())
            if need_ref_kl:
                ref_log_probs = torch.cat(lp_chunks, dim=0)
            if need_ref_val and val_chunks:
                ref_values = torch.cat(val_chunks, dim=0)

        tot_pg_loss = 0.0
        tot_v_loss = 0.0
        tot_ent = 0.0
        tot_kl = 0.0
        tot_clip = 0.0
        n_updates = 0

        for _ in range(self.cfg.ppo_epochs):
            perm = torch.randperm(n_steps, device=self.device)
            for start in range(0, n_steps, mb_size):
                idx = perm[start : start + mb_size]
                # Only transformer forward runs in AMP; all PPO/GAE/KL math stays strictly FP32
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    new_logp, entropy, values = evaluate_actions(
                        self.model, sq[idx], meta[idx], mask[idx], actions[idx]
                    )
                assert values is not None

                new_logp = new_logp.float()
                entropy = entropy.float()
                v_pred = values.float()

                log_ratio = (new_logp - old_log_probs[idx]).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                adv_mb = advantages[idx]

                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_mb
                pg_loss = -torch.min(surr1, surr2).mean()

                v_loss = F.smooth_l1_loss(v_pred, returns[idx])
                if ref_values is not None:
                    v_loss = v_loss + self.cfg.value_anchor_coef * F.smooth_l1_loss(v_pred, ref_values[idx])
                ent_mean = entropy.mean()

                kl_mean = torch.tensor(0.0, device=self.device)
                if ref_log_probs is not None:
                    kl_mean = schulman_kl_approx(new_logp, ref_log_probs[idx]).mean()

                loss = (
                    pg_loss
                    + self.cfg.value_coef * v_loss
                    - self.cfg.entropy_coef * ent_mean
                    + self.cfg.kl_coef * kl_mean
                )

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

                clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item()
                tot_pg_loss += pg_loss.item()
                tot_v_loss += v_loss.item()
                tot_ent += ent_mean.item()
                tot_kl += kl_mean.item()
                tot_clip += clip_frac
                n_updates += 1

        denom = max(1, n_updates)
        return {
            "mean_reward": batch.episode_returns.mean().item(),
            "solve_rate": batch.episode_solved.float().mean().item(),
            "policy_loss": tot_pg_loss / denom,
            "value_loss": tot_v_loss / denom,
            "entropy": tot_ent / denom,
            "kl": tot_kl / denom,
            "clip_frac": tot_clip / denom,
            "num_steps": float(n_steps),
        }
