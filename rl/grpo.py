"""
GRPO (Group Relative Policy Optimization) trainer for Chess RLVR.

Features:
  - Critic-free: samples G rollouts from the exact same puzzle state
  - Group-relative advantage: A_i = (R_i - mean(R_group)) / (std(R_group) + 1e-8)
  - Symmetric ratio clipping (eps = 0.2) + Schulman k3 KL penalty to frozen `sft_base`
  - Episode-level loss averaging (each rollout weighted equally regardless of move length)
  - Tracks `zero_grad_group_frac` (fraction of groups where all G rollouts solved or all failed)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from models.chess_transformer import ChessTransformer
from rl.common import evaluate_actions, schulman_kl_approx
from rl.rollout import RolloutBatch


@dataclass
class GRPOConfig:
    lr: float = 1e-4
    weight_decay: float = 0.01
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    entropy_coef: float = 0.0
    grpo_epochs: int = 2
    minibatch_size: int = 256
    grad_clip: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "auto"  # "auto" (bf16 on Ampere+, fp16 on T4), "bf16", "fp16", or "fp32"


def resolve_amp_dtype(amp_dtype: str, device: torch.device) -> Tuple[bool, torch.dtype]:
    """
    Resolve AMP precision while keeping model master weights & AdamW states in FP32.
    On CUDA Ampere+ (SM >= 8.0), uses bfloat16 (no GradScaler needed).
    On CUDA T4/Volta/Turing (SM < 8.0), uses float16 + GradScaler.
    """
    if device.type != "cuda" or amp_dtype == "fp32":
        return False, torch.float32
    if amp_dtype == "bf16":
        return True, torch.bfloat16
    if amp_dtype == "fp16":
        return True, torch.float16
    # "auto"
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def compute_group_advantages(
    batch: RolloutBatch,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute group-relative advantages broadcast to every step, plus episode-level weights (1/len(ep)).
    Also returns `zero_grad_group_frac`: fraction of groups with zero reward variance.
    """
    grp_to_ep_indices: Dict[int, List[int]] = defaultdict(list)
    for ep_idx, g_id in enumerate(batch.episode_groups.tolist()):
        grp_to_ep_indices[g_id].append(ep_idx)

    ep_adv = torch.zeros(len(batch.episode_returns), dtype=torch.float32)
    zero_var_groups = 0
    for ep_indices in grp_to_ep_indices.values():
        r = batch.episode_returns[ep_indices]
        std = r.std(unbiased=False)
        if std.item() < 1e-6:
            zero_var_groups += 1
            ep_adv[ep_indices] = 0.0
        else:
            ep_adv[ep_indices] = (r - r.mean()) / (std + 1e-8)

    zero_grad_group_frac = zero_var_groups / max(1, len(grp_to_ep_indices))

    # Map global episode_id -> local index in batch.episode_returns
    # Since episode_ids are sequential from an offset, normalize via min
    ep_id_offset = int(batch.episode_ids.min().item())
    local_ep_ids = batch.episode_ids - ep_id_offset

    # Count steps per episode for episode-level loss weighting
    ep_lengths = torch.bincount(local_ep_ids, minlength=len(batch.episode_returns)).clamp_min(1)
    step_adv = ep_adv[local_ep_ids]
    step_weights = 1.0 / ep_lengths[local_ep_ids].float()

    return step_adv, step_weights, zero_grad_group_frac


class GRPOTrainer:
    """Critic-free GRPO trainer."""

    def __init__(
        self,
        model: ChessTransformer,
        ref_model: Optional[ChessTransformer],
        config: GRPOConfig,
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
        # Master weights and AdamW moments stay in FP32; autocast handles bf16/fp16 compute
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
        # Keep model in eval() during RL updates to disable dropout:
        # dropout during PPO/GRPO corrupts importance ratios (ratio != 1 on step 0)
        # and injects noisy positive KL against the eval-mode reference model.
        self.model.eval()
        step_adv, step_weights, zero_grad_group_frac = compute_group_advantages(batch)

        sq = batch.square_tokens.to(self.device)
        meta = batch.meta_features.to(self.device)
        mask = batch.legal_mask.to(self.device)
        actions = batch.actions.to(self.device)
        old_log_probs = batch.old_log_probs.to(self.device)
        step_adv = step_adv.to(self.device)
        step_weights = step_weights.to(self.device)

        n_steps = actions.size(0)
        mb_size = min(self.cfg.minibatch_size, n_steps)

        # Compute frozen reference log_probs in minibatches (no_grad, not inference_mode,
        # so tensors are safe in subsequent autograd expressions)
        ref_log_probs: Optional[torch.Tensor] = None
        if self.ref_model is not None and self.cfg.kl_coef > 0.0:
            ref_chunks: List[torch.Tensor] = []
            ref_bs = max(mb_size, 512)
            with torch.no_grad():
                for start in range(0, n_steps, ref_bs):
                    end = start + ref_bs
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        lp, _, _ = evaluate_actions(
                            self.ref_model, sq[start:end], meta[start:end], mask[start:end], actions[start:end]
                        )
                    ref_chunks.append(lp.float())
            ref_log_probs = torch.cat(ref_chunks, dim=0)

        tot_pg_loss = 0.0
        tot_ent = 0.0
        tot_kl = 0.0
        tot_clip = 0.0
        n_updates = 0

        for _ in range(self.cfg.grpo_epochs):
            perm = torch.randperm(n_steps, device=self.device)
            for start in range(0, n_steps, mb_size):
                idx = perm[start : start + mb_size]
                # Only the transformer forward pass runs under autocast; all RL loss/KL math stays in FP32
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    new_logp, entropy, _ = evaluate_actions(
                        self.model, sq[idx], meta[idx], mask[idx], actions[idx]
                    )

                new_logp = new_logp.float()
                entropy = entropy.float()
                log_ratio = (new_logp - old_log_probs[idx]).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                adv_mb = step_adv[idx]
                w_mb = step_weights[idx]
                w_norm = w_mb / w_mb.sum().clamp_min(1e-8)

                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_mb
                pg_loss = -(torch.min(surr1, surr2) * w_norm).sum()

                ent_mean = entropy.mean()
                kl_mean = torch.tensor(0.0, device=self.device)
                if ref_log_probs is not None:
                    kl_per_step = schulman_kl_approx(new_logp, ref_log_probs[idx])
                    kl_mean = (kl_per_step * w_norm).sum()

                loss = pg_loss + self.cfg.kl_coef * kl_mean - self.cfg.entropy_coef * ent_mean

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
                tot_ent += ent_mean.item()
                tot_kl += kl_mean.item()
                tot_clip += clip_frac
                n_updates += 1

        denom = max(1, n_updates)
        return {
            "mean_reward": batch.episode_returns.mean().item(),
            "solve_rate": batch.episode_solved.float().mean().item(),
            "policy_loss": tot_pg_loss / denom,
            "entropy": tot_ent / denom,
            "kl": tot_kl / denom,
            "clip_frac": tot_clip / denom,
            "zero_grad_group_frac": zero_grad_group_frac,
            "num_steps": float(n_steps),
        }
