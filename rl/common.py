"""Shared utilities for PPO, GRPO, and DAPO trainers."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from models.chess_transformer import ChessTransformer, ChessTransformerConfig


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    use_value_head: Optional[bool] = None,
) -> ChessTransformer:
    """
    Load ChessTransformer from an SFT or RL checkpoint.

    If `use_value_head` is explicitly False (e.g., critic-free GRPO/DAPO), the value_head weights
    from `sft_base.pt` are cleanly ignored so all RL algorithms start from the exact same policy.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt["model_config"])
    if use_value_head is not None:
        cfg_dict["use_value_head"] = use_value_head

    model = ChessTransformer(ChessTransformerConfig(**cfg_dict)).to(device)
    state = ckpt["model_state_dict"]
    if use_value_head is False:
        state = {k: v for k, v in state.items() if not k.startswith("value_head.")}
        model.load_state_dict(state, strict=True)
    elif use_value_head is True and not any(k.startswith("value_head.") for k in state):
        model.load_state_dict(state, strict=False)
    else:
        model.load_state_dict(state, strict=True)
    return model


def save_rl_checkpoint(
    path: Path,
    model: ChessTransformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    algo: str,
    metrics_history: list,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "algo": algo,
        "step": step,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": metrics_history,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def evaluate_actions(
    model: ChessTransformer,
    square_tokens: torch.Tensor,
    meta_features: torch.Tensor,
    legal_mask: torch.Tensor,
    actions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Forward pass returning (log_probs, entropy, values) for given (state, action) pairs.
    All computations stay in float32 for RL numerical stability.
    """
    logits, values = model(square_tokens, meta_features, legal_mask)
    log_probs_all = F.log_softmax(logits.float(), dim=-1)
    probs_all = log_probs_all.exp()

    action_log_probs = log_probs_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
    # Mask illegal moves out of entropy sum so 0 * (-inf) never produces NaN
    safe_log_probs = torch.where(legal_mask, log_probs_all, torch.zeros_like(log_probs_all))
    entropy = -(probs_all * safe_log_probs).sum(dim=-1)
    return action_log_probs, entropy, values


def schulman_kl_approx(log_probs: torch.Tensor, ref_log_probs: torch.Tensor) -> torch.Tensor:
    """Unbiased, non-negative k3 KL estimator used in GRPO: exp(ref - cur) - (ref - cur) - 1."""
    diff = (ref_log_probs - log_probs).clamp(-20.0, 20.0)
    return torch.exp(diff) - diff - 1.0
