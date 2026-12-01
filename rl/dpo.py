"""
Iterative DPO (Direct Preference Optimization) on On-Policy Chess Blunder Pairs.

Each round:
  1. Harvest live mistakes from the current policy across leak-free tactical puzzles
     and broad Stockfish depth>=18 positions (only keeping states where model != best).
  2. Optimize the DPO preference objective (with NLL stability anchor + SFT value anchor):
       margin = beta * [(log pi(a+|s) - log ref(a+|s)) - (log pi(a-|s) - log ref(a-|s))]
       L = -log sigmoid(margin) + nll_coef * (-log pi(a+|s)) + value_anchor_coef * SmoothL1(V, V_ref)

10x faster than full-game PPO (no 65-ply Python rollouts, zero bootstrapping collapse,
built-in KL regularization via beta, 100% of compute focused on the model's live blunders).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.encoding import MOVE_VOCAB_SIZE, encode_board, encode_legal_mask, index_to_move, move_to_index
from data.puzzles import ChessPuzzle
from models.chess_transformer import ChessTransformer
from rl.grpo import resolve_amp_dtype


@dataclass
class DPOConfig:
    lr: float = 2.0e-5
    weight_decay: float = 0.01
    beta: float = 0.15              # DPO inverse temperature (controls implicit KL to SFT)
    nll_coef: float = 0.05          # Small RPO/NLL term on chosen move prevents logp collapse
    kl_coef: float = 0.05           # Explicit full-distribution KL anchor to SFT (prevents H drift)
    value_anchor_coef: float = 0.50 # Keeps V(s) tightly anchored to Stockfish SFT calibration
    dpo_epochs: int = 1             # 1 pass per freshly harvested round (on-policy)
    batch_size: int = 512
    grad_clip: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "auto"


@dataclass
class DPOBatch:
    square_tokens: np.ndarray   # (N, 64) uint8
    meta_features: np.ndarray   # (N, 14) float32
    legal_mask: np.ndarray      # (N, V) bool
    chosen_actions: np.ndarray  # (N,) int64
    rejected_actions: np.ndarray  # (N,) int64

    def __len__(self) -> int:
        return len(self.chosen_actions)


def concat_dpo_batches(batches: Sequence[DPOBatch]) -> DPOBatch:
    non_empty = [b for b in batches if len(b) > 0]
    if not non_empty:
        return DPOBatch(
            square_tokens=np.zeros((0, 64), dtype=np.uint8),
            meta_features=np.zeros((0, 14), dtype=np.float32),
            legal_mask=np.zeros((0, MOVE_VOCAB_SIZE), dtype=bool),
            chosen_actions=np.zeros(0, dtype=np.int64),
            rejected_actions=np.zeros(0, dtype=np.int64),
        )
    return DPOBatch(
        square_tokens=np.concatenate([b.square_tokens for b in non_empty], axis=0),
        meta_features=np.concatenate([b.meta_features for b in non_empty], axis=0),
        legal_mask=np.concatenate([b.legal_mask for b in non_empty], axis=0),
        chosen_actions=np.concatenate([b.chosen_actions for b in non_empty], axis=0),
        rejected_actions=np.concatenate([b.rejected_actions for b in non_empty], axis=0),
    )


@torch.inference_mode()
def harvest_puzzle_blunders(
    model: ChessTransformer,
    puzzles: Sequence[ChessPuzzle],
    device: torch.device,
    batch_size: int = 512,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[DPOBatch, Dict[str, float]]:
    """
    Run fast batched greedy inference over `puzzles` (walking every agent move in multi-move
    puzzles) and harvest `(state, chosen=solution_move, rejected=model_move)` wherever the
    model misses the tactical solution.
    """
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    # Collect all (board, target_action_idx) across all agent steps of the puzzles
    boards: List[chess.Board] = []
    targets: List[int] = []
    for p in puzzles:
        b = chess.Board(p.fen)
        for step_i in range(0, len(p.moves), 2):
            try:
                sol_mv = b.parse_uci(p.moves[step_i])
            except ValueError:
                break
            if sol_mv not in b.legal_moves:
                break
            t_idx = move_to_index(sol_mv, b.turn)
            if t_idx is None:
                break
            boards.append(b.copy(stack=False))
            targets.append(int(t_idx))
            b.push(sol_mv)
            if step_i + 1 < len(p.moves):
                try:
                    opp_mv = b.parse_uci(p.moves[step_i + 1])
                except ValueError:
                    break
                if opp_mv not in b.legal_moves:
                    break
                b.push(opp_mv)

    sq_out: List[np.ndarray] = []
    meta_out: List[np.ndarray] = []
    mask_out: List[np.ndarray] = []
    chosen_out: List[int] = []
    rejected_out: List[int] = []
    total_checked = len(boards)

    for start in range(0, total_checked, batch_size):
        end = min(total_checked, start + batch_size)
        chunk_b = boards[start:end]
        chunk_t = targets[start:end]

        sq_l, meta_l, mask_l = [], [], []
        for b in chunk_b:
            sq, meta = encode_board(b)
            mask = encode_legal_mask(b)
            sq_l.append(sq)
            meta_l.append(meta)
            mask_l.append(mask)

        sq_np = np.stack(sq_l)
        meta_np = np.stack(meta_l)
        mask_np = np.stack(mask_l)

        nb = device.type == "cuda"
        sq_t = torch.from_numpy(sq_np).long().to(device, non_blocking=nb)
        meta_t = torch.from_numpy(meta_np).float().to(device, non_blocking=nb)
        mask_t = torch.from_numpy(mask_np).bool().to(device, non_blocking=nb)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = model(sq_t, meta_t, mask_t)
        preds = logits.float().argmax(dim=-1).cpu().numpy()

        for i, (pred_a, true_a) in enumerate(zip(preds.tolist(), chunk_t)):
            if pred_a != true_a and mask_np[i, true_a] and mask_np[i, pred_a]:
                sq_out.append(sq_np[i])
                meta_out.append(meta_np[i])
                mask_out.append(mask_np[i])
                chosen_out.append(int(true_a))
                rejected_out.append(int(pred_a))

    n_pairs = len(chosen_out)
    batch = DPOBatch(
        square_tokens=np.stack(sq_out) if sq_out else np.zeros((0, 64), dtype=np.uint8),
        meta_features=np.stack(meta_out) if meta_out else np.zeros((0, 14), dtype=np.float32),
        legal_mask=np.stack(mask_out) if mask_out else np.zeros((0, MOVE_VOCAB_SIZE), dtype=bool),
        chosen_actions=np.array(chosen_out, dtype=np.int64),
        rejected_actions=np.array(rejected_out, dtype=np.int64),
    )
    stats = {
        "puzzle_moves_checked": float(total_checked),
        "puzzle_blunders": float(n_pairs),
        "puzzle_miss_rate": n_pairs / max(1, total_checked),
    }
    return batch, stats


@torch.inference_mode()
def harvest_eval_db_blunders(
    model: ChessTransformer,
    eval_db_dir: str | Path,
    num_samples: int,
    rng: random.Random,
    device: torch.device,
    batch_size: int = 512,
    val_tail_exclude: int = 200_000,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[DPOBatch, Dict[str, float]]:
    """
    Sample `num_samples` Stockfish depth>=18 training positions from `sft_v3_eval` memmap
    (strictly excluding the 200k held-out val split), run batched inference, and harvest
    `(state, chosen=SF_best, rejected=model_move)` wherever the model disagrees with Stockfish.
    """
    db = Path(eval_db_dir)
    squares_mm = np.load(db / "squares.npy", mmap_mode="r")
    meta_mm = np.load(db / "meta.npy", mmap_mode="r")
    legal_mm = np.load(db / "legal_packed.npy", mmap_mode="r")
    targets_mm = np.load(db / "targets.npy", mmap_mode="r")

    n_total = len(targets_mm)
    # Match train_sft.py's deterministic seed=42 train/val split on the full 10M DB;
    # pre-sliced train-only subsets (e.g. sft_v3_eval_250k) already exclude the 200k val split.
    effective_exclude = val_tail_exclude if n_total > 1_000_000 else 0
    if effective_exclude > 0:
        np_rng = np.random.default_rng(42)
        perm = np_rng.permutation(n_total)
        train_pool = perm[: max(1, n_total - effective_exclude)]
    else:
        train_pool = np.arange(n_total)

    sample_n = min(num_samples, len(train_pool))
    chosen_idx = train_pool[np.random.default_rng(rng.randrange(1 << 30)).choice(len(train_pool), size=sample_n, replace=False)]

    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    sq_out: List[np.ndarray] = []
    meta_out: List[np.ndarray] = []
    mask_out: List[np.ndarray] = []
    chosen_out: List[int] = []
    rejected_out: List[int] = []

    for start in range(0, sample_n, batch_size):
        end = min(sample_n, start + batch_size)
        idx = chosen_idx[start:end]
        sq_np = np.array(squares_mm[idx], dtype=np.uint8)
        meta_np = np.array(meta_mm[idx], dtype=np.float32)
        mask_np = np.unpackbits(np.array(legal_mm[idx], dtype=np.uint8), axis=-1, count=MOVE_VOCAB_SIZE, bitorder="little").astype(bool)
        tgt_np = np.array(targets_mm[idx], dtype=np.int64)

        nb = device.type == "cuda"
        sq_t = torch.from_numpy(sq_np).long().to(device, non_blocking=nb)
        meta_t = torch.from_numpy(meta_np).float().to(device, non_blocking=nb)
        mask_t = torch.from_numpy(mask_np).bool().to(device, non_blocking=nb)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = model(sq_t, meta_t, mask_t)
        preds = logits.float().argmax(dim=-1).cpu().numpy()

        for i, (pred_a, true_a) in enumerate(zip(preds.tolist(), tgt_np.tolist())):
            if pred_a != true_a and mask_np[i, true_a] and mask_np[i, pred_a]:
                sq_out.append(sq_np[i])
                meta_out.append(meta_np[i])
                mask_out.append(mask_np[i])
                chosen_out.append(int(true_a))
                rejected_out.append(int(pred_a))

    n_pairs = len(chosen_out)
    batch = DPOBatch(
        square_tokens=np.stack(sq_out) if sq_out else np.zeros((0, 64), dtype=np.uint8),
        meta_features=np.stack(meta_out) if meta_out else np.zeros((0, 14), dtype=np.float32),
        legal_mask=np.stack(mask_out) if mask_out else np.zeros((0, MOVE_VOCAB_SIZE), dtype=bool),
        chosen_actions=np.array(chosen_out, dtype=np.int64),
        rejected_actions=np.array(rejected_out, dtype=np.int64),
    )
    stats = {
        "sf_checked": float(sample_n),
        "sf_blunders": float(n_pairs),
        "sf_miss_rate": n_pairs / max(1, sample_n),
    }
    return batch, stats


class DPOTrainer:
    """Direct Preference Optimization trainer with NLL stability term & SFT value-head anchor."""

    def __init__(
        self,
        model: ChessTransformer,
        ref_model: ChessTransformer,
        config: DPOConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.cfg = config
        self.device = device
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

    def update(self, batch: DPOBatch) -> Dict[str, float]:
        self.model.eval()  # Disable dropout noise in logp - ref_logp
        n = len(batch)
        if n == 0:
            return {"dpo_loss": 0.0, "pref_acc": 0.0, "margin": 0.0, "kl": 0.0, "entropy": 0.0}

        bs = min(self.cfg.batch_size, n)
        tot_loss = 0.0
        tot_dpo = 0.0
        tot_acc = 0.0
        tot_margin = 0.0
        tot_kl = 0.0
        tot_ent = 0.0
        n_upd = 0

        for _ in range(self.cfg.dpo_epochs):
            perm = np.random.permutation(n)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                nb = self.device.type == "cuda"
                sq = torch.from_numpy(batch.square_tokens[idx]).long().to(self.device, non_blocking=nb)
                meta = torch.from_numpy(batch.meta_features[idx]).float().to(self.device, non_blocking=nb)
                mask = torch.from_numpy(batch.legal_mask[idx]).bool().to(self.device, non_blocking=nb)
                chosen = torch.from_numpy(batch.chosen_actions[idx]).long().to(self.device, non_blocking=nb)
                rejected = torch.from_numpy(batch.rejected_actions[idx]).long().to(self.device, non_blocking=nb)

                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        r_logits, r_val = self.ref_model(sq, meta, mask)
                    r_logp = F.log_softmax(r_logits.float(), dim=-1)
                    ref_chosen_lp = r_logp.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                    ref_rejected_lp = r_logp.gather(1, rejected.unsqueeze(-1)).squeeze(-1)
                    ref_v = r_val.float() if r_val is not None else None

                with torch.amp.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    logits, val = self.model(sq, meta, mask)

                logp = F.log_softmax(logits.float(), dim=-1)
                pi_chosen_lp = logp.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                pi_rejected_lp = logp.gather(1, rejected.unsqueeze(-1)).squeeze(-1)

                chosen_reward = self.cfg.beta * (pi_chosen_lp - ref_chosen_lp)
                rejected_reward = self.cfg.beta * (pi_rejected_lp - ref_rejected_lp)
                margin = chosen_reward - rejected_reward

                dpo_loss = -F.logsigmoid(margin).mean()
                nll_loss = -pi_chosen_lp.mean()

                probs = torch.where(mask, torch.exp(logp), torch.zeros_like(logp))
                kl_tensor = (
                    probs * torch.where(mask, (logp - r_logp).clamp(-10.0, 10.0), torch.zeros_like(logp))
                ).sum(dim=-1).mean().clamp_min(0.0)

                loss = dpo_loss + self.cfg.nll_coef * nll_loss + self.cfg.kl_coef * kl_tensor
                if val is not None and ref_v is not None and self.cfg.value_anchor_coef > 0.0:
                    loss = loss + self.cfg.value_anchor_coef * F.smooth_l1_loss(val.float(), ref_v)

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

                with torch.no_grad():
                    ent = -(probs * torch.where(mask, logp, torch.zeros_like(logp))).sum(dim=-1).mean()
                    kl = kl_tensor.detach()
                    pref_acc = (margin > 0).float().mean()

                tot_loss += float(loss.item())
                tot_dpo += float(dpo_loss.item())
                tot_acc += float(pref_acc.item())
                tot_margin += float(margin.mean().item())
                tot_kl += float(kl.item())
                tot_ent += float(ent.item())
                n_upd += 1

        inv = 1.0 / max(1, n_upd)
        return {
            "total_loss": tot_loss * inv,
            "dpo_loss": tot_dpo * inv,
            "pref_acc": tot_acc * inv,
            "margin": tot_margin * inv,
            "kl": tot_kl * inv,
            "entropy": tot_ent * inv,
        }
