"""
Pretrained Dueling Double-DQN (Negamax TD + Off-Policy Replay Buffer) for Chess RLVR.

Zero-cold-start Dueling Q-parameterization using existing ChessTransformer (Policy + Value):
    z_V(s) = atanh(clip(V_theta(s), -0.999, 0.999))
    A_tilde(s, a) = A_theta(s, a) - max_{a' in legal(s)} A_theta(s, a')   (<= 0)
    Q_theta(s, a) = tanh(z_V(s) + alpha * A_tilde(s, a))                  in [-1, +1]

On Step 0 from SFT v4:
  - Q(s, a*) == V_SFT(s) for the SFT best move a* (exact Stockfish calibration)
  - Q(s, a)  <  V_SFT(s) for suboptimal moves in exact SFT priority order
  - argmax_a Q(s, a) == argmax_a logits(s, a) -> 100% compatible with MCTS, Lichess bot & evals

Negamax Double-DQN Bellman backup (catches 1-2 ply blunders in 1 single TD step):
    if done:  y_td = terminal_reward in {-1, 0, +1}
    else:     a'*  = argmax_{a' in legal(s')} Q_online(s', a')
              y_td = -gamma * Q_target(s', a'*)
    target = (1 - mc_weight) * y_td + mc_weight * discounted_outcome
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.encoding import MOVE_VOCAB_SIZE, encode_board, encode_legal_mask, index_to_move
from models.chess_transformer import ChessTransformer
from rl.common import schulman_kl_approx
from rl.grpo import resolve_amp_dtype
from rl.selfplay import _is_fide_game_over

PACKED_MASK_BYTES = (MOVE_VOCAB_SIZE + 7) // 8


def pack_mask(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask.astype(np.uint8), bitorder="little")


def unpack_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1, count=MOVE_VOCAB_SIZE, bitorder="little").astype(bool)


def dueling_q_values(
    logits: torch.Tensor,
    values: torch.Tensor,
    legal_mask: torch.Tensor,
    adv_scale: float = 0.25,
) -> torch.Tensor:
    """
    Compute bounded Dueling Q-values Q(s, a) in [-1, +1] for all legal moves.
    Illegal moves are set to -1e9 so argmax / max strictly select legal moves.
    """
    logits_f = logits.float()
    val_f = values.float().clamp(-0.999, 0.999)
    z_v = torch.atanh(val_f).unsqueeze(-1)  # (B, 1)

    masked_logits = torch.where(legal_mask, logits_f, torch.full_like(logits_f, -1e9))
    max_adv = masked_logits.max(dim=-1, keepdim=True).values
    adv_centered = torch.where(legal_mask, masked_logits - max_adv, torch.zeros_like(logits_f))

    q_raw = torch.tanh(z_v + adv_scale * adv_centered)
    return torch.where(legal_mask, q_raw, torch.full_like(q_raw, -1e9))


@dataclass
class DQNConfig:
    lr: float = 2.0e-5
    weight_decay: float = 0.01
    gamma: float = 0.99
    adv_scale: float = 0.25         # Scales SFT advantage logits into atanh win-prob space
    mc_weight: float = 0.25         # 75% 1-step Negamax Double-DQN + 25% discounted FIDE outcome
    value_coef: float = 0.50        # Value-head Smooth-L1 loss weight
    value_anchor_coef: float = 0.25 # Anchors V(s) to frozen SFT Stockfish calibration
    kl_coef: float = 0.01           # Gentle policy KL anchor to SFT (preserves MCTS diversity)
    target_tau: float = 0.005       # Polyak EMA rate for target network
    batch_size: int = 512
    updates_per_step: int = 32      # Off-policy gradient steps per rollout batch
    grad_clip: float = 1.0
    use_amp: bool = True
    amp_dtype: str = "auto"


class ChessReplayBuffer:
    """Compact ring-buffer storing bit-packed (s, a, s', r, G, done) transitions (~721 B/item)."""

    def __init__(self, capacity: int = 150_000) -> None:
        self.capacity = int(capacity)
        self.sq = np.zeros((capacity, 64), dtype=np.uint8)
        self.meta = np.zeros((capacity, 14), dtype=np.float32)
        self.mask_p = np.zeros((capacity, PACKED_MASK_BYTES), dtype=np.uint8)
        self.next_sq = np.zeros((capacity, 64), dtype=np.uint8)
        self.next_meta = np.zeros((capacity, 14), dtype=np.float32)
        self.next_mask_p = np.zeros((capacity, PACKED_MASK_BYTES), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.uint16)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.mc_returns = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add_batch(
        self,
        sq: np.ndarray,
        meta: np.ndarray,
        mask_p: np.ndarray,
        next_sq: np.ndarray,
        next_meta: np.ndarray,
        next_mask_p: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        mc_returns: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        n = len(actions)
        if n == 0:
            return
        if n >= self.capacity:
            sq = sq[-self.capacity :]
            meta = meta[-self.capacity :]
            mask_p = mask_p[-self.capacity :]
            next_sq = next_sq[-self.capacity :]
            next_meta = next_meta[-self.capacity :]
            next_mask_p = next_mask_p[-self.capacity :]
            actions = actions[-self.capacity :]
            rewards = rewards[-self.capacity :]
            mc_returns = mc_returns[-self.capacity :]
            dones = dones[-self.capacity :]
            n = self.capacity

        end = self.pos + n
        if end <= self.capacity:
            sl = slice(self.pos, end)
            self.sq[sl] = sq
            self.meta[sl] = meta
            self.mask_p[sl] = mask_p
            self.next_sq[sl] = next_sq
            self.next_meta[sl] = next_meta
            self.next_mask_p[sl] = next_mask_p
            self.actions[sl] = actions
            self.rewards[sl] = rewards
            self.mc_returns[sl] = mc_returns
            self.dones[sl] = dones
        else:
            first = self.capacity - self.pos
            second = n - first
            self.sq[self.pos :] = sq[:first]
            self.meta[self.pos :] = meta[:first]
            self.mask_p[self.pos :] = mask_p[:first]
            self.next_sq[self.pos :] = next_sq[:first]
            self.next_meta[self.pos :] = next_meta[:first]
            self.next_mask_p[self.pos :] = next_mask_p[:first]
            self.actions[self.pos :] = actions[:first]
            self.rewards[self.pos :] = rewards[:first]
            self.mc_returns[self.pos :] = mc_returns[:first]
            self.dones[self.pos :] = dones[:first]

            self.sq[:second] = sq[first:]
            self.meta[:second] = meta[first:]
            self.mask_p[:second] = mask_p[first:]
            self.next_sq[:second] = next_sq[first:]
            self.next_meta[:second] = next_meta[first:]
            self.next_mask_p[:second] = next_mask_p[first:]
            self.actions[:second] = actions[first:]
            self.rewards[:second] = rewards[first:]
            self.mc_returns[:second] = mc_returns[first:]
            self.dones[:second] = dones[first:]

        self.pos = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        idx = np.random.randint(0, self.size, size=batch_size)
        nb = device.type == "cuda"
        return {
            "sq": torch.from_numpy(self.sq[idx].astype(np.int64)).to(device, non_blocking=nb),
            "meta": torch.from_numpy(self.meta[idx]).to(device, non_blocking=nb),
            "mask": torch.from_numpy(unpack_masks(self.mask_p[idx])).to(device, non_blocking=nb),
            "next_sq": torch.from_numpy(self.next_sq[idx].astype(np.int64)).to(device, non_blocking=nb),
            "next_meta": torch.from_numpy(self.next_meta[idx]).to(device, non_blocking=nb),
            "next_mask": torch.from_numpy(unpack_masks(self.next_mask_p[idx])).to(device, non_blocking=nb),
            "actions": torch.from_numpy(self.actions[idx].astype(np.int64)).to(device, non_blocking=nb),
            "rewards": torch.from_numpy(self.rewards[idx]).to(device, non_blocking=nb),
            "mc_returns": torch.from_numpy(self.mc_returns[idx]).to(device, non_blocking=nb),
            "dones": torch.from_numpy(self.dones[idx]).to(device, non_blocking=nb),
        }


@torch.inference_mode()
def collect_dqn_selfplay(
    model: ChessTransformer,
    start_fens: Sequence[str],
    device: torch.device,
    rng: random.Random,
    gamma: float = 0.99,
    temperature: float = 0.70,
    epsilon: float = 0.10,
    explore_top_k: int = 8,
    max_plies: int = 0,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Play full self-play FIDE games where BOTH White and Black moves become training
    transitions (2x sample efficiency over learner-only rollouts!).

    Exploration: with prob `epsilon`, picks uniformly from top-`explore_top_k` legal moves
    so the Q-network explicitly experiences both best moves and near-miss blunders; otherwise
    samples from temperature-scaled policy logits.
    """
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    n_games = len(start_fens)
    boards = [chess.Board(fen) for fen in start_fens]
    active = [True] * n_games
    plies = [0] * n_games

    # Per-game transition lists: (sq, meta, mask_p, action, next_sq, next_meta, next_mask_p, done, reward, turn)
    game_records: List[List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray, bool, float, bool]]] = [
        [] for _ in range(n_games)
    ]

    wins_w = wins_b = draws = truncs = 0
    total_plies = 0

    while any(active):
        act_idx = [i for i, a in enumerate(active) if a]
        sq_l, meta_l, mask_l = [], [], []
        for i in act_idx:
            sq, meta = encode_board(boards[i])
            mask = encode_legal_mask(boards[i])
            sq_l.append(sq)
            meta_l.append(meta)
            mask_l.append(mask)

        nb = device.type == "cuda"
        sq_t = torch.from_numpy(np.stack(sq_l)).long().to(device, non_blocking=nb)
        meta_t = torch.from_numpy(np.stack(meta_l)).float().to(device, non_blocking=nb)
        mask_t = torch.from_numpy(np.stack(mask_l)).bool().to(device, non_blocking=nb)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            logits, _ = model(sq_t, meta_t, mask_t)
        logits_cpu = logits.float().cpu()
        mask_cpu = torch.from_numpy(np.stack(mask_l)).bool()

        # Sample moves on CPU (avoids MPS multinomial bug & fast for batch<=128)
        if temperature <= 0.0:
            chosen_t = logits_cpu.argmax(dim=-1)
        else:
            scaled = torch.where(mask_cpu, logits_cpu / temperature, torch.full_like(logits_cpu, -1e9))
            probs = F.softmax(scaled, dim=-1).clamp_min(0.0)
            chosen_t = torch.multinomial(probs, num_samples=1).squeeze(-1)

        chosen_np = chosen_t.numpy()

        for k, gi in enumerate(act_idx):
            board = boards[gi]
            mover_is_white = board.turn

            # Epsilon-greedy over top-k legal moves to expose Q-net to alternative / blunder branches
            if epsilon > 0.0 and rng.random() < epsilon:
                legal_ids = np.flatnonzero(mask_l[k])
                if len(legal_ids) > 1:
                    k_eff = min(explore_top_k, len(legal_ids))
                    top_local = np.argpartition(logits_cpu[k].numpy()[legal_ids], -k_eff)[-k_eff:]
                    act_id = int(legal_ids[rng.choice(top_local.tolist())])
                else:
                    act_id = int(chosen_np[k])
            else:
                act_id = int(chosen_np[k])

            mv = index_to_move(act_id, board.turn)
            if mv not in board.legal_moves:
                mv = next(iter(board.legal_moves))
            board.push(mv)
            plies[gi] += 1

            hit_cap = (max_plies > 0) and (plies[gi] >= max_plies)
            game_over = hit_cap or _is_fide_game_over(board)

            if game_over:
                next_sq = np.zeros(64, dtype=np.uint8)
                next_meta = np.zeros(14, dtype=np.float32)
                next_mask_p = np.zeros(PACKED_MASK_BYTES, dtype=np.uint8)
                outcome = board.outcome(claim_draw=False)
                if outcome is not None and outcome.winner is not None:
                    rew = 1.0 if outcome.winner == mover_is_white else -1.0
                    if outcome.winner == chess.WHITE:
                        wins_w += 1
                    else:
                        wins_b += 1
                else:
                    rew = 0.0
                    if hit_cap and not _is_fide_game_over(board):
                        truncs += 1
                    else:
                        draws += 1
                active[gi] = False
                total_plies += plies[gi]
            else:
                next_sq, next_meta = encode_board(board)
                next_mask_p = pack_mask(encode_legal_mask(board))
                rew = 0.0

            game_records[gi].append(
                (
                    sq_l[k],
                    meta_l[k],
                    pack_mask(mask_l[k]),
                    act_id,
                    next_sq,
                    next_meta,
                    next_mask_p,
                    game_over,
                    rew,
                    mover_is_white,
                )
            )

    # Flatten & compute discounted terminal FIDE returns from each mover's perspective
    out_sq, out_meta, out_mp = [], [], []
    out_nsq, out_nmeta, out_nmp = [], [], []
    out_act, out_rew, out_mc, out_done = [], [], [], []

    for recs in game_records:
        if not recs:
            continue
        last_rew = recs[-1][8]
        last_mover_white = recs[-1][9]
        # Outcome from White's perspective (+1 White won, -1 Black won, 0 draw)
        white_outcome = last_rew if last_mover_white else -last_rew
        T = len(recs)
        for t, (sq, meta, mp, act, nsq, nmeta, nmp, done, rew, mover_w) in enumerate(recs):
            mover_outcome = white_outcome if mover_w else -white_outcome
            mc_ret = (gamma ** (T - 1 - t)) * mover_outcome
            out_sq.append(sq)
            out_meta.append(meta)
            out_mp.append(mp)
            out_nsq.append(nsq)
            out_nmeta.append(nmeta)
            out_nmp.append(nmp)
            out_act.append(act)
            out_rew.append(rew)
            out_mc.append(mc_ret)
            out_done.append(done)

    transitions = {
        "sq": np.stack(out_sq) if out_sq else np.zeros((0, 64), dtype=np.uint8),
        "meta": np.stack(out_meta) if out_meta else np.zeros((0, 14), dtype=np.float32),
        "mask_p": np.stack(out_mp) if out_mp else np.zeros((0, PACKED_MASK_BYTES), dtype=np.uint8),
        "next_sq": np.stack(out_nsq) if out_nsq else np.zeros((0, 64), dtype=np.uint8),
        "next_meta": np.stack(out_nmeta) if out_nmeta else np.zeros((0, 14), dtype=np.float32),
        "next_mask_p": np.stack(out_nmp) if out_nmp else np.zeros((0, PACKED_MASK_BYTES), dtype=np.uint8),
        "actions": np.array(out_act, dtype=np.uint16),
        "rewards": np.array(out_rew, dtype=np.float32),
        "mc_returns": np.array(out_mc, dtype=np.float32),
        "dones": np.array(out_done, dtype=np.bool_),
    }
    stats = {
        "games": float(n_games),
        "transitions": float(len(out_act)),
        "avg_plies": total_plies / max(1, n_games),
        "decisive_pct": 100.0 * (wins_w + wins_b) / max(1, n_games),
        "draw_pct": 100.0 * draws / max(1, n_games),
        "trunc_pct": 100.0 * truncs / max(1, n_games),
    }
    return transitions, stats


class DQNTrainer:
    """Off-policy Pretrained Dueling Double-DQN trainer with Negamax TD + EMA target network."""

    def __init__(
        self,
        model: ChessTransformer,
        ref_model: Optional[ChessTransformer],
        config: DQNConfig,
        device: torch.device,
    ) -> None:
        assert model.value_head is not None, "Dueling DQN requires ChessTransformer(use_value_head=True)"
        self.model = model
        self.target_model = copy.deepcopy(model).to(device)
        self.target_model.eval()
        for p in self.target_model.parameters():
            p.requires_grad_(False)

        self.ref_model = ref_model
        if self.ref_model is not None:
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

    @torch.no_grad()
    def _soft_update_target(self) -> None:
        tau = self.cfg.target_tau
        for p_tgt, p_src in zip(self.target_model.parameters(), self.model.parameters()):
            p_tgt.data.mul_(1.0 - tau).add_(p_src.data, alpha=tau)

    def update(self, buffer: ChessReplayBuffer) -> Dict[str, float]:
        self.model.eval()  # Disable dropout noise in TD targets & KL
        self.target_model.eval()

        tot_q_loss = 0.0
        tot_v_loss = 0.0
        tot_kl = 0.0
        tot_ent = 0.0
        tot_td_err = 0.0
        n_upd = self.cfg.updates_per_step

        for _ in range(n_upd):
            batch = buffer.sample(self.cfg.batch_size, self.device)
            sq, meta, mask = batch["sq"], batch["meta"], batch["mask"]
            nsq, nmeta, nmask = batch["next_sq"], batch["next_meta"], batch["next_mask"]
            actions = batch["actions"]
            rewards = batch["rewards"]
            mc_returns = batch["mc_returns"]
            dones = batch["dones"]

            # 1. Compute Negamax Double-DQN target (no grad)
            with torch.no_grad():
                not_done = ~dones
                y_td = rewards.clone()
                if not_done.any():
                    nd_sq = nsq[not_done]
                    nd_meta = nmeta[not_done]
                    nd_mask = nmask[not_done]
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        next_logits_on, next_v_on = self.model(nd_sq, nd_meta, nd_mask)
                        next_logits_tgt, next_v_tgt = self.target_model(nd_sq, nd_meta, nd_mask)
                    assert next_v_on is not None and next_v_tgt is not None
                    q_next_on = dueling_q_values(next_logits_on, next_v_on, nd_mask, self.cfg.adv_scale)
                    q_next_tgt = dueling_q_values(next_logits_tgt, next_v_tgt, nd_mask, self.cfg.adv_scale)
                    best_next_act = q_next_on.argmax(dim=-1, keepdim=True)
                    next_q_val = q_next_tgt.gather(1, best_next_act).squeeze(-1)
                    # Negamax sign flip: opponent's best Q(s', a') is learner's loss
                    y_td[not_done] = -self.cfg.gamma * next_q_val

                w_mc = self.cfg.mc_weight
                target_q = ((1.0 - w_mc) * y_td + w_mc * mc_returns).clamp(-1.0, 1.0)

                ref_logp = None
                ref_v = None
                if self.ref_model is not None and (self.cfg.kl_coef > 0.0 or self.cfg.value_anchor_coef > 0.0):
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        r_logits, r_val = self.ref_model(sq, meta, mask)
                    ref_logp = F.log_softmax(r_logits.float(), dim=-1)
                    if r_val is not None:
                        ref_v = r_val.float()

            # 2. Online Q(s, a) forward + loss in FP32
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                logits, values = self.model(sq, meta, mask)
            assert values is not None

            q_all = dueling_q_values(logits, values, mask, self.cfg.adv_scale)
            q_sa = q_all.gather(1, actions.unsqueeze(-1)).squeeze(-1)
            v_pred = values.float()

            q_loss = F.smooth_l1_loss(q_sa, target_q)

            # Value head tracks max_a Q target (blended with MC outcome) + optional SFT Stockfish anchor
            v_target = mc_returns
            v_loss = F.smooth_l1_loss(v_pred, v_target)
            if ref_v is not None and self.cfg.value_anchor_coef > 0.0:
                v_loss = v_loss + self.cfg.value_anchor_coef * F.smooth_l1_loss(v_pred, ref_v)

            # Full-distribution KL to frozen SFT (zero outlier spikes, keeps MCTS entropy healthy)
            logp = F.log_softmax(logits.float(), dim=-1)
            probs = torch.where(mask, torch.exp(logp), torch.zeros_like(logp))
            ent = -(probs * torch.where(mask, logp, torch.zeros_like(logp))).sum(dim=-1).mean()

            kl = torch.tensor(0.0, device=self.device)
            if ref_logp is not None and self.cfg.kl_coef > 0.0:
                kl_per_state = (
                    probs * torch.where(mask, (logp - ref_logp).clamp(-10.0, 10.0), torch.zeros_like(logp))
                ).sum(dim=-1)
                kl = kl_per_state.mean().clamp_min(0.0)

            loss = q_loss + self.cfg.value_coef * v_loss + self.cfg.kl_coef * kl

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

            self._soft_update_target()

            tot_q_loss += float(q_loss.item())
            tot_v_loss += float(v_loss.item())
            tot_kl += float(kl.item())
            tot_ent += float(ent.item())
            tot_td_err += float((q_sa - target_q).abs().mean().item())

        return {
            "q_loss": tot_q_loss / n_upd,
            "v_loss": tot_v_loss / n_upd,
            "td_mae": tot_td_err / n_upd,
            "kl": tot_kl / n_upd,
            "entropy": tot_ent / n_upd,
        }
