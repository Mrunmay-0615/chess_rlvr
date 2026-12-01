"""
Stage-2 Soft-Target MultiPV Stockfish Distillation Trainer (KL(p_SF || pi_theta) + Value).

Warm-starts from `SFT v4` (`--init-ckpt`) and trains on high-depth (`depth >= 24`)
Stockfish MultiPV probability distributions `p_SF(a|s)` instead of noisy 1-hot targets:
  - Rewards ALL near-equal good moves in quiet positions (zero bogus penalty)
  - Laser-focuses probability mass (~99.8%) on sharp "only-move" tactics & endgames
  - Preserves crisp MCTS entropy H & sharpens Value Head V(s) to depth>=24 Stockfish

Evaluates every epoch on:
  1. Held-out MultiPV val split (soft CE, exact KL to Stockfish, Top-1/Top-5, H, Value MAE)
  2. 1,000 held-out Lichess tactical puzzles (zero overlap)
  3. 256 balanced H2H games vs frozen Stage-1 `SFT v4` anchor
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.encoding import MOVE_VOCAB_SIZE, encode_board, encode_legal_mask, index_to_move
from data.puzzles import load_puzzles_jsonl, split_puzzles
from rl.common import load_model_from_checkpoint
from rl.grpo import resolve_amp_dtype
from rl.rollout import evaluate_puzzles
from rl.selfplay import evaluate_vs_anchor, load_start_fens


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: Optional[str] = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MultiPVInRAMLoader:
    """Fast zero-fork vectorized NumPy batch loader for MultiPV soft-target SFT."""

    def __init__(
        self,
        squares: np.ndarray,
        meta: np.ndarray,
        legal_packed: np.ndarray,
        pv_moves: np.ndarray,
        pv_probs: np.ndarray,
        values: np.ndarray,
        indices: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.squares = squares
        self.meta = meta
        self.legal_packed = legal_packed
        self.pv_moves = pv_moves
        self.pv_probs = pv_probs
        self.values = values
        self.indices = indices
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        n = len(self.indices)
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.rng.permutation(self.indices) if self.shuffle else self.indices
        n = len(order)
        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for start in range(0, limit, self.batch_size):
            idx = order[start : start + self.batch_size]
            sq = torch.from_numpy(self.squares[idx].astype(np.int64))
            mt = torch.from_numpy(self.meta[idx].astype(np.float32))
            mk = torch.from_numpy(
                np.unpackbits(self.legal_packed[idx], axis=-1, count=MOVE_VOCAB_SIZE, bitorder="little").astype(bool)
            )
            pm = torch.from_numpy(self.pv_moves[idx].astype(np.int64))
            pp = torch.from_numpy(self.pv_probs[idx].astype(np.float32))
            vl = torch.from_numpy(self.values[idx].astype(np.float32))
            yield sq, mt, mk, pm, pp, vl


def soft_policy_loss_and_metrics(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    pv_moves: torch.Tensor,
    pv_probs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute soft cross-entropy `-sum_k p_SF(a_k) log pi(a_k)` + exact KL(p_SF || pi) +
    Top-1 / Top-5 accuracy vs SF #1 move + policy entropy H.
    """
    logp = F.log_softmax(logits.float(), dim=-1)
    gathered_logp = logp.gather(1, pv_moves)
    soft_ce = -(pv_probs * gathered_logp).sum(dim=-1)

    target_ent = -(pv_probs * torch.log(pv_probs.clamp_min(1e-12))).sum(dim=-1)
    kl = (soft_ce - target_ent).clamp_min(0.0)

    best_move = pv_moves[:, 0]  # pv_moves is sorted descending by win probability
    top1 = (logits.argmax(dim=-1) == best_move).float()
    top5_idx = torch.topk(logits, k=5, dim=-1).indices
    top5 = (top5_idx == best_move.unsqueeze(-1)).any(dim=-1).float()

    probs = torch.where(legal_mask, torch.exp(logp), torch.zeros_like(logp))
    ent = -(probs * torch.where(legal_mask, logp, torch.zeros_like(logp))).sum(dim=-1)

    return soft_ce.mean(), kl.mean(), top1.mean(), top5.mean(), ent.mean()


@torch.inference_mode()
def evaluate_multipv(
    model: nn.Module,
    val_loader: MultiPVInRAMLoader,
    device: torch.device,
    value_loss_coef: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    tot_loss = tot_ce = tot_kl = tot_top1 = tot_top5 = tot_ent = tot_v_mae = 0.0
    total_n = 0
    nb = device.type == "cuda"

    for sq, mt, mk, pm, pp, vl in val_loader:
        bs = sq.size(0)
        sq = sq.to(device, non_blocking=nb)
        mt = mt.to(device, non_blocking=nb)
        mk = mk.to(device, non_blocking=nb)
        pm = pm.to(device, non_blocking=nb)
        pp = pp.to(device, non_blocking=nb)
        vl = vl.to(device, non_blocking=nb)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, values = model(sq, mt, mk)

        soft_ce, kl, top1, top5, ent = soft_policy_loss_and_metrics(logits, mk, pm, pp)
        loss = soft_ce
        if values is not None and value_loss_coef > 0.0:
            v_f = values.float()
            loss = loss + value_loss_coef * F.smooth_l1_loss(v_f, vl)
            tot_v_mae += float((v_f - vl).abs().mean().item()) * bs

        tot_loss += float(loss.item()) * bs
        tot_ce += float(soft_ce.item()) * bs
        tot_kl += float(kl.item()) * bs
        tot_top1 += float(top1.item()) * bs
        tot_top5 += float(top5.item()) * bs
        tot_ent += float(ent.item()) * bs
        total_n += bs

    inv = 1.0 / max(1, total_n)
    return {
        "val_loss": tot_loss * inv,
        "val_soft_ce": tot_ce * inv,
        "val_kl_sf": tot_kl * inv,
        "val_top1": tot_top1 * inv,
        "val_top5": tot_top5 * inv,
        "val_entropy": tot_ent * inv,
        "val_v_mae": tot_v_mae * inv,
    }


def lr_for_step(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_sft_multipv(
    config_path: str | Path,
    init_ckpt: str | Path,
    data_dir: str | Path,
    checkpoint_dir: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
    eval_every_override: Optional[int] = None,
    device_str: Optional[str] = None,
    resume: bool = False,
) -> Dict[str, object]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sft_cfg = cfg["sft"]
    seed = int(sft_cfg.get("seed", 42))
    set_seed(seed)
    device = select_device(device_str)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir = Path(checkpoint_dir or sft_cfg.get("checkpoint_dir", "checkpoints/sft_v4_stage2_multipv"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "sft_base.pt"
    metrics_path = ckpt_dir / "sft_metrics.json"

    # Load entire compact MultiPV dataset into RAM (~550-750 MB for 1.5M positions)
    ddir = Path(data_dir)
    squares = np.load(ddir / "squares.npy")
    meta = np.load(ddir / "meta.npy")
    legal_packed = np.load(ddir / "legal_packed.npy")
    pv_moves = np.load(ddir / "pv_moves.npy")
    pv_probs = np.load(ddir / "pv_probs.npy")
    values = np.load(ddir / "values.npy")

    n_total = len(values)
    val_size = min(int(sft_cfg.get("val_size", 50_000)), max(1, n_total // 10))
    perm = np.random.default_rng(42).permutation(n_total)
    train_idx = perm[:-val_size]
    val_idx = perm[-val_size:]

    batch_size = int(sft_cfg.get("batch_size", 512))
    grad_accum = max(1, int(sft_cfg.get("grad_accum_steps", 2)))
    epochs = int(epochs_override or sft_cfg.get("epochs", 4))
    base_lr = float(sft_cfg.get("lr", 1.0e-4))
    weight_decay = float(sft_cfg.get("weight_decay", 0.01))
    warmup_steps = int(sft_cfg.get("warmup_steps", 200))
    min_lr_ratio = float(sft_cfg.get("min_lr_ratio", 0.1))
    grad_clip = float(sft_cfg.get("grad_clip", 1.0))
    value_loss_coef = float(sft_cfg.get("value_loss_coef", 1.5))
    eval_every = int(eval_every_override or sft_cfg.get("eval_every", 500))

    train_loader = MultiPVInRAMLoader(
        squares, meta, legal_packed, pv_moves, pv_probs, values,
        indices=train_idx, batch_size=batch_size, shuffle=True, drop_last=True, seed=seed,
    )
    val_loader = MultiPVInRAMLoader(
        squares, meta, legal_packed, pv_moves, pv_probs, values,
        indices=val_idx, batch_size=batch_size, shuffle=False, drop_last=False, seed=seed,
    )

    # Optional 1k held-out puzzles & 256g H2H vs Stage-1 SFT v4 anchor
    val_puzzles = []
    puz_path = sft_cfg.get("eval_puzzles_path")
    if puz_path and Path(puz_path).exists():
        loaded_p = load_puzzles_jsonl(puz_path)
        val_puzzles = loaded_p if len(loaded_p) <= 1000 else split_puzzles(loaded_p, val_size=1000, seed=42)[1]

    eval_fens = []
    fens_path = sft_cfg.get("eval_fens_path")
    if fens_path and Path(fens_path).exists():
        all_fens = load_start_fens(fens_path)
        eval_n = int(sft_cfg.get("eval_h2h_positions", 64))
        if len(all_fens) > eval_n:
            erng = random.Random(seed + 999)
            eval_fens = [chess.STARTING_FEN, chess.STARTING_FEN] + erng.sample(all_fens, eval_n - 2)

    model = load_model_from_checkpoint(init_ckpt, device=device, use_value_head=True)
    anchor = load_model_from_checkpoint(init_ckpt, device=device, use_value_head=True) if eval_fens else None
    if anchor is not None:
        anchor.eval()
        for p in anchor.parameters():
            p.requires_grad_(False)

    use_amp, amp_dtype = resolve_amp_dtype("auto", device) if device.type == "cuda" else (False, torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = steps_per_epoch * epochs

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        history = list(ckpt.get("history", []))
        print(
            f"[MultiPV-SFT] Resumed from {latest_path} at epoch {start_epoch}, step {global_step} "
            f"(best_val_loss={best_val_loss:.4f})",
            flush=True,
        )

    print(
        f"[MultiPV-SFT] Device={device} | AMP={use_amp} ({amp_dtype}) | Batch={batch_size}x{grad_accum}={batch_size*grad_accum} | "
        f"Params={model.num_parameters():,} | Train={len(train_idx):,} | Val={len(val_idx):,} | "
        f"Epochs={epochs} ({total_steps:,} opt steps) | LR={base_lr:.1e}",
        flush=True,
    )

    def _save_ckpt(path: Path, ep: int) -> None:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model.config.__dict__,
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": ep,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "history": history,
            },
            path,
        )

    def _run_eval(ep: int, train_loss_avg: float, elapsed: float, run_h2h: bool) -> None:
        nonlocal best_val_loss
        val_m = evaluate_multipv(model, val_loader, device, value_loss_coef, use_amp, amp_dtype)
        rec: Dict[str, float] = {
            "epoch": float(ep),
            "global_step": float(global_step),
            "train_loss": train_loss_avg,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_sec": elapsed,
            **val_m,
        }

        puz_str = ""
        if val_puzzles:
            puz_m = evaluate_puzzles(model, val_puzzles, device=device)
            for k, v in puz_m.items():
                rec[f"puz_{k}"] = v
            puz_str = (
                f" | Puzzles={puz_m['eval_solve_rate']*100:.1f}% "
                f"(<1200={puz_m.get('eval_solve_<1200', 0.0)*100:.0f}% "
                f"12-16={puz_m.get('eval_solve_1200-1599', 0.0)*100:.0f}% "
                f"16-20={puz_m.get('eval_solve_1600-1999', 0.0)*100:.0f}% "
                f"2000+={puz_m.get('eval_solve_2000+', 0.0)*100:.0f}%)"
            )

        h2h_str = ""
        if run_h2h and anchor is not None and eval_fens:
            h2h = evaluate_vs_anchor(
                learner=model, anchor=anchor, eval_fens=eval_fens,
                device=device, temperature=0.20, max_plies=0, use_amp=use_amp, amp_dtype=amp_dtype,
            )
            rec.update(h2h)
            h2h_str = f" | vs SFTv4: {h2h['eval_score_pct']:.1f}% (Elo {h2h['eval_elo_delta']:+.1f})"

        history.append(rec)
        is_best = val_m["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_m["val_loss"]
            _save_ckpt(best_path, ep)
        _save_ckpt(latest_path, ep)
        with open(metrics_path, "w", encoding="utf-8") as mf:
            json.dump(history, mf, indent=2)

        tag = " [BEST]" if is_best else ""
        print(
            f"Step {global_step:05d} (Ep {ep}/{epochs}) ({elapsed:.1f}s) | "
            f"train={train_loss_avg:.4f} val={val_m['val_loss']:.4f} kl_sf={val_m['val_kl_sf']:.4f} | "
            f"top1={val_m['val_top1']*100:.2f}% top5={val_m['val_top5']*100:.2f}% "
            f"H={val_m['val_entropy']:.2f} v_mae={val_m['val_v_mae']:.4f}{puz_str}{h2h_str}{tag}",
            flush=True,
        )

    nb = device.type == "cuda"
    for ep in range(start_epoch + 1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_cnt = 0
        t_ep = time.perf_counter()

        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}", leave=False)
        for mb_idx, (sq, mt, mk, pm, pp, vl) in enumerate(pbar, start=1):
            sq = sq.to(device, non_blocking=nb)
            mt = mt.to(device, non_blocking=nb)
            mk = mk.to(device, non_blocking=nb)
            pm = pm.to(device, non_blocking=nb)
            pp = pp.to(device, non_blocking=nb)
            vl = vl.to(device, non_blocking=nb)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, values = model(sq, mt, mk)

            soft_ce, _, _, _, _ = soft_policy_loss_and_metrics(logits, mk, pm, pp)
            loss = soft_ce
            if values is not None and value_loss_coef > 0.0:
                loss = loss + value_loss_coef * F.smooth_l1_loss(values.float(), vl)

            scaled_loss = loss / grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            run_loss += float(loss.item())
            run_cnt += 1

            if mb_idx % grad_accum == 0:
                global_step += 1
                cur_lr = lr_for_step(global_step, total_steps, base_lr, warmup_steps, min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if global_step % 20 == 0:
                    pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{cur_lr:.2e}")

                if eval_every > 0 and global_step % eval_every == 0:
                    _run_eval(ep, run_loss / max(1, run_cnt), time.perf_counter() - t_ep, run_h2h=False)
                    model.train()

        _run_eval(ep, run_loss / max(1, run_cnt), time.perf_counter() - t_ep, run_h2h=True)

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "metrics_path": str(metrics_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 Soft MultiPV Stockfish Distillation Trainer.")
    parser.add_argument("--config", type=str, default="configs/sft_v4_stage2_multipv.yaml")
    parser.add_argument("--init-ckpt", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    res = train_sft_multipv(
        config_path=args.config,
        init_ckpt=args.init_ckpt,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs_override=args.epochs,
        eval_every_override=args.eval_every,
        device_str=args.device,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
