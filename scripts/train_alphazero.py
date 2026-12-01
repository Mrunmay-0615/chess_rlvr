"""
AlphaZero-Style Batched MCTS Self-Play RL Trainer (starting from SFT v3 Policy + Value).

Every iteration:
  1. Rolls out `games_per_iter` (64) full games in parallel using batched PUCT MCTS (48 sims/move)
     with exact FIDE termination rules.
  2. Pushes all `(board, pi_MCTS, z)` transitions into a rolling replay buffer.
  3. Trains Policy Head (CE to pi_MCTS) + Value Head (Smooth-L1 to z) + gentle KL to frozen SFT v3.
  4. Periodically evaluates the raw 1-ply network in a 128-game batched match vs. frozen SFT v3
     and saves `az_best.pt` / `az_latest.pt` / `az_metrics.json`.

Example:
  python scripts/train_alphazero.py \
      --config configs/rl_alphazero.yaml \
      --sft-ckpt checkpoints/sft_v3/sft_base.pt \
      --fens-path data/rl_start_fens.jsonl \
      --checkpoint-dir checkpoints/rl_alphazero_v3 \
      --resume
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import chess
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rl.alphazero import (
    AlphaZeroConfig,
    AlphaZeroReplayBuffer,
    AlphaZeroTrainer,
    collect_alphazero_games,
)
from rl.common import load_model_from_checkpoint, save_rl_checkpoint
from rl.grpo import resolve_amp_dtype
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


def lr_for_iter(it: int, total_iters: int, base_lr: float, warmup_iters: int, min_lr_ratio: float) -> float:
    if warmup_iters > 0 and it <= warmup_iters:
        return base_lr * (it / warmup_iters)
    progress = min(1.0, (it - warmup_iters) / max(1, total_iters - warmup_iters))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def sample_fens(rng: random.Random, fen_book: List[str], n: int, move1_frac: float) -> List[str]:
    n_m1 = int(round(n * move1_frac)) if fen_book else n
    out = [chess.STARTING_FEN] * n_m1
    n_book = n - len(out)
    if n_book > 0 and fen_book:
        if len(fen_book) >= n_book:
            out.extend(rng.sample(fen_book, n_book))
        else:
            out.extend(rng.choice(fen_book) for _ in range(n_book))
    rng.shuffle(out)
    return out


def train_alphazero(
    config_path: str | Path,
    sft_ckpt: str | Path,
    fens_path: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    total_iters_override: Optional[int] = None,
    device_str: Optional[str] = None,
    resume: bool = False,
) -> Dict[str, object]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    az_cfg = cfg["alphazero"]
    tr_cfg = AlphaZeroConfig(**cfg["trainer"])

    seed = int(az_cfg.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    device = select_device(device_str)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir = Path(checkpoint_dir or az_cfg.get("checkpoint_dir", "checkpoints/rl_alphazero_v3"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "az_latest.pt"
    best_path = ckpt_dir / "az_best.pt"
    metrics_path = ckpt_dir / "az_metrics.json"

    resolved_fens = Path(fens_path or az_cfg.get("fens_path", "data/rl_start_fens.jsonl"))
    all_fens = load_start_fens(resolved_fens) if resolved_fens.exists() else []
    eval_n = int(az_cfg.get("eval_positions", 64))
    if len(all_fens) > eval_n:
        eval_rng = random.Random(seed + 777)
        eval_indices = set(eval_rng.sample(range(len(all_fens)), eval_n - 2))
        eval_fens = [chess.STARTING_FEN, chess.STARTING_FEN] + [all_fens[i] for i in sorted(eval_indices)]
        train_fens = [fen for i, fen in enumerate(all_fens) if i not in eval_indices]
    else:
        eval_fens = [chess.STARTING_FEN] * max(2, eval_n)
        train_fens = all_fens

    # Load Policy + Value learner & frozen SFT v3 anchor
    learner = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=True)
    anchor = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=True)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    trainer = AlphaZeroTrainer(model=learner, ref_model=anchor, config=tr_cfg, device=device)
    use_amp, amp_dtype = (
        resolve_amp_dtype(tr_cfg.amp_dtype, device) if tr_cfg.use_amp else (False, torch.float32)
    )
    buffer = AlphaZeroReplayBuffer(capacity=int(az_cfg.get("buffer_capacity", 100_000)))

    start_iter = 1
    best_eval_score = -1.0
    history: List[Dict[str, float]] = []

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        learner.load_state_dict(ckpt["model_state_dict"], strict=True)
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_iter = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
        for row in history:
            if "eval_score_pct" in row:
                best_eval_score = max(best_eval_score, float(row["eval_score_pct"]))
        print(
            f"[AlphaZero] Resumed from {latest_path} at iter {start_iter - 1} "
            f"(best_eval_score={best_eval_score:.1f}%)",
            flush=True,
        )

    total_iters = int(total_iters_override or az_cfg.get("total_iters", 500))
    games_per_iter = int(az_cfg.get("games_per_iter", 64))
    move1_frac = float(az_cfg.get("move1_frac", 0.30))
    num_sims = int(az_cfg.get("num_sims", 48))
    c_puct = float(az_cfg.get("c_puct", 1.5))
    dir_alpha = float(az_cfg.get("dirichlet_alpha", 0.30))
    dir_eps = float(az_cfg.get("dirichlet_eps", 0.25))
    temp_open_plies = int(az_cfg.get("temp_opening_plies", 12))
    temp_open = float(az_cfg.get("temp_opening", 1.0))
    temp_play = float(az_cfg.get("temp_play", 0.25))
    max_plies = int(az_cfg.get("max_plies", 0))
    eval_every = int(az_cfg.get("eval_every", 10))
    eval_temp = float(az_cfg.get("eval_temperature", 0.20))
    warmup_iters = int(az_cfg.get("warmup_iters", 10))
    min_lr_ratio = float(az_cfg.get("min_lr_ratio", 0.2))

    param_dtype = next(learner.parameters()).dtype
    print(
        f"[AlphaZero] Device={device} | AMP={use_amp} ({amp_dtype}) | MasterWeights={param_dtype} | "
        f"Params={learner.num_parameters():,} | Games/iter={games_per_iter} | Sims={num_sims} | "
        f"BufCap={buffer.capacity:,} | KL={tr_cfg.kl_coef} | LR={tr_cfg.lr:.1e}",
        flush=True,
    )

    for it in range(start_iter, total_iters + 1):
        cur_lr = lr_for_iter(it, total_iters, tr_cfg.lr, warmup_iters, min_lr_ratio)
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = cur_lr

        t0 = time.perf_counter()
        batch_fens = sample_fens(rng, train_fens, games_per_iter, move1_frac)
        samples, g_stats = collect_alphazero_games(
            model=learner,
            start_fens=batch_fens,
            device=device,
            rng=rng,
            num_sims=num_sims,
            c_puct=c_puct,
            dirichlet_alpha=dir_alpha,
            dirichlet_eps=dir_eps,
            temp_opening_plies=temp_open_plies,
            temp_opening=temp_open,
            temp_play=temp_play,
            max_plies=max_plies,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        buffer.add(samples)
        sp_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        tr_metrics = trainer.train_steps(buffer, np_rng)
        upd_sec = time.perf_counter() - t1

        record: Dict[str, float] = {
            "iter": float(it),
            "lr": cur_lr,
            "buffer_size": float(len(buffer)),
            "selfplay_sec": sp_sec,
            "update_sec": upd_sec,
            **g_stats.to_dict(),
            **tr_metrics,
        }

        if it % eval_every == 0 or it == total_iters:
            t_ev = time.perf_counter()
            ev_res = evaluate_vs_anchor(
                learner=learner,
                anchor=anchor,
                eval_fens=eval_fens,
                device=device,
                temperature=eval_temp,
                max_plies=max_plies,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            ev_sec = time.perf_counter() - t_ev
            record.update(ev_res)
            record["eval_sec"] = ev_sec

            is_best = ev_res["eval_score_pct"] > best_eval_score
            if is_best:
                best_eval_score = ev_res["eval_score_pct"]
                save_rl_checkpoint(best_path, learner, trainer.optimizer, it, "alphazero", history + [record])
            save_rl_checkpoint(latest_path, learner, trainer.optimizer, it, "alphazero", history + [record])

            tag = " [BEST]" if is_best else ""
            print(
                f"[EVAL] Iter {it:04d}/{total_iters:04d} ({ev_sec:.1f}s) | "
                f"raw vs SFT v3 ({int(ev_res['eval_games'])}g): score={ev_res['eval_score_pct']:.1f}% "
                f"(Elo {ev_res['eval_elo_delta']:+.1f}) | W={ev_res['eval_win_rate']*100:.1f}% "
                f"D={ev_res['eval_draw_rate']*100:.1f}% L={ev_res['eval_loss_rate']*100:.1f}% | "
                f"kl={tr_metrics['kl']:.4f} H={tr_metrics['entropy']:.2f}{tag}",
                flush=True,
            )

        history.append(record)
        vram_str = f" vram={torch.cuda.max_memory_allocated(device)/(1024**3):.2f}GB" if device.type == "cuda" else ""
        print(
            f"Iter {it:04d}/{total_iters:04d} | W/D/B={g_stats.white_wins}/{g_stats.draws}/{g_stats.black_wins} "
            f"plies={record['avg_plies']:.1f} buf={len(buffer):,} | "
            f"p_loss={tr_metrics['policy_loss']:.3f} v_loss={tr_metrics['value_loss']:.3f} "
            f"v_mae={tr_metrics['v_mae']:.3f} kl={tr_metrics['kl']:.4f} H={tr_metrics['entropy']:.2f} | "
            f"sp={sp_sec:.1f}s upd={upd_sec:.1f}s{vram_str} lr={cur_lr:.2e}",
            flush=True,
        )

        if it % eval_every == 0 or it == total_iters:
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    if not best_path.exists():
        save_rl_checkpoint(best_path, learner, trainer.optimizer, total_iters, "alphazero", history)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {
        "best_eval_score_pct": best_eval_score,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "metrics_path": str(metrics_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaZero-Style Batched MCTS Self-Play RL Trainer.")
    parser.add_argument("--config", type=str, default="configs/rl_alphazero.yaml")
    parser.add_argument("--sft-ckpt", type=str, required=True)
    parser.add_argument("--fens-path", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--total-iters", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    res = train_alphazero(
        config_path=args.config,
        sft_ckpt=args.sft_ckpt,
        fens_path=args.fens_path,
        checkpoint_dir=args.checkpoint_dir,
        total_iters_override=args.total_iters,
        device_str=args.device,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
