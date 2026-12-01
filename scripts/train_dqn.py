"""
Off-Policy Pretrained Dueling Double-DQN Trainer (Negamax TD + Replay Buffer) for Chess RLVR.

Starts directly from `sft_base.pt` (SFT v4 Policy + Value), plays fast batched self-play
games (storing BOTH White & Black transitions into a 150k bit-packed replay buffer), and
trains via 1-step Negamax Double-DQN + 25% FIDE outcome grounding + gentle SFT KL/value anchors.

Example:
  python scripts/train_dqn.py \
      --config configs/rl_dqn_v4.yaml \
      --sft-ckpt checkpoints/sft_v4_38m/sft_base.pt \
      --checkpoint-dir checkpoints/rl_dqn_v4 \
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

from data.puzzles import load_puzzles_jsonl, split_puzzles
from rl.common import load_model_from_checkpoint, save_rl_checkpoint
from rl.dqn import ChessReplayBuffer, DQNConfig, DQNTrainer, collect_dqn_selfplay
from rl.grpo import resolve_amp_dtype
from rl.rollout import evaluate_puzzles
from rl.selfplay import (
    evaluate_vs_anchor,
    load_start_fens,
    load_tactical_fens,
    resolve_tactical_max_rating,
    sample_start_positions,
)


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


def lr_for_step(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_dqn(
    config_path: str | Path,
    sft_ckpt: str | Path,
    init_ckpt: Optional[str | Path] = None,
    fens_path: Optional[str | Path] = None,
    tactical_fens_path: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    total_steps_override: Optional[int] = None,
    device_str: Optional[str] = None,
    resume: bool = False,
) -> Dict[str, object]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sp_cfg = cfg["selfplay"]
    dqn_cfg = DQNConfig(**dict(cfg["dqn"]))

    seed = int(sp_cfg.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)
    device = select_device(device_str)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir = Path(checkpoint_dir or sp_cfg.get("checkpoint_dir", "checkpoints/rl_dqn_v4"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "dqn_latest.pt"
    best_path = ckpt_dir / "dqn_best.pt"
    metrics_path = ckpt_dir / "dqn_metrics.json"

    # Load balanced starting FENs + deterministic held-out eval FENs
    resolved_fens = Path(fens_path or sp_cfg.get("fens_path", "data/rl_start_fens.jsonl"))
    all_fens = load_start_fens(resolved_fens) if resolved_fens.exists() else []
    eval_n = int(sp_cfg.get("eval_positions", 128))
    if len(all_fens) > eval_n:
        eval_rng = random.Random(seed + 999)
        eval_indices = set(eval_rng.sample(range(len(all_fens)), eval_n - 2))
        eval_fens = [chess.STARTING_FEN, chess.STARTING_FEN] + [all_fens[i] for i in sorted(eval_indices)]
        train_fens = [fen for i, fen in enumerate(all_fens) if i not in eval_indices]
    else:
        eval_fens = [chess.STARTING_FEN] * max(2, eval_n)
        train_fens = all_fens

    resolved_tac = tactical_fens_path or sp_cfg.get("tactical_fens_path")
    tactical_pool = (
        load_tactical_fens(Path(resolved_tac))
        if resolved_tac and Path(resolved_tac).exists()
        else []
    )
    tactical_frac = float(sp_cfg.get("tactical_frac", 0.0)) if tactical_pool else 0.0
    tactical_stages = sp_cfg.get("tactical_curriculum_stages")

    eval_puzzles_path = sp_cfg.get("eval_puzzles_path")
    val_puzzles = []
    if eval_puzzles_path and Path(eval_puzzles_path).exists():
        loaded_puz = load_puzzles_jsonl(eval_puzzles_path)
        eval_puz_n = int(sp_cfg.get("eval_puzzles_size", 1000))
        if len(loaded_puz) > eval_puz_n:
            _, val_puzzles = split_puzzles(loaded_puz, val_size=eval_puz_n, seed=42)
        else:
            val_puzzles = loaded_puz

    learner_init_path = init_ckpt if init_ckpt is not None else sft_ckpt
    learner = load_model_from_checkpoint(learner_init_path, device=device, use_value_head=True)
    anchor = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=True)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    trainer = DQNTrainer(model=learner, ref_model=anchor, config=dqn_cfg, device=device)
    use_amp, amp_dtype = (
        resolve_amp_dtype(dqn_cfg.amp_dtype, device) if dqn_cfg.use_amp else (False, torch.float32)
    )

    buffer = ChessReplayBuffer(capacity=int(sp_cfg.get("buffer_capacity", 150_000)))
    min_buffer_size = int(sp_cfg.get("min_buffer_size", 8_192))

    start_step = 1
    best_eval_score = -1.0
    history: List[Dict[str, float]] = []

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        learner.load_state_dict(ckpt["model_state_dict"], strict=True)
        trainer.target_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
        for row in history:
            if "eval_score_pct" in row:
                best_eval_score = max(best_eval_score, float(row["eval_score_pct"]))
        print(
            f"[Dueling-DQN] Resumed from {latest_path} at step {start_step - 1} "
            f"(best_eval_score={best_eval_score:.1f}%)",
            flush=True,
        )

    total_steps = int(total_steps_override or sp_cfg.get("total_steps", 300))
    games_per_step = int(sp_cfg.get("games_per_step", 64))
    max_plies = int(sp_cfg.get("max_plies", 0))
    move1_frac = float(sp_cfg.get("move1_frac", 0.25))
    explore_temp = float(sp_cfg.get("explore_temperature", 0.70))
    eps_start = float(sp_cfg.get("epsilon_start", 0.15))
    eps_end = float(sp_cfg.get("epsilon_end", 0.05))
    explore_top_k = int(sp_cfg.get("explore_top_k", 8))
    eval_every = int(sp_cfg.get("eval_every", 20))
    eval_temp = float(sp_cfg.get("eval_temperature", 0.20))
    log_every = int(sp_cfg.get("log_every", 1))
    warmup_steps = int(sp_cfg.get("warmup_steps", 10))
    min_lr_ratio = float(sp_cfg.get("min_lr_ratio", 0.2))

    print(
        f"[Dueling-DQN] Device={device} | AMP={use_amp} ({amp_dtype}) | Params={learner.num_parameters():,} | "
        f"TrainFENs={len(train_fens):,} | TacticalFENs={len(tactical_pool):,} ({tactical_frac*100:.0f}%) | "
        f"Games/step={games_per_step} | Upd/step={dqn_cfg.updates_per_step}x{dqn_cfg.batch_size} | "
        f"BufCap={buffer.capacity:,} | MC={dqn_cfg.mc_weight:.2f} | KL={dqn_cfg.kl_coef} | LR={dqn_cfg.lr:.1e}",
        flush=True,
    )

    # Warm-fill replay buffer before first gradient update
    while len(buffer) < min_buffer_size:
        tac_cap = resolve_tactical_max_rating(start_step, tactical_stages) if tactical_pool else None
        pos = sample_start_positions(
            rng,
            train_fens,
            games_per_step,
            move1_frac=move1_frac,
            tactical_pool=tactical_pool if tactical_frac > 0.0 else None,
            tactical_frac=tactical_frac,
            tactical_max_rating=tac_cap,
        )
        trans, _ = collect_dqn_selfplay(
            model=learner,
            start_fens=[fen for fen, _ in pos],
            device=device,
            rng=rng,
            gamma=dqn_cfg.gamma,
            temperature=explore_temp,
            epsilon=eps_start,
            explore_top_k=explore_top_k,
            max_plies=max_plies,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        buffer.add_batch(**trans)
        print(f"[Dueling-DQN] Warmup replay buffer: {len(buffer):,}/{min_buffer_size:,} transitions", flush=True)

    for step in range(start_step, total_steps + 1):
        cur_lr = lr_for_step(step, total_steps, dqn_cfg.lr, warmup_steps, min_lr_ratio)
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = cur_lr

        frac = min(1.0, (step - 1) / max(1, total_steps - 1))
        cur_eps = eps_start + (eps_end - eps_start) * frac

        t0 = time.perf_counter()
        tac_cap = resolve_tactical_max_rating(step, tactical_stages) if tactical_pool else None
        pos = sample_start_positions(
            rng,
            train_fens,
            games_per_step,
            move1_frac=move1_frac,
            tactical_pool=tactical_pool if tactical_frac > 0.0 else None,
            tactical_frac=tactical_frac,
            tactical_max_rating=tac_cap,
        )
        trans, sp_stats = collect_dqn_selfplay(
            model=learner,
            start_fens=[fen for fen, _ in pos],
            device=device,
            rng=rng,
            gamma=dqn_cfg.gamma,
            temperature=explore_temp,
            epsilon=cur_eps,
            explore_top_k=explore_top_k,
            max_plies=max_plies,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        buffer.add_batch(**trans)
        rollout_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        upd_metrics = trainer.update(buffer)
        update_sec = time.perf_counter() - t1

        record: Dict[str, float] = {
            "step": float(step),
            "lr": cur_lr,
            "epsilon": cur_eps,
            "buffer_size": float(len(buffer)),
            "rollout_sec": rollout_sec,
            "update_sec": update_sec,
            **sp_stats,
            **upd_metrics,
        }

        if step % eval_every == 0 or step == total_steps:
            t_eval = time.perf_counter()
            eval_res = evaluate_vs_anchor(
                learner=learner,
                anchor=anchor,
                eval_fens=eval_fens,
                device=device,
                temperature=eval_temp,
                max_plies=max_plies,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            eval_sec = time.perf_counter() - t_eval
            record.update(eval_res)
            record["eval_sec"] = eval_sec

            puz_str = ""
            if val_puzzles:
                puz_res = evaluate_puzzles(learner, val_puzzles, device=device)
                for k, v in puz_res.items():
                    record[f"puz_{k}"] = v
                puz_str = (
                    f" | Puzzles={puz_res['eval_solve_rate']*100:.1f}% "
                    f"(<1200={puz_res.get('eval_solve_<1200', 0.0)*100:.0f}% "
                    f"12-16={puz_res.get('eval_solve_1200-1599', 0.0)*100:.0f}% "
                    f"16-20={puz_res.get('eval_solve_1600-1999', 0.0)*100:.0f}% "
                    f"2000+={puz_res.get('eval_solve_2000+', 0.0)*100:.0f}%)"
                )

            is_best = eval_res["eval_score_pct"] > best_eval_score
            if is_best:
                best_eval_score = eval_res["eval_score_pct"]
                save_rl_checkpoint(best_path, learner, trainer.optimizer, step, "dueling_dqn", history + [record])
            save_rl_checkpoint(latest_path, learner, trainer.optimizer, step, "dueling_dqn", history + [record])

            tag = " [BEST]" if is_best else ""
            print(
                f"[EVAL] Step {step:04d}/{total_steps:04d} ({eval_sec:.1f}s) | "
                f"vs SFT: score={eval_res['eval_score_pct']:.1f}% (Elo {eval_res['eval_elo_delta']:+.1f}) | "
                f"W={eval_res['eval_win_rate']*100:.1f}% D={eval_res['eval_draw_rate']*100:.1f}% "
                f"L={eval_res['eval_loss_rate']*100:.1f}% (trunc={eval_res['eval_trunc_rate']*100:.1f}%) | "
                f"KL={upd_metrics['kl']:.4f} H={upd_metrics['entropy']:.2f}{puz_str}{tag}",
                flush=True,
            )

        history.append(record)
        if step % log_every == 0 or step == 1 or step == total_steps:
            vram_str = ""
            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                vram_str = f" vram={peak_gb:.2f}GB"
            print(
                f"Step {step:04d}/{total_steps:04d} | buf={len(buffer):6d} (+{int(sp_stats['transitions']):4d}) "
                f"plies={sp_stats['avg_plies']:.1f} dec={sp_stats['decisive_pct']:.0f}% | "
                f"q_loss={upd_metrics['q_loss']:.4f} td_mae={upd_metrics['td_mae']:.3f} v_loss={upd_metrics['v_loss']:.3f} "
                f"kl={upd_metrics['kl']:.4f} H={upd_metrics['entropy']:.2f} | "
                f"roll={rollout_sec:.1f}s upd={update_sec:.1f}s{vram_str} eps={cur_eps:.2f} lr={cur_lr:.2e}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    if not best_path.exists():
        save_rl_checkpoint(best_path, learner, trainer.optimizer, total_steps, "dueling_dqn", history)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {
        "best_eval_score_pct": best_eval_score,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "metrics_path": str(metrics_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Off-Policy Dueling Double-DQN Trainer for Chess RLVR.")
    parser.add_argument("--config", type=str, default="configs/rl_dqn_v4.yaml")
    parser.add_argument("--sft-ckpt", type=str, required=True)
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--fens-path", type=str, default=None)
    parser.add_argument("--tactical-fens-path", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    res = train_dqn(
        config_path=args.config,
        sft_ckpt=args.sft_ckpt,
        init_ckpt=args.init_ckpt,
        fens_path=args.fens_path,
        tactical_fens_path=args.tactical_fens_path,
        checkpoint_dir=args.checkpoint_dir,
        total_steps_override=args.total_steps,
        device_str=args.device,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
