"""
Full-Game Self-Play GRPO Trainer for Chess RLVR (SFT v2 -> RLVR).

Starts from `sft_base.pt` (SFT v2), rolls out G full games per starting position
against a frozen opponent league, and optimizes end-of-game win/draw/loss (+1/0/-1)
using critic-free GRPO with Schulman k3 KL regularization to the frozen SFT anchor.

Mixed-precision training note:
  Model parameters and AdamW optimizer states ALWAYS remain in FP32.
  `torch.amp.autocast` runs forward/backward matmuls in bf16 (Ampere+) or fp16 + GradScaler (T4),
  while policy log_softmax, importance ratios, and KL remain in FP32.

Example:
  python scripts/train_selfplay_rl.py \
      --config configs/rl_selfplay_grpo.yaml \
      --sft-ckpt checkpoints/sft_v2/sft_base.pt \
      --fens-path data/rl_start_fens.jsonl \
      --checkpoint-dir checkpoints/rl_grpo_v2 \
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
from rl.grpo import GRPOConfig, GRPOTrainer, resolve_amp_dtype
from rl.ppo import PPOConfig, PPOTrainer
from rl.rollout import evaluate_puzzles
from rl.selfplay import (
    OpponentLeague,
    collect_selfplay_rollouts,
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


def train_selfplay_grpo(
    config_path: str | Path,
    sft_ckpt: str | Path,
    algo: Optional[str] = None,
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
    resolved_algo = (algo or ("ppo" if "ppo" in cfg else "grpo")).lower()
    if resolved_algo == "ppo":
        algo_cfg = PPOConfig(**dict(cfg["ppo"]))
        prefix = "ppo"
    else:
        algo_cfg = GRPOConfig(**dict(cfg["grpo"]))
        prefix = "grpo"

    seed = int(sp_cfg.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)
    device = select_device(device_str)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir = Path(checkpoint_dir or sp_cfg.get("checkpoint_dir", f"checkpoints/rl_{prefix}_v3"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / f"{prefix}_latest.pt"
    best_path = ckpt_dir / f"{prefix}_best.pt"
    metrics_path = ckpt_dir / f"{prefix}_metrics.json"

    # Load balanced starting FEN book + reserve a deterministic held-out eval FEN set
    resolved_fens = Path(fens_path or sp_cfg.get("fens_path", "data/rl_start_fens.jsonl"))
    all_fens = load_start_fens(resolved_fens) if resolved_fens.exists() else []
    eval_n = int(sp_cfg.get("eval_positions", 20))
    if len(all_fens) > eval_n:
        eval_rng = random.Random(seed + 999)
        eval_indices = set(eval_rng.sample(range(len(all_fens)), eval_n - 2))
        eval_fens = [chess.STARTING_FEN, chess.STARTING_FEN] + [all_fens[i] for i in sorted(eval_indices)]
        train_fens = [fen for i, fen in enumerate(all_fens) if i not in eval_indices]
    else:
        eval_fens = [chess.STARTING_FEN] * max(2, eval_n)
        train_fens = all_fens

    # Optional Tactical-Curriculum FEN pool (leak-free train puzzles)
    resolved_tac = tactical_fens_path or sp_cfg.get("tactical_fens_path")
    tactical_pool = (
        load_tactical_fens(Path(resolved_tac))
        if resolved_tac and Path(resolved_tac).exists()
        else []
    )
    tactical_frac = float(sp_cfg.get("tactical_frac", 0.0)) if tactical_pool else 0.0
    tactical_stages = sp_cfg.get("tactical_curriculum_stages")

    # Optional held-out 1,000-puzzle benchmark for live tactical tracking at [EVAL]
    eval_puzzles_path = sp_cfg.get("eval_puzzles_path")
    val_puzzles = []
    if eval_puzzles_path and Path(eval_puzzles_path).exists():
        loaded_puz = load_puzzles_jsonl(eval_puzzles_path)
        eval_puz_n = int(sp_cfg.get("eval_puzzles_size", 1000))
        if len(loaded_puz) > eval_puz_n:
            _, val_puzzles = split_puzzles(loaded_puz, val_size=eval_puz_n, seed=42)
        else:
            val_puzzles = loaded_puz

    # Load learner & frozen SFT anchor.
    # For PPO: require & train value_head (anchored to SFT v3's Stockfish value head).
    # For GRPO: preserve any trained value_head frozen inside the checkpoint for MCTS.
    learner_init_path = init_ckpt if init_ckpt is not None else sft_ckpt
    use_vh = True if resolved_algo == "ppo" else None
    learner = load_model_from_checkpoint(learner_init_path, device=device, use_value_head=use_vh)
    if resolved_algo != "ppo" and learner.value_head is not None:
        for p in learner.value_head.parameters():
            p.requires_grad_(False)
    anchor = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=use_vh)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    if resolved_algo == "ppo":
        trainer = PPOTrainer(model=learner, ref_model=anchor, config=algo_cfg, device=device)
    else:
        trainer = GRPOTrainer(model=learner, ref_model=anchor, config=algo_cfg, device=device)
    use_amp, amp_dtype = (
        resolve_amp_dtype(algo_cfg.amp_dtype, device) if algo_cfg.use_amp else (False, torch.float32)
    )

    league = OpponentLeague(
        anchor_model=anchor,
        max_snapshots=int(sp_cfg.get("league_max_snapshots", 5)),
        latest_prob=float(sp_cfg.get("league_latest_prob", 0.50)),
        older_prob=float(sp_cfg.get("league_older_prob", 0.30)),
        anchor_prob=float(sp_cfg.get("league_anchor_prob", 0.20)),
    )

    start_step = 1
    best_eval_score = -1.0
    history: List[Dict[str, float]] = []

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        learner.load_state_dict(ckpt["model_state_dict"], strict=True)
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
        for row in history:
            if "eval_score_pct" in row:
                best_eval_score = max(best_eval_score, float(row["eval_score_pct"]))
        league.add_snapshot(learner, device)
        print(
            f"[SelfPlay-GRPO] Resumed from {latest_path} at step {start_step - 1} "
            f"(best_eval_score={best_eval_score:.1f}%)",
            flush=True,
        )
    elif init_ckpt is not None:
        league.add_snapshot(learner, device)
        print(
            f"[SelfPlay-GRPO] Initialized weights-only from {init_ckpt} (fresh optimizer, anchor={sft_ckpt})",
            flush=True,
        )

    total_steps = int(total_steps_override or sp_cfg.get("total_steps", 500))
    pos_per_step = int(sp_cfg.get("positions_per_step", 16))
    group_size = int(sp_cfg.get("group_size", 8))
    max_plies = int(sp_cfg.get("max_plies", 0))
    move1_frac = float(sp_cfg.get("move1_frac", 0.30))
    learner_temp = float(sp_cfg.get("learner_temperature", 0.80))
    opp_temp = float(sp_cfg.get("opponent_temperature", 0.50))
    opp_top_k = int(sp_cfg.get("opponent_top_k", 0))
    trunc_mat_scale = float(sp_cfg.get("truncation_material_scale", 0.0))
    opp_update_every = int(sp_cfg.get("opponent_update_every", 25))
    opp_promote_score = float(sp_cfg.get("opponent_promote_score_pct", 0.0))
    opp_promote_window = max(1, int(sp_cfg.get("opponent_promote_window", 5)))
    opp_promote_min_steps = max(1, int(sp_cfg.get("opponent_promote_min_steps", 10)))
    eval_every = int(sp_cfg.get("eval_every", 25))
    eval_temp = float(sp_cfg.get("eval_temperature", 0.20))
    log_every = int(sp_cfg.get("log_every", 5))
    warmup_steps = int(sp_cfg.get("warmup_steps", 15))
    min_lr_ratio = float(sp_cfg.get("min_lr_ratio", 0.1))

    from rl.stockfish_critic import StockfishCritic

    sf_critic: Optional[StockfishCritic] = None
    sf_adv_w = float(getattr(algo_cfg, "sf_adv_weight", 0.0))
    sf_val_w = float(getattr(algo_cfg, "sf_val_weight", 0.0))
    if resolved_algo == "ppo" and (sf_adv_w > 0.0 or sf_val_w > 0.0):
        sf_critic = StockfishCritic(
            stockfish_path=str(sp_cfg.get("stockfish_path", "auto")),
            depth=int(sp_cfg.get("sf_depth", 6)),
            nodes=int(sp_cfg.get("sf_nodes", 0)),
            num_workers=int(sp_cfg.get("sf_workers", 0)),
        )

    param_dtype = next(learner.parameters()).dtype
    tag_upper = resolved_algo.upper()
    tac_info = (
        f" | TacticalFENs={len(tactical_pool):,} ({tactical_frac*100:.0f}%)"
        if tactical_pool and tactical_frac > 0.0
        else ""
    )
    topk_info = f" | OppTopK={opp_top_k}" if opp_top_k > 0 else ""
    gate_info = (
        f" | OppGate>={opp_promote_score:.0f}% (win={opp_promote_window}, min={opp_promote_min_steps})"
        if opp_promote_score > 0.0
        else ""
    )
    sf_info = (
        f" | SF-Critic(d={sf_critic.depth}, w={sf_critic.num_workers}, adv={sf_adv_w:.2f}, val={sf_val_w:.2f})"
        if sf_critic is not None
        else ""
    )
    print(
        f"[SelfPlay-{tag_upper}] Device={device} | AMP={use_amp} ({amp_dtype}) | MasterWeights={param_dtype} | "
        f"Params={learner.num_parameters():,} | TrainFENs={len(train_fens):,}{tac_info}{topk_info}{gate_info}{sf_info} | "
        f"Games/step={pos_per_step}x{group_size}={pos_per_step * group_size} | "
        f"MaxPlies={max_plies} | KL={algo_cfg.kl_coef} | LR={algo_cfg.lr:.1e}",
        flush=True,
    )

    recent_scores: List[float] = []
    steps_since_opp_update = 0

    for step in range(start_step, total_steps + 1):
        cur_lr = lr_for_step(step, total_steps, algo_cfg.lr, warmup_steps, min_lr_ratio)
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = cur_lr

        t0 = time.perf_counter()
        tac_max_rating = resolve_tactical_max_rating(step, tactical_stages) if tactical_pool else None
        positions = sample_start_positions(
            rng,
            train_fens,
            pos_per_step,
            move1_frac=move1_frac,
            tactical_pool=tactical_pool if tactical_frac > 0.0 else None,
            tactical_frac=tactical_frac,
            tactical_max_rating=tac_max_rating,
        )
        batch, sp_stats = collect_selfplay_rollouts(
            learner=learner,
            league=league,
            start_positions=positions,
            group_size=group_size,
            device=device,
            rng=rng,
            max_plies=max_plies,
            learner_temperature=learner_temp,
            opponent_temperature=opp_temp,
            opponent_top_k=opp_top_k,
            truncation_material_scale=trunc_mat_scale,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            sf_critic=sf_critic,
        )
        rollout_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        upd_metrics = trainer.update(batch)
        update_sec = time.perf_counter() - t1

        record: Dict[str, float] = {
            "step": float(step),
            "lr": cur_lr,
            "rollout_sec": rollout_sec,
            "update_sec": update_sec,
            **sp_stats.to_dict(),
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
                save_rl_checkpoint(best_path, learner, trainer.optimizer, step, f"{prefix}_selfplay", history + [record])
            save_rl_checkpoint(latest_path, learner, trainer.optimizer, step, f"{prefix}_selfplay", history + [record])

            tag = " [BEST]" if is_best else ""
            print(
                f"[EVAL] Step {step:04d}/{total_steps:04d} ({eval_sec:.1f}s) | "
                f"vs SFT: score={eval_res['eval_score_pct']:.1f}% (Elo {eval_res['eval_elo_delta']:+.1f}) | "
                f"W={eval_res['eval_win_rate']*100:.1f}% D={eval_res['eval_draw_rate']*100:.1f}% "
                f"L={eval_res['eval_loss_rate']*100:.1f}% (trunc={eval_res['eval_trunc_rate']*100:.1f}%) | "
                f"KL={upd_metrics['kl']:.4f} H={upd_metrics['entropy']:.2f}{puz_str}{tag}",
                flush=True,
            )

        recent_scores.append(float(record["score_pct"]))
        if len(recent_scores) > opp_promote_window:
            recent_scores.pop(0)
        steps_since_opp_update += 1

        if opp_promote_score > 0.0:
            avg_recent = sum(recent_scores) / len(recent_scores)
            if (
                steps_since_opp_update >= opp_promote_min_steps
                and len(recent_scores) >= opp_promote_window
                and avg_recent >= opp_promote_score
            ):
                league.add_snapshot(learner, device)
                steps_since_opp_update = 0
                recent_scores.clear()
                print(
                    f"[League] Promoted snapshot at step {step} "
                    f"(avg_{opp_promote_window}={avg_recent:.1f}% >= {opp_promote_score:.1f}%, "
                    f"pool={len(league.snapshots)} + SFT anchor)",
                    flush=True,
                )
        elif step % opp_update_every == 0:
            league.add_snapshot(learner, device)
            steps_since_opp_update = 0
            print(f"[League] Added snapshot at step {step} (pool={len(league.snapshots)} + SFT anchor)", flush=True)

        history.append(record)
        if step % log_every == 0 or step == 1 or step == total_steps:
            vram_str = ""
            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                vram_str = f" vram={peak_gb:.2f}GB"
            extra_str = (
                f"v_loss={record['value_loss']:.3f}"
                if "value_loss" in record
                else f"zero_grp={record.get('zero_grad_group_frac', 0.0)*100:.0f}%"
            )
            sf_str = (
                f" sf_d={sp_stats.mean_sf_delta:+.3f} blund={sp_stats.blunder_rate*100:.1f}%({sp_stats.sf_eval_sec:.1f}s)"
                if sf_critic is not None
                else ""
            )
            print(
                f"Step {step:04d}/{total_steps:04d} | score={record['score_pct']:5.1f}% "
                f"(W/D/L/T={sp_stats.wins}/{sp_stats.draws}/{sp_stats.losses}/{sp_stats.truncated}) | "
                f"plies={record['avg_plies']:.1f} moves={int(record['num_steps'])} | "
                f"kl={record['kl']:.4f} H={record['entropy']:.2f} clip={record['clip_frac']:.2f} "
                f"{extra_str}{sf_str} | roll={rollout_sec:.1f}s upd={update_sec:.1f}s{vram_str} lr={cur_lr:.2e}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    if sf_critic is not None:
        sf_critic.close()

    if not best_path.exists():
        save_rl_checkpoint(best_path, learner, trainer.optimizer, total_steps, f"{prefix}_selfplay", history)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {
        "best_eval_score_pct": best_eval_score,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "metrics_path": str(metrics_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Game Self-Play RL Trainer (GRPO / PPO+GAE).")
    parser.add_argument("--config", type=str, default="configs/rl_selfplay_grpo.yaml")
    parser.add_argument("--algo", type=str, default=None, choices=["grpo", "ppo"], help="Auto-detected from config if omitted")
    parser.add_argument("--sft-ckpt", type=str, required=True)
    parser.add_argument(
        "--init-ckpt",
        type=str,
        default=None,
        help="Optional RL checkpoint to load model weights ONLY (fresh optimizer, keeps --sft-ckpt as KL/eval anchor).",
    )
    parser.add_argument("--fens-path", type=str, default=None)
    parser.add_argument("--tactical-fens-path", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    result = train_selfplay_grpo(
        config_path=args.config,
        sft_ckpt=args.sft_ckpt,
        algo=args.algo,
        init_ckpt=args.init_ckpt,
        fens_path=args.fens_path,
        tactical_fens_path=args.tactical_fens_path,
        checkpoint_dir=args.checkpoint_dir,
        total_steps_override=args.total_steps,
        device_str=args.device,
        resume=args.resume,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
