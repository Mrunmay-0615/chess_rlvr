"""
Unified Stage 2 RLVR Post-Training Script for PPO, GRPO, and DAPO.

All three algorithms fork identically from the same `sft_base.pt` checkpoint and share:
  - Identical Lichess puzzle train/val splits
  - Identical verifiable reward engine
  - Identical ELO-bucketed greedy puzzle evaluation & JSON metric logging

Example:
  python scripts/train_rl.py --algo dapo --config configs/rl_dapo.yaml \
      --sft-ckpt /kaggle/working/checkpoints/sft_base/sft_base.pt \
      --puzzles-path /kaggle/working/data/puzzles_100k.jsonl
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

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.puzzles import ChessPuzzle, DEFAULT_PUZZLE_URL, build_puzzle_cache, load_puzzles_jsonl, split_puzzles
from rl.common import load_model_from_checkpoint, save_rl_checkpoint
from rl.dapo import DAPOConfig, DAPOTrainer, filter_active_groups_and_advantages
from rl.grpo import GRPOConfig, GRPOTrainer
from rl.ppo import PPOConfig, PPOTrainer
from rl.rewards import PuzzleRewardVerifier
from rl.rollout import RolloutBatch, collect_puzzle_rollouts, concat_rollout_batches, evaluate_puzzles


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


def _sample_puzzles(rng: random.Random, pool: List[ChessPuzzle], k: int) -> List[ChessPuzzle]:
    if len(pool) >= k:
        return rng.sample(pool, k)
    return [rng.choice(pool) for _ in range(k)]


def _collect_dapo_dynamic_batch(
    model,
    train_puzzles: List[ChessPuzzle],
    rng: random.Random,
    target_active_groups: int,
    group_size: int,
    device: torch.device,
    temperature: float,
    verifier: PuzzleRewardVerifier,
    max_rounds: int = 4,
) -> RolloutBatch:
    """
    DAPO Dynamic Sampling collector: keeps sampling puzzle groups until at least
    `target_active_groups` non-zero-variance groups are collected (up to `max_rounds`).
    """
    batches: List[RolloutBatch] = []
    active_groups_so_far = 0
    grp_offset = 0
    ep_offset = 0

    for _ in range(max_rounds):
        needed = max(4, target_active_groups - active_groups_so_far)
        chunk = _sample_puzzles(rng, train_puzzles, needed)
        batch = collect_puzzle_rollouts(
            model=model,
            puzzles=chunk,
            group_size=group_size,
            device=device,
            temperature=temperature,
            verifier=verifier,
            group_id_offset=grp_offset,
            episode_id_offset=ep_offset,
        )
        batches.append(batch)
        grp_offset += batch.num_groups
        ep_offset += len(batch.episode_returns)

        _, _, zero_frac = filter_active_groups_and_advantages(batch, dynamic_sampling=True)
        active_groups_so_far += int(round(batch.num_groups * (1.0 - zero_frac)))
        if active_groups_so_far >= target_active_groups:
            break

    return batches[0] if len(batches) == 1 else concat_rollout_batches(batches)


def train_rl(
    algo: str,
    config_path: str | Path,
    sft_ckpt: str | Path,
    puzzles_path: str | Path,
    checkpoint_dir: Optional[str | Path] = None,
    total_steps_override: Optional[int] = None,
    device_str: Optional[str] = None,
    resume: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    algo = algo.lower()
    assert algo in ("ppo", "grpo", "dapo"), f"Unknown algo: {algo}"
    set_seed(seed)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rl_cfg = cfg["rl"]
    algo_cfg = cfg[algo]

    total_steps = total_steps_override or int(rl_cfg["total_steps"])
    puzzles_per_step = int(rl_cfg["puzzles_per_step"])
    group_size = int(rl_cfg["group_size"])
    temperature = float(rl_cfg.get("temperature", 1.0))
    partial_credit = float(rl_cfg.get("partial_credit", 0.0))
    eval_every = int(rl_cfg.get("eval_every", 25))
    log_every = int(rl_cfg.get("log_every", 1 if total_steps <= 500 else 50))
    val_size = int(rl_cfg.get("val_size", 500))
    max_dynamic_rounds = int(rl_cfg.get("max_dynamic_rounds", 4))
    ckpt_dir = Path(checkpoint_dir or rl_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(device_str)
    print(f"[RLVR:{algo.upper()}] Device={device} | Steps={total_steps} | SFT={sft_ckpt} | Checkpoints={ckpt_dir}")

    # Auto-build puzzle cache if path doesn't exist yet and source URL is in config
    puzzles_file = Path(puzzles_path)
    if not puzzles_file.exists():
        puzzle_src = cfg.get("puzzles", {}).get("source", DEFAULT_PUZZLE_URL)
        max_puz = int(cfg.get("puzzles", {}).get("max_puzzles", 250_000))
        print(f"[RLVR:{algo.upper()}] Caching {max_puz:,} puzzles from {puzzle_src} -> {puzzles_file}")
        build_puzzle_cache(source=puzzle_src, output_path=puzzles_file, max_puzzles=max_puz)

    all_puzzles = load_puzzles_jsonl(puzzles_file)
    train_puzzles, val_puzzles = split_puzzles(all_puzzles, val_size=val_size, seed=seed)
    print(f"[RLVR:{algo.upper()}] Puzzles: {len(train_puzzles):,} train | {len(val_puzzles):,} val")

    use_value_head = algo == "ppo"
    model = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=use_value_head)

    ref_model = None
    if algo in ("ppo", "grpo") and float(algo_cfg.get("kl_coef", 0.0)) > 0.0:
        ref_model = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=False)

    if algo == "ppo":
        trainer = PPOTrainer(model, ref_model, PPOConfig(**algo_cfg), device=device)
    elif algo == "grpo":
        trainer = GRPOTrainer(model, ref_model, GRPOConfig(**algo_cfg), device=device)
    else:
        trainer = DAPOTrainer(model, DAPOConfig(**algo_cfg), device=device)

    base_lr = float(algo_cfg.get("lr", 5e-5))
    min_lr_ratio = float(rl_cfg.get("min_lr_ratio", 0.1))

    verifier = PuzzleRewardVerifier(partial_credit=partial_credit)
    rng = random.Random(seed)
    history: List[Dict[str, float]] = []

    best_path = ckpt_dir / f"{algo}_best.pt"
    latest_path = ckpt_dir / f"{algo}_latest.pt"
    start_step = 1
    best_eval_solve = 0.0

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0)) + 1
        history = list(ckpt.get("history", []))
        evals = [r["eval_solve_rate"] for r in history if "eval_solve_rate" in r]
        best_eval_solve = max(evals) if evals else 0.0
        print(f"[RLVR:{algo.upper()}] Resumed from {latest_path} at step {start_step} (best_eval={best_eval_solve*100:.2f}%)")
    else:
        # Step 0 baseline eval (exact SFT starting point)
        base_eval = evaluate_puzzles(model, val_puzzles, device=device)
        base_row: Dict[str, float] = {"step": 0.0, **base_eval}
        history.append(base_row)
        best_eval_solve = base_eval["eval_solve_rate"]
        print(f"[Step 0000] SFT baseline eval_solve={best_eval_solve*100:.2f}% | {base_eval}")
        save_rl_checkpoint(best_path, model, trainer.optimizer, step=0, algo=algo, metrics_history=history)

    for step in range(start_step, total_steps + 1):
        t0 = time.perf_counter()

        # Cosine LR decay from base_lr -> base_lr * min_lr_ratio
        progress = min(1.0, (step - 1) / max(1, total_steps - 1))
        cur_lr = base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = cur_lr

        if algo == "dapo" and bool(algo_cfg.get("dynamic_sampling", True)):
            batch = _collect_dapo_dynamic_batch(
                model=model,
                train_puzzles=train_puzzles,
                rng=rng,
                target_active_groups=puzzles_per_step,
                group_size=group_size,
                device=device,
                temperature=temperature,
                verifier=verifier,
                max_rounds=max_dynamic_rounds,
            )
        else:
            chunk = _sample_puzzles(rng, train_puzzles, puzzles_per_step)
            batch = collect_puzzle_rollouts(
                model=model,
                puzzles=chunk,
                group_size=group_size,
                device=device,
                temperature=temperature,
                verifier=verifier,
            )

        stats = trainer.update(batch)
        elapsed = time.perf_counter() - t0
        row: Dict[str, float] = {"step": float(step), "lr": cur_lr, "step_sec": elapsed, **stats}

        do_eval = (step % eval_every == 0) or (step == total_steps)
        if do_eval:
            eval_metrics = evaluate_puzzles(model, val_puzzles, device=device)
            row.update(eval_metrics)
            if eval_metrics["eval_solve_rate"] >= best_eval_solve:
                best_eval_solve = eval_metrics["eval_solve_rate"]
                save_rl_checkpoint(best_path, model, trainer.optimizer, step=step, algo=algo, metrics_history=history)
            save_rl_checkpoint(latest_path, model, trainer.optimizer, step=step, algo=algo, metrics_history=history)

        history.append(row)
        if do_eval or step % log_every == 0:
            with open(ckpt_dir / f"{algo}_metrics.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

            eval_str = f" | eval_solve={row['eval_solve_rate']*100:.2f}%" if "eval_solve_rate" in row else ""
            zg_str = f" | zero_grp={row['zero_grad_group_frac']*100:.1f}%" if "zero_grad_group_frac" in row else ""
            print(
                f"[{algo.upper()} {step:05d}/{total_steps:05d}] ({elapsed:.2f}s) "
                f"lr={cur_lr:.1e} | rew={row['mean_reward']:+.3f} | train_solve={row['solve_rate']*100:.1f}% | "
                f"H={row['entropy']:.2f}{zg_str}{eval_str}",
                flush=True,
            )

    return {
        "algo": algo,
        "best_eval_solve": best_eval_solve,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 RLVR Trainer (PPO / GRPO / DAPO).")
    parser.add_argument("--algo", type=str, required=True, choices=["ppo", "grpo", "dapo"])
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--sft-ckpt", type=str, required=True)
    parser.add_argument("--puzzles-path", type=str, required=True)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rl(
        algo=args.algo,
        config_path=args.config,
        sft_ckpt=args.sft_ckpt,
        puzzles_path=args.puzzles_path,
        checkpoint_dir=args.checkpoint_dir,
        total_steps_override=args.total_steps,
        device_str=args.device,
        resume=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
