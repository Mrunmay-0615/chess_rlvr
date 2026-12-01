"""
Iterative DPO Trainer on On-Policy Chess Blunder Pairs (Tactical Puzzles + Stockfish Eval DB).

Each round (~90s on Colab T4 for 38.4M SFT v4):
  1. Harvests live mistakes from the current policy across leak-free train puzzles
     and (when available) Stockfish depth>=18 train positions.
  2. Runs 1 on-policy DPO epoch with NLL anchor + SFT value-head anchor.
  3. Evaluates on 256 balanced real games vs frozen SFT anchor + 1,000 held-out puzzles.

Example:
  python scripts/train_dpo.py \
      --config configs/rl_dpo_v4.yaml \
      --sft-ckpt checkpoints/sft_v4_38m/sft_base.pt \
      --checkpoint-dir checkpoints/rl_dpo_v4 \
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
from rl.dpo import (
    DPOConfig,
    DPOTrainer,
    concat_dpo_batches,
    harvest_eval_db_blunders,
    harvest_puzzle_blunders,
)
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


def lr_for_round(rnd: int, total_rounds: int, base_lr: float, warmup_rounds: int, min_lr_ratio: float) -> float:
    if warmup_rounds > 0 and rnd <= warmup_rounds:
        return base_lr * (rnd / warmup_rounds)
    progress = min(1.0, (rnd - warmup_rounds) / max(1, total_rounds - warmup_rounds))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_iterative_dpo(
    config_path: str | Path,
    sft_ckpt: str | Path,
    init_ckpt: Optional[str | Path] = None,
    puzzles_path: Optional[str | Path] = None,
    eval_db_dir: Optional[str | Path] = None,
    fens_path: Optional[str | Path] = None,
    checkpoint_dir: Optional[str | Path] = None,
    rounds_override: Optional[int] = None,
    device_str: Optional[str] = None,
    resume: bool = False,
) -> Dict[str, object]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    iter_cfg = cfg["iterative_dpo"]
    dpo_cfg = DPOConfig(**dict(cfg["dpo"]))

    seed = int(iter_cfg.get("seed", 42))
    set_seed(seed)
    rng = random.Random(seed)
    device = select_device(device_str)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir = Path(checkpoint_dir or iter_cfg.get("checkpoint_dir", "checkpoints/rl_dpo_v4"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "dpo_latest.pt"
    best_path = ckpt_dir / "dpo_best.pt"
    metrics_path = ckpt_dir / "dpo_metrics.json"

    # Leak-free puzzle split (exact same seed=42, val_size=1000 as benchmark)
    resolved_puz = Path(puzzles_path or iter_cfg.get("puzzles_path", "data/puzzles_100k.jsonl"))
    all_puzzles = load_puzzles_jsonl(resolved_puz)
    val_puz_size = int(iter_cfg.get("val_puzzles_size", 1000))
    train_puzzles, val_puzzles = split_puzzles(all_puzzles, val_size=val_puz_size, seed=42)

    # Held-out balanced real-game eval FENs (exact same split as PPO/GRPO/DQN)
    resolved_fens = Path(fens_path or iter_cfg.get("fens_path", "data/rl_start_fens.jsonl"))
    all_fens = load_start_fens(resolved_fens) if resolved_fens.exists() else []
    eval_n = int(iter_cfg.get("eval_positions", 128))
    if len(all_fens) > eval_n:
        eval_rng = random.Random(seed + 999)
        eval_indices = set(eval_rng.sample(range(len(all_fens)), eval_n - 2))
        eval_fens = [chess.STARTING_FEN, chess.STARTING_FEN] + [all_fens[i] for i in sorted(eval_indices)]
    else:
        eval_fens = [chess.STARTING_FEN] * max(2, eval_n)

    resolved_db = eval_db_dir or iter_cfg.get("eval_db_dir")
    has_eval_db = bool(resolved_db) and (Path(resolved_db) / "targets.npy").exists()

    learner_init_path = init_ckpt if init_ckpt is not None else sft_ckpt
    learner = load_model_from_checkpoint(learner_init_path, device=device, use_value_head=None)
    anchor = load_model_from_checkpoint(sft_ckpt, device=device, use_value_head=None)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)

    trainer = DPOTrainer(model=learner, ref_model=anchor, config=dpo_cfg, device=device)
    use_amp, amp_dtype = (
        resolve_amp_dtype(dpo_cfg.amp_dtype, device) if dpo_cfg.use_amp else (False, torch.float32)
    )

    start_round = 1
    best_eval_score = -1.0
    history: List[Dict[str, float]] = []

    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        learner.load_state_dict(ckpt["model_state_dict"], strict=True)
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_round = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
        for row in history:
            if "eval_score_pct" in row:
                best_eval_score = max(best_eval_score, float(row["eval_score_pct"]))
        print(
            f"[Iter-DPO] Resumed from {latest_path} at round {start_round - 1} "
            f"(best_eval_score={best_eval_score:.1f}%)",
            flush=True,
        )

    total_rounds = int(rounds_override or iter_cfg.get("total_rounds", 20))
    puzzles_per_round = int(iter_cfg.get("puzzles_per_round", 25_000))
    sf_samples_per_round = int(iter_cfg.get("sf_samples_per_round", 40_000)) if has_eval_db else 0
    eval_every = int(iter_cfg.get("eval_every", 1))
    eval_temp = float(iter_cfg.get("eval_temperature", 0.20))
    warmup_rounds = int(iter_cfg.get("warmup_rounds", 2))
    min_lr_ratio = float(iter_cfg.get("min_lr_ratio", 0.15))

    print(
        f"[Iter-DPO] Device={device} | AMP={use_amp} ({amp_dtype}) | Params={learner.num_parameters():,} | "
        f"TrainPuzzles={len(train_puzzles):,} ({puzzles_per_round:,}/rnd) | "
        f"EvalDB={'YES (' + str(sf_samples_per_round) + '/rnd)' if has_eval_db else 'NO'} | "
        f"Beta={dpo_cfg.beta} | NLL={dpo_cfg.nll_coef} | ValAnchor={dpo_cfg.value_anchor_coef} | LR={dpo_cfg.lr:.1e}",
        flush=True,
    )

    for rnd in range(start_round, total_rounds + 1):
        cur_lr = lr_for_round(rnd, total_rounds, dpo_cfg.lr, warmup_rounds, min_lr_ratio)
        for pg in trainer.optimizer.param_groups:
            pg["lr"] = cur_lr

        # 1. Harvest live blunders from current policy
        t0 = time.perf_counter()
        sample_n = min(puzzles_per_round, len(train_puzzles))
        sampled_puzzles = rng.sample(train_puzzles, sample_n)
        puz_batch, puz_stats = harvest_puzzle_blunders(
            model=learner,
            puzzles=sampled_puzzles,
            device=device,
            batch_size=dpo_cfg.batch_size,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        batches = [puz_batch]
        sf_stats: Dict[str, float] = {}
        if has_eval_db and sf_samples_per_round > 0:
            sf_batch, sf_stats = harvest_eval_db_blunders(
                model=learner,
                eval_db_dir=resolved_db,
                num_samples=sf_samples_per_round,
                rng=rng,
                device=device,
                batch_size=dpo_cfg.batch_size,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            batches.append(sf_batch)

        combined = concat_dpo_batches(batches)
        harvest_sec = time.perf_counter() - t0

        # 2. DPO preference update on harvested blunder pairs
        t1 = time.perf_counter()
        upd_metrics = trainer.update(combined)
        update_sec = time.perf_counter() - t1

        record: Dict[str, float] = {
            "round": float(rnd),
            "lr": cur_lr,
            "pairs": float(len(combined)),
            "harvest_sec": harvest_sec,
            "update_sec": update_sec,
            **puz_stats,
            **sf_stats,
            **upd_metrics,
        }

        # 3. Dual eval: 256 balanced games vs SFT anchor + 1,000 held-out puzzles
        if rnd % eval_every == 0 or rnd == total_rounds:
            t_eval = time.perf_counter()
            eval_res = evaluate_vs_anchor(
                learner=learner,
                anchor=anchor,
                eval_fens=eval_fens,
                device=device,
                temperature=eval_temp,
                max_plies=0,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            puz_res = evaluate_puzzles(learner, val_puzzles, device=device)
            eval_sec = time.perf_counter() - t_eval

            record.update(eval_res)
            record["eval_sec"] = eval_sec
            for k, v in puz_res.items():
                record[f"puz_{k}"] = v

            is_best = eval_res["eval_score_pct"] > best_eval_score
            if is_best:
                best_eval_score = eval_res["eval_score_pct"]
                save_rl_checkpoint(best_path, learner, trainer.optimizer, rnd, "iterative_dpo", history + [record])
            save_rl_checkpoint(latest_path, learner, trainer.optimizer, rnd, "iterative_dpo", history + [record])

            tag = " [BEST]" if is_best else ""
            vram_str = ""
            if device.type == "cuda":
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                vram_str = f" vram={peak_gb:.2f}GB"
            sf_miss_str = f" sf_miss={sf_stats['sf_miss_rate']*100:.1f}%" if sf_stats else ""
            print(
                f"[EVAL] Round {rnd:02d}/{total_rounds:02d} (harv={harvest_sec:.1f}s upd={update_sec:.1f}s eval={eval_sec:.1f}s) | "
                f"pairs={len(combined):,} (puz_miss={puz_stats['puzzle_miss_rate']*100:.1f}%{sf_miss_str}) | "
                f"dpo={upd_metrics['dpo_loss']:.3f} acc={upd_metrics['pref_acc']*100:.1f}% KL={upd_metrics['kl']:.3f} H={upd_metrics['entropy']:.2f} | "
                f"vs SFT: {eval_res['eval_score_pct']:.1f}% (Elo {eval_res['eval_elo_delta']:+.1f}) | "
                f"Puzzles={puz_res['eval_solve_rate']*100:.1f}% "
                f"(<1200={puz_res.get('eval_solve_<1200', 0.0)*100:.0f}% "
                f"12-16={puz_res.get('eval_solve_1200-1599', 0.0)*100:.0f}% "
                f"16-20={puz_res.get('eval_solve_1600-1999', 0.0)*100:.0f}% "
                f"2000+={puz_res.get('eval_solve_2000+', 0.0)*100:.0f}%){vram_str}{tag}",
                flush=True,
            )

        history.append(record)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    if not best_path.exists():
        save_rl_checkpoint(best_path, learner, trainer.optimizer, total_rounds, "iterative_dpo", history)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {
        "best_eval_score_pct": best_eval_score,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "metrics_path": str(metrics_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative DPO Trainer on Chess Blunder Pairs.")
    parser.add_argument("--config", type=str, default="configs/rl_dpo_v4.yaml")
    parser.add_argument("--sft-ckpt", type=str, required=True)
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--puzzles-path", type=str, default=None)
    parser.add_argument("--eval-db-dir", type=str, default=None)
    parser.add_argument("--fens-path", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    res = train_iterative_dpo(
        config_path=args.config,
        sft_ckpt=args.sft_ckpt,
        init_ckpt=args.init_ckpt,
        puzzles_path=args.puzzles_path,
        eval_db_dir=args.eval_db_dir,
        fens_path=args.fens_path,
        checkpoint_dir=args.checkpoint_dir,
        rounds_override=args.rounds,
        device_str=args.device,
        resume=args.resume,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
