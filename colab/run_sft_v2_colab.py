"""
One-command Colab Pro runner for Stage 1 SFT v2 (Spatial From-To Transformer + Games & Puzzles).

Usage in a Colab Pro notebook (A100 or L4 GPU):
    from google.colab import drive
    drive.mount('/content/drive')
    %cd /content/drive/MyDrive/chess_rlvr   # or wherever you uploaded/cloned chess_rlvr
    !pip install -q python-chess zstandard pyyaml tqdm
    !python colab/run_sft_v2_colab.py --config configs/sft_v2_colab.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.lichess_sft import build_sft_dataset
from scripts.train_sft import train_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Colab Pro SFT v2 builder + trainer.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/sft_v2_colab.yaml"))
    parser.add_argument("--data-dir", type=str, default=None, help="Override data_dir (e.g. Google Drive cache)")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint_dir (e.g. Drive path)")
    parser.add_argument("--max-positions", type=int, default=None)
    parser.add_argument("--max-puzzle-positions", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--build-only", action="store_true", help="Only build & cache dataset (run on free CPU runtime!)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    data_dir = Path(args.data_dir or data_cfg["data_dir"])
    meta_file = data_dir / "metadata.json"

    if meta_file.exists():
        print(f"[Colab SFT v2] Found cached dataset at {data_dir}, skipping build.")
    else:
        puzzle_src = data_cfg.get("puzzle_source")
        local_puzzle_zst = "/tmp/lichess_puzzles.csv.zst"
        if puzzle_src and str(puzzle_src).startswith("http"):
            print(f"[Colab SFT v2] Fast-downloading puzzle archive via curl -> {local_puzzle_zst}...")
            subprocess.run(["curl", "-sSL", str(puzzle_src), "-o", local_puzzle_zst], check=True)
            puzzle_src = local_puzzle_zst

        print(f"[Colab SFT v2] Building mixed Games + Puzzles SFT dataset at {data_dir}...")
        meta = build_sft_dataset(
            source=data_cfg["source"],
            output_dir=data_dir,
            max_positions=args.max_positions or int(data_cfg["max_positions"]),
            min_elo=int(data_cfg.get("min_elo", 2000)),
            min_base_time=int(data_cfg.get("min_base_time", 180)),
            min_plies=int(data_cfg.get("min_plies", 20)),
            sample_prob=float(data_cfg.get("sample_prob", 0.5)),
            winner_only=bool(data_cfg.get("winner_only", False)),
            puzzle_source=puzzle_src,
            max_puzzle_positions=(
                args.max_puzzle_positions
                if args.max_puzzle_positions is not None
                else int(data_cfg.get("max_puzzle_positions", 500_000))
            ),
            puzzle_min_rating=int(data_cfg.get("puzzle_min_rating", 800)),
            puzzle_max_rating=int(data_cfg.get("puzzle_max_rating", 2400)),
        )
        print("[Colab SFT v2] Dataset built:", json.dumps(meta, indent=2))

    if args.build_only:
        print(f"[Colab SFT v2] --build-only complete! Dataset saved to {data_dir}.")
        return

    result = train_sft(
        config_path=args.config,
        data_dir=data_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs_override=args.epochs,
        num_workers=args.num_workers,
        resume=True,
    )
    print(f"[Colab SFT v2] Done! Best checkpoint: {result['best_checkpoint']} (val_loss={result['best_val_loss']:.4f})")


if __name__ == "__main__":
    main()
