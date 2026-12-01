"""
One-command Kaggle background runner for Stage 1 SFT.

Usage in a Kaggle Notebook (with GPU + Internet enabled, then click "Save & Run All"):
    !git clone <your-repo-url> chess_rlvr_repo
    %cd chess_rlvr_repo/chess_rlvr
    !pip install -q python-chess zstandard pyyaml
    !python kaggle/run_sft_kaggle.py --config configs/sft_kaggle.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.lichess_sft import build_sft_dataset
from scripts.train_sft import train_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Kaggle SFT builder + trainer.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/sft_kaggle.yaml"))
    parser.add_argument("--max-positions", type=int, default=None, help="Override max_positions from config")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    data_dir = Path(data_cfg["data_dir"])
    meta_file = data_dir / "metadata.json"

    if meta_file.exists():
        print(f"[Kaggle] Found cached dataset at {data_dir}, skipping build.")
    else:
        print(f"[Kaggle] Streaming & building SFT dataset at {data_dir}...")
        meta = build_sft_dataset(
            source=data_cfg["source"],
            output_dir=data_dir,
            max_positions=args.max_positions or int(data_cfg["max_positions"]),
            min_elo=int(data_cfg.get("min_elo", 1800)),
            min_base_time=int(data_cfg.get("min_base_time", 180)),
            min_plies=int(data_cfg.get("min_plies", 20)),
            sample_prob=float(data_cfg.get("sample_prob", 0.5)),
            winner_only=bool(data_cfg.get("winner_only", False)),
        )
        print("[Kaggle] Dataset built:", json.dumps(meta, indent=2))

    result = train_sft(
        config_path=args.config,
        data_dir=data_dir,
        epochs_override=args.epochs,
        num_workers=args.num_workers,
        resume=True,
    )
    print(f"[Kaggle] Done! Best checkpoint saved to: {result['best_checkpoint']} (val_loss={result['best_val_loss']:.4f})")


if __name__ == "__main__":
    main()
