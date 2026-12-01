"""
Stage 1 SFT / Behavior Cloning trainer for ChessTransformer.

Features:
  - Auto-selects CUDA / MPS / CPU with AMP (bf16 on Ampere+, fp16+GradScaler on T4/P100)
  - Legal-move masked cross-entropy loss + Top-1 & Top-5 validation accuracy
  - AdamW (no decay on biases/LayerNorm/embeddings) + linear warmup + cosine decay
  - Full checkpointing (`latest.pt` + best `sft_base.pt`) with `--resume` support
  - Logs `sft_metrics.json` for ablation plots and the live web dashboard
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

try:
    from tqdm import tqdm
except ImportError:
    class _DummyPbar:
        def __init__(self, iterable=None, **kwargs):
            self._it = iterable

        def __iter__(self):
            return iter(self._it) if self._it is not None else iter(())

        def set_postfix(self, **kwargs):
            pass

    def tqdm(iterable=None, **kwargs):
        return _DummyPbar(iterable, **kwargs)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.encoding import MOVE_VOCAB_SIZE
from data.lichess_sft import make_train_val_datasets
from models.chess_transformer import ChessTransformer, ChessTransformerConfig


def unpack_legal_mask_tensor(packed: torch.Tensor, bit_shifts: torch.Tensor) -> torch.Tensor:
    """Vectorized bit-unpack on GPU/CPU: (B, 235) uint8 -> (B, MOVE_VOCAB_SIZE) bool."""
    if packed.dtype == torch.bool:
        return packed
    unpacked = ((packed.unsqueeze(-1) >> bit_shifts) & 1).bool()
    return unpacked.reshape(packed.size(0), -1)[:, :MOVE_VOCAB_SIZE]


class FastInRAMBatchLoader:
    """
    Zero-fork vectorized batch iterator over a preloaded ChessSFTDataset.
    Replaces per-sample Python __getitem__ + multiprocessing IPC with a single
    vectorized NumPy gather per batch, cutting CPU dataloading overhead to ~2 ms/batch
    while keeping RAM usage to 1x dataset size (no worker fork duplication).
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        pin_memory: bool = False,
        seed: int = 42,
    ) -> None:
        self.ds = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.pin_memory = pin_memory
        self.rng = np.random.default_rng(seed)
        self.n = len(dataset)

    def __len__(self) -> int:
        if self.drop_last:
            return self.n // self.batch_size
        return math.ceil(self.n / self.batch_size)

    def __iter__(self):
        if self.ds.indices is not None:
            order = self.ds.indices.copy()
        else:
            order = np.arange(self.n, dtype=np.int64)
        if self.shuffle:
            self.rng.shuffle(order)

        limit = (self.n // self.batch_size) * self.batch_size if self.drop_last else self.n
        for start in range(0, limit, self.batch_size):
            idx = order[start : start + self.batch_size]
            sq = torch.from_numpy(self.ds.squares[idx].astype(np.int64, copy=False))
            meta = torch.from_numpy(self.ds.meta[idx].astype(np.float32, copy=False))
            if self.ds.return_packed_mask:
                mask = torch.from_numpy(np.ascontiguousarray(self.ds.legal_packed[idx]))
            else:
                bits = np.unpackbits(self.ds.legal_packed[idx], axis=1)[:, :MOVE_VOCAB_SIZE]
                mask = torch.from_numpy(bits.astype(np.bool_, copy=False))
            target = torch.from_numpy(self.ds.targets[idx].astype(np.int64, copy=False))
            if self.pin_memory:
                sq = sq.pin_memory()
                meta = meta.pin_memory()
                mask = mask.pin_memory()
                target = target.pin_memory()
            if self.ds.values is not None:
                val = torch.from_numpy(self.ds.values[idx].astype(np.float32, copy=False))
                if self.pin_memory:
                    val = val.pin_memory()
                yield sq, meta, mask, target, val
            else:
                yield sq, meta, mask, target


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


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "embed" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate(
    model: ChessTransformer,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    bit_shifts: torch.Tensor,
    value_loss_coef: float = 0.0,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_v_mae = 0.0
    total_top1 = 0
    total_top5 = 0
    total_entropy = 0.0
    total_samples = 0
    has_val_targets = False

    for batch in val_loader:
        if len(batch) == 5:
            sq, meta, mask, target, val_target = batch
            val_target = val_target.to(device, non_blocking=True)
            has_val_targets = True
        else:
            sq, meta, mask, target = batch
            val_target = None

        sq = sq.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        mask = unpack_legal_mask_tensor(mask.to(device, non_blocking=True), bit_shifts)
        target = target.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, values = model(sq, meta, mask)
            loss = F.cross_entropy(logits, target)
            if val_target is not None and values is not None and value_loss_coef > 0.0:
                loss = loss + value_loss_coef * F.smooth_l1_loss(values.float(), val_target)

        bsz = target.size(0)
        total_loss += loss.item() * bsz
        total_samples += bsz
        if val_target is not None and values is not None:
            total_v_mae += (values.float() - val_target).abs().sum().item()

        top1 = logits.argmax(dim=-1)
        total_top1 += (top1 == target).sum().item()

        k = min(5, logits.size(-1))
        top5 = logits.topk(k=k, dim=-1).indices
        total_top5 += (top5 == target.unsqueeze(-1)).any(dim=-1).sum().item()

        probs = F.softmax(logits.float(), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).sum().item()
        total_entropy += entropy

    denom = max(1, total_samples)
    out = {
        "val_loss": total_loss / denom,
        "val_top1": total_top1 / denom,
        "val_top5": total_top5 / denom,
        "val_entropy": total_entropy / denom,
    }
    if has_val_targets and model.value_head is not None:
        out["val_v_mae"] = total_v_mae / denom
    return out


def save_checkpoint(
    path: Path,
    model: ChessTransformer,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    history: List[Dict[str, float]],
    end_of_epoch: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "end_of_epoch": end_of_epoch,
        "best_val_loss": best_val_loss,
        "history": history,
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def train_sft(
    config_path: str | Path,
    data_dir: str | Path,
    checkpoint_dir: Optional[str | Path] = None,
    init_ckpt: Optional[str | Path] = None,
    value_loss_coef: Optional[float] = None,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    grad_accum_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    num_workers: int = 2,
    val_fraction: float = 0.02,
    eval_every: int = 0,
    device_str: Optional[str] = None,
    resume: bool = False,
    seed: int = 42,
) -> Dict[str, object]:
    set_seed(seed)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = ChessTransformerConfig(**cfg["model"])
    sft_cfg = cfg["sft"]

    batch_size = batch_size_override or int(sft_cfg["batch_size"])
    grad_accum_steps = max(1, int(grad_accum_override or sft_cfg.get("grad_accum_steps", 1)))
    lr = lr_override or float(sft_cfg["lr"])
    weight_decay = float(sft_cfg.get("weight_decay", 0.01))
    epochs = epochs_override or int(sft_cfg["epochs"])
    warmup_steps = int(sft_cfg.get("warmup_steps", 500))
    grad_clip = float(sft_cfg.get("grad_clip", 1.0))
    v_loss_coef = float(value_loss_coef if value_loss_coef is not None else sft_cfg.get("value_loss_coef", 1.0))
    ckpt_dir = Path(checkpoint_dir or sft_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda"
    # Use native bf16 only on Ampere+ (SM >= 8.0); T4 (SM 7.5) is ~3x faster in native fp16
    if use_amp and torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = torch.float16

    print(
        f"[SFT] Device: {device} | AMP: {use_amp} ({amp_dtype if use_amp else 'fp32'}) | "
        f"Batch: {batch_size}x{grad_accum_steps}={batch_size * grad_accum_steps} | "
        f"Data: {data_dir} | Checkpoints: {ckpt_dir}"
    )

    bit_shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
    train_ds, val_ds = make_train_val_datasets(
        data_dir,
        val_fraction=val_fraction,
        seed=seed,
        preload_ram=True,
        return_packed_mask=True,
    )
    pin_mem = device.type == "cuda"
    train_loader = FastInRAMBatchLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= batch_size,
        pin_memory=pin_mem,
        seed=seed,
    )
    val_loader = FastInRAMBatchLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_mem,
        seed=seed,
    )

    model = ChessTransformer(model_cfg).to(device)
    print(f"[SFT] Model params: {model.num_parameters():,} | Train: {len(train_ds):,} | Val: {len(val_ds):,}")

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "sft_base.pt"
    if resume and latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"])
        global_step = int(ckpt["global_step"])
        if ckpt.get("end_of_epoch", True):
            start_epoch += 1
        best_val_loss = float(ckpt["best_val_loss"])
        history = list(ckpt.get("history", []))
        print(
            f"[SFT] Resumed from {latest_path} at epoch {start_epoch} "
            f"step {global_step} (best_val_loss={best_val_loss:.4f})"
        )
    elif init_ckpt is not None and Path(init_ckpt).exists():
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
        print(
            f"[SFT] Warm-started weights from {init_ckpt} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
    total_steps = max(1, epochs * steps_per_epoch)

    def _run_eval_and_save(epoch_idx: int, train_loss_val: float, elapsed_sec: float, cur_lr_val: float, end_of_epoch: bool) -> None:
        nonlocal best_val_loss
        val_metrics = evaluate(
            model,
            val_loader,
            device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            bit_shifts=bit_shifts,
            value_loss_coef=v_loss_coef,
        )
        row: Dict[str, float] = {
            "epoch": float(epoch_idx + 1),
            "global_step": float(global_step),
            "train_loss": train_loss_val,
            "val_loss": val_metrics["val_loss"],
            "val_top1": val_metrics["val_top1"],
            "val_top5": val_metrics["val_top5"],
            "val_entropy": val_metrics["val_entropy"],
            "lr": cur_lr_val,
            "epoch_sec": elapsed_sec,
        }
        if "val_v_mae" in val_metrics:
            row["val_v_mae"] = val_metrics["val_v_mae"]
        history.append(row)

        is_best = val_metrics["val_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["val_loss"]
            save_checkpoint(best_path, model, optimizer, scaler, epoch_idx, global_step, best_val_loss, history, end_of_epoch=end_of_epoch)

        save_checkpoint(latest_path, model, optimizer, scaler, epoch_idx, global_step, best_val_loss, history, end_of_epoch=end_of_epoch)
        with open(ckpt_dir / "sft_metrics.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        sample = model.predict_move(chess.Board(), temperature=0.0, top_k=3, device=device)
        top3_str = ", ".join(f"{m['uci']}:{m['prob']:.2f}" for m in sample["top_moves"])
        v_str = f" | v_mae={val_metrics['val_v_mae']:.4f}" if "val_v_mae" in val_metrics else ""
        best_tag = " [BEST]" if is_best else ""
        tag = f"Epoch {epoch_idx + 1:02d}/{epochs:02d}" if end_of_epoch else f"Step {global_step:06d} (Ep {epoch_idx + 1})"
        print(
            f"{tag} ({elapsed_sec:.1f}s) | "
            f"train_loss={train_loss_val:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"top1={val_metrics['val_top1']*100:.2f}% | top5={val_metrics['val_top5']*100:.2f}% | "
            f"H={val_metrics['val_entropy']:.2f}{v_str} | start_top3=[{top3_str}]{best_tag}",
            flush=True,
        )
        model.train()

    for epoch in range(start_epoch, epochs):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_samples = 0
        window_loss = 0.0
        window_samples = 0
        t_win = t0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
        n_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        cur_lr = get_cosine_lr(global_step, total_steps, warmup_steps, lr)
        for batch_idx, batch in enumerate(pbar):
            is_step_boundary = ((batch_idx + 1) % grad_accum_steps == 0) or (batch_idx + 1 == n_batches)

            if len(batch) == 5:
                sq, meta, mask, target, val_target = batch
                val_target = val_target.to(device, non_blocking=True)
            else:
                sq, meta, mask, target = batch
                val_target = None

            sq = sq.to(device, non_blocking=True)
            meta = meta.to(device, non_blocking=True)
            mask = unpack_legal_mask_tensor(mask.to(device, non_blocking=True), bit_shifts)
            target = target.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits, values = model(sq, meta, mask)
                loss = F.cross_entropy(logits, target)
                if val_target is not None and values is not None and v_loss_coef > 0.0:
                    loss = loss + v_loss_coef * F.smooth_l1_loss(values.float(), val_target)

            loss_scaled = loss / grad_accum_steps
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            bsz = target.size(0)
            running_loss += loss.item() * bsz
            running_samples += bsz
            window_loss += loss.item() * bsz
            window_samples += bsz

            if is_step_boundary:
                cur_lr = get_cosine_lr(global_step, total_steps, warmup_steps, lr)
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
                global_step += 1
                pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{cur_lr:.2e}")

                if eval_every > 0 and global_step % eval_every == 0:
                    _run_eval_and_save(
                        epoch,
                        window_loss / max(1, window_samples),
                        time.perf_counter() - t_win,
                        cur_lr,
                        end_of_epoch=False,
                    )
                    window_loss = 0.0
                    window_samples = 0
                    t_win = time.perf_counter()

        _run_eval_and_save(
            epoch,
            running_loss / max(1, running_samples),
            time.perf_counter() - t0,
            cur_lr,
            end_of_epoch=True,
        )

    return {
        "best_val_loss": best_val_loss,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChessTransformer via SFT / Behavior Cloning.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs/sft_small.yaml"))
    parser.add_argument("--data-dir", type=str, required=True, help="Directory created by data/lichess_sft.py or lichess_eval_sft.py")
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--init-ckpt", type=str, default=None, help="Optional checkpoint to warm-start weights (strict=False)")
    parser.add_argument("--value-loss-coef", type=float, default=None, help="Weight for value head Smooth-L1 loss when values.npy exists")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=0, help="Evaluate & checkpoint every N steps (0 = end of epoch only)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_sft(
        config_path=args.config,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        init_ckpt=args.init_ckpt,
        value_loss_coef=args.value_loss_coef,
        epochs_override=args.epochs,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum_steps,
        lr_override=args.lr,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        eval_every=args.eval_every,
        device_str=args.device,
        resume=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
