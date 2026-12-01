"""
Lichess SFT dataset builder and memory-mapped PyTorch Dataset.

Supports streaming directly from:
  - Remote Lichess `.pgn.zst` URLs (stops early as soon as `max_positions` is reached)
  - Local `.pgn.zst` files
  - Local plain `.pgn` files

Stores positions in compact memory-mapped `.npy` arrays (~357 MB per 1M positions):
  - squares.npy      : uint8   (N, 64)
  - meta.npy         : float32 (N, 14)
  - legal_packed.npy : uint8   (N, ceil(MOVE_VOCAB_SIZE / 8))
  - targets.npy      : uint16  (N,)
"""

from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import chess
import chess.pgn
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from tqdm import tqdm
except ImportError:
    class _DummyPbar:
        def __init__(self, iterable=None, **kwargs):
            self._it = iterable

        def __iter__(self):
            return iter(self._it) if self._it is not None else iter(())

        def update(self, n=1):
            pass

        def close(self):
            pass

    def tqdm(iterable=None, **kwargs):
        return _DummyPbar(iterable, **kwargs)

from data.encoding import (
    META_DIM,
    MOVE_VOCAB_SIZE,
    NUM_SQUARES,
    encode_board,
    encode_legal_mask,
    move_to_index,
)

DEFAULT_LICHESS_URL = (
    "https://database.lichess.org/standard/lichess_db_standard_rated_2023-01.pgn.zst"
)
PACKED_MASK_BYTES = (MOVE_VOCAB_SIZE + 7) // 8


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_base_time_seconds(tc: Optional[str]) -> Optional[int]:
    """Parse PGN TimeControl like '300+0' or '180+2' -> base seconds."""
    if not tc or tc in ("-", "?"):
        return None
    base = tc.split("+", 1)[0]
    return _parse_int(base)


def _passes_game_filter(
    headers: chess.pgn.Headers,
    min_elo: int,
    min_base_time: int,
) -> bool:
    if headers.get("Result", "*") not in ("1-0", "0-1", "1/2-1/2"):
        return False

    white_elo = _parse_int(headers.get("WhiteElo"))
    black_elo = _parse_int(headers.get("BlackElo"))
    if min_elo > 0:
        if white_elo is None or black_elo is None:
            return False
        if white_elo < min_elo or black_elo < min_elo:
            return False

    if min_base_time > 0:
        base_sec = _parse_base_time_seconds(headers.get("TimeControl"))
        if base_sec is not None and base_sec < min_base_time:
            return False

    return True


@contextmanager
def open_pgn_text_stream(source: str) -> Iterator[io.TextIOBase]:
    """Open a local `.pgn`, local `.pgn.zst`, or remote `http(s)://...pgn.zst` as a text stream."""
    is_url = source.startswith("http://") or source.startswith("https://")
    is_zst = source.endswith(".zst")

    if is_zst:
        try:
            import zstandard as zstd
        except ImportError as exc:
            raise ImportError(
                "Reading .pgn.zst requires `zstandard`. Install via `pip install zstandard`."
            ) from exc

        if is_url:
            req = urllib.request.Request(
                source,
                headers={"User-Agent": "chess-rlvr-sft-builder/1.0"},
            )
            raw = urllib.request.urlopen(req, timeout=60)
        else:
            raw = open(source, "rb")

        try:
            dctx = zstd.ZstdDecompressor()
            reader = dctx.stream_reader(raw)
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            try:
                yield text_stream
            finally:
                text_stream.close()
                reader.close()
        finally:
            raw.close()
    else:
        if is_url:
            req = urllib.request.Request(
                source,
                headers={"User-Agent": "chess-rlvr-sft-builder/1.0"},
            )
            raw = urllib.request.urlopen(req, timeout=60)
            try:
                text_stream = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
                try:
                    yield text_stream
                finally:
                    text_stream.close()
            finally:
                raw.close()
        else:
            with open(source, "r", encoding="utf-8", errors="replace") as f:
                yield f


def build_sft_dataset(
    source: str,
    output_dir: str | Path,
    max_positions: int = 500_000,
    min_elo: int = 1800,
    min_base_time: int = 180,
    min_plies: int = 20,
    sample_prob: float = 1.0,
    winner_only: bool = False,
    puzzle_source: Optional[str] = None,
    max_puzzle_positions: int = 0,
    puzzle_min_rating: int = 800,
    puzzle_max_rating: int = 2400,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Stream games from `source` (and optionally tactical puzzles from `puzzle_source`)
    and write memory-mapped `.npy` arrays to `output_dir`.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    total_capacity = max_positions + max(0, max_puzzle_positions)
    squares_mm = np.lib.format.open_memmap(
        out / "squares.npy", mode="w+", dtype=np.uint8, shape=(total_capacity, NUM_SQUARES)
    )
    meta_mm = np.lib.format.open_memmap(
        out / "meta.npy", mode="w+", dtype=np.float32, shape=(total_capacity, META_DIM)
    )
    legal_mm = np.lib.format.open_memmap(
        out / "legal_packed.npy", mode="w+", dtype=np.uint8, shape=(total_capacity, PACKED_MASK_BYTES)
    )
    targets_mm = np.lib.format.open_memmap(
        out / "targets.npy", mode="w+", dtype=np.uint16, shape=(total_capacity,)
    )

    rng = random.Random(seed)
    count = 0
    games_seen = 0
    games_used = 0
    puzzle_positions_added = 0

    pbar = tqdm(total=max_positions, desc="Building SFT game positions", unit="pos")
    with open_pgn_text_stream(source) as stream:
        while count < max_positions:
            game = chess.pgn.read_game(stream)
            if game is None:
                break
            games_seen += 1

            if not _passes_game_filter(game.headers, min_elo=min_elo, min_base_time=min_base_time):
                continue

            moves = list(game.mainline_moves())
            if len(moves) < min_plies:
                continue

            result = game.headers.get("Result", "*")
            games_used += 1
            board = game.board()

            for move in moves:
                if count >= max_positions:
                    break

                keep = True
                if winner_only:
                    if result == "1-0" and board.turn != chess.WHITE:
                        keep = False
                    elif result == "0-1" and board.turn != chess.BLACK:
                        keep = False
                    elif result == "1/2-1/2":
                        keep = False

                if keep and (sample_prob >= 1.0 or rng.random() < sample_prob):
                    if board.is_legal(move):
                        sq, meta = encode_board(board)
                        mask = encode_legal_mask(board)
                        target_idx = move_to_index(move, board.turn)

                        squares_mm[count] = sq.astype(np.uint8)
                        meta_mm[count] = meta
                        legal_mm[count] = np.packbits(mask)
                        targets_mm[count] = target_idx
                        count += 1
                        pbar.update(1)

                board.push(move)

    pbar.close()
    game_positions_added = count

    # Optionally mix tactical puzzle solution moves directly into SFT
    if puzzle_source and max_puzzle_positions > 0:
        import csv
        from data.puzzles import open_puzzle_csv_stream, parse_lichess_puzzle_row

        puz_pbar = tqdm(total=max_puzzle_positions, desc="Adding SFT puzzle positions", unit="pos")
        with open_puzzle_csv_stream(puzzle_source) as pstream:
            reader = csv.DictReader(pstream)
            for row in reader:
                if puzzle_positions_added >= max_puzzle_positions or count >= total_capacity:
                    break
                try:
                    rating = int(row["Rating"])
                    pop = int(row.get("Popularity", 100))
                except (KeyError, ValueError):
                    continue
                if rating < puzzle_min_rating or rating > puzzle_max_rating or pop < 50:
                    continue

                puzzle = parse_lichess_puzzle_row(row, max_agent_moves=5)
                if puzzle is None:
                    continue

                board = chess.Board(puzzle.fen)
                for idx, uci in enumerate(puzzle.moves):
                    if puzzle_positions_added >= max_puzzle_positions or count >= total_capacity:
                        break
                    try:
                        mv = chess.Move.from_uci(uci)
                    except ValueError:
                        break
                    if not board.is_legal(mv):
                        break

                    # Even indices (0, 2, 4, ...) are the agent's tactical solution moves
                    if idx % 2 == 0:
                        sq, meta = encode_board(board)
                        mask = encode_legal_mask(board)
                        target_idx = move_to_index(mv, board.turn)

                        squares_mm[count] = sq.astype(np.uint8)
                        meta_mm[count] = meta
                        legal_mm[count] = np.packbits(mask)
                        targets_mm[count] = target_idx
                        count += 1
                        puzzle_positions_added += 1
                        puz_pbar.update(1)

                    board.push(mv)
        puz_pbar.close()

    # Flush memmaps; if fewer than total_capacity were found, trim arrays cleanly on disk
    squares_mm.flush()
    meta_mm.flush()
    legal_mm.flush()
    targets_mm.flush()
    del squares_mm, meta_mm, legal_mm, targets_mm

    if count < total_capacity:
        for fname in ("squares.npy", "meta.npy", "legal_packed.npy", "targets.npy"):
            path = out / fname
            arr = np.load(path)[:count].copy()
            np.save(path, arr)

    metadata: Dict[str, object] = {
        "num_positions": count,
        "game_positions": game_positions_added,
        "puzzle_positions": puzzle_positions_added,
        "games_seen": games_seen,
        "games_used": games_used,
        "source": source,
        "puzzle_source": puzzle_source,
        "min_elo": min_elo,
        "min_base_time": min_base_time,
        "min_plies": min_plies,
        "sample_prob": sample_prob,
        "winner_only": winner_only,
        "move_vocab_size": MOVE_VOCAB_SIZE,
        "packed_mask_bytes": PACKED_MASK_BYTES,
    }
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


class ChessSFTDataset(Dataset):
    """
    Fast PyTorch Dataset for SFT training.

    When `preload_ram=True`, loads the compact arrays into RAM (~1.7 GB for 5M positions)
    to eliminate random disk/mmap I/O bottlenecks on Colab/Kaggle.
    Returns packed `legal_packed` (uint8, 235 bytes) so bit-unpacking can run vectorized on GPU.
    """

    def __init__(
        self,
        data_dir: str | Path,
        indices: Optional[np.ndarray] = None,
        preload_ram: bool = False,
        return_packed_mask: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir)
        mmap_mode = None if preload_ram else "r"
        self.squares = np.load(self.data_dir / "squares.npy", mmap_mode=mmap_mode)
        self.meta = np.load(self.data_dir / "meta.npy", mmap_mode=mmap_mode)
        self.legal_packed = np.load(self.data_dir / "legal_packed.npy", mmap_mode=mmap_mode)
        self.targets = np.load(self.data_dir / "targets.npy", mmap_mode=mmap_mode)
        val_path = self.data_dir / "values.npy"
        self.values = np.load(val_path, mmap_mode=mmap_mode) if val_path.exists() else None
        self.has_values = self.values is not None

        self.total_len = len(self.targets)
        self.indices = indices
        self.return_packed_mask = return_packed_mask

    def __len__(self) -> int:
        return len(self.indices) if self.indices is not None else self.total_len

    def __getitem__(self, idx: int):
        real_idx = int(self.indices[idx]) if self.indices is not None else idx
        sq = torch.from_numpy(np.array(self.squares[real_idx], dtype=np.int64))
        meta = torch.from_numpy(np.array(self.meta[real_idx], dtype=np.float32))
        if self.return_packed_mask:
            mask = torch.from_numpy(np.array(self.legal_packed[real_idx], dtype=np.uint8))
        else:
            mask_bits = np.unpackbits(self.legal_packed[real_idx], count=MOVE_VOCAB_SIZE).astype(np.bool_)
            mask = torch.from_numpy(mask_bits)
        target = torch.tensor(int(self.targets[real_idx]), dtype=torch.long)
        if self.values is not None:
            val = torch.tensor(float(self.values[real_idx]), dtype=torch.float32)
            return sq, meta, mask, target, val
        return sq, meta, mask, target


def make_train_val_datasets(
    data_dir: str | Path,
    val_fraction: float = 0.02,
    seed: int = 42,
    preload_ram: bool = False,
    return_packed_mask: bool = False,
) -> Tuple[ChessSFTDataset, ChessSFTDataset]:
    """Create deterministic train/val split sharing underlying arrays when preloaded."""
    base = ChessSFTDataset(
        data_dir, preload_ram=preload_ram, return_packed_mask=return_packed_mask
    )
    n = len(base)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_fraction))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    # Share loaded arrays between train and val so RAM isn't duplicated
    train_ds = object.__new__(ChessSFTDataset)
    train_ds.__dict__.update(base.__dict__)
    train_ds.indices = train_idx

    val_ds = object.__new__(ChessSFTDataset)
    val_ds.__dict__.update(base.__dict__)
    val_ds.indices = val_idx
    return train_ds, val_ds


def main() -> None:
    parser = argparse.ArgumentParser(description="Build memory-mapped Lichess SFT dataset.")
    parser.add_argument("--source", type=str, default=DEFAULT_LICHESS_URL, help="Local PGN/.pgn.zst or remote URL")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write .npy dataset files")
    parser.add_argument("--max-positions", type=int, default=500_000)
    parser.add_argument("--min-elo", type=int, default=1800)
    parser.add_argument("--min-base-time", type=int, default=180)
    parser.add_argument("--min-plies", type=int, default=20)
    parser.add_argument("--sample-prob", type=float, default=0.5, help="Fraction of plies sampled per game for diversity")
    parser.add_argument("--winner-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = build_sft_dataset(
        source=args.source,
        output_dir=args.output_dir,
        max_positions=args.max_positions,
        min_elo=args.min_elo,
        min_base_time=args.min_base_time,
        min_plies=args.min_plies,
        sample_prob=args.sample_prob,
        winner_only=args.winner_only,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
