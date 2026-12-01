"""
FastAPI backend for the Chess RLVR Arena web app.

Launch with:
    cd chess_rlvr
    uvicorn web.backend.app:app --reload --port 8000

Auto-discovers checkpoints in `chess_rlvr/checkpoints/` (SFT, PPO, GRPO, DAPO) and
falls back to a lightweight `Demo (Untrained)` model if no checkpoints are present yet.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import chess
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Single-threaded CPU inference avoids macOS OpenMP threadpool deadlocks under uvicorn
# and is faster for batch_size=1 (~3-4 ms/move).
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.chess_transformer import ChessTransformer, ChessTransformerConfig
from rl.common import load_model_from_checkpoint
from search.mcts import MCTSEngine

FRONTEND_DIR = ROOT / "web" / "frontend"
CHECKPOINTS_DIR = ROOT / "checkpoints"
ARENA_RESULTS_PATH = ROOT / "web" / "backend" / "arena_results.json"


class AgentRegistry:
    """Loads and caches ChessTransformer agents on CPU for <10 ms/move inference."""

    CANDIDATES = {
        "PPO v4 Tactical S2 (38M)": ["rl_ppo_v4_tactical_s2/ppo_best.pt"],
        "PPO v4 Tactical (38M)": ["rl_ppo_v4_tactical/ppo_best.pt"],
        "SFT v4 (38M, P+V)": ["sft_v4_38m/sft_base.pt"],
        "PPO v3 (P+V)": ["rl_ppo_v3/ppo_v3.pt", "rl_ppo_v3/ppo_best.pt"],
        "GRPO v3 (P+V)": ["rl_grpo_v3/grpo_v3.pt", "rl_grpo_v3/grpo_best.pt"],
        "AlphaZero v3": ["rl_alphazero_v3/az_best.pt", "rl_alphazero_v3/az_v3.pt"],
        "SFT v3 (P+V)": ["sft_v3/sft_base.pt", "sft_v3.pt"],
        "GRPO v2": ["rl_grpo_v2/grpo_v2.pt", "rl_grpo_v2/grpo_best.pt"],
        "SFT v2": ["sft_v2/sft_base.pt", "sft_v2.pt"],
        "SFT": ["sft_base.pt", "sft_base/sft_base.pt", "sft_small/sft_base.pt"],
        "PPO": ["ppo_best.pt", "rl_ppo/ppo_best.pt"],
        "GRPO": ["grpo_best.pt", "rl_grpo/grpo_best.pt"],
        "DAPO": ["dapo_best.pt", "rl_dapo/dapo_best.pt"],
    }

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.models: Dict[str, ChessTransformer] = {}
        self.info: Dict[str, Dict[str, Any]] = {}
        self._load_all()

    def _load_all(self) -> None:
        loaded_paths = set()
        for name, rel_paths in self.CANDIDATES.items():
            for rel in rel_paths:
                path = CHECKPOINTS_DIR / rel
                if path.exists():
                    self._register_checkpoint(name, path)
                    loaded_paths.add(path.resolve())
                    break

        # Also auto-discover any other .pt checkpoints (e.g. checkpoints/test.pt)
        if CHECKPOINTS_DIR.exists():
            for path in sorted(CHECKPOINTS_DIR.rglob("*.pt")):
                if path.resolve() in loaded_paths or path.name.endswith("latest.pt"):
                    continue
                name = path.stem
                if name in self.models:
                    name = f"{path.parent.name}/{path.stem}"
                try:
                    self._register_checkpoint(name, path)
                    loaded_paths.add(path.resolve())
                except Exception:
                    continue

        if not self.models:
            # Always provide a working demo model so the UI is playable immediately
            demo_cfg = ChessTransformerConfig(
                d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.0, use_value_head=True
            )
            demo = ChessTransformer(demo_cfg).to(self.device)
            demo.eval()
            self.models["Demo (Untrained)"] = demo
            self.info["Demo (Untrained)"] = {
                "name": "Demo (Untrained)",
                "params": demo.num_parameters(),
                "checkpoint": "in-memory demo (drop .pt files into checkpoints/)",
                "has_value_head": True,
            }

    def _register_checkpoint(self, name: str, path: Path) -> None:
        model = load_model_from_checkpoint(path, device=self.device, use_value_head=None)
        model.eval()
        self.models[name] = model
        self.info[name] = {
            "name": name,
            "params": model.num_parameters(),
            "checkpoint": str(path.relative_to(ROOT)),
            "has_value_head": model.value_head is not None,
        }

    def get(self, name: str) -> ChessTransformer:
        if name not in self.models:
            raise HTTPException(status_code=404, detail=f"Agent '{name}' not loaded. Available: {list(self.models)}")
        return self.models[name]


registry = AgentRegistry()

app = FastAPI(title="Chess RLVR Arena", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "agents": list(registry.info.keys())}


class FenRequest(BaseModel):
    fen: str = chess.STARTING_FEN


class ApplyMoveRequest(BaseModel):
    fen: str
    uci: str


class AgentMoveRequest(BaseModel):
    fen: str
    agent: str
    temperature: float = 0.2
    top_k: int = 5
    mcts_sims: int = 0


def _board_status(board: chess.Board) -> Dict[str, Any]:
    legal = []
    for m in board.legal_moves:
        legal.append(
            {
                "uci": m.uci(),
                "san": board.san(m),
                "from": chess.square_name(m.from_square),
                "to": chess.square_name(m.to_square),
                "promotion": chess.piece_symbol(m.promotion) if m.promotion else None,
            }
        )

    outcome = board.outcome(claim_draw=True)
    return {
        "fen": board.fen(),
        "turn": "w" if board.turn == chess.WHITE else "b",
        "in_check": board.is_check(),
        "game_over": outcome is not None,
        "result": outcome.result() if outcome else None,
        "termination": outcome.termination.name if outcome else None,
        "legal_moves": legal,
    }


@app.get("/api/models")
async def list_models() -> Dict[str, Any]:
    return {"agents": list(registry.info.values())}


@app.post("/api/legal_moves")
async def get_legal_moves(req: FenRequest) -> Dict[str, Any]:
    try:
        board = chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc
    return _board_status(board)


@app.post("/api/apply_move")
async def apply_human_move(req: ApplyMoveRequest) -> Dict[str, Any]:
    try:
        board = chess.Board(req.fen)
        move = chess.Move.from_uci(req.uci)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if move not in board.legal_moves:
        raise HTTPException(status_code=400, detail=f"Illegal move: {req.uci}")

    san = board.san(move)
    board.push(move)
    status = _board_status(board)
    status["played_uci"] = move.uci()
    status["played_san"] = san
    return status


@app.post("/api/move")
async def agent_move(req: AgentMoveRequest) -> Dict[str, Any]:
    try:
        board = chess.Board(req.fen)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid FEN: {exc}") from exc

    if board.is_game_over(claim_draw=True):
        return _board_status(board)

    model = registry.get(req.agent)
    t0 = time.perf_counter()
    if req.mcts_sims > 1:
        engine = MCTSEngine(model, device=registry.device)
        pred = engine.search(
            board,
            num_sims=min(req.mcts_sims, 400),
            temperature=max(0.0, req.temperature),
            top_k=req.top_k,
        )
    else:
        pred = model.predict_move(
            board, temperature=max(0.0, req.temperature), top_k=req.top_k, device=registry.device
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    top_moves_enriched = []
    for tm in pred["top_moves"]:
        m = chess.Move.from_uci(tm["uci"])
        top_moves_enriched.append(
            {
                "uci": tm["uci"],
                "san": board.san(m) if m in board.legal_moves else tm["uci"],
                "prob": round(float(tm["prob"]), 4),
            }
        )

    chosen_move: chess.Move = pred["move"]
    played_san = board.san(chosen_move)
    board.push(chosen_move)

    status = _board_status(board)
    status.update(
        {
            "agent": req.agent,
            "played_uci": chosen_move.uci(),
            "played_san": played_san,
            "top_moves": top_moves_enriched,
            "entropy": round(float(pred["entropy"]), 4),
            "value": round(float(pred["value"]), 4) if pred["value"] is not None else None,
            "latency_ms": round(latency_ms, 2),
        }
    )
    print(f"[API] /api/move agent={req.agent} move={played_san} ({latency_ms:.1f} ms)", flush=True)
    return status


@app.get("/api/leaderboard")
def get_leaderboard() -> Dict[str, Any]:
    arena_data: Dict[str, Any] = {}
    if ARENA_RESULTS_PATH.exists():
        with open(ARENA_RESULTS_PATH, "r", encoding="utf-8") as f:
            arena_data = json.load(f)

    # Also auto-load any training metric JSONs from checkpoints/
    curves: Dict[str, Any] = {}
    if CHECKPOINTS_DIR.exists():
        for p in CHECKPOINTS_DIR.rglob("*_metrics.json"):
            key = p.stem.replace("_metrics", "").upper()
            try:
                with open(p, "r", encoding="utf-8") as f:
                    curves[key] = json.load(f)
            except Exception:
                continue

    return {
        "arena": arena_data,
        "training_curves": curves,
        "loaded_agents": list(registry.info.keys()),
    }


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))
