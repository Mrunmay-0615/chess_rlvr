# Chess RLVR Arena — Full-Game Self-Play RLVR & Stockfish Distillation (SFT → PPO / GRPO / DAPO / DPO / DQN + PUCT MCTS)

A custom **38.4M-parameter Spatial Chess Transformer** built from scratch in PyTorch, distilled from **10M Stockfish depth ≥ 18 evaluations (Policy + Value)** and **high-depth MultiPV soft distributions**, post-trained with **Full-Game Self-Play RLVR** (pure FIDE win/draw/loss outcome rewards across **PPO + GAE**, **Tactical-Curriculum PPO**, **Stockfish-Critic Dense PPO**, **GRPO**, **DAPO**, **AlphaZero**, **Dueling Double-DQN**, and **Iterative DPO** ablations), paired with **batched PUCT MCTS** (`2.63 ms/sim` on Apple Silicon MPS), and deployed as both a **live playable Chess Arena web app** and a **rated Lichess BOT**.

---

## Architecture (Spatial From-To Bilinear Policy + Value Head)

```text
Board (FEN) -> Canonical Side-to-Move View (always White to move)
  ├── 64 Square Tokens (13 piece IDs) -> Embedding(13, d_model)
  └── 14 Global Meta Features (castling, ep-file, halfmove clock) -> MLP -> 1 Global Token
        ↓
  65 Tokens + Learned Positional Embeddings -> Pre-Norm Transformer Encoder (v3: 8L/d=384/14.5M | v4: 12L/d=512/38.4M)
        ↓
  ├── Spatial From-To Policy Head (dim=128)
  │    └── 64x64 bilinear square affinity gathered into 1,880 canonical UCI moves + promo bias (0% illegal)
  └── Value Head
       └── Global token MLP -> tanh -> V(s) ∈ [-1, +1] (side-to-move expected outcome)
```

---

## Key Results & Milestones

### 1. SFT Evolution (v1 Pooled → v2 Spatial → v3 14.5M SF → v4 38.4M SF → Stage-2 MultiPV Soft SFT)

| Model | Params | Policy Head | Dataset | Stockfish Val Loss (200k) | SF Top-1 | SF Top-5 | Entropy (H) | Value MAE |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **SFT v1** | 5.4M | Mean-Pooled | 1M Lichess games | 2.7444 | 23.14% | 56.35% | 2.279 | — |
| **SFT v2 (step 12k)** | 14.5M | Spatial From-To | 5M (4M games + 1M puzzles) | 2.1355 | 36.79% | 77.20% | 1.551 | — |
| **SFT v3 (step 15k)** | 14.5M | Spatial From-To + V | 10M Stockfish depth ≥ 18 | 1.7675 *(+value)* | 43.84% | 84.64% | 1.682 | 0.1647 |
| **SFT v4 (Ep 4, step 38k)** | **38.4M** | Spatial From-To + V | **10M Stockfish depth ≥ 18** | **1.6281** *(+value)* | **46.84%+** | **87.57%+** | 1.570 | **0.1437** |

- The **Spatial From-To bilinear head** surpassed v1's entire 12-epoch run in just 800 steps.
- Scaling to **SFT v4 (38.4M)** cut val loss by `-0.1394`, raised SF Top-1 by `+3.0%+`, and nearly doubled `2000+` tactical puzzle accuracy (`16.28% → 31.40%`).
- **Stage-2 Soft MultiPV Distillation** ([`data/multipv_sft.py`](data/multipv_sft.py), [`scripts/train_sft_multipv.py`](scripts/train_sft_multipv.py)) extends SFT with high-depth (`depth ≥ 24`, `MultiPV ≥ 2`) Boltzmann win-probability distributions (`tau = 0.05`) so equal moves share probability smoothly while sharp tactical only-moves receive ~99.8% mass.

---

### 2. Full-Game Self-Play RLVR & Post-Training Ablations (v1 → v4)

| Matchup (Exact FIDE Rules, MPS) | Games | Score | Elo Δ | W / D / L | Takeaway |
|---|---:|---:|---:|---|---|
| **GRPO v1 / DAPO v1** *(puzzle-only RL)* vs `SFT v1` | Arena | — | **-84.5 / -126.8** | — | Puzzle-only RL causes severe game distribution shift & entropy collapse |
| **GRPO v2 (`kl=0.05` → `0.02`)** vs `SFT v2` | 2,560 | **63.1%** *(peak 65.0%)* | **+92.7** *(peak +107.8)* | — | Full-game FIDE self-play works; hits 1-ply sparse-credit ceiling |
| **AlphaZero v3 (`32 sims`)** vs `SFT v3` | 128 × 10 | 33.6%–42.6% | **-60 to -118** | — | Shallow noisy `pi_MCTS` degrades Stockfish prior |
| **GRPO v3 (raw)** vs `SFT v3 (raw)` | 256 / 64 *(held-out)* | 55.3% / 50.0% | +36.8 / 0.0 | 29.7% / 40.6% / 29.7% | Critic-free GRPO drifted frozen V (`+0.177`) & over-sharpened H (`0.575`) |
| **`PPO + GAE v3 (raw)`** vs `SFT v3 (raw)` | 256 / 64 *(held-out)* | **63.5%** / **63.3%** | **+96.0** / **+94.6** | **51.6% / 23.4% / 25.0%** | GAE + value anchor + entropy bonus holds up 100% on held-out |
| **`PPO + GAE v3 + MCTS-50`** vs `SFT v3 + MCTS-50` | 12 | **58.3%** | **+58.5** | **5 / 4 / 3** | First RL model to beat SFT v3 under PUCT MCTS (`V=+0.086`, `H=0.970`) |
| **Dueling Double-DQN v4** vs `SFT v4` | 256 | 12.7% | **-335.0** | — | Off-policy Negamax TD bootstrapping flattened logits (`H=2.52`) |
| **Iterative DPO v4** vs `SFT v4` | 256 | 38.3%–41.8% | **-57 to -83** | — | Lifted puzzles to `70.1%–76.4%`, but negative `-logp_rejected` flattened `H → 2.16` |
| **Stockfish-Critic Dense PPO v4** vs `SFT v4` | 256 | 56.2% | **+43.7** | 38.7% / 35.2% / 26.2% | Cut blunder rate `8.4% → 4.8%`; reached `69.8%` puzzles (`90% <1200`) |
| **`Tactical-Curriculum PPO v4 (raw)`** vs `SFT v4 (raw)` | 256 / 64 *(held-out)* | **59.8%** / **55.5%** | **+68.7** / **+38.2** | 40.6% / 29.7% / 29.7% | **Best v4 RL model** (`H=0.92`, `68.2%` puzzles, `40.7%` on `2000+`) |
| **`Tactical-Curriculum PPO v4 (raw)`** vs `PPO v3 (raw)` | 64 *(held-out)* | **74.2%** | **+183.7** | **64.1% / 20.3% / 15.6%** | **+183.7 Elo raw over previous #1 champion (`~+430 Elo` over SFT v2)** |

### 3. Tactical Puzzle Benchmark (1,000 Held-Out Lichess Puzzles, Greedy, `seed=42`)

| Model | Overall | `<1200` | `1200–1599` | `1600–1999` | `2000+` |
|---|---:|---:|---:|---:|---:|
| **SFT v2** *(overlaps train)* | 66.10% | 91.69% | 71.03% | 39.34% | 19.77% |
| **SFT v3 (14.5M, P+V)** *(zero overlap)* | 60.00% | 79.37% | 65.42% | 40.57% | 16.28% |
| **PPO + GAE v3 (14.5M, P+V)** *(zero overlap)* | 59.30% | 81.66% | 61.37% | 36.89% | 24.42% |
| **SFT v4 (38.4M, Ep 4, P+V)** *(zero overlap)* | 62.90% | 80.80% | 64.49% | 46.31% | 31.40% |
| **Tactical-Curriculum PPO v4 (38.4M)** *(zero overlap)* | **68.20%** | **88.83%** | **68.54%** | **47.95%** | **40.70%** *(best)* |

### 4. Live Lichess BOT Deployment
- Deployed via [`scripts/lichess_bot.py`](scripts/lichess_bot.py) with batched PUCT MCTS (`~2.63 ms/sim` for 38.4M v4 on MPS — supports **1,600 sims** at ~4.2s/move in `10+5` Rapid).
- Initial 14.5M `SFT v3` baseline reached **~1723 Lichess Blitz BOT Elo** at ~157 sims avg; upgraded default checkpoint to 38.4M `Tactical-Curriculum PPO v4` / `SFT v4`.

---

## Engineering Highlights
- **Pure verifiable outcome reward (`+1 / 0 / -1`):** Exact FIDE termination (`is_repetition(3)`, `is_fifty_moves()`, checkmate, stalemate, insufficient material) with `max_plies=0`.
- **Tactical-Curriculum Start-FEN Pool:** 50% leak-free tactical puzzles (difficulty-staged `≤1600 → ≤2000 → all`) + 25% balanced middlegames + 25% Move-1, with 0% overlap against the 1k test split.
- **Frozen Opponent League:** 50% latest snapshot / 30% older snapshot / 20% frozen SFT anchor, supporting both fixed-interval and performance-gated promotion + optional `opponent_top_k` sampling.
- **Numerical & Search Stability:** FP32 master weights & AdamW under FP16 AMP; `model.eval()` during RL updates (zero dropout noise in importance ratios & KL); exact on-policy learner sampling (`T=1.0`); value-head anchoring (`SmoothL1(V_theta, V_sft)`) + entropy bonus to preserve MCTS calibration.

---

## Quick Start

### 1. Launch the Live Playable Chess Arena Web App
```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uvicorn web.backend.app:app --port 8000
```
Open **http://localhost:8000** to play against any local checkpoint with `Raw / 50 / 100 / 200`-sim PUCT MCTS, live Top-5 move probabilities, entropy, and eval bar.

### 2. Run the Rated Lichess BOT
```bash
export LICHESS_TOKEN="lip_..."
python scripts/lichess_bot.py \
  --ckpt checkpoints/rl_ppo_v4_tactical/ppo_best.pt \
  --sims 1600 \
  --initial-seconds-per-sim 0.003 \
  --max-move-seconds 15
```

### 3. Training Pipelines
```bash
# Stage-1 SFT (38.4M Policy+Value from 10M Stockfish depth>=18 evals)
python scripts/train_sft.py --config configs/sft_v4_38m.yaml --data-dir data/sft_v3_eval --resume

# Stage-2 Soft-Target MultiPV Stockfish Distillation (depth>=24, MultiPV>=2)
python data/multipv_sft.py --output-dir data/sft_v4_multipv --max-positions 1500000 --min-depth 24
python scripts/train_sft_multipv.py --config configs/sft_v4_stage2_multipv.yaml --init-ckpt checkpoints/sft_v4_38m/sft_base.pt --data-dir data/sft_v4_multipv --resume

# Full-Game Tactical-Curriculum Self-Play PPO + GAE
python scripts/train_selfplay_rl.py --algo ppo --config configs/rl_selfplay_ppo_tactical.yaml --sft-ckpt checkpoints/sft_v4_38m/sft_base.pt --resume
```

### 4. Verification Tests
```bash
python tests/test_phase1.py          # Canonical encoding, legal mask, Spatial Transformer & CPU latency
python tests/test_phase2_sft.py      # Streaming PGN -> memmap dataset -> SFT + --resume
python tests/test_phase3_rl.py       # End-to-end PPO, GRPO, and DAPO on tactical puzzles
python tests/test_selfplay_rl.py     # Full-game self-play RL, FIDE rules, dropout-free KL & resume
python tests/test_tactical_rl.py     # Tactical curriculum, 0% leakage, OppTopK, score-gating & dense SF critic
python tests/test_dqn.py             # Pretrained Dueling Double-DQN & bit-packed replay buffer
python tests/test_dpo.py             # Iterative DPO on-policy blunder harvesting & preference lift
python tests/test_multipv_sft.py     # High-depth MultiPV Boltzmann targets & soft KL SFT + --resume
python tests/test_mcts_and_sft_v3.py # Stockfish eval builder, Policy+Value SFT warm-start & PUCT MCTS
python tests/test_alphazero.py       # Batched AlphaZero MCTS self-play, replay buffer & resume
python tests/test_phase4.py          # Bradley-Terry ELO, round-robin arena & FastAPI backend
```
