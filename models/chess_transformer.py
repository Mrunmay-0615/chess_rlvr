"""
Compact Pre-Norm Chess Transformer with legal-move masked policy head and optional value head.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.encoding import (
    META_DIM,
    MOVE_FROM_SQ,
    MOVE_PROMO_ID,
    MOVE_TO_SQ,
    MOVE_VOCAB_SIZE,
    NUM_PIECE_TOKENS,
    NUM_SQUARES,
    encode_board_tensors,
    index_to_move,
)


@dataclass
class ChessTransformerConfig:
    vocab_size: int = MOVE_VOCAB_SIZE
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    use_value_head: bool = True
    policy_head_type: str = "pooled"  # "pooled" (v1) or "spatial" (v2 From-To bilinear head)
    spatial_head_dim: int = 128


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer encoder block using PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, T, C)
        x = x + self.resid_drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class ChessTransformer(nn.Module):
    """
    Board-to-Move Transformer for SFT, PPO, GRPO, and DAPO.

    Inputs:
        square_tokens: LongTensor of shape (B, 64) with piece IDs in [0, 12]
        meta_features: FloatTensor of shape (B, 14) with castling/ep/clock info
        legal_mask: Optional BoolTensor of shape (B, vocab_size)
    Outputs:
        logits: FloatTensor of shape (B, vocab_size) (masked if legal_mask provided)
        value: Optional FloatTensor of shape (B,) in [-1, 1] if use_value_head=True
    """

    def __init__(self, config: ChessTransformerConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.piece_embed = nn.Embedding(NUM_PIECE_TOKENS, d)
        self.meta_proj = nn.Sequential(
            nn.Linear(META_DIM, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # 64 board squares + 1 global metadata token
        self.pos_embed = nn.Parameter(torch.randn(1, NUM_SQUARES + 1, d) * 0.02)
        self.embed_drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d, config.n_heads, config.d_ff, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d)

        if config.policy_head_type == "spatial":
            dp = config.spatial_head_dim
            self.from_proj = nn.Linear(d, dp, bias=False)
            self.to_proj = nn.Linear(d, dp, bias=False)
            self.promo_head = nn.Linear(d, 5)  # 0=non-promo, 1..4=q/r/b/n
            self.register_buffer("move_from_sq", torch.from_numpy(MOVE_FROM_SQ), persistent=False)
            self.register_buffer("move_to_sq", torch.from_numpy(MOVE_TO_SQ), persistent=False)
            self.register_buffer("move_promo_id", torch.from_numpy(MOVE_PROMO_ID), persistent=False)
            self.policy_head = None
        else:
            self.policy_head = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, config.vocab_size),
            )
            self.from_proj = None
            self.to_proj = None
            self.promo_head = None

        if config.use_value_head:
            self.value_head = nn.Sequential(
                nn.Linear(d, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, 1),
            )
        else:
            self.value_head = None

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        square_tokens: torch.Tensor,
        meta_features: torch.Tensor,
        legal_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        sq_emb = self.piece_embed(square_tokens)  # (B, 64, d)
        global_tok = self.meta_proj(meta_features).unsqueeze(1)  # (B, 1, d)

        x = torch.cat([global_tok, sq_emb], dim=1)  # (B, 65, d)
        x = self.embed_drop(x + self.pos_embed)

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        global_out = x[:, 0]  # (B, d)
        sq_out = x[:, 1:]     # (B, 64, d)
        pooled = global_out + sq_out.mean(dim=1)

        if self.config.policy_head_type == "spatial":
            q_from = self.from_proj(sq_out)  # (B, 64, dp)
            k_to = self.to_proj(sq_out)      # (B, 64, dp)
            pair_scores = torch.matmul(q_from, k_to.transpose(1, 2)) / math.sqrt(
                self.config.spatial_head_dim
            )  # (B, 64, 64)
            move_logits = pair_scores[:, self.move_from_sq, self.move_to_sq]  # (B, V)
            promo_scores = self.promo_head(sq_out)  # (B, 64, 5)
            promo_bias = promo_scores[:, self.move_to_sq, self.move_promo_id]  # (B, V)
            logits = move_logits + promo_bias
        else:
            logits = self.policy_head(pooled)

        if legal_mask is not None:
            # Cast to float32 for numerically safe masking even under fp16/bf16 AMP
            logits = logits.float().masked_fill(~legal_mask, -1e9)

        value = None
        if self.value_head is not None:
            value = torch.tanh(self.value_head(pooled)).squeeze(-1)

        return logits, value

    @torch.no_grad()
    def predict_move(
        self,
        board: chess.Board,
        temperature: float = 0.0,
        top_k: int = 5,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, object]:
        """
        Inference helper returning chosen move, top-k move probabilities, entropy, and value.
        Designed for both arena evaluation and the live web Move Inspector.
        """
        self.eval()
        dev = device if device is not None else next(self.parameters()).device
        sq, meta, mask = encode_board_tensors(board, device=dev)
        logits, value = self.forward(sq, meta, mask)
        logits_1d = logits[0]

        probs = F.softmax(logits_1d, dim=-1)
        entropy = -(probs * (probs.clamp_min(1e-12).log())).sum().item()

        if temperature <= 0.0:
            chosen_idx = int(torch.argmax(logits_1d).item())
        else:
            scaled_probs = F.softmax(logits_1d / temperature, dim=-1)
            chosen_idx = int(torch.multinomial(scaled_probs, num_samples=1).item())

        chosen_move = index_to_move(chosen_idx, board.turn)

        num_legal = int(mask[0].sum().item())
        k = min(top_k, num_legal)
        top_probs, top_indices = torch.topk(probs, k=k)
        top_moves: List[Dict[str, object]] = [
            {
                "uci": index_to_move(int(idx.item()), board.turn).uci(),
                "prob": float(p.item()),
            }
            for p, idx in zip(top_probs, top_indices)
        ]

        return {
            "move": chosen_move,
            "uci": chosen_move.uci(),
            "top_moves": top_moves,
            "entropy": float(entropy),
            "value": float(value[0].item()) if value is not None else None,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
