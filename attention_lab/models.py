"""Three readable, self-contained PyTorch models sharing the same input tokens:

  - v1: BlenderModel       — Bag-of-words mean pooling (no order, no attention).
  - v2: NumberedLineModel  — Word + positional embeddings fed into a fixed-slot
                             MLP (knows slot numbers, no dynamic Q/K/V routing).
  - v3: SpotlightModel     — Real Multi-Head Scaled Dot-Product Self-Attention
                             (Query, Key, Value) with relative distance bias +
                             causal mask option + residual connection.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BlenderModel(nn.Module):
    """v1 — The Blender: averages static word vectors across the sentence."""

    def __init__(self, vocab_size: int, d_model: int, num_classes: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, num_classes),
        )

    def sentence_vector(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = (token_ids != 0).unsqueeze(-1).float()
        vecs = self.embed(token_ids) * mask
        return vecs.sum(dim=1) / lengths.unsqueeze(-1).float().clamp(min=1.0)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pooled = self.sentence_vector(token_ids, lengths)
        return self.mlp(pooled)


class NumberedLineModel(nn.Module):
    """v2 — The Numbered Line: tags every token with its slot number and
    reads all slots through a fixed-position neural layer (no Q/K/V attention).
    """

    def __init__(self, vocab_size: int, d_model: int, max_len: int, num_classes: int):
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_embed = nn.Embedding(max_len, d_model)
        # Fixed per-slot weights: slot 1 always uses slot 1's weights, etc.
        self.slot_proj = nn.Linear(max_len * d_model, d_model * 2)
        self.out = nn.Sequential(
            nn.ReLU(),
            nn.Linear(d_model * 2, num_classes),
        )

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(bsz, seq_len)
        mask = (token_ids != 0).unsqueeze(-1).float()
        x = (self.embed(token_ids) + self.pos_embed(positions)) * mask
        return self.out(self.slot_proj(x.reshape(bsz, -1)))


class MultiHeadSelfAttention(nn.Module):
    """Readable Multi-Head Scaled Dot-Product Self-Attention with relative distance bias."""

    def __init__(self, d_model: int, num_heads: int, max_len: int, causal: bool = True):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.max_len = max_len
        self.causal = causal

        # Three learned role projections: Query (yellow), Key (blue), Value (green)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Relative distance bias per head (distances -max_len .. +max_len)
        # lets heads learn "word right before me" regardless of absolute slot!
        self.rel_bias = nn.Embedding(2 * max_len + 1, num_heads)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape

        # Project each token into Query, Key, Value cards across parallel heads
        q = self.W_q(x).view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(bsz, seq_len, self.num_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product match scores: (Q · K^T) / sqrt(d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        # Add learned relative distance bias
        pos = torch.arange(seq_len, device=x.device)
        rel = (pos.unsqueeze(1) - pos.unsqueeze(0) + self.max_len).clamp(0, 2 * self.max_len)
        scores = scores + self.rel_bias(rel).permute(2, 0, 1).unsqueeze(0)

        # Causal mask: a token can only shine its spotlight backward (and on itself)
        if self.causal:
            future_mask = torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
                diagonal=1,
            )
            scores = scores.masked_fill(future_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        # Mask out <PAD> positions
        key_mask = pad_mask.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_mask, float("-inf"))

        # Softmax turns match scores into spotlight percentages summing to 100%
        weights = F.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)

        # Weighted blend of Value cards
        blended = torch.matmul(weights, v)
        merged = blended.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.W_o(merged), weights


class SpotlightModel(nn.Module):
    """v3 — The Spotlight: tiny 1-block causal Transformer with real Q/K/V attention."""

    def __init__(self, vocab_size: int, d_model: int, max_len: int, num_heads: int, num_classes: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_len, causal=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward_with_internals(self, token_ids: torch.Tensor, lengths: torch.Tensor):
        bsz = token_ids.shape[0]
        pad_mask = token_ids == 0
        static_x = self.embed(token_ids)
        attn_out, attn_weights = self.attn(static_x, pad_mask)
        h = self.norm1(static_x + attn_out)
        h = self.norm2(h + self.ffn(h))

        last_idx = (lengths - 1).clamp(min=0)
        final_vec = h[torch.arange(bsz, device=token_ids.device), last_idx]
        logits = self.head(final_vec)
        return logits, attn_weights, static_x, h

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        logits, _, _, _ = self.forward_with_internals(token_ids, lengths)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
