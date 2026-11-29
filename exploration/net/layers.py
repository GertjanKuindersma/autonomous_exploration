"""Building blocks: masked encoder layer (Eq. 13), cross-attention decoder (Eq. 14-15).

Normalisation placement (pre-LayerNorm residual blocks) and the final LayerNorm are not given in
the paper: [ASSUMPTION], chosen to match the predecessor code CAtNIPP/attention_net.py:150-190.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import NetConfig


def feed_forward(d: int, ffn: int) -> nn.Sequential:
    # [CAtNIPP] attention_net.py:161 nn.Sequential(Linear(d, 512), ReLU, Linear(512, d))
    return nn.Sequential(nn.Linear(d, ffn), nn.ReLU(), nn.Linear(ffn, d))


class EncoderLayer(nn.Module):
    """One adjacency-masked self-attention layer, Eq. (13): H^(l) = EncoderLayer(H^(l-1), M_t)."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d)
        self.attn = nn.MultiheadAttention(cfg.d, cfg.n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(cfg.d)
        self.ffn = feed_forward(cfg.d, cfg.ffn_dim)
        self.n_heads = cfg.n_heads

    def forward(self, h: torch.Tensor, blocked: torch.Tensor) -> torch.Tensor:
        # h (B, N, d); blocked (B, N, N) bool, True = masked out
        x = self.ln1(h)
        # nn.MultiheadAttention wants one mask per (batch, head): batch-major order
        mask = blocked.repeat_interleave(self.n_heads, dim=0)
        a, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        h = h + a
        return h + self.ffn(self.ln2(h))


class DecoderLayer(nn.Module):
    """Eq. (15) context step: query = current node h_c, keys/values = all encoded nodes H_t.

    No adjacency mask here: the paper applies M_t only inside the encoder (Eq. 13).
    Padding nodes are excluded with key_padding_mask.
    """

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.ln_q = nn.LayerNorm(cfg.d)
        self.ln_kv = nn.LayerNorm(cfg.d)
        self.attn = nn.MultiheadAttention(cfg.d, cfg.n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(cfg.d)
        self.ffn = feed_forward(cfg.d, cfg.ffn_dim)

    def forward(self, q: torch.Tensor, memory: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        # q (B, 1, d); memory (B, N, d); pad (B, N) bool, True = padding
        m = self.ln_kv(memory)
        a, _ = self.attn(self.ln_q(q), m, m, key_padding_mask=pad, need_weights=False)
        h = q + a
        return h + self.ffn(self.ln2(h))
