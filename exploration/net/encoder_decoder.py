"""Graph encoder-decoder shared by the policy and each Q-network (Sec. 3.3.2, Fig. 4).

Each network owns its own copy (independent weights), as the paper requires for the value networks.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .batch import GraphBatch
from .config import NetConfig
from .layers import DecoderLayer, EncoderLayer


class GraphEncoderDecoder(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.embed = nn.Linear(cfg.input_dim, cfg.d)                           # Eq. (12): H0 = X W_e + b_e
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.n_enc_layers)])  # Eq. (13)
        self.final_ln = nn.LayerNorm(cfg.d)                                     # [ASSUMPTION]
        self.decoder = DecoderLayer(cfg)                                        # Eq. (15) Decoder(h_c, H)

    def forward(self, batch: GraphBatch):
        """Returns
        H     (B, N, d)  encoded node features, Eq. (14)
        h_c   (B, 1, d)  encoded current node
        h_bar (B, 1, d)  decoder output: current node enriched with graph context
        """
        h = self.embed(batch.X)
        for layer in self.layers:
            h = layer(h, batch.blocked)
        H = self.final_ln(h)
        h_c = H.gather(1, batch.c.view(-1, 1, 1).expand(-1, 1, H.size(-1)))
        h_bar = self.decoder(h_c, H, pad=~batch.valid)
        return H, h_c, h_bar
