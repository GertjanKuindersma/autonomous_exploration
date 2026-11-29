"""Policy (PolicyNet, Eq. 15-17) and Q-network (Eq. 18) heads on top of the encoder-decoder."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .batch import GraphBatch
from .config import NetConfig
from .encoder_decoder import GraphEncoderDecoder


class PolicyNet(nn.Module):
    """pi_theta(a = v_j | o_t) over the neighbours N(v_t) of the current node. Sec. 3.3.2."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        self.net = GraphEncoderDecoder(cfg)
        self.W_c = nn.Linear(2 * cfg.d, cfg.d)          # Eq. (15): z = W_c [h_bar; h_c] + b_c
        self.W_q = nn.Linear(cfg.d, cfg.d, bias=False)  # Eq. (16) W_q  (single head, d_k = d)
        self.W_k = nn.Linear(cfg.d, cfg.d, bias=False)  # Eq. (16) W_k

    def logits(self, batch: GraphBatch) -> torch.Tensor:
        """Scores w_j for every node, -inf outside N(c). Shape (B, N).

        Eq. (16): w_j = beta * tanh( (W_q z)^T (W_k h_j) / sqrt(d) )
        Eq. (17): softmax over the feasible set N(c) only  -> masking with -inf before log_softmax.
        """
        H, h_c, h_bar = self.net(batch)
        z = self.W_c(torch.cat([h_bar, h_c], dim=-1))                       # (B, 1, d)
        u = (self.W_q(z) @ self.W_k(H).transpose(1, 2)) / math.sqrt(self.cfg.d)  # (B, 1, N)
        w = self.cfg.beta * torch.tanh(u).squeeze(1)                        # (B, N)
        return w.masked_fill(~batch.nbr, float("-inf"))

    def log_probs(self, batch: GraphBatch):
        """Returns (logp, p), both (B, N). Entries outside N(c) are exactly 0 (not -inf) so that
        products like p * logp stay finite in the SAC losses."""
        logits = self.logits(batch)
        logp = torch.log_softmax(logits, dim=-1).masked_fill(~batch.nbr, 0.0)
        p = logp.exp() * batch.nbr
        return logp, p


class QNet(nn.Module):
    """Q_k(o_t, a = v_j) for every node v_j. Sec. 3.3.3, Eq. (18). Masking to N(c) is done by the caller."""

    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.net = GraphEncoderDecoder(cfg)
        self.f_q = nn.Linear(3 * cfg.d, 1)   # Eq. (18): linear map of xi_j = Concat(h_bar, h_c, h_j)

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        H, h_c, h_bar = self.net(batch)
        N = H.size(1)
        xi = torch.cat([h_bar.expand(-1, N, -1), h_c.expand(-1, N, -1), H], dim=-1)  # (B, N, 3d)
        return self.f_q(xi).squeeze(-1)                                              # (B, N)
