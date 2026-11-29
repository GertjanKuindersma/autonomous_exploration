"""Turn a list of graph Observations (Sec. 3.3.1) into padded tensors.

Shapes (B = batch, N = max node count in the batch):
    X       (B, N, 4)     float   node features, x and y divided by map_size
    blocked (B, N, N)     bool    True = attention NOT allowed (Eq. 13: M_ij = 1)
    valid   (B, N)        bool    True for real nodes, False for padding
    c       (B,)          long    index of the robot's current node
    nbr     (B, N)        bool    True for N(c): the legal actions (Eq. 17)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from ..graph import Observation
from .config import NetConfig


@dataclass
class GraphBatch:
    X: torch.Tensor
    blocked: torch.Tensor
    valid: torch.Tensor
    c: torch.Tensor
    nbr: torch.Tensor

    def to(self, device):
        return GraphBatch(*(t.to(device) for t in (self.X, self.blocked, self.valid, self.c, self.nbr)))


def collate(obs_list: list[Observation], cfg: NetConfig, device="cpu") -> GraphBatch:
    B = len(obs_list)
    N = max(len(o.X) for o in obs_list)
    X = torch.zeros(B, N, cfg.input_dim)
    adj = torch.zeros(B, N, N, dtype=torch.bool)
    valid = torch.zeros(B, N, dtype=torch.bool)
    c = torch.zeros(B, dtype=torch.long)
    nbr = torch.zeros(B, N, dtype=torch.bool)
    for b, o in enumerate(obs_list):
        n = len(o.X)
        if o.c is None or o.N is None or len(o.N) == 0:
            raise ValueError("robot node has no neighbours: no legal action (Sec. 3.3.1)")
        feat = torch.as_tensor(o.X, dtype=torch.float32).clone()
        feat[:, :2] = feat[:, :2] / cfg.map_size                      # [ASSUMPTION] scale x, y
        X[b, :n] = feat
        adj[b, :n, :n] = torch.as_tensor(o.A)
        valid[b, :n] = True
        c[b] = o.c
        nbr[b, torch.as_tensor(o.N, dtype=torch.long)] = True
    # Eq. (13): M_ij = 0 where (v_i, v_j) is an edge, 1 otherwise.
    # Diagonal is always allowed so no row is fully masked: a fully masked softmax row is NaN, and
    # 0 * NaN then spreads NaN into real nodes. Padding keys are blocked except on the diagonal.
    eye = torch.eye(N, dtype=torch.bool)
    blocked = ~(adj | eye)
    blocked |= ~valid[:, None, :] & ~eye
    return GraphBatch(X, blocked, valid, c, nbr).to(device)
