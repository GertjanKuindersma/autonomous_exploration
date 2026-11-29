"""Sec. 3.2.6  Edge construction."""
from __future__ import annotations

import math

import numpy as np

from .geometry import line_cells
from .params import Params


def build_edges(pos, T, p: Params):
    """Edge (v_i, v_j) iff v_j is in the 11x11 (step 1 m, <=120 candidates) window around v_i,
    ||v_i - v_j|| <= r, and the segment crosses no non-traversable cell of T_t.
    Unknown cells do not block an edge (the paper notes such edges are not guaranteed reachable).
    NB: the 11x11 window only reaches +-5 m per axis, i.e. slightly less than r = 7 m."""
    H, W = T.shape
    N = len(pos)
    idx = -np.ones((H, W), int)
    if N:
        idx[pos[:, 1], pos[:, 0]] = np.arange(N)
    nontrav = T > p.eps
    hw = p.half_window
    offsets = [(dx, dy) for dy in range(-hw, hw + 1) for dx in range(-hw, hw + 1) if (dx, dy) != (0, 0)]
    assert len(offsets) <= 120 or hw != 5
    A = np.zeros((N, N), bool)
    for i in range(N):
        x, y = int(pos[i, 0]), int(pos[i, 1])
        for dx, dy in offsets:
            xj, yj = x + dx, y + dy
            if not (0 <= xj < W and 0 <= yj < H):
                continue
            j = idx[yj, xj]
            if j <= i or math.hypot(dx, dy) > p.r:        # j==-1 (no node) or pair already done
                continue
            cx, cy = line_cells((x, y), (xj, yj))
            if not nontrav[cy, cx].any():
                A[i, j] = A[j, i] = True
    return A
