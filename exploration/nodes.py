"""Sec. 3.2.4 / 3.2.5  Node sampling, validity and utility."""
from __future__ import annotations

import math

import numpy as np

from .params import BLANK, TYPE_A, UNKNOWN, Params


def sample_block(x0, y0, x1, y1, btype, p: Params):
    """Adaptive sampling: lattice aligned to the block boundary, interval d_q by region type
    (Sec. 3.2.4, d_q = d_A | d_B | empty for BLANK)."""
    if btype == BLANK:
        return []
    d = p.d_A if btype == TYPE_A else p.d_B
    return [(x, y) for y in range(y0, y1, d) for x in range(x0, x1, d)]


def is_valid_cell(m, p: Params):
    """Sec. 3.2.5: keep a candidate iff 0 <= m <= eps or m == -1."""
    return m == UNKNOWN or (0.0 <= m <= p.eps)


def extract_frontiers(T, p: Params):
    """Frontier cells F_t. [ASSUMPTION] known traversable cell with a 4-connected unknown
    neighbour (paper: 'boundary between known and unknown regions')."""
    unk = T < 0
    trav = (T >= 0) & (T <= p.eps)
    pad = np.pad(unk, 1, constant_values=False)
    nb_unk = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
    return trav & nb_unk


def disc_cell_count(radius):
    r = int(math.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return int(np.count_nonzero(xx ** 2 + yy ** 2 <= radius ** 2))


def node_utility(T, pos, p: Params):
    """Sec. 3.2.5: u_i = w_f * f_bar_i + w_s * s_i.   Returns (u, f_bar, s)."""
    F = np.argwhere(extract_frontiers(T, p))[:, ::-1]                  # (K,2) as (x, y)
    if len(pos) and len(F):
        d2 = ((pos[:, None, :] - F[None, :, :]) ** 2).sum(-1)
        f_i = (d2 <= p.r_f ** 2).sum(1).astype(float)                  # frontier points within r_f
    else:
        f_i = np.zeros(len(pos))
    f_max = p.f_max if p.f_max is not None else disc_cell_count(p.r_f)
    f_bar = np.clip(f_i / f_max, 0.0, 1.0)                             # Eq. (11)
    m = T[pos[:, 1], pos[:, 0]] if len(pos) else np.zeros(0)
    s = np.where(m == UNKNOWN, 0.5, 1.0 - 0.7 * m / p.eps)             # terrain score s_i
    u = p.w_f * f_bar + p.w_s * s
    return u, f_bar, s
