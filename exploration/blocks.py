"""Sec. 3.2.2  Region-block classification (Eqs. (3)-(8))."""
from __future__ import annotations

import math

import numpy as np

from .params import BLANK, TYPE_A, TYPE_B, Params


def block_statistics(blk, p: Params):
    n_q = blk.size
    n_u = int(np.count_nonzero(blk < 0))
    n_o = int(np.count_nonzero(blk > p.eps))
    n_k = n_q - n_u                                          # Eq. (3)
    rho_u = n_u / n_q                                        # Eq. (4)
    rho_o = n_o / n_k if n_k > 0 else 0.0                    # Eq. (5)
    C = blk[(blk >= 0) & (blk <= p.eps)]                     # C_q, traversable cells
    mu_q = float(C.mean()) if C.size else float("nan")       # Eq. (6)
    beta_q = float(np.median(np.abs(C - np.median(C)))) if C.size else float("nan")  # Eq. (7)
    return dict(n_q=n_q, n_u=n_u, n_o=n_o, n_k=n_k, rho_u=rho_u, rho_o=rho_o, mu=mu_q, beta=beta_q)


def classify_block(blk, p: Params):
    """Stepwise decision: observation sufficiency -> obstacle ratio -> terrain complexity."""
    s = block_statistics(blk, p)
    if s["rho_u"] >= p.T_u:                 # too little observed
        return BLANK
    if s["rho_o"] > p.T_o:                  # many obstacles / hazards
        return TYPE_B
    # Eq. (8)
    return TYPE_A if (s["mu"] <= p.T_mu and s["beta"] <= p.T_beta) else TYPE_B


def block_grid_shape(shape, p: Params):
    """Eq. (2): boundary blocks are kept as (smaller) independent blocks."""
    return math.ceil(shape[0] / p.block), math.ceil(shape[1] / p.block)
