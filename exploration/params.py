"""Constants and parameters (Table 1) of the terrain-aware graph, Zhao et al. (2026)."""
from __future__ import annotations

from dataclasses import dataclass

UNKNOWN = -1.0   # Eq. (1): m(c_p) = -1
NONTRAV = 255.0  # any value in (eps, +inf) is non-traversable, Eq. (1)
BLANK, TYPE_A, TYPE_B = 0, 1, 2


@dataclass(frozen=True)
class Params:
    eps: float = 89.0      # traversability threshold, Eq. (1)
    T_u: float = 0.8       # unknown-ratio threshold, Sec. 3.2.2
    T_o: float = 0.6       # non-traversable-ratio threshold, Sec. 3.2.2
    T_mu: float = 40.0     # mean-terrain threshold, Eq. (8)
    T_beta: float = 8.0    # terrain-variation (MAD) threshold, Eq. (8)
    d_A: int = 4           # Type-A sampling interval [m], Sec. 3.2.4
    d_B: int = 2           # Type-B sampling interval [m]
    d_min: float = 1.0     # minimum inter-node distance [m], Sec. 3.2.5
    r_f: float = 12.0      # frontier counting radius [m], Eq. (11)
    r: float = 7.0         # neighbour radius [m], Sec. 3.2.6
    w_f: float = 0.5       # frontier weight, u_i = w_f*f_bar + w_s*s
    w_s: float = 0.5       # terrain weight
    block: int = 9         # region-block size [m], Eq. (2)
    half_window: int = 5   # 11x11 candidate window -> 120 candidates, Sec. 3.2.6
    # [ASSUMPTION] f_max in Eq. (11) is "theoretical maximum" but no number is given.
    # None -> number of grid cells inside the radius-r_f disc (a strict upper bound).
    f_max: float | None = None
    # [ASSUMPTION] cap on nodes per graph. Not in the paper. Largest graph in the paper: 524 nodes
    # (Sec. 5.1.2). Without a cap, Type-B blocks can give up to ~1600 nodes, and attention memory is O(N^2).
    # Frozen nodes are never dropped; new candidates are dropped in row-major block order once the cap is reached.
    max_nodes: int = 600
