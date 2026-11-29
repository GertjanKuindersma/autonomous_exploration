"""Terrain-aware node graph G_t = (V_t, E_t) and its stateful builder (Sec. 3.2.3 - 3.2.6).

This module only turns a traversability map T_t into a graph. It knows nothing about the robot,
the ground truth, rewards or policies.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .blocks import block_grid_shape, classify_block
from .edges import build_edges
from .geometry import _SpatialHash
from .nodes import is_valid_cell, node_utility, sample_block
from .params import BLANK, Params


@dataclass(frozen=True)
class Observation:
    """o_t = {X_t, A_t, c_t, N_t} (Sec. 3.3.1) -- the only thing a policy gets to see.

    X : (N, 4) float32   node features [x, y, u, b]
    A : (N, N) bool      symmetric adjacency matrix
    c : int | None       index of the robot's current node
    N : (k,) int | None  indices of the neighbours of c (the legal actions)
    """
    X: np.ndarray
    A: np.ndarray
    c: int | None
    N: np.ndarray | None


class NodeGraph:
    """G_t = (V_t, E_t) with node features x_i = [p_i, u_i, b_i] (Sec. 3.2.5)."""

    def __init__(self, pos, u, f_bar, s, b, A, block_type, frozen):
        self.pos = pos                                                   # (N,2) int, (x, y) in m
        self.u, self.f_bar, self.s, self.b = u, f_bar, s, b
        self.X = np.column_stack([pos[:, 0], pos[:, 1], u, b]).astype(np.float32)   # X_t
        self.A = A                                                       # A_t, symmetric bool
        self.block_type, self.frozen = block_type, frozen
        self._index = {(int(x), int(y)): i for i, (x, y) in enumerate(pos)}

    def __len__(self):
        return len(self.pos)

    def index_of(self, xy):
        return self._index.get((int(xy[0]), int(xy[1])))

    def neighbors(self, i):
        return np.flatnonzero(self.A[i])

    def observation(self, xy) -> Observation:
        """o_t for a robot standing at `xy`."""
        c = self.index_of(xy)
        return Observation(X=self.X, A=self.A, c=c, N=None if c is None else self.neighbors(c))


class NodeGraphBuilder:
    """Stateful because of the freezing mechanism (Sec. 3.2.3) and visitation flags b_i."""

    def __init__(self, shape, params: Params = Params()):
        self.p, self.shape = params, shape
        self.nb = block_grid_shape(shape, params)
        self.frozen = np.zeros(self.nb, bool)                            # all unfrozen initially
        self.block_type = np.full(self.nb, BLANK, int)
        self._nodes = {(by, bx): [] for by in range(self.nb[0]) for bx in range(self.nb[1])}
        self.visited: set[tuple[int, int]] = set()
        self.last_dropped = 0                                          # nodes removed by the cap in the last update

    def block_of(self, xy):
        return int(xy[1]) // self.p.block, int(xy[0]) // self.p.block

    def _extent(self, by, bx):
        b, (H, W) = self.p.block, self.shape
        return bx * b, by * b, min((bx + 1) * b, W), min((by + 1) * b, H)

    # ---- Sec. 3.2.3 ------------------------------------------------------------------
    def mark_reached(self, xy):
        """Robot reached the block containing the target node -> freeze it. The reached node is
        force-kept so the robot's position is always a node [ASSUMPTION: harness invariant]."""
        key = self.block_of(xy)
        self.frozen[key] = True
        pt = (int(xy[0]), int(xy[1]))
        if pt not in self._nodes[key]:
            self._nodes[key].append(pt)
        self.visited.add(pt)

    # ---- Sec. 3.2.2 - 3.2.6 -----------------------------------------------------------
    def update(self, T) -> NodeGraph:
        p = self.p
        keys = sorted(self._nodes)                                       # row-major block order
        cand = {}
        for key in keys:
            if self.frozen[key]:
                continue                                                 # 3.2.3: keep type + nodes
            x0, y0, x1, y1 = self._extent(*key)
            btype = classify_block(T[y0:y1, x0:x1], p)                   # 3.2.2, Eqs. (3)-(8)
            self.block_type[key] = btype
            pts = sample_block(x0, y0, x1, y1, btype, p)                 # 3.2.4
            cand[key] = [q for q in pts if is_valid_cell(T[q[1], q[0]], p)]   # 3.2.5 validity

        # 3.2.5 minimum spacing. [ASSUMPTION] frozen nodes are accepted unconditionally and first;
        # new candidates are then filtered greedily in row-major block order.
        hashed, final = _SpatialHash(p.d_min), {}
        for key in keys:
            if self.frozen[key]:
                final[key] = list(self._nodes[key])
                for q in final[key]:
                    hashed.add(q)
        # [ASSUMPTION] node cap p.max_nodes (Params): frozen nodes always kept; new candidates are
        # added in row-major block order until the cap is reached, the rest are counted as dropped.
        n_total = sum(len(v) for v in final.values())
        self.last_dropped = 0
        for key in keys:
            if self.frozen[key]:
                continue
            final[key] = []
            for q in cand[key]:
                if hashed.free(q):
                    if n_total >= p.max_nodes:
                        self.last_dropped += 1
                        continue
                    hashed.add(q)
                    final[key].append(q)
                    n_total += 1
        self._nodes = final

        allpts = sorted((q for v in final.values() for q in v), key=lambda q: (q[1], q[0]))
        pos = np.array(allpts, int).reshape(-1, 2)                       # V_t, Eq. (10), canonical order
        u, f_bar, s = node_utility(T, pos, p)                            # 3.2.5 utility, Eq. (11)
        b = np.array([1.0 if (int(x), int(y)) in self.visited else 0.0 for x, y in pos])
        A = build_edges(pos, T, p)                                       # 3.2.6
        return NodeGraph(pos, u, f_bar, s, b, A, self.block_type.copy(), self.frozen.copy())
