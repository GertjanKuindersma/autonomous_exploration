"""Ground-truth world: hidden map, line-of-sight sensor, physical motion, coverage.

No graph and no policy in here. T_t (what the robot knows) is derived from m_true and `known`.
"""
from __future__ import annotations

import numpy as np

from .geometry import line_cells
from .params import UNKNOWN, Params
from .terrain import generate_terrain


class TerrainSim:
    """Ground truth m_true is revealed by a line-of-sight disc sensor."""

    def __init__(self, seed=0, size=64, params: Params = Params(), sensor_radius=8):
        self.p, self.R = params, sensor_radius
        self.m_true, self.occ, self.start = generate_terrain(seed, size)
        self.known = np.zeros(self.m_true.shape, bool)

    @property
    def T(self):
        """Traversability map as known to the robot (-1 = unknown)."""
        return np.where(self.known, self.m_true, UNKNOWN)

    def clear(self):
        self.known = np.zeros(self.m_true.shape, bool)

    def reveal(self, xy):
        H, W = self.m_true.shape
        R, cx, cy = self.R, int(xy[0]), int(xy[1])
        dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
        sel = dx ** 2 + dy ** 2 <= R * R
        dx, dy = dx[sel], dy[sel]
        tx, ty = cx + dx, cy + dy
        inb = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
        dx, dy, tx, ty = dx[inb], dy[inb], tx[inb], ty[inb]
        K = 2 * R + 1
        t = np.linspace(0.0, 1.0, K)[None, :-1]                          # exclude target cell itself
        px = np.clip(np.floor(cx + t * dx[:, None] + 0.5).astype(int), 0, W - 1)
        py = np.clip(np.floor(cy + t * dy[:, None] + 0.5).astype(int), 0, H - 1)
        blocked = self.occ[py, px] & ~((px == tx[:, None]) & (py == ty[:, None]))   # target never occludes itself
        visible = ~blocked.any(1)
        self.known[ty[visible], tx[visible]] = True

    def coverage(self):
        trav = (self.m_true >= 0) & (self.m_true <= self.p.eps)
        return float((self.known & trav).sum() / trav.sum())

    def move(self, start, target):
        """Drive start -> target in a straight line, revealing terrain on the way.
        Returns (success, final_cell); stops before the first physically impassable cell."""
        xs, ys = line_cells(start, target)
        cur = start
        for x, y in zip(xs[1:], ys[1:]):
            if self.m_true[y, x] > self.p.eps:                           # physically impassable
                return False, cur
            cur = (int(x), int(y))
            self.reveal(cur)
        return True, cur
