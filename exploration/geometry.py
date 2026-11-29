"""Grid geometry helpers shared by the graph builder and the simulator."""
from __future__ import annotations

import math

import numpy as np


def line_cells(a, b):
    """Cells on the segment a->b (inclusive), 8-connected, direction-independent."""
    (x0, y0), (x1, y1) = (int(a[0]), int(a[1])), (int(b[0]), int(b[1]))
    flip = (x0, y0) > (x1, y1)
    if flip:
        x0, y0, x1, y1 = x1, y1, x0, y0
    n = max(abs(x1 - x0), abs(y1 - y0))
    if n == 0:
        xs, ys = np.array([x0]), np.array([y0])
    else:
        t = np.arange(n + 1) / n
        xs = np.floor(x0 + t * (x1 - x0) + 0.5).astype(int)
        ys = np.floor(y0 + t * (y1 - y0) + 0.5).astype(int)
    return (xs[::-1], ys[::-1]) if flip else (xs, ys)


class _SpatialHash:
    """Bucket grid for the d_min test of Sec. 3.2.5."""

    def __init__(self, d):
        self.d, self.b = d, {}

    def _key(self, pt):
        return int(math.floor(pt[0] / self.d)), int(math.floor(pt[1] / self.d))

    def free(self, pt):
        kx, ky = self._key(pt)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for q in self.b.get((kx + i, ky + j), ()):
                    if math.hypot(pt[0] - q[0], pt[1] - q[1]) <= self.d:   # need  ||vk - vj|| > d_min
                        return False
        return True

    def add(self, pt):
        self.b.setdefault(self._key(pt), []).append(pt)
