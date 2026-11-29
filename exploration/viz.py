"""Plotting helpers."""
from __future__ import annotations

import numpy as np

from .params import BLANK, TYPE_A, TYPE_B, Params


def render_T(T, eps):
    img = np.zeros(T.shape + (3,))
    unk, non = T < 0, T > eps
    tr = ~unk & ~non
    img[unk] = (0.12, 0.14, 0.30)
    img[tr] = (1.0 - 0.7 * np.clip(T[tr] / eps, 0, 1))[:, None]          # lighter = flatter
    return img


def plot_graph(ax, graph, T, p: Params, robot=None, trail=None, title=""):
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    H, W = T.shape
    ax.imshow(render_T(T, p.eps), origin="lower", interpolation="nearest")
    tint = {TYPE_A: (0.2, 0.8, 0.3, 0.20), TYPE_B: (1.0, 0.5, 0.0, 0.25), BLANK: (0, 0, 0, 0)}
    for by in range(graph.block_type.shape[0]):
        for bx in range(graph.block_type.shape[1]):
            w, h = min(p.block, W - bx * p.block), min(p.block, H - by * p.block)
            fz = graph.frozen[by, bx]
            ax.add_patch(Rectangle((bx * p.block - 0.5, by * p.block - 0.5), w, h,
                                   fc=tint[graph.block_type[by, bx]],
                                   ec="cyan" if fz else "white", lw=1.6 if fz else 0.4))
    iu = np.argwhere(np.triu(graph.A))
    if len(iu):
        ax.add_collection(LineCollection([[graph.pos[i], graph.pos[j]] for i, j in iu],
                                         colors=(0.2, 1, 0.2, 0.45), linewidths=0.4))
    sc = ax.scatter(graph.pos[:, 0], graph.pos[:, 1], c=graph.u, cmap="viridis", vmin=0, vmax=1, s=14,
                    edgecolors=["red" if v else "none" for v in graph.b], linewidths=0.9)
    if trail is not None and len(trail) > 1:
        tr = np.array(trail)
        ax.plot(tr[:, 0], tr[:, 1], "r-", lw=1.0)
    if robot is not None:
        ax.plot(*robot, "r^", ms=9, mec="w")
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(-0.5, H - 0.5)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return sc
