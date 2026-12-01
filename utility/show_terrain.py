"""Plot the terrain for a seed: ground truth (left) and what the robot has revealed (right).

    python -m utility.show_terrain --seed 3                 # revealed after the start sensor scan
    python -m utility.show_terrain --seed 3 --steps 50      # after 50 greedy exploration decisions
    python -m utility.show_terrain --seed 3 --save map.png  # write a PNG instead of opening a window

Unknown cells are dark blue. Brighter traversable cells are flatter.
"""
import argparse

import matplotlib.pyplot as plt

from exploration.env import ExplorationEnv
from exploration.params import Params
from exploration.policies import greedy_policy
from exploration.viz import render_T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="map seed")
    ap.add_argument("--size", type=int, default=64, help="map side in cells")
    ap.add_argument("--steps", type=int, default=0, help="greedy decisions before plotting")
    ap.add_argument("--save", default=None, help="write the figure to this file instead of showing it")
    a = ap.parse_args(argv)

    env = ExplorationEnv(seed=a.seed, size=a.size)
    trail = [env.pos]
    for _ in range(a.steps):
        g = env.graph
        j = greedy_policy(g, g.index_of(env.pos))
        if j is None or env.coverage() >= 0.95:
            break
        env.step(j)
        trail.append(env.pos)

    eps = Params().eps
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5))
    left.imshow(render_T(env.m_true, eps), origin="lower", interpolation="nearest")
    left.set_title(f"ground truth, seed {a.seed}")
    right.imshow(render_T(env.T, eps), origin="lower", interpolation="nearest")
    if len(trail) > 1:
        right.plot([p[0] for p in trail], [p[1] for p in trail], "r-", lw=1)
    right.plot(*env.pos, "r^", ms=9, mec="w")
    right.set_title(f"revealed: {100 * env.coverage():.1f} % of traversable area, {a.steps} steps")
    for ax in (left, right):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    if a.save:
        fig.savefig(a.save, dpi=120)
        print("saved", a.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
