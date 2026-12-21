"""Render the terrain of a range of map seeds, one image file per seed.

    python -m utility.render_maps --seeds 100-109 --out maps/                 # ground truth + start scan
    python -m utility.render_maps --seeds 1,5,9 --out maps/ --steps 50        # after 50 greedy decisions
    python -m utility.render_maps --seeds 0-99 --out maps/ --format pdf --size 96

Seeds are either an inclusive range "a-b" or a comma-separated list "1,5,9". For each seed the
output is <out>/map_<seed>.<format>: a side-by-side of the ground truth (left) and what the robot
has revealed (right), same rendering as utility.show_terrain. Existing files are overwritten.
Uses the non-interactive Agg backend, so it works on headless machines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from matplotlib.figure import Figure

from exploration.env import ExplorationEnv
from exploration.params import Params
from exploration.policies import greedy_policy
from exploration.viz import render_T


def parse_seeds(s: str):
    if "-" in s:
        a, b = s.split("-", 1)
        lo, hi = int(a), int(b)
        if hi < lo:
            raise argparse.ArgumentTypeError(f"empty seed range {s!r}")
        return list(range(lo, hi + 1))
    return [int(x) for x in s.split(",") if x.strip()]


def render_seed(seed: int, size: int, steps: int, path: Path, dpi: int, eps: float):
    env = ExplorationEnv(seed=seed, size=size)
    trail = [env.pos]
    done = 0
    for _ in range(steps):
        g = env.graph
        j = greedy_policy(g, g.index_of(env.pos))
        if j is None or env.coverage() >= 0.95:
            break
        env.step(j)
        trail.append(env.pos)
        done += 1

    fig = Figure(figsize=(10, 5))
    left, right = fig.subplots(1, 2)
    left.imshow(render_T(env.m_true, eps), origin="lower", interpolation="nearest")
    left.set_title(f"ground truth, seed {seed}")
    right.imshow(render_T(env.T, eps), origin="lower", interpolation="nearest")
    if len(trail) > 1:
        right.plot([p[0] for p in trail], [p[1] for p in trail], "r-", lw=1)
    right.plot(*env.pos, "r^", ms=9, mec="w")
    right.set_title(
        f"revealed: {100 * env.coverage():.1f} % of traversable area, {done} steps"
    )
    for ax in (left, right):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    return done, env.coverage()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seeds", type=parse_seeds, required=True,
                    help="map seeds: range 'a-b' (inclusive) or list '1,5,9'")
    ap.add_argument("--out", type=Path, required=True, help="output directory (created if missing)")
    ap.add_argument("--size", type=int, default=64, help="map side in cells")
    ap.add_argument("--steps", type=int, default=0, help="greedy exploration decisions before rendering")
    ap.add_argument("--format", default="png", choices=["png", "pdf", "svg", "jpg"],
                    help="output file format")
    ap.add_argument("--dpi", type=int, default=120)
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    eps = Params().eps
    for seed in a.seeds:
        path = a.out / f"map_{seed}.{a.format}"
        done, cov = render_seed(seed, a.size, a.steps, path, a.dpi, eps)
        print(f"seed {seed}: {done} steps, coverage {cov:.3f} -> {path}", flush=True)
    print(f"rendered {len(a.seeds)} maps to {a.out}")


if __name__ == "__main__":
    main()
