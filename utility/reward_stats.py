"""Measure the reward terms over rollouts, to choose and justify the clip bounds.

    python -m utility.reward_stats --seeds 10 --size 64

Two behaviour policies are measured: greedy (best-utility unvisited neighbour) and uniform random over
N(c). Reports per-term statistics, the raw total, and how often the clip changes the reward.
"""
from __future__ import annotations

import argparse

import numpy as np

from exploration.env import ExplorationEnv
from exploration.policies import greedy_policy
from exploration.reward import RewardConfig

TERMS = ["info", "terrain", "cov", "time", "rep", "fail"]


def rollout(policy: str, seed: int, size: int, max_steps: int, rng):
    env = ExplorationEnv(seed=seed, size=size)
    rows = []
    for _ in range(max_steps):
        g = env.graph
        c = g.index_of(env.pos)
        if env.coverage() >= 0.95:
            break
        if policy == "greedy":
            j = greedy_policy(g, c)
        else:
            j = int(rng.choice(g.neighbors(c)))
        if j is None:
            break
        _, info = env.step(j)
        rows.append(info["reward_terms"])
        if info["reward_terms"]["d_cov"] < 0:
            raise AssertionError("coverage decreased")
    return rows


def summarise(name, rows, cfg: RewardConfig):
    raw = np.array([r["raw"] for r in rows])
    clipped = np.array([r["clipped"] for r in rows])
    print(f"\n== {name}: {len(rows)} decisions")
    print(f"{'term':>8} {'mean':>8} {'p1':>8} {'p99':>8} {'min':>8} {'max':>8}")
    for k in TERMS:
        v = np.array([r[k] for r in rows])
        print(f"{k:>8} {v.mean():8.3f} {np.percentile(v, 1):8.3f} {np.percentile(v, 99):8.3f} "
              f"{v.min():8.3f} {v.max():8.3f}")
    print(f"{'raw':>8} {raw.mean():8.3f} {np.percentile(raw, 1):8.3f} {np.percentile(raw, 99):8.3f} "
          f"{raw.min():8.3f} {raw.max():8.3f}")
    frac = np.mean(raw != clipped)
    print(f"clip [{cfg.r_min}, {cfg.r_max}] changes {100 * frac:.2f} % of decisions "
          f"({np.sum(raw > cfg.r_max)} above, {np.sum(raw < cfg.r_min)} below)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=128)
    a = ap.parse_args(argv)
    cfg = RewardConfig()
    rng = np.random.default_rng(0)
    for policy in ("greedy", "random"):
        rows = []
        for s in range(a.seeds):
            rows += rollout(policy, s, a.size, a.max_steps, rng)
        summarise(policy, rows, cfg)


if __name__ == "__main__":
    main()
