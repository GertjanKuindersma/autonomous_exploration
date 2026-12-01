"""Demo: greedy baseline on the synthetic world.  python -m utility.demo --seed 0"""
import numpy as np

from exploration.env import ExplorationEnv
from exploration.policies import greedy_policy
from exploration.viz import plot_graph, render_T


def run_demo(seed=0, steps=150, out="demo.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    env = ExplorationEnv(seed)
    p = env.p
    trail, snaps = [env.pos], {}
    print(f"{'step':>4} {'nodes':>5} {'edges':>5} {'A/B/BLANK':>10} {'frozen':>6} {'cov':>6} {'new':>4} ok")
    g = env.graph
    for k in range(steps + 1):
        g = env.graph
        n = np.bincount(g.block_type.ravel(), minlength=3)
        if k % 10 == 0:
            print(f"{k:4d} {len(g):5d} {int(g.A.sum()) // 2:5d} {n[1]:3d}/{n[2]:2d}/{n[0]:2d} "
                  f"{int(g.frozen.sum()):6d} {env.coverage():6.2f}")
        if k in (0, 8, 25) or env.coverage() >= 0.95:
            snaps[k] = (g, env.T.copy(), env.pos, list(trail), env.coverage())
        c = g.index_of(env.pos)
        j = greedy_policy(g, c)
        if env.coverage() >= 0.95 or j is None:
            break
        _, info = env.step(j)
        trail.append(env.pos)
    print(f"finished after {k} decisions, coverage {env.coverage():.3f}")
    fig, axs = plt.subplots(1, 1 + len(snaps), figsize=(4.2 * (1 + len(snaps)), 4.4))
    axs[0].imshow(render_T(env.m_true, p.eps), origin="lower", interpolation="nearest")
    axs[0].set_title("ground truth m_true", fontsize=9)
    axs[0].set_xticks([]); axs[0].set_yticks([])
    for ax, (k, (g, T, pos, tr, cov)) in zip(axs[1:], sorted(snaps.items())):
        sc = plot_graph(ax, g, T, p, robot=pos, trail=tr, title=f"step {k}: {len(g)} nodes, cov {cov:.2f}")
    fig.colorbar(sc, ax=axs, label="node utility u_i", shrink=0.8)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--out", default="demo.png")
    a = ap.parse_args()
    run_demo(a.seed, a.steps, a.out)
