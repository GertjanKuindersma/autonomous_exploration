"""Analyse a training run: curves, held-out evaluation, and a rollout movie of a checkpoint.

    python -m utility.analyze plot     runs/Nov29                 # training curves from episodes.csv (+ returns.png)
    python -m utility.analyze evaluate runs/Nov29 --maps 100-109  # return of checkpoint vs greedy baseline
    python -m utility.analyze movie    runs/Nov29 --map 100       # GIF of one rollout of the checkpoint

Outputs go to <run>/analysis/. CPU only, so it does not compete with a GPU training run.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from exploration.env import ExplorationEnv
from exploration.graph import Observation
from exploration.net import NetConfig, PolicyNet, collate
from exploration.params import Params
from exploration.policies import greedy_policy
from exploration.reward import REWARD_TERMS
from exploration.viz import plot_graph, render_T


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def run_settings(cfg: dict) -> dict:
    """Run settings from config.json. Runs before the config-file change store them under 'args'."""
    return cfg["run"] if "run" in cfg else cfg["args"]


def load_run(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    net_cfg = NetConfig(**cfg["net"])
    ck = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    actor = PolicyNet(net_cfg)
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return cfg, net_cfg, actor, ck


def read_episodes(run: Path):
    with open(run / "episodes.csv") as f:
        return list(csv.DictReader(f))


def _roll(x, w=10):
    """Centred moving mean over w episodes. NaN-aware, normalised at the edges, and works for runs
    shorter than w (np.convolve 'same' would return the wrong length there)."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(len(x))
    lo, hi = np.maximum(0, i - w // 2), np.minimum(len(x), i + w // 2 + 1)
    num, den = cs[hi] - cs[lo], cn[hi] - cn[lo]
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def plot_returns(rows, run: Path, out: Path):
    """returns.png: episode return vs the Q-value of the chosen actions, and the return split into
    the summed reward terms (plus the clip correction). Needs the columns that train.py writes
    since the Q/term logging was added; older runs are skipped with a message."""
    import matplotlib.pyplot as plt

    if "q_start" not in rows[0] or f"ret_{REWARD_TERMS[0]}" not in rows[0]:
        print(f"{run.name}: episodes.csv has no Q-value / reward-term columns, skipping returns.png")
        return
    col = lambda k: np.array([_num(r.get(k)) for r in rows])
    ep = np.arange(len(rows))
    ret, q0, qm, clip = col("return"), col("q_start"), col("q_mean"), col("ret_clip")
    terms = {k: col(f"ret_{k}") for k in REWARD_TERMS}
    half = len(rows) // 2

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    a.plot(ep, ret, ".", alpha=0.35, label="return (sum of clipped rewards)")
    a.plot(ep, _roll(ret), "k", label="return, 10-episode mean")
    a.plot(ep, q0, ".", alpha=0.35, c="C1", label="Q(s0, a0)")
    a.plot(ep, _roll(q0), "C1", label="Q(s0, a0), 10-episode mean")
    a.plot(ep, _roll(qm), "C2", label="mean Q(s_t, a_t), 10-episode mean")
    a.set_xlabel("episode")
    a.set_title("Return vs Q-value of the chosen actions")
    a.legend(fontsize=8)

    a = ax[0, 1]
    sc = a.scatter(ret, q0, c=ep, cmap="viridis", s=12)
    lim = [np.nanmin([ret, q0]), np.nanmax([ret, q0])]
    a.plot(lim, lim, "k--", lw=1, label="Q = return")
    a.set_xlabel("episode return")
    a.set_ylabel("Q(s0, a0) at first decision")
    a.set_title("Calibration: first-step Q vs realised return")
    a.legend(fontsize=8)
    fig.colorbar(sc, ax=a, label="episode")

    a = ax[1, 0]
    for k in REWARD_TERMS:
        a.plot(ep, _roll(terms[k]), label=f"ret_{k}")
    a.plot(ep, _roll(clip), ":", c="gray", label="ret_clip")
    a.plot(ep, _roll(ret), "k", lw=1.5, label="return")
    a.axhline(0, c="gray", lw=0.5)
    a.set_xlabel("episode")
    a.set_title("Return split into reward terms (10-episode mean)")
    a.legend(fontsize=8, ncol=2)

    a = ax[1, 1]
    names = list(REWARD_TERMS) + ["clip", "return"]
    series = [terms[k] for k in REWARD_TERMS] + [clip, ret]
    x = np.arange(len(names))
    for i, (lbl, sl) in enumerate([("first half", slice(0, half)), ("second half", slice(half, None))]):
        means = [np.nanmean(s[sl]) for s in series]
        stds = [np.nanstd(s[sl]) for s in series]
        a.bar(x + (i - 0.5) * 0.4, means, 0.4, yerr=stds, capsize=2, label=lbl)
    a.set_xticks(x)
    a.set_xticklabels(names)
    a.axhline(0, c="gray", lw=0.5)
    a.set_ylabel("mean per episode (bar), std (whisker)")
    a.set_title("Where the return comes from: first vs second half of training")
    a.legend(fontsize=8)

    fig.suptitle(f"{run.name}: return, Q-value and reward terms, {len(rows)} episodes")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "returns.png", dpi=110)
    print("wrote", out / "returns.png")


# ---------------------------------------------------------------------------------------------
def cmd_plot(run: Path, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_episodes(run)
    ep = np.arange(len(rows))
    col = lambda k: np.array([_num(r.get(k)) for r in rows])
    cov, succ, dec = col("coverage"), col("success"), col("decisions")
    ret = col("return") if "return" in rows[0] else None
    lq, lpi, H, al = col("loss_q"), col("loss_pi"), col("entropy"), col("alpha")
    n_max, n_mean, sec, t_upd = (
        col("n_max"),
        col("n_mean"),
        col("seconds"),
        col("t_update_s"),
    )
    roll = _roll

    fig, ax = plt.subplots(3, 2, figsize=(13, 12))
    a = ax[0, 0]
    if ret is not None:
        a.plot(ep, ret, ".", alpha=0.4, label="episode return")
        a.plot(ep, roll(ret), "k", label="10-episode mean")
        a.legend()
        a.set_title("Return per episode")
    else:
        a.text(
            0.5,
            0.5,
            "episode return not logged in this run\n(added to train.py after this run)",
            ha="center",
            va="center",
            transform=a.transAxes,
        )
        a.set_title("Return per episode: not available")
    a = ax[0, 1]
    a.plot(ep, cov, ".", alpha=0.4, label="coverage")
    a.plot(ep, roll(cov), "k", label="10-episode mean")
    a.plot(ep[succ == 1], cov[succ == 1], "g*", ms=10, label="reached 95 %")
    a.axhline(0.95, ls="--", c="gray")
    a.set_ylim(0, 1)
    a.legend()
    a.set_title("Coverage per episode")
    a = ax[1, 0]
    a.plot(ep, dec, ".", alpha=0.5)
    a.set_title("Decisions per episode (128 = time-out)")
    a = ax[1, 1]
    a.plot(ep, lq, label="loss_q")
    a.plot(ep, lpi, label="loss_pi")
    a.set_yscale("symlog")
    a.legend()
    a.set_title("Losses (mean over episode's updates)")
    a = ax[2, 0]
    a.plot(ep, H, label="entropy")
    a.plot(ep, al, label="alpha")
    a.legend()
    a.set_title("Policy entropy and temperature")
    a = ax[2, 1]
    a.plot(ep, n_max, label="largest graph in episode")
    a.plot(ep, n_mean, label="mean graph size")
    a.axhline(
        Params().max_nodes, c="r", ls="--", label=f"node cap {Params().max_nodes}"
    )
    a.legend()
    a.set_title("Graph size")
    fig.suptitle(f"{run.name}: {len(rows)} episodes")
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training.png", dpi=110)

    fig, a = plt.subplots(figsize=(8, 4))
    a.plot(ep, sec, ".", alpha=0.5, label="episode seconds")
    a.plot(ep, t_upd, ".", alpha=0.5, label="update seconds")
    a.plot(ep, sec - t_upd, ".", alpha=0.5, label="act + env seconds")
    a.legend()
    a.set_title("Time per episode")
    fig.tight_layout()
    fig.savefig(out / "timing.png", dpi=110)
    print("wrote", out / "training.png", out / "timing.png")
    plot_returns(rows, run, out)


# ---------------------------------------------------------------------------------------------
def rollout(actor, map_seed, size, max_steps, greedy, start=None):
    """One episode. Returns list of per-decision dicts and the final env.

    The action RNG is seeded from map_seed, so a given map gives the same sampled rollout
    whether it is run from `evaluate` or `movie`."""
    rng = np.random.default_rng(map_seed)
    env = ExplorationEnv(seed=map_seed, size=size)
    if start is not None:
        obs = env.reset(start)
    else:
        obs = env.graph.observation(env.pos)
    steps = []
    for k in range(max_steps):
        g = env.graph
        if greedy:
            j = greedy_policy(g, obs.c)
            probs = None
        else:
            batch = collate([obs], actor.cfg, "cpu")
            with torch.no_grad():
                _, p = actor.log_probs(batch)
            p = p[0].numpy()
            j = int(rng.choice(len(p), p=p / p.sum())) if p.sum() > 0 else None
            probs = p
        if j is None:
            break
        steps.append(
            dict(
                obs=obs,
                graph=g,
                pos=env.pos,
                action=j,
                probs=probs,
                T=env.T.copy(),
                coverage_before=env.coverage(),
            )
        )
        nxt, info = env.step(j)
        steps[-1]["reward"] = info["reward"]
        steps[-1]["coverage_after"] = info["coverage"]
        obs = nxt
        if info["coverage"] >= 0.95:
            break
    return steps, env


def cmd_evaluate(run: Path, out: Path, maps, max_steps: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg, net_cfg, actor, ck = load_run(run)
    size = run_settings(cfg)["size"]
    res = {"learned (sampled)": [], "greedy baseline": []}
    for m in maps:
        for name, greedy in [("learned (sampled)", False), ("greedy baseline", True)]:
            steps, env = rollout(actor, m, size, max_steps, greedy)
            res[name].append(
                dict(
                    map=m,
                    ret=sum(s["reward"] for s in steps),
                    cov=env.coverage(),
                    dec=len(steps),
                )
            )
            print(
                f"{name:18s} map {m:4d}: return {res[name][-1]['ret']:8.2f}  cov {res[name][-1]['cov']:.3f}"
                f"  decisions {res[name][-1]['dec']}",
                flush=True,
            )

    out.mkdir(parents=True, exist_ok=True)
    with open(out / "evaluation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "map", "return", "coverage", "decisions"])
        for name, rows in res.items():
            for r in rows:
                w.writerow(
                    [name, r["map"], f"{r['ret']:.3f}", f"{r['cov']:.4f}", r["dec"]]
                )

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(maps))
    for i, (name, rows) in enumerate(res.items()):
        ax[0].bar(x + (i - 0.5) * 0.4, [r["ret"] for r in rows], 0.4, label=name)
        ax[1].bar(x + (i - 0.5) * 0.4, [r["cov"] for r in rows], 0.4, label=name)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([str(m) for m in maps])
        a.set_xlabel("held-out map seed")
    ax[0].set_ylabel("episode return (Sec. 3.3.3 reward)")
    ax[0].legend()
    ax[1].set_ylabel("coverage at end")
    ax[1].axhline(0.95, ls="--", c="gray")
    fig.suptitle(
        f"{run.name}: last checkpoint (episode {ck['episode']}, {ck['n_updates']} updates) on unseen maps"
    )
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=110)
    print("wrote", out / "evaluation.png")


# ---------------------------------------------------------------------------------------------
def cmd_movie(run: Path, out: Path, map_seed: int, max_steps: int, greedy: bool):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    cfg, net_cfg, actor, ck = load_run(run)
    steps, env = rollout(actor, map_seed, run_settings(cfg)["size"], max_steps, greedy)
    p = Params()
    trail = [s["pos"] for s in steps] + [env.pos]
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13, 4.8))
    ax_map = fig.add_subplot(1, 3, 1)
    ax_graph = fig.add_subplot(1, 3, 2)
    ax_pi = fig.add_subplot(1, 3, 3)
    writer = PillowWriter(fps=3)
    name = out / f"rollout_map{map_seed}_{'greedy' if greedy else 'sampled'}.gif"
    with writer.saving(fig, str(name), dpi=80):
        for k, s in enumerate(steps + [None]):
            for a in (ax_map, ax_graph, ax_pi):
                a.clear()
            T = steps[-1]["T"] if s is None else s["T"]
            g = steps[-1]["graph"] if s is None else s["graph"]
            pos = env.pos if s is None else s["pos"]
            ax_map.imshow(render_T(T, p.eps), origin="lower", interpolation="nearest")
            tr = np.array(trail[: k + 1])
            ax_map.plot(tr[:, 0], tr[:, 1], "r-", lw=1)
            ax_map.plot(*pos, "r^", ms=9, mec="w")
            ax_map.set_title("robot's map (blue = unknown)", fontsize=9)
            ax_map.set_xticks([])
            ax_map.set_yticks([])
            plot_graph(
                ax_graph,
                g,
                T,
                p,
                robot=pos,
                title="graph: colour = utility u_i, red edge = unvisited",
            )
            if s is not None:
                nb = s["obs"].N
                ax_graph.plot(
                    g.pos[nb, 0], g.pos[nb, 1], "o", mfc="none", mec="m", ms=12, mew=2
                )
                ax_graph.plot(
                    g.pos[s["action"], 0], g.pos[s["action"], 1], "*", c="m", ms=16
                )
                if s["probs"] is not None:
                    ax_pi.bar(
                        range(len(nb)),
                        s["probs"][nb],
                        color=["m" if j == s["action"] else "gray" for j in nb],
                    )
                    ax_pi.set_xticks(range(len(nb)))
                    ax_pi.set_xticklabels([f"{g.u[j]:.2f}" for j in nb], fontsize=7)
                    ax_pi.set_xlabel("neighbour utility u_j", fontsize=8)
                    ax_pi.set_ylabel("pi(a = v_j | o_t)")
                    ax_pi.set_ylim(0, 1)
                    ax_pi.set_title(
                        f"policy over N(c); chosen: {'greedy' if greedy else 'sampled'}",
                        fontsize=9,
                    )
                ret_so_far = sum(x["reward"] for x in steps[:k])
            else:
                ret_so_far = sum(x["reward"] for x in steps)
                ax_pi.text(
                    0.5, 0.5, "end of rollout", ha="center", transform=ax_pi.transAxes
                )
            cov_now = env.coverage() if s is None else s["coverage_before"]
            fig.suptitle(
                f"{run.name}, map {map_seed}, decision {k}: coverage {cov_now:.2f}, "
                f"return so far {ret_so_far:.1f}",
                fontsize=10,
            )
            writer.grab_frame()
    print(
        "wrote", name, f"({len(steps)} decisions, final coverage {env.coverage():.3f})"
    )


def parse_maps(s: str):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plot", "evaluate", "movie"):
        s = sub.add_parser(name)
        s.add_argument("run", type=Path)
        s.add_argument("--out", type=Path, default=None)
        if name == "evaluate":
            s.add_argument(
                "--maps",
                default="900-909",
                help="held-out map seeds, e.g. 100-109 or 1,5,9",
            )
            s.add_argument("--max-steps", type=int, default=128)
        if name == "movie":
            s.add_argument(
                "--map", type=int, default=100, help="map seed to roll out on"
            )
            s.add_argument("--max-steps", type=int, default=128)
            s.add_argument(
                "--greedy",
                action="store_true",
                help="greedy instead of sampled actions",
            )
    a = ap.parse_args(argv)
    out = a.out or (a.run / "analysis")
    if a.cmd == "plot":
        cmd_plot(a.run, out)
    elif a.cmd == "evaluate":
        cmd_evaluate(a.run, out, parse_maps(a.maps), a.max_steps)
    else:
        cmd_movie(a.run, out, a.map, a.max_steps, a.greedy)


if __name__ == "__main__":
    main()
