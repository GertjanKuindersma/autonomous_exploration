"""Command-line training run for the exploration policy (discrete SAC, Sec. 3.3).

    python -m exploration.train --config configs/small.json --out runs/small   # small network, quick
    python -m exploration.train --config configs/paper.json --out runs/paper   # paper-sized network

All settings come from the --config file (see exploration/settings.py and configs/). There are no
overrides on the command line. To change a setting, copy a config file and edit the copy.

Each run writes to --out:
    config.json       the full settings used, copied from the config file (the file is the record)
    episodes.csv      one row per episode: return, coverage, decisions, losses, graph sizes, time per phase,
                      Q of the chosen actions (q_start, q_mean), and the return split into reward terms
                      (ret_info, ret_terrain, ret_cov, ret_time, ret_rep, ret_fail, ret_clip)
    checkpoint.pt     actor, twin Q-networks, log_alpha (saved after every episode)

Map mode (see DESIGN_TRACE.md section 11), set by run.map_mode in the config file:
    fixed         one map (run.seed) for all episodes, random start per episode. Paper Sec. 4.
    per-episode   map seed+k in episode k, start from the map generator.

Reward: Sec. 3.3.3 terms, see exploration/reward.py and DESIGN_TRACE.md section 10.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import ExplorationEnv
from .net import DiscreteSAC, ReplayBuffer, Transition
from .reward import REWARD_TERMS
from .settings import Settings, load
from .terrain import sample_start


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config", required=True, help="settings file, e.g. configs/small.json or configs/paper.json"
    )
    ap.add_argument(
        "--out", required=True, help="output directory for logs and checkpoint"
    )
    return ap


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def make_env(s: Settings, map_seed: int) -> ExplorationEnv:
    # the graph and reward settings come from the config file, not from the module defaults
    return ExplorationEnv(
        seed=map_seed,
        size=s.run.size,
        params=s.graph,
        sensor_radius=s.reward.sensor_radius,
        reward_cfg=s.reward,
    )


EP_FIELDS = [
    "episode",
    "map_seed",
    "start_x",
    "start_y",
    "decisions",
    "coverage",
    "success",
    "return",
    "updates",
    "loss_q",
    "loss_pi",
    "entropy",
    "alpha",
    "seconds",
    "n_max",
    "n_mean",
    "dropped",
    "t_act_s",
    "t_env_s",
    "t_update_s",
    # Q-value of the action taken: q_start at the first decision, q_mean over all decisions
    "q_start",
    "q_mean",
    # return split into the summed reward terms; ret_clip = return - sum(raw terms), the effect of clip()
    *[f"ret_{k}" for k in REWARD_TERMS],
    "ret_clip",
]


def train(a) -> None:
    s: Settings = load(a.config)
    r, sac_cfg = s.run, s.sac
    device = resolve_device(r.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(dict(source=str(a.config), **s.to_dict()), indent=2)
    )

    torch.manual_seed(r.seed)
    rng = np.random.default_rng(r.seed)
    agent = DiscreteSAC(s.net, sac_cfg, device=device)

    buf = ReplayBuffer(sac_cfg.buffer_capacity, rng=rng)
    n_params = sum(p.numel() for p in agent.actor.parameters())
    print(
        f"config {a.config}  | policy parameters: {n_params:,}  | d={s.net.d} enc_layers={s.net.n_enc_layers} "
        f"learn_start={sac_cfg.learn_start} batch={sac_cfg.batch_size} buffer={sac_cfg.buffer_capacity} "
        f"max_nodes={s.graph.max_nodes} map_mode={r.map_mode} device={device}",
        flush=True,
    )

    dropped_total = 0
    with open(out / "episodes.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(EP_FIELDS)
        for ep in range(r.episodes):
            t0 = time.time()
            if r.map_mode == "fixed":
                map_seed = r.seed
                env = make_env(s, map_seed)
                start = sample_start(
                    env.m_true, np.random.default_rng(r.seed + 10_000 + ep)
                )
                obs = env.reset(start)
            else:
                map_seed = r.seed + ep
                env = make_env(s, map_seed)
                obs = env.graph.observation(env.pos)
                start = env.pos
            ep_return, ep_stats, steps, success = 0.0, [], 0, False
            n_seen, t_act, t_env, t_upd = [], 0.0, 0.0, 0.0
            q_taken, term_sum, clip_sum = [], {k: 0.0 for k in REWARD_TERMS}, 0.0
            for steps in range(1, r.max_steps + 1):
                ta = time.perf_counter()
                act = agent.act(obs)
                q_taken.append(float(agent.q_min(obs)[act]))
                t_act += time.perf_counter() - ta
                te = time.perf_counter()
                nxt, info = env.step(act)
                t_env += time.perf_counter() - te
                n_seen.append(info["n_nodes"])
                dropped_total += info["n_dropped"]
                ep_return += info["reward"]
                for k in REWARD_TERMS:
                    term_sum[k] += info["reward_terms"][k]
                clip_sum += info["reward"] - info["reward_terms"]["raw"]
                done = info["coverage"] >= r.coverage_goal
                buf.add(Transition(obs, act, info["reward"], nxt, done=done))
                obs = nxt
                if len(buf) >= sac_cfg.learn_start:
                    for _ in range(r.updates_per_step):
                        batch = buf.sample(sac_cfg.batch_size)
                        tu = time.perf_counter()
                        ep_stats.append(agent.update(batch))
                        t_upd += time.perf_counter() - tu
                if done:
                    success = True
                    break
            cov = env.coverage()
            # no updates before learn_start: log blanks, not NaN, so warm-up is not mistaken for divergence
            mean = {
                k: float(np.mean([s[k] for s in ep_stats])) if ep_stats else None
                for k in ("loss_q", "loss_pi", "entropy", "alpha")
            }
            fmt = lambda v, spec: format(v, spec) if v is not None else "-"
            log.writerow(
                [
                    ep,
                    map_seed,
                    start[0],
                    start[1],
                    steps,
                    f"{cov:.4f}",
                    int(success),
                    f"{ep_return:.3f}",
                    agent.n_updates,
                    fmt(mean["loss_q"], ".6g"),
                    fmt(mean["loss_pi"], ".6g"),
                    fmt(mean["entropy"], ".4f"),
                    fmt(mean["alpha"], ".4f"),
                    f"{time.time() - t0:.1f}",
                    max(n_seen),
                    f"{np.mean(n_seen):.1f}",
                    dropped_total,
                    f"{t_act:.2f}",
                    f"{t_env:.2f}",
                    f"{t_upd:.2f}",
                    f"{q_taken[0]:.4f}",
                    f"{np.mean(q_taken):.4f}",
                    *[f"{term_sum[k]:.4f}" for k in REWARD_TERMS],
                    f"{clip_sum:.4f}",
                ]
            )
            f.flush()
            print(
                f"ep {ep:4d} map {map_seed:5d} steps {steps:3d} return {ep_return:7.2f} cov {cov:.3f} "
                f"{'OK ' if success else '   '} updates {agent.n_updates:6d} "
                f"N_max {max(n_seen):4d} "
                f"loss_q {fmt(mean['loss_q'], '.4g')} H {fmt(mean['entropy'], '.3f')} alpha {fmt(mean['alpha'], '.3f')} "
                f"t(act/env/upd) {t_act:.1f}/{t_env:.1f}/{t_upd:.1f}s "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
            torch.save(
                dict(
                    actor=agent.actor.state_dict(),
                    q1=agent.q1.state_dict(),
                    q2=agent.q2.state_dict(),
                    log_alpha=agent.log_alpha.detach(),
                    episode=ep,
                    n_updates=agent.n_updates,
                ),
                out / "checkpoint.pt",
            )
    print(f"done. logs and checkpoint in {out}", flush=True)


def main(argv=None):
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
