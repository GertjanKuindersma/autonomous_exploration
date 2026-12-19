"""Command-line training run for the exploration policy (discrete SAC, Sec. 3.3).

    python -m exploration.train --episodes 3 --out runs/smoke           # quick check
    python -m exploration.train --episodes 300 --paper --out runs/paper # paper-sized network, fixed map

Each run writes to --out:
    config.json       all settings used (resolved map mode included)
    episodes.csv      one row per episode: return, coverage, decisions, losses, graph sizes, time per phase,
                      Q of the chosen actions (q_start, q_mean), and the return split into reward terms
                      (ret_info, ret_terrain, ret_cov, ret_time, ret_rep, ret_fail, ret_clip)
    checkpoint.pt     actor, twin Q-networks, log_alpha (saved after every episode)

Map mode (see DESIGN_TRACE.md section 11):
    fixed         one map (--seed) for all episodes, random start per episode. Paper Sec. 4.
    per-episode   map seed+k in episode k, start from the map generator. Our default without --paper.

Reward: Sec. 3.3.3 terms, see exploration/reward.py and DESIGN_TRACE.md section 10.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import ExplorationEnv
from .net import DiscreteSAC, NetConfig, ReplayBuffer, SACConfig, Transition
from .params import Params
from .reward import REWARD_TERMS
from .terrain import sample_start


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out", required=True, help="output directory for logs and checkpoint"
    )
    ap.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="number of training episodes (paper: 300)",
    )
    ap.add_argument(
        "--seed", type=int, default=0, help="base seed (map seed in fixed mode)"
    )
    ap.add_argument(
        "--size", type=int, default=64, help="map side in cells (paper: 64 m x 64 m)"
    )
    ap.add_argument(
        "--max-steps", type=int, default=128, help="decisions per episode (Sec. 4)"
    )
    ap.add_argument(
        "--coverage-goal",
        type=float,
        default=0.95,
        help="episode ends at this coverage (Sec. 4)",
    )
    ap.add_argument(
        "--map-mode",
        choices=["fixed", "per-episode"],
        default=None,
        help="fixed: one map, random start per episode (paper). per-episode: new map each episode. "
        "Default: fixed with --paper, per-episode otherwise.",
    )
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument(
        "--paper",
        action="store_true",
        help="use the paper's sizes: d=128, 6 encoder layers, batch 64, buffer 2500, learn-start 1000",
    )
    # network
    ap.add_argument("--d", type=int, default=None)
    ap.add_argument("--enc-layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    # SAC
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--buffer", type=int, default=None)
    ap.add_argument("--learn-start", type=int, default=None)
    ap.add_argument("--target-sync", type=int, default=None)
    ap.add_argument("--lr-actor", type=float, default=None)
    ap.add_argument("--lr-critic", type=float, default=None)
    ap.add_argument("--lr-alpha", type=float, default=None)
    ap.add_argument("--updates-per-step", type=int, default=1)
    return ap


def make_configs(a) -> tuple[NetConfig, SACConfig]:
    net = NetConfig()
    sac = SACConfig()
    if not a.paper:
        print("WARNING: running a smaller network")
        # small defaults for quick runs; --paper keeps the dataclass defaults above
        net = NetConfig(d=32, n_heads=4, n_enc_layers=2, ffn_dim=64)
        sac = SACConfig(
            learn_start=64, batch_size=16, buffer_capacity=500, target_sync_every=10
        )
    overrides_net = {
        k: v
        for k, v in dict(d=a.d, n_enc_layers=a.enc_layers, n_heads=a.heads).items()
        if v is not None
    }
    overrides_sac = {
        k: v
        for k, v in dict(
            batch_size=a.batch_size,
            buffer_capacity=a.buffer,
            learn_start=a.learn_start,
            target_sync_every=a.target_sync,
            lr_actor=a.lr_actor,
            lr_critic=a.lr_critic,
            lr_alpha=a.lr_alpha,
        ).items()
        if v is not None
    }
    return dataclasses.replace(net, **overrides_net), dataclasses.replace(
        sac, **overrides_sac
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
    net_cfg, sac_cfg = make_configs(a)
    params = Params()
    map_mode = "per-episode"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(
            dict(
                args=vars(a),
                map_mode=map_mode,
                net=dataclasses.asdict(net_cfg),
                sac=dataclasses.asdict(sac_cfg),
                graph=dataclasses.asdict(params),
                reward="exploration/reward.py RewardConfig()",
            ),
            indent=2,
        )
    )

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    agent = DiscreteSAC(net_cfg, sac_cfg, device=a.device)

    print(
        f"Creating SAC with {
            json.dumps(
                dict(
                    args=vars(a),
                    map_mode=map_mode,
                    net=dataclasses.asdict(net_cfg),
                    sac=dataclasses.asdict(sac_cfg),
                    graph=dataclasses.asdict(params),
                    reward='exploration/reward.py RewardConfig()',
                ),
                indent=2,
            )
        }"
    )

    buf = ReplayBuffer(sac_cfg.buffer_capacity, rng=rng)
    n_params = sum(p.numel() for p in agent.actor.parameters())
    print(
        f"policy parameters: {n_params:,}  | learn_start={sac_cfg.learn_start} batch={sac_cfg.batch_size} "
        f"buffer={sac_cfg.buffer_capacity} max_nodes={params.max_nodes} map_mode={map_mode} device={a.device}",
        flush=True,
    )

    dropped_total = 0
    with open(out / "episodes.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(EP_FIELDS)
        for ep in range(a.episodes):
            t0 = time.time()
            if map_mode == "fixed":
                map_seed = a.seed
                env = ExplorationEnv(seed=map_seed, size=a.size)
                start = sample_start(
                    env.m_true, np.random.default_rng(a.seed + 10_000 + ep)
                )
                obs = env.reset(start)
            else:
                map_seed = a.seed + ep
                env = ExplorationEnv(seed=map_seed, size=a.size)
                obs = env.graph.observation(env.pos)
                start = env.pos
            ep_return, ep_stats, steps, success = 0.0, [], 0, False
            n_seen, t_act, t_env, t_upd = [], 0.0, 0.0, 0.0
            q_taken, term_sum, clip_sum = [], {k: 0.0 for k in REWARD_TERMS}, 0.0
            for steps in range(1, a.max_steps + 1):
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
                done = info["coverage"] >= a.coverage_goal
                buf.add(Transition(obs, act, info["reward"], nxt, done=done))
                obs = nxt
                if len(buf) >= sac_cfg.learn_start:
                    for _ in range(a.updates_per_step):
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
