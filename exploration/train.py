"""Command-line training run for the exploration policy (discrete SAC, Sec. 3.3).

    python -m exploration.train --episodes 3 --out runs/smoke           # quick check
    python -m exploration.train --episodes 300 --paper --out runs/paper # paper-sized network and buffer

Each run writes to --out:
    config.json       all settings used
    episodes.csv      one row per episode: coverage, decisions, losses, graph sizes, time per phase, memory
    memory.csv        one row per gradient update: batch graph sizes, node count, time, CUDA allocator state
    memory_summary.txt  torch.cuda.memory_summary() after the latest episode (CUDA only)
    oom.txt           written only if a CUDA out-of-memory error occurs
    checkpoint.pt     actor, twin Q-networks, log_alpha (saved after every episode)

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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory for logs and checkpoint")
    ap.add_argument("--episodes", type=int, default=300, help="number of training episodes (paper: 300)")
    ap.add_argument("--seed", type=int, default=0, help="base seed; episode k uses map seed+k")
    ap.add_argument("--size", type=int, default=64, help="map side in cells (paper: 64 m x 64 m)")
    ap.add_argument("--max-steps", type=int, default=128, help="decisions per episode (Sec. 4)")
    ap.add_argument("--coverage-goal", type=float, default=0.95, help="episode ends at this coverage (Sec. 4)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--paper", action="store_true",
                    help="use the paper's sizes: d=128, 6 encoder layers, batch 64, buffer 2500, learn-start 1000")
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
        # small defaults for quick runs; --paper keeps the dataclass defaults above
        net = NetConfig(d=32, n_heads=4, n_enc_layers=2, ffn_dim=64)
        sac = SACConfig(learn_start=64, batch_size=16, buffer_capacity=500, target_sync_every=10)
    overrides_net = {k: v for k, v in dict(d=a.d, n_enc_layers=a.enc_layers, n_heads=a.heads).items() if v is not None}
    overrides_sac = {k: v for k, v in dict(batch_size=a.batch_size, buffer_capacity=a.buffer,
                                           learn_start=a.learn_start, target_sync_every=a.target_sync,
                                           lr_actor=a.lr_actor, lr_critic=a.lr_critic,
                                           lr_alpha=a.lr_alpha).items() if v is not None}
    return dataclasses.replace(net, **overrides_net), dataclasses.replace(sac, **overrides_sac)


MB = 1024 ** 2
MEM_FIELDS = ["episode", "step", "update", "batch_n_max", "batch_n_mean", "n_nodes", "n_dropped",
              "t_update_s", "alloc_mb", "reserved_mb", "peak_alloc_mb", "alloc_retries", "ooms", "wall_s"]
EP_FIELDS = ["episode", "map_seed", "decisions", "coverage", "success", "updates",
             "loss_q", "loss_pi", "entropy", "alpha", "seconds",
             "n_max", "n_mean", "dropped", "t_act_s", "t_env_s", "t_update_s",
             "peak_alloc_mb", "reserved_mb", "alloc_retries"]


def cuda_mem(dev: torch.device) -> dict:
    """Allocator state. Empty dict of NaNs on CPU so the same code runs everywhere."""
    if dev.type != "cuda":
        return dict(alloc_mb=float("nan"), reserved_mb=float("nan"), peak_alloc_mb=float("nan"),
                    alloc_retries=0, ooms=0)
    st = torch.cuda.memory_stats(dev)
    return dict(alloc_mb=st.get("allocated_bytes.all.current", 0) / MB,
                reserved_mb=st.get("reserved_bytes.all.current", 0) / MB,
                peak_alloc_mb=st.get("allocated_bytes.all.peak", 0) / MB,
                alloc_retries=st.get("num_alloc_retries", 0), ooms=st.get("num_ooms", 0))


def write_oom_report(out: Path, dev, ep, step, n_updates, batch) -> None:
    lines = [f"OOM at episode {ep}, decision {step}, update {n_updates}",
             f"batch node counts (obs, next_obs): {[(len(t.obs.X), len(t.next_obs.X)) for t in batch]}",
             f"stats: {cuda_mem(dev)}"]
    if dev.type == "cuda":
        lines += ["", torch.cuda.memory_summary(dev, abbreviated=False)]
    (out / "oom.txt").write_text("\n".join(lines))


def train(a) -> None:
    net_cfg, sac_cfg = make_configs(a)
    params = Params()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(
        dict(args=vars(a), net=dataclasses.asdict(net_cfg), sac=dataclasses.asdict(sac_cfg),
             graph=dataclasses.asdict(params), reward="exploration/reward.py RewardConfig()"), indent=2))

    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    agent = DiscreteSAC(net_cfg, sac_cfg, device=a.device)
    buf = ReplayBuffer(sac_cfg.buffer_capacity, rng=rng)
    n_params = sum(p.numel() for p in agent.actor.parameters())
    print(f"policy parameters: {n_params:,}  | learn_start={sac_cfg.learn_start} batch={sac_cfg.batch_size} "
          f"buffer={sac_cfg.buffer_capacity} max_nodes={params.max_nodes} device={a.device}", flush=True)

    dropped_total = 0
    with open(out / "episodes.csv", "w", newline="") as f, open(out / "memory.csv", "w", newline="") as mf:
        log, mlog = csv.writer(f), csv.writer(mf)
        log.writerow(EP_FIELDS)
        mlog.writerow(MEM_FIELDS)
        for ep in range(a.episodes):
            t0 = time.time()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            env = ExplorationEnv(seed=a.seed + ep, size=a.size)
            obs = env.graph.observation(env.pos)
            ep_stats, steps, success = [], 0, False
            n_seen, t_act, t_env, t_upd = [], 0.0, 0.0, 0.0
            for steps in range(1, a.max_steps + 1):
                ta = time.perf_counter()
                act = agent.act(obs)
                t_act += time.perf_counter() - ta
                te = time.perf_counter()
                nxt, info = env.step(act)
                t_env += time.perf_counter() - te
                n_seen.append(info["n_nodes"])
                dropped_total += info["n_dropped"]
                done = info["coverage"] >= a.coverage_goal
                buf.add(Transition(obs, act, info["reward"], nxt, done=done))
                obs = nxt
                if len(buf) >= sac_cfg.learn_start:
                    for _ in range(a.updates_per_step):
                        batch = buf.sample(sac_cfg.batch_size)
                        sizes = [max(len(t.obs.X), len(t.next_obs.X)) for t in batch]
                        tu = time.perf_counter()
                        try:
                            ep_stats.append(agent.update(batch))
                        except torch.cuda.OutOfMemoryError:
                            write_oom_report(out, dev, ep, steps, agent.n_updates, batch)
                            raise
                        dt = time.perf_counter() - tu
                        t_upd += dt
                        m = cuda_mem(dev)
                        mlog.writerow([ep, steps, agent.n_updates, max(sizes), f"{np.mean(sizes):.1f}",
                                       info["n_nodes"], info["n_dropped"], f"{dt:.4f}",
                                       f"{m['alloc_mb']:.1f}", f"{m['reserved_mb']:.1f}",
                                       f"{m['peak_alloc_mb']:.1f}", m["alloc_retries"], m["ooms"],
                                       f"{time.time() - t0:.1f}"])
                        mf.flush()
                if done:
                    success = True
                    break
            cov = env.coverage()
            # no updates before learn_start: log blanks, not NaN, so warm-up is not mistaken for divergence
            mean = {k: float(np.mean([s[k] for s in ep_stats])) if ep_stats else None
                    for k in ("loss_q", "loss_pi", "entropy", "alpha")}
            fmt = lambda v, spec: format(v, spec) if v is not None else "-"
            m = cuda_mem(dev)
            log.writerow([ep, a.seed + ep, steps, f"{cov:.4f}", int(success), agent.n_updates,
                          fmt(mean['loss_q'], '.6g'), fmt(mean['loss_pi'], '.6g'), fmt(mean['entropy'], '.4f'),
                          fmt(mean['alpha'], '.4f'), f"{time.time() - t0:.1f}",
                          max(n_seen), f"{np.mean(n_seen):.1f}", dropped_total,
                          f"{t_act:.2f}", f"{t_env:.2f}", f"{t_upd:.2f}",
                          f"{m['peak_alloc_mb']:.1f}", f"{m['reserved_mb']:.1f}", m["alloc_retries"]])
            f.flush()
            print(f"ep {ep:4d} map {a.seed + ep:5d} steps {steps:3d} cov {cov:.3f} "
                  f"{'OK ' if success else '   '} updates {agent.n_updates:6d} "
                  f"N_max {max(n_seen):4d} "
                  f"loss_q {fmt(mean['loss_q'], '.4g')} H {fmt(mean['entropy'], '.3f')} alpha {fmt(mean['alpha'], '.3f')} "
                  f"t(act/env/upd) {t_act:.1f}/{t_env:.1f}/{t_upd:.1f}s "
                  f"mem peak {m['peak_alloc_mb']:.0f} reserved {m['reserved_mb']:.0f} MB retries {m['alloc_retries']} "
                  f"({time.time() - t0:.1f}s)", flush=True)
            if dev.type == "cuda":
                (out / "memory_summary.txt").write_text(torch.cuda.memory_summary(dev, abbreviated=False))
            torch.save(dict(actor=agent.actor.state_dict(), q1=agent.q1.state_dict(),
                            q2=agent.q2.state_dict(), log_alpha=agent.log_alpha.detach(),
                            episode=ep, n_updates=agent.n_updates), out / "checkpoint.pt")
    print(f"done. logs and checkpoint in {out}", flush=True)


def main(argv=None):
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
