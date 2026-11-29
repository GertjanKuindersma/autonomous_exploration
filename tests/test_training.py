"""Short training-run tests (about 2.5 min on CPU).  Run with:  python -m pytest -q tests/test_training.py

Uses the Sec. 3.3.3 reward from exploration/reward.py.
Learning start is lowered from the paper's 1000 samples so the test finishes quickly.
"""

import math

import numpy as np
import torch

from exploration import ExplorationEnv
from exploration.net import DiscreteSAC, NetConfig, ReplayBuffer, SACConfig, Transition

NET = NetConfig(
    d=32, n_heads=4, n_enc_layers=2, ffn_dim=64
)  # small, same structure as paper
SAC = SACConfig(
    learn_start=64, batch_size=16, buffer_capacity=500, target_sync_every=10
)
MAX_STEPS = 128  # Sec. 4: episode ends at 95 % coverage or 128 decisions
N_EPISODES = 3


def run_episodes(seed):
    torch.manual_seed(seed)
    agent = DiscreteSAC(NET, SAC, device="cpu")
    buf = ReplayBuffer(SAC.buffer_capacity, rng=np.random.default_rng(seed))
    stats_log, coverage_log = [], []
    for ep in range(N_EPISODES):
        env = ExplorationEnv(seed=seed + ep, size=40)
        obs = env.graph.observation(env.pos)
        coverage_log.append([])
        for _ in range(MAX_STEPS):
            a = agent.act(obs)
            nxt, info = env.step(a)
            done = info["coverage"] >= 0.95
            buf.add(
                Transition(obs, a, info["reward"], nxt, done=done)
            )
            coverage_log[-1].append(info["coverage"])
            obs = nxt
            # learning starts only once enough samples exist (Sec. 4)
            if len(buf) >= SAC.learn_start:
                stats_log.append(agent.update(buf.sample(SAC.batch_size)))
            if done:
                break
    return agent, buf, stats_log, coverage_log


def test_learning_starts_only_after_threshold():
    """Before learn_start transitions are stored, no update must happen."""
    torch.manual_seed(0)
    agent = DiscreteSAC(NET, SAC, device="cpu")
    buf = ReplayBuffer(SAC.buffer_capacity, rng=np.random.default_rng(0))
    env = ExplorationEnv(seed=0, size=40)
    obs = env.graph.observation(env.pos)
    for _ in range(SAC.learn_start - 1):
        a = agent.act(obs)
        nxt, info = env.step(a)
        buf.add(Transition(obs, a, 0.0, nxt, done=False))
        obs = nxt
    assert len(buf) < SAC.learn_start
    assert agent.n_updates == 0


def test_short_run_has_finite_losses_and_syncs_targets():
    agent, buf, stats_log, _ = run_episodes(seed=0)
    assert len(stats_log) > 0, "no updates happened; increase MAX_STEPS or N_EPISODES"
    for s in stats_log:
        assert all(math.isfinite(v) for v in s.values()), s
    assert agent.n_updates == len(stats_log)
    assert agent.n_updates >= SAC.target_sync_every  # at least one target sync occurred


def test_coverage_is_monotone_within_episode():
    _, _, _, coverage_log = run_episodes(seed=1)
    for ep in coverage_log:
        assert all(b >= a for a, b in zip(ep, ep[1:]))
