"""Tests for exploration.net. Run:  python -m pytest -q tests/test_net.py"""
import math

import numpy as np
import pytest
import torch

from exploration import ExplorationEnv
from exploration.graph import Observation
from exploration.net import (DiscreteSAC, NetConfig, PolicyNet, QNet, ReplayBuffer, SACConfig,
                             Transition, alpha_loss, collate)

torch.manual_seed(0)
SMALL = NetConfig(d=32, n_heads=4, n_enc_layers=2, ffn_dim=64)     # fast tests, same structure


def obs_from(X, A, c):
    X = np.asarray(X, np.float32)
    A = np.asarray(A, bool)
    N = np.flatnonzero(A[c])
    return Observation(X=X, A=A, c=c, N=N)


def chain_obs(n=6, c=2, seed=0):
    """Path graph 0-1-2-...-(n-1) with random features."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 64, n), rng.uniform(0, 64, n),
                         rng.uniform(0, 1, n), rng.integers(0, 2, n)])
    A = np.zeros((n, n), bool)
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = True
    return obs_from(X, A, c)


# ---- Sec. 3.3.1 / Eq. (13): the adjacency mask -------------------------------------------
def test_blocked_mask_follows_eq13():
    o = chain_obs(5)
    b = collate([o], SMALL)
    bl = b.blocked[0]
    assert not bl.diagonal().any()                      # self-attention always allowed
    assert not bl[0, 1] and not bl[1, 0]                # edges: M_ij = 0
    assert bl[0, 2]                                     # no edge: M_ij = 1


def test_encoder_mask_isolates_components():
    """Two disconnected components: changing features of one must not change the other's encoding."""
    n = 8
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (n, 4)).astype(np.float32)
    A = np.zeros((n, n), bool)
    for i in range(3):                                   # component 1: nodes 0..3
        A[i, i + 1] = A[i + 1, i] = True
    for i in range(4, 7):                                # component 2: nodes 4..7
        A[i, i + 1] = A[i + 1, i] = True
    net = PolicyNet(SMALL).eval()
    o1 = obs_from(X, A, c=0)
    X2 = X.copy()
    X2[4:] += 5.0                                        # perturb component 2 only
    o2 = obs_from(X2, A, c=0)
    H1, _, _ = net.net(collate([o1], SMALL))
    H2, _, _ = net.net(collate([o2], SMALL))
    assert torch.allclose(H1[0, :4], H2[0, :4], atol=1e-5)
    assert not torch.allclose(H1[0, 4:], H2[0, 4:], atol=1e-3)


# ---- Eq. (17): the policy lives on N(c) only ---------------------------------------------
def test_policy_is_distribution_over_neighbours_only():
    o = chain_obs(6, c=2)
    net = PolicyNet(SMALL).eval()
    logp, p = net.log_probs(collate([o], SMALL))
    assert set(np.flatnonzero(p[0].detach().numpy() > 0)) == {1, 3}
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.isfinite(logp).all()


def test_padding_does_not_change_policy():
    """Batching with a larger graph must give the same probabilities as the graph alone."""
    o = chain_obs(5, c=1, seed=3)
    big = chain_obs(12, c=4, seed=4)
    net = PolicyNet(SMALL).eval()
    _, p_single = net.log_probs(collate([o], SMALL))
    _, p_batch = net.log_probs(collate([o, big], SMALL))
    assert torch.allclose(p_single[0, :5], p_batch[0, :5], atol=1e-5)
    assert (p_batch[0, 5:] == 0).all()


def test_pointer_clipping_bounds_logits():
    o = chain_obs(6, c=2)
    net = PolicyNet(SMALL).eval()
    w = net.logits(collate([o], SMALL))[0, [1, 3]]
    assert (w.abs() <= SMALL.beta + 1e-6).all()          # Eq. (16) beta * tanh(.)


def test_isolated_robot_node_is_rejected():
    X = np.zeros((3, 4), np.float32)
    o = obs_from(X, np.zeros((3, 3), bool), c=0)
    with pytest.raises(ValueError):
        collate([o], SMALL)


# ---- Eq. (18): Q-network -----------------------------------------------------------------
def test_q_output_shape_and_independence_of_networks():
    o = chain_obs(6, c=2)
    b = collate([o], SMALL)
    q = QNet(SMALL)
    assert q(b).shape == (1, 6)
    policy_params = {id(p) for p in PolicyNet(SMALL).parameters()}
    assert not any(id(p) in policy_params for p in q.parameters())


# ---- Eq. (20)-(22): SAC --------------------------------------------------------------------
def random_transitions(n, seed=0):
    rng = np.random.default_rng(seed)
    trs = []
    for _ in range(n):
        o = chain_obs(int(rng.integers(3, 9)), c=int(rng.integers(0, 3)), seed=int(rng.integers(1000)))
        nbr = [int(j) for j in o.N]
        o2 = chain_obs(len(o.X), c=nbr[0], seed=int(rng.integers(1000)))
        trs.append(Transition(obs=o, action=nbr[0], reward=float(rng.normal()), next_obs=o2,
                              done=bool(rng.random() < 0.2)))
    return trs


def test_sac_update_is_finite_and_updates_params():
    agent = DiscreteSAC(SMALL, SACConfig(learn_start=0, batch_size=8), device="cpu")
    before = [p.clone() for p in agent.actor.parameters()][:1]
    stats = agent.update(random_transitions(8))
    assert all(math.isfinite(v) for v in stats.values())
    assert not torch.equal(before[0], list(agent.actor.parameters())[0])


def test_alpha_loss_direction():
    """Policy more random than target (H > H_target) must push log_alpha down."""
    la = torch.tensor(0.0, requires_grad=True)
    loss = alpha_loss(torch.tensor([2.0]), la, torch.tensor([1.0]))
    loss.backward()
    assert la.grad.item() > 0          # gradient descent then decreases log_alpha


def test_target_networks_sync_at_interval():
    cfg = SACConfig(target_sync_every=2)
    agent = DiscreteSAC(SMALL, cfg, device="cpu")
    tr = random_transitions(4)
    agent.update(tr)
    t_before = [p.clone() for p in agent.q1_t.parameters()][0]
    assert torch.equal(t_before, [p for p in agent.q1_t.parameters()][0])   # no sync yet
    agent.update(tr)                                                         # 2nd update -> sync
    assert torch.equal([p for p in agent.q1.parameters()][0],
                       [p for p in agent.q1_t.parameters()][0])


def test_critic_fits_fixed_targets():
    """Sanity check: with a high learning rate, the critic error on a fixed batch goes down."""
    torch.manual_seed(0)
    cfg = SACConfig(lr_critic=1e-3, lr_actor=1e-5, lr_alpha=1e-5, target_sync_every=10**9)
    agent = DiscreteSAC(SMALL, cfg, device="cpu")
    tr = random_transitions(16, seed=5)
    first = agent.update(tr)["loss_q"]
    for _ in range(60):
        last = agent.update(tr)["loss_q"]
    assert last < first


def test_act_returns_neighbour():
    o = chain_obs(6, c=2)
    agent = DiscreteSAC(SMALL, SACConfig(), device="cpu")
    for _ in range(20):
        assert agent.act(o) in (1, 3)
    assert agent.act(o, greedy=True) in (1, 3)


# ---- integration with the real environment ---------------------------------------------------
def test_rollout_on_real_graph_runs_and_updates():
    env = ExplorationEnv(seed=0, size=40)
    agent = DiscreteSAC(SMALL, SACConfig(learn_start=0, batch_size=8), device="cpu")
    buf = ReplayBuffer(200, rng=np.random.default_rng(0))
    obs = env.graph.observation(env.pos)
    for _ in range(40):
        a = agent.act(obs)
        nxt, info = env.step(a)
        buf.add(Transition(obs, a, info["reward"], nxt, done=info["coverage"] >= 0.95))
        obs = nxt
        if len(buf) >= 8:
            stats = agent.update(buf.sample(8))
            assert all(math.isfinite(v) for v in stats.values())


def test_no_row_is_fully_masked_in_padded_batch():
    """Regression: a fully masked attention row gives NaN (torch 2.3.1), which poisons real nodes."""
    b = collate([chain_obs(5, c=1, seed=3), chain_obs(12, c=4, seed=4)], SMALL)
    assert not b.blocked.all(-1).any()
    net = PolicyNet(SMALL).eval()
    logp, p = net.log_probs(b)
    assert torch.isfinite(logp).all() and torch.isfinite(p).all()
