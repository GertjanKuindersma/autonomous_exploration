"""Discrete Soft Actor-Critic over the neighbour set N(v_t). Sec. 3.3.3, Eq. (20)-(22).

Equation numbers in comments refer to Zhao et al. (2026). Items not in the paper are tagged.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from ..graph import Observation
from .batch import GraphBatch, collate
from .config import NetConfig, SACConfig
from .heads import PolicyNet, QNet


def alpha_loss(H: torch.Tensor, log_alpha: torch.Tensor, H_target: torch.Tensor) -> torch.Tensor:
    """Temperature loss. d/d(log_alpha) = (H - H_target): if the policy is more random than the
    target, log_alpha decreases.  [ASSUMPTION] auto-tuning rule, not spelled out in the paper
    ("automatic adjustment mechanism", Sec. 3.3.3). Objective J(alpha) = E[-alpha (log pi + H_target)]
    is written in LSDRL (Cao et al. 2024, Sec. IV-C); we optimise log(alpha) so alpha stays positive.
    With H = -E[log pi], dJ/dalpha = H - H_target, which is what this loss reproduces."""
    return (log_alpha * (H.detach() - H_target)).mean()


@dataclass
class Transition:
    obs: Observation
    action: int          # node index v_j chosen from N(c)
    reward: float
    next_obs: Observation
    done: bool           # d_t: 1 only for true termination (95 % coverage), not for time-outs


class ReplayBuffer:
    """FIFO replay buffer, capacity from Sec. 4 (2500). Uniform sampling."""

    def __init__(self, capacity: int, rng=None):
        self.capacity = capacity
        self.data: list[Transition] = []
        self.pos = 0
        self.rng = rng if rng is not None else np.random.default_rng()

    def add(self, tr: Transition):
        if len(self.data) < self.capacity:
            self.data.append(tr)
        else:
            self.data[self.pos] = tr
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, n: int) -> list[Transition]:
        idx = self.rng.choice(len(self.data), size=n, replace=False)
        return [self.data[i] for i in idx]

    def __len__(self):
        return len(self.data)


class DiscreteSAC(nn.Module):
    def __init__(self, net_cfg: NetConfig, sac_cfg: SACConfig, device="cpu"):
        super().__init__()
        self.net_cfg, self.cfg, self.device = net_cfg, sac_cfg, device
        self.actor = PolicyNet(net_cfg)                      # Sec. 3.3.2
        self.q1, self.q2 = QNet(net_cfg), QNet(net_cfg)      # twin Q networks, Eq. (18)
        self.q1_t = copy.deepcopy(self.q1)                   # target networks, Eq. (21)
        self.q2_t = copy.deepcopy(self.q2)
        for p in list(self.q1_t.parameters()) + list(self.q2_t.parameters()):
            p.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(sac_cfg.init_alpha)))
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=sac_cfg.lr_actor)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()),
                                      lr=sac_cfg.lr_critic)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=sac_cfg.lr_alpha)
        self.n_updates = 0
        self.to(device)

    # ---- acting ----------------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: Observation, greedy: bool = False) -> int:
        """Sample v_j in N(c) from pi(a|o). Returns a global node index."""
        batch = collate([obs], self.net_cfg, self.device)
        logp, p = self.actor.log_probs(batch)
        if greedy:
            return int(p.argmax(dim=-1)[0])
        return int(torch.multinomial(p[0], 1)[0])

    @torch.no_grad()
    def q_min(self, obs: Observation) -> torch.Tensor:
        """min(Q1, Q2)(o, a) for every node a = v_j of the graph, shape (N,). Used for logging only."""
        batch = collate([obs], self.net_cfg, self.device)
        return torch.min(self.q1(batch), self.q2(batch))[0]

    # ---- learning --------------------------------------------------------------------
    def target_entropy(self, batch: GraphBatch) -> torch.Tensor:
        k = batch.nbr.sum(-1).clamp(min=1).float()
        return self.cfg.target_entropy_scale * torch.log(k)               # [LSDRL] 0.01 * log(k), per state

    def update(self, transitions: list[Transition], rewards=None) -> dict:
        """One SAC gradient step on a list of transitions. `rewards` overrides tr.reward (used by
        callers that compute the Sec. 3.3.3 reward elsewhere)."""
        B = len(transitions)
        batch = collate([t.obs for t in transitions], self.net_cfg, self.device)
        next_batch = collate([t.next_obs for t in transitions], self.net_cfg, self.device)
        a = torch.tensor([t.action for t in transitions], device=self.device)
        r = torch.tensor([t.reward if rewards is None else rewards[i]
                          for i, t in enumerate(transitions)], dtype=torch.float32, device=self.device)
        done = torch.tensor([float(t.done) for t in transitions], device=self.device)
        alpha = self.log_alpha.exp().detach()

        # ---- Eq. (21): soft target, expectation over the next state's neighbour actions
        with torch.no_grad():
            logp2, p2 = self.actor.log_probs(next_batch)
            q_min_t = torch.min(self.q1_t(next_batch), self.q2_t(next_batch))
            soft_v = (p2 * (q_min_t - alpha * logp2)).sum(-1)
            y = r + self.cfg.gamma * (1.0 - done) * soft_v                # (B,)

        # ---- Eq. (22): MSE on the taken action
        q1_a = self.q1(batch).gather(1, a[:, None]).squeeze(1)
        q2_a = self.q2(batch).gather(1, a[:, None]).squeeze(1)
        loss_q = ((q1_a - y) ** 2).mean() + ((q2_a - y) ** 2).mean()
        self.opt_q.zero_grad()
        loss_q.backward()
        self.opt_q.step()

        # ---- Eq. (20): policy loss, exact sum over N(c). Q is detached: only the actor moves here.
        logp, p = self.actor.log_probs(batch)
        with torch.no_grad():
            q_min = torch.min(self.q1(batch), self.q2(batch))
        loss_pi = (p * (alpha * logp - q_min)).sum(-1).mean()
        self.opt_actor.zero_grad()
        loss_pi.backward()
        self.opt_actor.step()

        # ---- temperature
        H = -(p * logp).sum(-1)
        loss_a = alpha_loss(H, self.log_alpha, self.target_entropy(batch))
        self.opt_alpha.zero_grad()
        loss_a.backward()
        self.opt_alpha.step()

        # ---- target network sync at fixed intervals (Sec. 3.3.3)
        self.n_updates += 1
        if self.n_updates % self.cfg.target_sync_every == 0:
            self.q1_t.load_state_dict(self.q1.state_dict())
            self.q2_t.load_state_dict(self.q2.state_dict())

        return dict(loss_q=loss_q.item(), loss_pi=loss_pi.item(), loss_alpha=loss_a.item(),
                    entropy=H.mean().item(), alpha=self.log_alpha.exp().item(),
                    q_mean=q_min.mean().item())
