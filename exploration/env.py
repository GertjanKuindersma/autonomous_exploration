"""ExplorationEnv: glue between the ground-truth simulator, the node graph and the reward.

reset()/step() follow the usual RL shape, but the observation is a graph (`Observation`) and the
action is the index of a neighbour node. `info["reward"]` is the clipped reward of Sec. 3.3.3
(see exploration/reward.py); `info["reward_terms"]` holds the raw terms.
"""
from __future__ import annotations

import math

import numpy as np

from .graph import NodeGraphBuilder, Observation
from .params import Params
from .reward import RewardCalculator, RewardConfig
from .sim import TerrainSim


class ExplorationEnv:
    def __init__(self, seed=0, size=64, params: Params = Params(), sensor_radius=8,
                 reward_cfg: RewardConfig | None = None):
        self.p = params
        self.sim = TerrainSim(seed, size, params, sensor_radius)
        self.reward = RewardCalculator(reward_cfg or RewardConfig(sensor_radius=sensor_radius), params)
        self.reset(self.sim.start)

    # convenience accessors (read-only views of the simulator)
    @property
    def T(self):
        return self.sim.T

    @property
    def m_true(self):
        return self.sim.m_true

    @property
    def known(self):
        return self.sim.known

    def coverage(self):
        return self.sim.coverage()

    def reset(self, start) -> Observation:
        sim = self.sim
        sim.clear()
        self.builder = NodeGraphBuilder(sim.m_true.shape, self.p)
        sim.reveal(start)
        g = self.builder.update(sim.T)
        T = sim.T
        ok = [i for i, (x, y) in enumerate(g.pos) if T[y, x] >= 0]       # nearest known node
        d = np.hypot(*(g.pos[ok] - np.array(start)).T)
        self.pos = tuple(int(v) for v in g.pos[ok[int(np.argmin(d))]])
        self.builder.mark_reached(self.pos)                              # start block counts as reached
        sim.reveal(self.pos)
        self.graph = self.builder.update(sim.T)
        self.reward.reset(sim.T, sim.coverage())
        return self.graph.observation(self.pos)

    def step(self, target_idx):
        g = self.graph
        c = g.index_of(self.pos)
        assert g.A[c, target_idx], "target must be a neighbour of the current node"
        # facts about the decision, taken from the graph the policy saw
        s_target = float(g.s[target_idx])
        visited_before = bool(g.b[target_idx] == 1.0)
        target_xy = tuple(int(v) for v in g.pos[target_idx])
        dist = math.hypot(target_xy[0] - self.pos[0], target_xy[1] - self.pos[1])

        known0 = int(self.sim.known.sum())
        ok, _ = self.sim.move(self.pos, target_xy)                       # failure => robot stays
        if ok:
            self.pos = target_xy
            self.builder.update(self.sim.T)                              # refresh target block first,
            self.builder.mark_reached(self.pos)                          # then freeze it (3.2.3)
        self.graph = self.builder.update(self.sim.T)
        reward, terms = self.reward(self.sim.T, self.coverage(), s_target=s_target,
                                    visited_before=visited_before, dist=dist, success=ok)
        info = dict(success=ok, new_cells=int(self.sim.known.sum()) - known0, coverage=self.coverage(),
                    reward=reward, reward_terms=terms, n_nodes=len(self.graph),
                    n_dropped=self.builder.last_dropped)
        return self.graph.observation(self.pos), info
