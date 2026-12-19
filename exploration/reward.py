"""Reward for one node-selection decision. Sec. 3.3.3 of Zhao et al. (2026).

    r = 2.5 r_info + r_terrain + r_cov + r_time + r_rep + r_fail,   r_bar = clip(r, r_min, r_max)   (Eq. 19)

Term definitions are NOT in the paper. The choices below follow the LSDRL/ARiADNE reward code
where it has one (see DESIGN_TRACE.md section 10). Every constant is tagged in RewardConfig.
Raw (unclipped) terms are returned so the clip can be checked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .nodes import extract_frontiers
from .params import Params


REWARD_TERMS = ("info", "terrain", "cov", "time", "rep", "fail")
"""Keys of the weighted terms in RewardCalculator's `terms` dict (their sum is the raw reward)."""


@dataclass(frozen=True)
class RewardConfig:
    sensor_radius: int = 8       # [PAPER-sim] sensor disc radius in cells (TerrainSim default)
    w_info: float = 2.5           # [PAPER] Sec. 3.3.3: information-gain coefficient 2.5
    w_other: float = 1.0          # [PAPER] Sec. 3.3.3: all other weights 1
    cov_scale: float = 50.0       # [ASSUMPTION] scales the coverage gain; see DESIGN_TRACE 10.2
    time_div: float = 16.0        # [CODE] ARiADNE env.py:72 `-dist / UPDATING_MAP_SIZE * 5` = -dist/16
    rep_penalty: float = 1.0      # [ASSUMPTION] r_rep = -1 for a revisited target
    fail_penalty: float = 1.0     # [ASSUMPTION] r_fail = -1 for a blocked move
    r_min: float = -5.0           # [ASSUMPTION] clip bounds; see DESIGN_TRACE 10.4
    r_max: float = 5.0

    @property
    def info_norm(self) -> float:
        # [CODE] ARiADNE env.py:83 `delta_num / (SENSOR_RANGE * 3.14 // FRONTIER_CELL_SIZE)`.
        # Same rule in our units: floor(pi * sensor radius / frontier cell), frontier cell = 1 cell.
        return float(math.floor(math.pi * self.sensor_radius))


class RewardCalculator:
    """Stateful: remembers the frontier set and coverage from the previous decision."""

    def __init__(self, cfg: RewardConfig, params: Params):
        self.cfg, self.p = cfg, params
        self.F = None
        self.coverage = 0.0

    def reset(self, T: np.ndarray, coverage: float) -> None:
        self.F = extract_frontiers(T, self.p)
        self.coverage = coverage

    def __call__(self, T_new: np.ndarray, coverage_new: float, *, s_target: float,
                 visited_before: bool, dist: float, success: bool) -> tuple[float, dict]:
        """Reward for the move that just happened.

        s_target       terrain score of the target node (Sec. 3.2.5), before the move
        visited_before target node had b_j = 1 before the move
        dist           distance from the start to the target node [cells = m]
        success        False if the straight-line move was blocked
        """
        c, w = self.cfg, self.cfg.w_other
        F_new = extract_frontiers(T_new, self.p)
        n_obs = int(np.count_nonzero(self.F & ~F_new))          # frontier cells observed this decision
        d_cov = coverage_new - self.coverage

        terms = dict(
            info=c.w_info * n_obs / c.info_norm,                # 2.5 * r_info
            terrain=w * (s_target - 1.0),                       # penalty: 0 on flat, -0.7 on worst known terrain
            cov=w * c.cov_scale * d_cov,
            time=w * (-dist / c.time_div),
            rep=w * (-c.rep_penalty if visited_before else 0.0),
            fail=w * (-c.fail_penalty if not success else 0.0),
        )
        raw = float(sum(terms.values()))
        clipped = float(np.clip(raw, c.r_min, c.r_max))
        terms.update(n_obs=n_obs, raw=raw, clipped=clipped, d_cov=d_cov)

        self.F, self.coverage = F_new, coverage_new
        return clipped, terms
