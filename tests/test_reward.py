"""Tests for exploration/reward.py (Sec. 3.3.3). Expected values are computed by hand here.
Run:  python -m pytest -q tests/test_reward.py
"""
import numpy as np

from exploration import ExplorationEnv
from exploration.params import UNKNOWN, Params
from exploration.reward import RewardCalculator, RewardConfig

P = Params()
CFG = RewardConfig()        # sensor_radius 8 -> info_norm = floor(pi*8) = 25


def calc_with(T, coverage=0.5):
    c = RewardCalculator(CFG, P)
    c.reset(T, coverage)
    return c


def call(c, T, coverage=0.5, s=1.0, visited=False, dist=0.0, success=True):
    return c(T, coverage, s_target=s, visited_before=visited, dist=dist, success=success)


def test_info_norm_matches_ariadne_rule():
    assert CFG.info_norm == 25.0        # floor(pi * 8)


def test_info_term_counts_observed_frontier_cells():
    # 9x9 known flat map with an unknown column at x=8: frontier = column x=7 (9 cells).
    T = np.full((9, 9), 5.0)
    T[:, 8] = UNKNOWN
    c = calc_with(T)
    T2 = np.full((9, 9), 5.0)                       # column 8 revealed -> no frontier left
    r, t = call(c, T2)
    assert t["n_obs"] == 9
    assert np.isclose(t["info"], 2.5 * 9 / 25)      # 2.5 * r_info, r_info = 9/25
    assert np.isclose(r, 2.5 * 9 / 25)


def test_time_term_is_minus_distance_over_16():
    T = np.full((9, 9), 5.0)
    c = calc_with(T)
    r, t = call(c, T, dist=16.0)
    assert np.isclose(t["time"], -1.0)
    assert np.isclose(r, -1.0)


def test_terrain_term_penalises_hard_terrain():
    T = np.full((9, 9), 5.0)
    c = calc_with(T)
    _, t = call(c, T, s=0.3)                        # worst known terrain score
    assert np.isclose(t["terrain"], -0.7)
    c = calc_with(T)
    _, t = call(c, T, s=1.0)                        # flat terrain: no penalty
    assert np.isclose(t["terrain"], 0.0)


def test_revisit_and_failure_penalties():
    T = np.full((9, 9), 5.0)
    c = calc_with(T)
    r, t = call(c, T, visited=True, success=False)
    assert t["rep"] == -1.0 and t["fail"] == -1.0
    assert np.isclose(r, -2.0)


def test_coverage_term_scale_50():
    T = np.full((9, 9), 5.0)
    c = calc_with(T, coverage=0.5)
    _, t = call(c, T, coverage=0.52)
    assert np.isclose(t["cov"], 50 * 0.02)          # = 1.0


def test_raw_is_sum_of_terms_and_clip_bounds_hold():
    T = np.full((9, 9), 5.0)
    c = calc_with(T, coverage=0.5)
    r, t = call(c, T, coverage=1.5, visited=True, success=False, dist=100.0, s=0.3)
    terms = ["info", "terrain", "cov", "time", "rep", "fail"]
    assert np.isclose(t["raw"], sum(t[k] for k in terms))
    assert t["raw"] > CFG.r_max                     # large cov jump is clipped
    assert r == CFG.r_max


def test_negative_clip():
    T = np.full((9, 9), 5.0)
    c = calc_with(T)
    r, t = call(c, T, visited=True, success=False, dist=200.0, s=0.3)
    assert t["raw"] < CFG.r_min
    assert r == CFG.r_min


def test_env_step_returns_clipped_reward_and_terms():
    env = ExplorationEnv(seed=0, size=40)
    j = int(env.graph.neighbors(env.graph.index_of(env.pos))[0])
    _, info = env.step(j)
    assert CFG.r_min <= info["reward"] <= CFG.r_max
    assert info["reward"] == np.clip(info["reward_terms"]["raw"], CFG.r_min, CFG.r_max)
    assert {"info", "terrain", "cov", "time", "rep", "fail", "n_obs", "raw"} <= set(info["reward_terms"])
