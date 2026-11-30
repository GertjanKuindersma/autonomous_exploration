"""Fixed-map training: one map, random start per episode (Sec. 4). Run: python -m pytest -q tests/test_map_mode.py"""
import numpy as np

from exploration import ExplorationEnv
from exploration.terrain import generate_terrain, sample_start


def test_sample_start_is_traversable_with_clear_neighbourhood():
    m, _, _ = generate_terrain(3, size=64)
    s = sample_start(m, np.random.default_rng(0))
    x, y = s
    assert 0 <= m[y, x] <= 89.0
    assert ((m[y - 2:y + 3, x - 2:x + 3] >= 0) & (m[y - 2:y + 3, x - 2:x + 3] <= 89.0)).all()


def test_sample_start_varies_with_rng():
    m, _, _ = generate_terrain(3, size=64)
    starts = {sample_start(m, np.random.default_rng(k)) for k in range(20)}
    assert len(starts) > 5


def test_fixed_map_same_terrain_different_start():
    e0 = ExplorationEnv(seed=5, size=64)
    e1 = ExplorationEnv(seed=5, size=64)
    assert np.array_equal(e0.m_true, e1.m_true)
    s = sample_start(e1.m_true, np.random.default_rng(1))
    e1.reset(s)
    assert e1.graph.index_of(e1.pos) is not None      # robot starts on a graph node
    assert np.array_equal(e1.m_true, e0.m_true)
