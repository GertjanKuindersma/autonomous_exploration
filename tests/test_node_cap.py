"""Node cap (Params.max_nodes). Run:  python -m pytest -q tests/test_node_cap.py"""
import numpy as np

from exploration import NodeGraphBuilder, Params
from exploration.params import UNKNOWN


def rough_map(seed=0, n=64):
    # uniform 0..80 gives mu > T_mu, so most blocks are Type B (25 nodes each at d_B = 2)
    return np.random.default_rng(seed).uniform(0, 80, (n, n))


def test_cap_keeps_first_nodes_in_acceptance_order():
    """The capped graph is exactly the first max_nodes nodes the uncapped builder would accept,
    in row-major block order. Later candidates are dropped and counted."""
    T = rough_map()
    ub = NodeGraphBuilder(T.shape, Params(max_nodes=10**9))
    gu = ub.update(T)
    accepted = [tuple(q) for key in sorted(ub._nodes) for q in ub._nodes[key]]
    assert len(gu) == len(accepted) > 100
    cb = NodeGraphBuilder(T.shape, Params(max_nodes=30))
    gc = cb.update(T)
    assert {tuple(q) for q in gc.pos} == set(accepted[:30])
    assert len(gc) == 30 and cb.last_dropped > 0


def test_frozen_nodes_survive_the_cap():
    T = rough_map(seed=1)
    b = NodeGraphBuilder(T.shape, Params(max_nodes=40))
    b.update(T)
    b.mark_reached((4, 4))                  # freezes block (0, 0) and keeps its node
    g = b.update(T)
    assert g.index_of((4, 4)) is not None
    assert g.frozen[0, 0]


def test_default_cap_does_not_bind_on_flat_map():
    T = np.full((64, 64), 5.0)              # Type A everywhere: 16 * 16 * 16 nodes at d_A = 4
    b = NodeGraphBuilder(T.shape, Params())
    g = b.update(T)
    assert len(g) < Params().max_nodes and b.last_dropped == 0


def test_unknown_map_is_unaffected():
    T = np.full((64, 64), float(UNKNOWN))
    g = NodeGraphBuilder(T.shape, Params(max_nodes=5)).update(T)
    assert len(g) == 0
