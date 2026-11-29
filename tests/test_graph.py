"""Tests for the exploration package. Run:  python -m pytest -q tests"""
import numpy as np

from exploration import (BLANK, NONTRAV, TYPE_A, TYPE_B, UNKNOWN, ExplorationEnv, NodeGraphBuilder,
                         Params)
from exploration.blocks import block_statistics, classify_block
from exploration.edges import build_edges
from exploration.geometry import line_cells
from exploration.nodes import extract_frontiers, node_utility
from exploration.policies import greedy_policy
from exploration.terrain import generate_terrain

P = Params()


def flat_map(h=27, w=27, m=5.0):
    return np.full((h, w), m)


# ---- 3.2.2 ------------------------------------------------------------------------------
def test_block_statistics_match_eqs_3_to_7():
    blk = np.full((9, 9), 10.0)
    blk[:3, :] = UNKNOWN            # 27 unknown
    blk[3, :] = NONTRAV             # 9 non-traversable
    s = block_statistics(blk, P)
    assert (s["n_q"], s["n_u"], s["n_o"], s["n_k"]) == (81, 27, 9, 54)      # Eq. (3)
    assert np.isclose(s["rho_u"], 27 / 81)                                  # Eq. (4)
    assert np.isclose(s["rho_o"], 9 / 54)                                   # Eq. (5)
    assert np.isclose(s["mu"], 10.0) and np.isclose(s["beta"], 0.0)         # Eqs. (6), (7)


def test_block_classification_rules():
    assert classify_block(np.full((9, 9), UNKNOWN), P) == BLANK
    unk = np.full((9, 9), 5.0); unk.flat[:65] = UNKNOWN                      # rho_u = 0.80 -> BLANK
    assert classify_block(unk, P) == BLANK
    assert classify_block(np.full((9, 9), 5.0), P) == TYPE_A
    assert classify_block(np.full((9, 9), 30.0), P) == TYPE_B               # mu > T_mu
    obst = np.full((9, 9), 5.0); obst.flat[:33] = NONTRAV                   # rho_o = 0.41 > T_o
    assert classify_block(obst, P) == TYPE_B
    spread = np.array([0.0, 20.0, 40.0] * 27).reshape(9, 9)                  # mu = 20 <= T_mu, MAD = 20
    assert classify_block(spread, P) == TYPE_B                               # beta > T_beta
    edge = np.full((3, 9), 5.0)                                              # partial boundary block
    assert classify_block(edge, P) == TYPE_A


# ---- 3.2.4 / 3.2.5 ----------------------------------------------------------------------
def test_sampling_alignment_spacing_and_validity():
    T = flat_map(27, 27, 5.0)
    T[:9, 9:18] = np.random.default_rng(0).uniform(0, 80, (9, 9))           # one Type-B block
    T[12, 12] = NONTRAV
    b = NodeGraphBuilder(T.shape, P)
    g = b.update(T)
    assert b.block_type[0, 1] == TYPE_B and b.block_type[0, 0] == TYPE_A
    D = np.hypot(*(g.pos[:, None] - g.pos[None]).transpose(2, 0, 1))
    np.fill_diagonal(D, np.inf)
    assert D.min() > P.d_min                                                 # spacing constraint
    for x, y in g.pos:
        by, bx = y // 9, x // 9
        d = P.d_A if b.block_type[by, bx] == TYPE_A else P.d_B
        assert (x - bx * 9) % d == 0 and (y - by * 9) % d == 0               # block-aligned lattice
        assert 0 <= T[y, x] <= P.eps or T[y, x] == UNKNOWN                   # validity
    assert (12, 12) not in {tuple(q) for q in g.pos}


def test_blank_blocks_have_no_nodes_and_unknown_nodes_are_kept():
    T = np.full((27, 27), UNKNOWN)
    T[:, :14] = 5.0                       # block column 1 is ~44 % known -> not BLANK, with unknown nodes
    g = NodeGraphBuilder(T.shape, P).update(T)
    assert (g.pos[:, 0] < 18).all()       # nothing in the fully unknown column 2
    assert (T[g.pos[:, 1], g.pos[:, 0]] == UNKNOWN).any()


# ---- 3.2.5 utility ----------------------------------------------------------------------
def test_utility_terms():
    T = flat_map(27, 27, 0.0)
    pos = np.array([[13, 13]])
    u, f, s = node_utility(T, pos, P)
    assert f[0] == 0 and np.isclose(s[0], 1.0) and np.isclose(u[0], 0.5)     # no frontier, m=0
    T[10:15, 10:15] = UNKNOWN                                                # hole -> frontier ring
    assert extract_frontiers(T, P).sum() == 20
    T2 = T.copy(); T2[11, 11] = 89.0                                         # node on worst traversable cell
    u2, f2, s2 = node_utility(T2, np.array([[11, 11]]), P)
    assert f2[0] > 0 and np.isclose(s2[0], 0.3)                              # 1 - 0.7*89/89
    _, _, s3 = node_utility(T, np.array([[12, 12]]), P)
    assert s3[0] == 0.5                                                      # unknown cell -> 0.5


# ---- 3.2.6 ------------------------------------------------------------------------------
def test_edges_respect_walls_and_window():
    T = flat_map(27, 27, 5.0)
    T[:, 13] = NONTRAV                                                       # vertical wall
    pos = np.array([[10, 10], [16, 10], [10, 14], [12, 12], [12, 20], [10, 21]])
    A = build_edges(pos, T, P)
    assert (A == A.T).all() and not A.diagonal().any()
    assert not A[0, 1]                                                       # blocked by wall
    assert A[0, 2] and A[0, 3]                                               # open, within window
    assert not A[3, 4]                                                       # 8 m apart > window / r
    assert A[4, 5]
    far = np.array([[0, 0], [6, 0]])                                         # 6 m: outside 11x11 window
    assert not build_edges(far, T, P)[0, 1]


def test_unknown_cells_do_not_block_edges():
    T = flat_map(27, 27, 5.0)
    T[:, 13] = UNKNOWN
    A = build_edges(np.array([[10, 10], [15, 10]]), T, P)
    assert A[0, 1]


def test_line_cells_symmetric():
    for a, b in [((0, 0), (5, 3)), ((2, 7), (9, 1)), ((4, 4), (4, 9))]:
        x1, y1 = line_cells(a, b)
        x2, y2 = line_cells(b, a)
        assert (x1 == x2[::-1]).all() and (y1 == y2[::-1]).all()


# ---- 3.2.3 ------------------------------------------------------------------------------
def test_freezing_keeps_type_and_nodes():
    T = flat_map(27, 27, 5.0)
    b = NodeGraphBuilder(T.shape, P)
    g0 = b.update(T)
    b.mark_reached((4, 4))
    assert b.frozen[0, 0] and not b.frozen[1, 1]
    frozen_nodes = {tuple(q) for q in g0.pos if q[0] < 9 and q[1] < 9}
    T2 = np.random.default_rng(1).uniform(20, 60, T.shape)                   # terrain "changes"
    g1 = b.update(T2)
    assert b.block_type[0, 0] == TYPE_A                                      # frozen type retained
    assert {tuple(q) for q in g1.pos if q[0] < 9 and q[1] < 9} == frozen_nodes
    assert b.block_type[1, 1] == TYPE_B                                      # unfrozen block reclassified
    assert g1.b[g1.index_of((4, 4))] == 1.0                                  # visited flag


# ---- terrain / env ----------------------------------------------------------------------
def test_generate_terrain_deterministic_and_reasonable():
    m1, o1, s1 = generate_terrain(3)
    m2, o2, s2 = generate_terrain(3)
    assert (m1 == m2).all() and (o1 == o2).all() and s1 == s2
    trav = (m1 >= 0) & (m1 <= P.eps)
    assert 0.6 < trav.mean() < 0.95 and trav[s1[1], s1[0]]


def test_rollout_invariants_and_determinism():
    def run(seed):
        env = ExplorationEnv(seed)
        Xs, prev_known = [], 0
        for _ in range(40):
            g = env.graph
            c = g.index_of(env.pos)
            assert c is not None and g.b[c] == 1.0                           # robot stands on a visited node
            assert (g.A == g.A.T).all()
            T = env.T
            for x, y in g.pos:                                               # unfrozen blocks: no node on a known
                if not g.frozen[y // 9, x // 9]:                             # obstacle (frozen nodes are kept by design)
                    assert T[y, x] <= P.eps
            assert env.known.sum() >= prev_known
            prev_known = env.known.sum()
            Xs.append(g.X.copy())
            j = greedy_policy(g, c)
            if j is None:
                break
            env.step(j)
        return Xs

    a, b = run(2), run(2)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
