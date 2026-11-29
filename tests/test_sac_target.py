"""Target entropy uses the LSDRL scale 0.01 * log(k), k = |N(c)| (Cao et al. 2024, Sec. V-A)."""
import math

import numpy as np
import torch

from exploration.graph import Observation
from exploration.net import DiscreteSAC, NetConfig, SACConfig, collate

SMALL = NetConfig(d=32, n_heads=4, n_enc_layers=2, ffn_dim=64)


def star_obs(k):
    """Robot at node 0 with k neighbours (nodes 1..k)."""
    n = k + 1
    A = np.zeros((n, n), bool)
    A[0, 1:] = A[1:, 0] = True
    X = np.zeros((n, 4), np.float32)
    return Observation(X=X, A=A, c=0, N=np.arange(1, n))


def test_target_entropy_scale_is_lsdrl():
    assert SACConfig().target_entropy_scale == 0.01


def test_target_entropy_per_state():
    agent = DiscreteSAC(SMALL, SACConfig(), device="cpu")
    batch = collate([star_obs(4), star_obs(20)], SMALL)
    H = agent.target_entropy(batch)
    assert torch.allclose(H, torch.tensor([0.01 * math.log(4), 0.01 * math.log(20)]), atol=1e-6)
