#!/usr/bin/env python3
"""Hyper-parameters, each tagged with where it comes from. See DESIGN_TRACE.md for the full table.

Tags
----
[PAPER]      stated in Zhao et al. (2026); section given
[CAtNIPP]    taken from the predecessor code CAtNIPP/ (Cao et al. 2022); file:line given
[ASSUMPTION] our choice, not stated in the paper; reason given
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NetConfig:
    input_dim: int = 4  # [PAPER] Sec. 3.3.2, Eq. (12): X = [x, y, u, b]
    d: int = 128  # [CAtNIPP] parameters.py:3 EMBEDDING_DIM. Paper: not stated.
    n_heads: int = 4  # [CAtNIPP] attention_net.py:235-236 n_head=4. Paper: not stated.
    n_enc_layers: int = 6  # [PAPER] Sec. 3.3.2, "six encoder layers" after Eq. (13)
    ffn_dim: int = 512  # [CAtNIPP] attention_net.py:161,182 nn.Linear(d, 512)
    beta: float = 10.0  # [CAtNIPP] attention_net.py:17 tanh_clipping = 10. Eq. (16) "clipping coeff."
    map_size: float = (
        64.0  # [ASSUMPTION] divisor that scales x, y to ~[0, 1]. Paper: not stated.
    )


@dataclass(frozen=True)
class SACConfig:
    gamma: float = 1.0  # [PAPER] Sec. 4 "discount factor gamma was set to 1"
    lr_actor: float = 1e-5  # [PAPER] Sec. 4 Adam, lr 1e-5 (policy)
    lr_critic: float = 1e-5  # [PAPER] Sec. 4 Adam, lr 1e-5 (both Q networks)
    lr_alpha: float = 1e-4  # [PAPER] Sec. 4 temperature learning rate 1e-4
    batch_size: int = 64  # [PAPER] Sec. 4
    buffer_capacity: int = 25000  # [PAPER] Sec. 4 replay capacity # This seems low, which may explain the variance in the paper
    learn_start: int = (
        1000  # [PAPER] Sec. 4 "updates began after more than 1000 samples"
    )
    target_sync_every: int = (
        100  # [ASSUMPTION] paper says "synchronized at fixed intervals", no number
    )
    init_alpha: float = 1.0  # [ASSUMPTION] initial temperature. Paper: not stated.
    target_entropy_scale: float = 0.01  # [LSDRL] Cao et al. 2024 Sec. V-A: "target entropy is set to 0.01 * log(k)".
    # Applied per state with k = |N(c)| (LSDRL uses fixed k = 20).
