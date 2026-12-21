# Design trace: exploration/net

Every implementation choice, where it came from, and where it lives in the code.

Tags:
- **PAPER**: stated in Zhao et al. (2026); section or equation given.
- **CAtNIPP**: taken from the predecessor code `CAtNIPP/` (Cao et al. 2022); file:line given.
- **ASSUMPTION**: our choice; the paper and CAtNIPP do not settle it. The reason is given.
- **LIBRARY**: PyTorch default; not a research decision.

Parameter count at the paper's configuration (d=128, 6 encoder layers): policy 1.45 M, each Q-network 1.39 M.

## 1. Observation to tensors (`batch.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Node features | `X = [x, y, u, b]`, 4 columns | PAPER | Sec. 3.3.2, Eq. (12) | `graph.py` `NodeGraph.X` |
| Scaling of x, y | divided by 64 m | ASSUMPTION | Paper does not state a normalisation; without it, raw cell coordinates (0-64) would dwarf u and b in the linear embedding. | `NetConfig.map_size`, `batch.py` `collate` |
| Action set | neighbours N(c) only | PAPER | Sec. 3.3.1, Eq. (17) | `batch.py` `GraphBatch.nbr` |
| Padding | zero-padded to the batch's largest graph, with valid flags | LIBRARY | Graph size varies per map and per decision (Sec. 3.2.5, 3.2.6) | `batch.py` `GraphBatch.valid` |
| Robot node with no neighbours | raises `ValueError` | ASSUMPTION | No legal action exists, so the policy cannot be defined. The caller must handle it (e.g. stop the episode). | `batch.py` `collate` |

## 2. Adjacency mask (`batch.py`, `layers.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Mask convention | `M_ij = 0` on edges, `1` otherwise (True = blocked) | PAPER | Eq. (13) | `batch.py` `blocked = ~(adj \| eye)` |
| Diagonal unmasked | self-attention always allowed | ASSUMPTION | Eq. (13) leaves `M_ii` unspecified. A fully masked row gives NaN in softmax. | `batch.py` `eye` |
| Padding keys blocked | `blocked \|= ~valid` | LIBRARY | Padding must not influence real nodes | `batch.py` |
| Mask used in encoder only | decoder and pointer have no adjacency mask | PAPER | Sec. 3.3.2: mask in "the encoder"; the decoder only pads. | `layers.py` `DecoderLayer` (uses `key_padding_mask`) |
| Difference from CAtNIPP | CAtNIPP passes `mask=None` to its encoder (`attention_net.py:334`) | CAtNIPP | We follow the paper. | - |

## 3. Encoder (`layers.py`, `encoder_decoder.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Embedding size d | 128 | CAtNIPP | `CAtNIPP/parameters.py:3`. Paper does not state it. | `NetConfig.d` |
| Heads | 4 | CAtNIPP | `CAtNIPP/attention_net.py:235-236`. Paper does not state it. | `NetConfig.n_heads` |
| Input embedding | `H0 = X W_e + b_e` | PAPER | Eq. (12) | `encoder_decoder.py` `embed` |
| Encoder layers | 6 | PAPER | Sec. 3.3.2 "six encoder layers" (CAtNIPP uses 1, `attention_net.py:235`) | `NetConfig.n_enc_layers` |
| Layer structure | `H <- H + MHA(LN(H))`, then `H <- H + FFN(LN(H))` | ASSUMPTION | Paper writes `EncoderLayer(H, M)` without internals. Pre-LayerNorm is the usual stable choice; CAtNIPP uses the same structure (`attention_net.py:156-175`). | `layers.py` `EncoderLayer` |
| Feed-forward width | 512, ReLU | CAtNIPP | `attention_net.py:161, 182` | `layers.py` `feed_forward` |
| Final LayerNorm | after the last encoder layer | ASSUMPTION | Needed with pre-LN residuals. CAtNIPP has none. | `encoder_decoder.py` `final_ln` |
| Attention | scaled dot-product, multi-head | PAPER | Eq. (13) "attention" | `layers.py` (`nn.MultiheadAttention`) |

## 4. Decoder and context (`layers.py`, `encoder_decoder.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Query | encoded current node `h_c` | PAPER | Sec. 3.3.2, text before Eq. (15) | `encoder_decoder.py` `h_c` |
| Keys/values | all encoded nodes `H` | PAPER | Same | `layers.py` `DecoderLayer` |
| Decoder layers | 1 | CAtNIPP | `attention_net.py:236` `n_layer=1`. The paper's text does not give a count. | `encoder_decoder.py` |
| Decoder structure | `h = h_c + CA(LN(h_c), LN(H))`, then `h + FFN(LN(h))` | ASSUMPTION | Same pre-LN style as the encoder | `layers.py` `DecoderLayer` |

## 5. Policy head, PolicyNet (`heads.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Action query | `z = W_c [h_bar; h_c] + b_c`, Linear(2d, d) | PAPER | Eq. (15) | `heads.py` `PolicyNet.W_c` |
| Pointer | single head, `d_k = d` | PAPER | Eq. (16) | `heads.py` `W_q`, `W_k` |
| Scale factor | `1/sqrt(d)` | PAPER | Eq. (16) | `heads.py` `logits` |
| Logit clip beta | 10 | CAtNIPP | `attention_net.py:17` `tanh_clipping = 10`. Eq. (16) names beta but gives no value. | `NetConfig.beta` |
| Softmax set | N(c) only, others -inf before log-softmax | PAPER | Eq. (17) | `heads.py` `logits`, `log_probs` |
| Zero probability for non-neighbours | `logp = 0`, `p = 0` (not -inf) | LIBRARY | Avoids `0 * -inf = NaN` in the SAC sums | `heads.py` `log_probs` |

## 6. Q-networks, QNet (`heads.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Number of Q networks | 2 (twin), each with a target copy | PAPER | Eq. (18) `k in {1, 2}`, Eq. (21) | `sac.py` `q1, q2, q1_t, q2_t` |
| Weights | independent of the policy and of each other | PAPER | Sec. 3.3.2 "network parameters are independent" | `sac.py` (separate modules) |
| Feature | `xi_j = Concat(h_bar, h_c, h_j)`, linear map to a scalar | PAPER | Eq. (18) | `heads.py` `QNet.f_q` |
| Masking | Q is computed for all nodes; the SAC sums apply N(c) | ASSUMPTION | The paper evaluates Q over N(v_t), so values outside N(c) are unused. Masking happens in the loss. | `sac.py` `update` |

## 7. Discrete SAC (`sac.py`)

| Decision | Value | Tag | Source | Code |
|---|---|---|---|---|
| Algorithm | discrete SAC with exact expectations over N(c) | PAPER | Sec. 3.3.3, Eq. (20)-(22) | `sac.py` `update` |
| Soft target | `y = r + gamma (1-d) sum_j pi (min_k Q'_k - alpha log pi)` | PAPER | Eq. (21) | `sac.py` `update` |
| Critic loss | MSE on the taken action, both Q networks | PAPER | Eq. (22) | `sac.py` `update` |
| Actor loss | `sum_j pi (alpha log pi - min_k Q_k)`, Q detached | PAPER | Eq. (20); detaching Q is what "update the policy only" implies | `sac.py` `update` |
| gamma | 1 | PAPER | Sec. 4 | `config.py` `SACConfig.gamma` |
| Optimiser | Adam | PAPER | Sec. 4 | `sac.py` `__init__` |
| Learning rate, policy | 1e-5 | PAPER | Sec. 4 | `SACConfig.lr_actor` |
| Learning rate, Q | 1e-5 | PAPER | Sec. 4 | `SACConfig.lr_critic` |
| Learning rate, alpha | 1e-4 | PAPER | Sec. 4 | `SACConfig.lr_alpha` |
| Batch size | 64 | PAPER | Sec. 4 | `SACConfig.batch_size` |
| Replay capacity | 2500 | PAPER | Sec. 4 | `sac.py` `ReplayBuffer` |
| Learning starts after | 1000 samples | PAPER | Sec. 4 | `SACConfig.learn_start` (**not yet enforced; the caller must check**) |
| Target sync | hard copy every 100 updates | ASSUMPTION | Paper says "fixed intervals", no number | `SACConfig.target_sync_every` |
| Temperature loss | `log_alpha * (H - H_target)`, i.e. J(alpha) = E[-alpha (log pi + H_target)] | LSDRL | Cao et al. 2024 Sec. IV-C writes J(alpha) = E[-alpha(log pi + H)]. We optimise log(alpha) so alpha stays positive. | `sac.py` `alpha_loss` |
| Target entropy | `0.01 * log(k)`, per state, k = \|N(c)\| | LSDRL | Cao et al. 2024 Sec. V-A: "target entropy is set to 0.01 · log(k)", with k = 20 there. We apply it per state because our action set size varies. | `config.py` `SACConfig.target_entropy_scale`, `sac.py` `target_entropy` |
| Initial alpha | 1.0 | ASSUMPTION | Not stated | `SACConfig.init_alpha` |
| Terminal flag d_t | 1 only at 95 % coverage | PAPER | Sec. 4: episode ends at 95 % coverage or 128 steps. Time-outs are not terminal. | `sac.py` `Transition.done` (set by caller) |


## 8. Not implemented yet

| Item | Paper | Status |
|---|---|---|
| Training loop (episodes, 128-step limit, 300 episodes) | Sec. 4 | `exploration/train.py` implements it with the reward in section 10. Only short runs have been done. |
| Learning-start check (1000 samples) | Sec. 4 | Left to the caller; `exploration/train.py` checks it. |
| Laplacian positional encoding | CAtNIPP `worker.py` `calculate_position_embedding` | Not used. The paper does not mention it, so we omit it. |
| LSTM and single value head | CAtNIPP `attention_net.py:239` | Not used. The paper uses twin Q-networks and no recurrence. |

## 9. Environment notes

- Tests run on CPU (`CUDA_VISIBLE_DEVICES=""`). The installed torch build (2.15, cu132) does not support this machine's Quadro P620 (sm_61); it prints a warning on import but runs on CPU.
- Conda env used: `pygame` (torch 2.15, numpy 2.4.6, pytest 9.1.1).

## 10. Reward, Sec. 3.3.3 (implemented in `exploration/reward.py`)

The paper gives the total `r = 2.5 r_info + r_terrain + r_cov + r_time + r_rep + r_fail` and the clip `r̄ = clip(r, r_min, r_max)` (Eq. 19), but no definitions for the terms and no clip bounds. The term definitions below follow the LSDRL/ARiADNE code where it has one. LSDRL (Cao et al. 2024) is cited in Zhao as previous work from the same group, and Zhao reuses its training setup. Constants that come from neither the paper nor code are marked ASSUMPTION.

| Term | Definition | Constant | Tag | Source |
|---|---|---|---|---|
| `r_info` | `n_obs / info_norm`, with `n_obs = \|F_t \ F_{t+1}\|` (frontier cells observed this decision), weighted by 2.5 | `info_norm = ⌊π · 8⌋ = 25` | PAPER weight, CODE constant | ARiADNE `env.py:83`: `delta_num / (SENSOR_RANGE·3.14 // FRONTIER_CELL_SIZE)` |
| `r_terrain` | `s_j − 1`, with `s_j` the target node's terrain score (Sec. 3.2.5). Range [−0.7, 0] for known cells, −0.5 for unknown | weight 1 | PAPER weight, our reading of sign | Sec. 3.2.5 defines `s_j` |
| `r_cov` | `cov_scale · Δcoverage` (known traversable fraction) | `cov_scale = 50` | ASSUMPTION | Scale chosen, see 10.2 |
| `r_time` | `−L / 16`, with `L` the start-to-target distance in metres | `time_div = 16` | CODE | ARiADNE `env.py:72`: `-dist / UPDATING_MAP_SIZE * 5`, with UPDATING_MAP_SIZE = 80 m, which is 5/80 = 1/16 |
| `r_rep` | `−1` if the target node was visited before (`b_j = 1`) | `1` | ASSUMPTION | Zhao lists the term; magnitude is ours |
| `r_fail` | `−1` if the straight-line move was blocked | `1` | ASSUMPTION | Zhao lists the term; magnitude is ours |
| Clip | `r̄ = clip(r, −5, 5)` | `[−5, 5]` | ASSUMPTION | See 10.3 |

Only the total is clipped. The raw terms are returned in `info["reward_terms"]` (`exploration/env.py` `step`).

### 10.1 Why r_time uses the code constant

The LSDRL paper gives `a = 1/64`, but its code and ARiADNE's code use `1/16`. We use the code value, because it is the more recent implementation. This keeps the cost scale the same across later benchmarks, which is the goal.

### 10.2 Why cov_scale = 50

Measured over 768 decisions (greedy and uniform-random policies, 3 maps, `python -m utility.reward_stats`):

| Policy | mean of unweighted r_info (n_obs / 25) | mean of r_cov (scaled by 50) |
|---|---|---|
| greedy | 0.311 | 0.307 |
| random | 0.106 | 0.101 |

Without scaling, the mean coverage gain is about 0.006 per decision, roughly 50 times smaller than the mean frontier term. A scale of 50 makes the two means equal under both policies. The weights are then 2.5 and 1 as in the paper.

### 10.3 Why clip, and why ±5

**Why clip.** Zhao gives the reason: "to reduce numerical fluctuations during training, the total reward is further interval-clipped". The mechanism is this. The reward has three sources of variance:
- the frontier count (0 to 25 cells per decision, worth 0 to 2.5),
- coverage jumps (up to about 1.6 after scaling in the measurements),
- the −1 penalties.

With γ = 1, the TD target `y = r + V(o')` (Eq. 21) accumulates these over up to 128 decisions. The critic loss (Eq. 22) is squared. A decision with r = 3 when the typical value is 0.7 gives an error about 4 times larger and a squared loss about 16 times larger. One such transition can dominate a minibatch of 64. The gradient spike changes Adam's second-moment estimate, which damps later steps. The actor loss (Eq. 20) uses Q, so the policy inherits the critic's fluctuations. Clipping bounds each transition's contribution to the critic target.

**Effect in our data.** Across the 768 decisions, the raw total lies in [−1.8, 3.2], and the clip changed 0 decisions. So in these rollouts the clip is a safety net, not an active part of the reward.

**Why ±5.**
- Negative side: the analytical lower bound is `−0.7 (r_terrain) − 1 (r_rep) − 1 (r_fail) − 7/16 (r_time, longest edge 7 m)`, about −3.1. The bound −5 can never be reached.
- Positive side: the analytical maximum of `r_info` is 2.5. `r_cov` is bounded by the cells revealed in one move divided by the traversable count. A 7 m move with sensor radius 8 reveals at most about 310 cells, and the traversable count is above 2000, so the coverage term could in principle reach about 7 in an extreme decision. This is a known limit: a decision that reveals roughly 30 % of the map would be clipped. Not observed.
- The bound is symmetric and about 1.5 times the largest measured raw total.

### 10.4 Not used

The LSDRL and ARiADNE finish bonus (`+20` when all utilities are zero) is not in Zhao's equation, so it is left out.

## 11. Training environment: map mode (`run.map_mode` in the config file)

**What the paper says.** Sec. 4: "The training environment used a simulated uneven-terrain scenario with dimensions of 64 m × 64 m, as shown in Fig. 5. At the beginning of each training episode, the robot started from a random position within the traversable area of the environment." The paper therefore trains on one fixed scene and randomises only the start. Its generalisation test uses four other scenes (Sec. 4.1, not used for training).

**Two modes (`exploration/train.py`).**

| Mode | Map | Start | Source |
|---|---|---|---|
| `fixed` | one map, `run.seed`, for every episode | random traversable cell per episode | PAPER (Sec. 4) |
| `per-episode` | map seed `run.seed + k` in episode k | from the map generator (`TerrainSim.start`) | our previous default; not in the paper |

- **Setting.** `run.map_mode` in the config file. Both shipped presets (`configs/paper.json`, `configs/small.json`) use `per-episode`, which is what the runs so far used. Before the config-file change, `--paper` was documented as `fixed`, but the code always used `per-episode` (the `--map-mode` flag was parsed and ignored). To follow the paper, set `"map_mode": "fixed"` in a copy of `paper.json`.
- **Start rule (`exploration/terrain.py` `sample_start`).** The paper says "random position within the traversable area". Our rule draws a cell whose 5 × 5 neighbourhood lies in the largest traversable component, the same rule the map generator uses for its start. ASSUMPTION for the exact neighbourhood.
- **Logging.** `episodes.csv` records `map_seed`, `start_x`, `start_y` and `return` per episode, so the mode can be checked from the output.

**Why it matters.** A fixed map may make the policy overfit one scene. A new map every episode gives more variety, which may generalise better, but it departs from what the paper describes. The paper's generalisation check uses separate scenes, so the held-out evaluation (`python -m utility.analyze evaluate`, maps 100–109 by default) is the comparable measure in either mode.

**Runs so far.** `runs/Nov29` was trained before the flag existed. Its `episodes.csv` has `map_seed` 0–99, so it used per-episode maps. Its `config.json` has no `map_mode` entry.
