# Network architecture & training plan

Paper: Zhao et al., *Terrain-aware graph-based deep RL for autonomous exploration in uneven
environments*, Control Eng. Practice 177 (2026) 107216. Section numbers below refer to the paper.

## 0. Big picture (read this first if RL is new)

Each "decision" the robot stands on a node of the graph and must pick **one of its neighbour nodes**
to drive to. That is a discrete choice from a *variable-size* set (a node has 3 neighbours here, 20
there). The network's job is: given the whole graph, output a score for each neighbour.

```
obs o_t = {X (N x 4 features), A (N x N adjacency), c (robot's node), N(c) (neighbours = legal actions)}
   |
   |  Linear embed  (Eq.12)         X -> H0           N x d
   |  Encoder x6, masked by A (13)  H0 -> H           N x d      "each node learns about its surroundings"
   |  Decoder (query = node c)      -> h_bar          d          "what matters for the decision at c"
   |  concat + Linear (Eq.15)       -> z              d
   |  Pointer (Eq.16-17)            z vs h_j, j in N(c) -> softmax over neighbours  = policy pi(a|o)
   v
 Q-networks: same encoder/decoder structure, own weights -> one Q-value per neighbour (Eq.18)
 Trained with discrete Soft Actor-Critic (Eq.20-22) on a reward built from exploration progress (3.3.3)
```

"Actor-critic" here = policy network (actor) + two Q-networks (critics). There is **no** separate
state-value network, even though the text says "value network".

## 1. Components, how to implement them, where in the paper

| # | Component | What it does | Implementation | Paper |
|---|-----------|--------------|----------------|-------|
| 1 | **Observation** | The graph as arrays. `X` columns are `[x, y, u_i, b_i]` (position, utility, visited flag). | Already done: `exploration.graph.Observation`. Turn into tensors; normalise `x,y` (e.g. divide by map size) since the paper does not say. | 3.2.5, 3.3.1 |
| 2 | **Dense / embedding** | Projects the 4 heterogeneous features into a common `d`-dim space. | `nn.Linear(4, d)`. `H0 = X W + b`. | 3.3.2, Eq. 12 |
| 3 | **Mask `M_t`** | Stops attention between non-connected nodes, so information only flows along graph edges. | Boolean `(N,N)`: `masked = ~(A \| I)`. **Keep the diagonal unmasked** — the paper's `M_ii` is unspecified, and a fully masked row gives NaN in softmax. Same convention as the paper (True/1 = blocked) matches `nn.MultiheadAttention`'s `attn_mask`. In batches, also mask padding nodes. | Eq. 13 |
| 3b | **Action mask** | Restricts the policy softmax to `N(c)`. | `scores[~is_neighbour] = -inf` before softmax. This is how the "dynamic action space" is handled — nothing more exotic. | Eq. 17 |
| 4 | **Encoder layer** (x6) | Masked self-attention: node `i` aggregates features of its neighbours. | Standard Transformer encoder layer: MHA -> add&norm -> FFN -> add&norm. Use `nn.TransformerEncoderLayer(d, heads, 4d, batch_first=True)` with `src_mask`. After 6 layers a node has seen nodes up to **6 hops** away (about 6 x 5 m = 30 m on a 64 m map): "global" is a generous word. | Eq. 13-14, "six encoder layers" |
| 5 | **Decoder** | Cross-attention with `Query = h_c` (current node), `Key = Value = H` (all nodes). Returns `h_bar`. | One `nn.MultiheadAttention` layer (+ residual/norm/FFN), query is a single vector so it is cheap. | Eq. 15 text |
| 6 | **Action-query projection** | Merges the node's own embedding with the context. | `z = nn.Linear(2d, d)(cat[h_bar, h_c])`. | Eq. 15 |
| 7 | **PolicyNet pointer head** | Scores each neighbour. | `w_j = beta * tanh((W_q z)^T (W_k h_j) / sqrt(d))`, then masked softmax. `beta` = logit clip (10 is the usual value in pointer networks; paper gives no number). | Eq. 16-17, Fig. 4 |
| 8 | **QNet** (x2, + 2 target copies) | Estimates long-term return of each neighbour action. | Same encoder+decoder (**independent weights**, own embedding layer). `xi_j = cat[h_bar, h_c, h_j]` -> `nn.Linear(3d, 1)` (or small MLP) -> `Q(o, v_j)`; one forward gives Q for all neighbours. | Eq. 18 |
| 9 | **Replay buffer** | Stores `(o, a, r, o', done)`. Graphs differ in size, so store as python objects / padded arrays. | Ring buffer, capacity 2500; learning starts after 1000 samples; batch 64. Collate with padding to `N_max` in the batch. | Sec. 4 |
| 10 | **Discrete SAC losses** | Train actor, critics, temperature. | See below. | Eq. 20-22 |
| 11 | **Reward** | Learning signal. | See below. | 3.3.3, Eq. 18-19 (reward eq.), 19 clip |

Total weights are ~1.2 M per network at `d=128` (6 enc layers x ~200 k), x3 trained networks plus 2 targets.

### Discrete SAC in 5 lines (Eq. 20-22)
With a discrete action set, SAC needs no sampling tricks: expectations over actions are exact sums.
```
y      = r + gamma*(1-done) * sum_j pi(j|o') * ( min_k Qtarget_k(o',j) - alpha*log pi(j|o') )   # Eq.21
L_Q_k  = (Q_k(o,a) - y)^2                                                                        # Eq.22
L_pi   = sum_j pi(j|o) * ( alpha*log pi(j|o) - min_k Q_k(o,j) )                                  # Eq.20
alpha  auto-tuned towards a target entropy; targets copied every K steps (or Polyak averaged)
```
`sum_j` runs only over the neighbour set `N(c)` of that state, hence the action mask again.

### Reward terms (the paper names them but never defines them)
`r = 2.5 r_info + r_terrain + r_cov + r_time + r_rep + r_fail`, then clipped (clip bounds not given).
Suggested concrete definitions, all computable from what `ExplorationEnv.step()` already returns:

| Term | Suggestion |
|------|-----------|
| `r_info` | newly revealed cells (`info["new_cells"]`) / a normaliser (e.g. sensor disc area) |
| `r_terrain` | terrain score `s_i` of the target node (already in the graph) |
| `r_cov` | `Δ coverage` |
| `r_time` | `-(path length) / const` (needs `step` to return distance) |
| `r_rep` | `-1` if the target was already visited (`b_j = 1`) |
| `r_fail` | `-1` if `info["success"]` is False |

Reward code is deliberately **not** in the env yet; it should be a separate module so it can be tuned.

## 2. What the paper gives vs. what we must choose

Given: 6 encoder layers; Adam, lr 1e-5 (actor and both Qs), alpha lr 1e-4; batch 64; buffer 2500;
start learning after 1000 samples; gamma = 1; episode ends at 95 % coverage or 128 decisions;
300 episodes; reward weights (2.5, 1, 1, 1, 1, 1); 64 m x 64 m training map, random start.

**Not given — we must pick and document:** embedding size `d`, number of heads, FFN width, `beta`,
reward term definitions and clip bounds, target-entropy, target-net sync interval, gradient updates
per environment step, feature normalisation, decoder mask. Values confirmed in the predecessor
code `CAtNIPP/` (Cao et al. 2022, same group; the Zhao paper does not state these):

| Choice | Value | Source in `CAtNIPP/` |
|--------|-------|----------------------|
| embedding size `d` | 128 | `parameters.py:3` `EMBEDDING_DIM = 128` |
| heads (encoder and decoder) | 4 | `attention_net.py:235-236` `n_head=4` |
| encoder / decoder layers | 1 / 1 (paper: 6 encoder layers) | `attention_net.py:235-236` `n_layer=1` |
| FFN width | 512 | `attention_net.py:161, 182` `nn.Linear(d, 512)` |
| pointer logit clip `beta` | 10 | `attention_net.py:17` `tanh_clipping = 10` |
| input features | 4 (`x, y, info, std`) — matches Zhao's `[x, y, u, b]` | `parameters.py:2` `INPUT_DIM = 4` |

Two differences from the Zhao paper to keep in mind:
* CAtNIPP's `graph_embedding` calls the encoder with `mask=None` (`attention_net.py:334`), so it does
  **not** apply the adjacency mask of Eq. 13. Our implementation follows Eq. 13 as the paper states.
* CAtNIPP uses PPO with an LSTM and a single value head, not discrete SAC with twin Q-networks.
  Only the attention blocks transfer directly.

I did not confirm these against the pretrained checkpoint's tensor shapes: loading it was blocked.

## 3. Training-time estimate (back of the napkin, treat as +/- 3x)

### Measured here
Our Python environment (greedy policy, 5 seeds, 64x64 map, this machine): **~65 ms per decision**
(rising to ~100-150 ms late in an episode when the graph has 400-500 nodes), i.e. **~8-13 s per
128-step episode**, mean graph size ~240 nodes, max ~520 (paper reports 272-524 nodes at 95 %).
Terrain generation + reset: ~0.05 s.

### Paper's number
300 episodes in 21 h = **~70 s per episode, ~0.5 s per decision**. That is dominated by Gazebo/ROS
(robot actually driving at <= 1 m/s, LiDAR, SLAM), not by the network. We do not have that
cost: our "robot" teleports along an edge in a grid world.

### Network cost
Per graph with N=300, d=128, FFN 512: ~165 MFLOP per encoder layer (weights 118 + attention 46),
~1 GFLOP per 6-layer forward. One SAC update on a batch of 64 needs roughly 12 forward-equivalents
per graph (policy, 2 Qs, 2 target Qs, forward + backward) -> **~0.8 TFLOP per update**.

| Hardware | Sustained (realistic) | Per update | 300 episodes, 1 update/step (38 k updates) |
|----------|----------------------|-----------|--------------------------------------------|
| This machine's GPU: Quadro P620, 4 GB | ~0.5 TFLOPS | ~1.5 s | ~16 h (and 4 GB memory is tight at batch 64 x 500 nodes) |
| 12-core CPU | ~0.2 TFLOPS | ~4 s | ~40 h |
| Modern GPU (RTX 3090/4090 class) | ~20 TFLOPS | ~0.04-0.1 s | **~0.5-1 h** |

Add the environment: 300 x ~10 s = **~1 h** single process (parallelisable over the 12 cores).

### What to expect
* **Per episode:** ~10 s env + (128 updates x 0.05 s ≈ 6 s) ≈ **~15-20 s on a decent GPU**; ~3 min on the P620.
* **Paper-scale (300 episodes):** ~1.5-2 h on a decent GPU. Cheap enough to iterate on.
* **Realistic scale:** 300 episodes at lr 1e-5 is very little for SAC; expect to need ~10x more
  (3000 episodes ≈ 400 k steps): **~10-15 h on a decent GPU**, impractical on the P620 (~1 week).
* **Cheapening levers:** `d=64` and 3 encoder layers (~8x cheaper), one update every 4 steps,
  mixed precision, several env workers feeding one learner, training on smaller maps.

## 4. Things that make less sense / caveats for a newcomer

1. **Gazebo/ROS/SLAM is not needed** to study the network. The grid world is a legitimate
   stand-in; the cost is that we learn nothing about sim-to-real (the paper's real-robot part).
2. **"Shared graph representation" vs "independent parameters"** — Sec. 3.3.2 says both. I read it
   as: same architecture, independent weights for policy and each Q.
3. **gamma = 1 with a 128-step cut-off.** Hitting the step limit is a time-out, not a true
   terminal state; the paper does not say how `d_t` is set then. Treat only "95 % coverage reached"
   as `done`, and bootstrap through time-outs.
4. **Replay buffer of 2500 with 128-step episodes = ~20 episodes of memory**, highly correlated
   samples, lr 1e-5. Unusual; probably under-trained. Consider a larger buffer (e.g. 50 k).
5. **Absolute (x, y) as input** ties the policy to a map frame. Position relative to the current
   node is more transferable; worth an ablation.
6. **One training map** in the paper; our generator makes a new map per seed, so we can train on
   many and hold out others, which is better science.
7. **The node graph being non-stationary** (nodes appear/disappear as blocks are re-classified) is
   the paper's contribution, but for studying the learning architecture it is just "the input".
   Task 1's split lets you swap it for a simpler fixed graph if useful.
8. Our greedy baseline does badly on some seeds (seed 3: 15 % coverage and only 73 nodes after 128
   steps). I did not investigate why (possibly repeated failed moves) — worth a look, since it is
   exactly the kind of case a learned policy should beat.
