# Known limitations

Each entry says what happens, what we know, and what is still open.

## 1. GPU out-of-memory with large graphs

**Status:** observed once. Mitigated by a node cap. The 100-episode GPU run (`runs/Nov29`) completed with the cap, with peak allocated memory of about 7.8 GB and reserved memory of about 8.9 GB, so the 16 GB limit was not reached in that run.

**What happened.** On a 16 GB GPU with the paper's settings (batch 64, d = 128, 6 encoder layers), a training run ran out of memory after episode 21 (1807 gradient updates).

**Cause (mechanism).**
- Every graph in a batch is padded to the largest graph in that batch.
- Each encoder layer stores an attention matrix of size batch × heads × N × N for backpropagation.
- Memory therefore grows with N², and a single large graph sets the cost for the whole batch.
- The actor and the two critics are all forwarded with gradients, so several of these matrices can be alive at once.
- Graph size depends on how many blocks are Type B. Type-B blocks sample every 2 cells (25 nodes per 9 × 9 block), so the theoretical maximum is about 1600 nodes.

**Estimate.** These are back-of-envelope numbers, not measurements.

| N (nodes) | One attention matrix (batch 64, 4 heads, float32) | Six layers |
|---|---|---|
| 520 (paper maximum) | 277 MB | 1.7 GB |
| 600 (our cap) | 369 MB | 2.2 GB |
| 1600 (uncapped worst case) | 2.6 GB | 16 GB |

At 1600 nodes the attention matrices alone would exceed the card. The cap limits this worst case to roughly 7 times less memory per layer than the uncapped maximum.

**Mitigation in the code.**
- `Params.max_nodes = 600` (`exploration/params.py`). The paper's largest graph was 524 nodes, so the cap should not affect typical runs. It is not from the paper.
- When the cap binds, frozen nodes are always kept, and new candidate nodes are added in row-major block order until the limit is reached. The rest are dropped and counted (`info["n_dropped"]`).
- Memory logging is on the `memory-logging` branch, not on `main`. On that branch, memory is logged per update (`memory.csv`), per episode (`episodes.csv`), and as a full allocator summary (`memory_summary.txt`). On an out-of-memory error, `oom.txt` records the batch graph sizes and the allocator state.

**Open.**
- Whether 600 nodes fits in 16 GB with the peak of the critic and actor passes. The new logs answer this.
- How often the cap binds in practice. `n_dropped` answers this.
- The cap biases which nodes survive towards the top rows of the map. This is a side effect of the row-major order and has not been evaluated.

## 2. Per-episode time increases over the run

**Status:** not explained.

Episode time rose steadily over the first 21 episodes. Growing graphs do not explain it on their own, because each episode starts from a small graph. Candidate explanations are allocator fragmentation (reserved memory grows and the allocator retries more), and changes in the learned behaviour (more decisions per episode). `episodes.csv` now records time per phase (`t_act_s`, `t_env_s`, `t_update_s`), allocator retries, and graph sizes. Use these to decide between the two.

## 3. Deviation from the paper's graph size

The paper does not state a node cap. Our cap of 600 applies only when a graph would otherwise exceed it, and the dropped candidates change the graph the policy sees. Any results from capped runs should record how often the cap bound.
