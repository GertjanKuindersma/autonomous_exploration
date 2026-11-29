"""Non-learned baseline policy (stand-in for the RL policy)."""
from __future__ import annotations

from collections import deque

from ..graph import NodeGraph


def greedy_policy(graph: NodeGraph, c: int):
    """Stand-in for the RL policy: best-utility unvisited neighbour, else BFS to nearest unvisited."""
    cand = [j for j in graph.neighbors(c) if graph.b[j] == 0]
    if cand:
        return int(max(cand, key=lambda j: graph.u[j]))
    parent, q = {c: None}, deque([c])
    while q:
        i = q.popleft()
        for j in graph.neighbors(i):
            if j not in parent:
                parent[j] = i
                if graph.b[j] == 0:
                    while parent[j] != c:
                        j = parent[j]
                    return int(j)
                q.append(j)
    return None


class GreedyPolicy:
    """Policy-interface wrapper around `greedy_policy`."""

    def act(self, graph, obs):
        return greedy_policy(graph, obs.c)
