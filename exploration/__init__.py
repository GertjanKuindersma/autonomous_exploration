"""Terrain-aware exploration (Zhao et al., Control Eng. Practice 177 (2026) 107216).

Layers (each only depends on the ones above it):
  params, terrain, blocks, geometry, nodes, edges  -- Sec. 3.2 building blocks
  graph      NodeGraph / NodeGraphBuilder / Observation  -- map T_t -> graph
  sim        TerrainSim   -- ground truth, sensor, motion
  env        ExplorationEnv -- sim + graph, gym-like reset/step
  policies   -- anything mapping Observation -> neighbour index (greedy baseline; RL networks go here)
"""
from .env import ExplorationEnv
from .graph import NodeGraph, NodeGraphBuilder, Observation
from .params import BLANK, NONTRAV, TYPE_A, TYPE_B, UNKNOWN, Params
