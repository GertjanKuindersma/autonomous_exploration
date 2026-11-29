"""Policy interface. Anything that maps an Observation to a neighbour index can drive the env."""
from __future__ import annotations

from typing import Protocol

from ..graph import NodeGraph, Observation


class Policy(Protocol):
    def act(self, graph: NodeGraph, obs: Observation) -> int | None:
        """Return the index of a neighbour of obs.c, or None to stop."""
