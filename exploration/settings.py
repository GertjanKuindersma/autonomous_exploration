"""Training settings, loaded from one JSON file (see configs/).

A settings file has five sections, and every key is required. Unknown keys are an error, so a file
cannot silently fall back to a dataclass default:

    run     episodes, seed, size, max_steps, coverage_goal, updates_per_step, map_mode, device
    net     NetConfig      (exploration/net/config.py)
    sac     SACConfig      (exploration/net/config.py)
    graph   Params         (exploration/params.py)
    reward  RewardConfig   (exploration/reward.py)

The dataclass defaults in those modules are not used by training. The JSON file is the only source.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

from .net import NetConfig, SACConfig
from .params import Params
from .reward import RewardConfig

MAP_MODES = ("fixed", "per-episode")
DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class RunConfig:
    episodes: int          # number of training episodes (paper: 300)
    seed: int              # base seed: map seed in fixed mode, map seed + episode in per-episode mode
    size: int              # map side in cells (paper: 64)
    max_steps: int         # decisions per episode (paper Sec. 4: 128)
    coverage_goal: float   # episode ends at this coverage (paper Sec. 4: 0.95)
    updates_per_step: int  # gradient updates after each environment step
    map_mode: str          # "fixed": one map, random start (paper Sec. 4). "per-episode": new map per episode.
    device: str            # "auto" (cuda if available, else cpu), "cpu" or "cuda"


@dataclass(frozen=True)
class Settings:
    run: RunConfig
    net: NetConfig
    sac: SACConfig
    graph: Params
    reward: RewardConfig

    def to_dict(self) -> dict:
        return {
            name: dataclasses.asdict(getattr(self, name))
            for name in ("run", "net", "sac", "graph", "reward")
        }


_SECTIONS = {
    "run": RunConfig,
    "net": NetConfig,
    "sac": SACConfig,
    "graph": Params,
    "reward": RewardConfig,
}


def _build(section: str, cls, data):
    if not isinstance(data, dict):
        raise ValueError(f"settings section '{section}' must be a JSON object")
    fields = {f.name for f in dataclasses.fields(cls)}
    missing = sorted(fields - data.keys())
    extra = sorted(data.keys() - fields)
    if missing or extra:
        raise ValueError(
            f"settings section '{section}': missing keys {missing}, unknown keys {extra}"
        )
    return cls(**data)


def load(path: str | Path) -> Settings:
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a JSON object")
    missing = sorted(_SECTIONS.keys() - raw.keys())
    extra = sorted(raw.keys() - _SECTIONS.keys())
    if missing or extra:
        raise ValueError(f"{path}: missing sections {missing}, unknown sections {extra}")
    s = Settings(**{name: _build(name, cls, raw[name]) for name, cls in _SECTIONS.items()})
    if s.run.map_mode not in MAP_MODES:
        raise ValueError(f"{path}: run.map_mode must be one of {MAP_MODES}, got {s.run.map_mode!r}")
    if s.run.device not in DEVICES:
        raise ValueError(f"{path}: run.device must be one of {DEVICES}, got {s.run.device!r}")
    return s
