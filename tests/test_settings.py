"""Settings files (configs/*.json). Run: python -m pytest -q tests/test_settings.py"""
import dataclasses
import json
from pathlib import Path

import pytest

from exploration.net import NetConfig, SACConfig
from exploration.params import Params
from exploration.reward import RewardConfig
from exploration.settings import load

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def _raw(name="small.json"):
    return json.loads((CONFIGS / name).read_text())


def _write(tmp_path, raw):
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(raw))
    return p


@pytest.mark.parametrize("name", ["small.json", "paper.json"])
def test_presets_load_and_round_trip(name):
    s = load(CONFIGS / name)
    assert s.to_dict() == _raw(name)


def test_paper_preset_matches_code_defaults():
    """The paper preset must equal the dataclass defaults, which carry the paper/CAtNIPP/ASSUMPTION tags."""
    s = load(CONFIGS / "paper.json")
    assert s.net == NetConfig()
    assert s.sac == SACConfig()
    assert s.graph == Params()
    assert s.reward == RewardConfig()


def test_missing_key_is_an_error(tmp_path):
    raw = _raw()
    del raw["sac"]["gamma"]
    with pytest.raises(ValueError, match="missing keys"):
        load(_write(tmp_path, raw))


def test_unknown_key_is_an_error(tmp_path):
    raw = _raw()
    raw["net"]["dropout"] = 0.1
    with pytest.raises(ValueError, match="unknown keys"):
        load(_write(tmp_path, raw))


def test_missing_section_is_an_error(tmp_path):
    raw = _raw()
    del raw["reward"]
    with pytest.raises(ValueError, match="missing sections"):
        load(_write(tmp_path, raw))


def test_bad_map_mode_is_an_error(tmp_path):
    raw = _raw()
    raw["run"]["map_mode"] = "paper"
    with pytest.raises(ValueError, match="map_mode"):
        load(_write(tmp_path, raw))


def test_bad_device_is_an_error(tmp_path):
    raw = _raw()
    raw["run"]["device"] = "gpu"
    with pytest.raises(ValueError, match="device"):
        load(_write(tmp_path, raw))
