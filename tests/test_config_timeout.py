from __future__ import annotations

from pathlib import Path

import yaml

from qwen_sg.config import load_config


ROOT = Path(__file__).resolve().parents[1]
V1_PILOT = ROOT / "configs/v1_pilot.yaml"


def _write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_omitted_profile_timeout_inherits_budget_timeout(tmp_path: Path) -> None:
    data = yaml.safe_load(V1_PILOT.read_text(encoding="utf-8"))
    data["providers"]["offline"].pop("timeout_seconds", None)
    data["budget"]["request_timeout_seconds"] = 300

    cfg = load_config(_write_config(tmp_path, data))

    assert cfg.providers["offline"].timeout_seconds == 300


def test_explicit_profile_timeout_is_preserved(tmp_path: Path) -> None:
    data = yaml.safe_load(V1_PILOT.read_text(encoding="utf-8"))
    data["providers"]["offline"]["timeout_seconds"] = 0.05
    data["budget"]["request_timeout_seconds"] = 300

    cfg = load_config(_write_config(tmp_path, data))

    assert cfg.providers["offline"].timeout_seconds == 0.05
