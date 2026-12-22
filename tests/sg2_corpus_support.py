from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from qwen_sg.catalog import Catalog, load_catalog
from qwen_sg.compile import compile_program
from qwen_sg.config import Config
from qwen_sg.models import parse_answer, public_case_from_raw
from qwen_sg.registry import CapabilitySnapshot, load_registry
from qwen_sg.sg2_models import Sg2PublicCase, Sg2Ready

ROOT = Path(__file__).resolve().parents[1]
PILOT_CONFIG = ROOT / "configs/cobot_pilot.yaml"
CATALOG_PATH = ROOT / "src/qwen_sg/catalogs/cobot_v2.yaml"
SNAPSHOT_PATH = ROOT / "src/qwen_sg/catalogs/cobot_registry_partial.yaml"
OLD_PILOT_CONFIG = ROOT / "configs/pilot.yaml"
OLD_SCALE_CONFIG = ROOT / "configs/scale.yaml"


def catalog() -> Catalog:
    return load_catalog(CATALOG_PATH)


def registry() -> CapabilitySnapshot:
    return load_registry(SNAPSHOT_PATH)


def pilot_config(tmp_path: Path, **updates: Any) -> Config:
    raw = yaml.safe_load(PILOT_CONFIG.read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw.update(updates)
    return Config.model_validate(raw)


def pilot_config_raw(tmp_path: Path, **updates: Any) -> dict[str, Any]:
    raw = yaml.safe_load(PILOT_CONFIG.read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw.update(updates)
    return raw


def snapshot_raw() -> dict[str, Any]:
    return yaml.safe_load(SNAPSHOT_PATH.read_text(encoding="utf-8"))


def with_snapshot_copy(tmp_path: Path, **snapshot_updates: Any) -> tuple[Path, CapabilitySnapshot]:
    raw = snapshot_raw()
    raw.update(snapshot_updates)
    raw.pop("hash", None)
    snap = CapabilitySnapshot.model_validate(raw).with_computed_hash()
    path = tmp_path / "cobot_registry_changed.yaml"
    path.write_text(
        yaml.safe_dump(snap.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path, snap


def canonical(answer: Any) -> str:
    if hasattr(answer, "model_dump"):
        data = answer.model_dump(mode="json")
    else:
        data = answer
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_and_compile_sg2(answer: dict[str, Any], public: dict[str, Any], *, bindings=None):
    parsed = parse_answer(json.dumps(answer, ensure_ascii=False))
    assert isinstance(parsed, Sg2Ready)
    case = public_case_from_raw({"public": public})
    assert isinstance(case, Sg2PublicCase)
    return compile_program(parsed, case, catalog(), registry=registry(), bindings=bindings)


def case_public(case: Any) -> Sg2PublicCase:
    return case.public


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_public(public: Sg2PublicCase) -> dict[str, Any]:
    return copy.deepcopy(public.model_dump(mode="json"))
