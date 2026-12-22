from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from qwen_sg.catalog import Catalog
from qwen_sg.models import Answer, ExecutionState, PublicCase
from qwen_sg.registry import CapabilitySnapshot
from qwen_sg.sg2_models import Sg2Answer, Sg2PublicCase
from qwen_sg.v1_models import (
    V1Catalog,
    V1Example,
    V1Private,
    V1PublicCase,
)
from qwen_sg.v1_models import v1_result_schema as result_schema_v1

_ANSWER_SCHEMA_ADAPTER: TypeAdapter[Answer] = TypeAdapter(Answer)
_SG2_ANSWER_SCHEMA_ADAPTER: TypeAdapter[Sg2Answer] = TypeAdapter(Sg2Answer)


def _canonical_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(schema, sort_keys=True, ensure_ascii=False, allow_nan=False))


def input_schema() -> dict[str, Any]:
    return _canonical_schema(PublicCase.model_json_schema())


def result_schema() -> dict[str, Any]:
    return _canonical_schema(_ANSWER_SCHEMA_ADAPTER.json_schema())


def snapshot_schema() -> dict[str, Any]:
    return _canonical_schema(ExecutionState.model_json_schema())


def catalog_schema() -> dict[str, Any]:
    return _canonical_schema(Catalog.model_json_schema())


def all_schemas() -> dict[str, dict[str, Any]]:
    return {
        "input": input_schema(),
        "result": result_schema(),
        "snapshot": snapshot_schema(),
        "catalog": catalog_schema(),
    }


def export_schemas(directory: Path) -> dict[str, dict[str, Any]]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    schemas = all_schemas()
    for name, schema in schemas.items():
        text = json.dumps(schema, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        (directory / f"{name}.json").write_text(text, encoding="utf-8")
    return schemas


# ---------------------------------------------------------------------------
# sg-2 schemas (separate from the legacy sg-1 all_schemas() keys)
# ---------------------------------------------------------------------------


def sg2_input_schema() -> dict[str, Any]:
    return _canonical_schema(Sg2PublicCase.model_json_schema())


def sg2_result_schema() -> dict[str, Any]:
    return _canonical_schema(_SG2_ANSWER_SCHEMA_ADAPTER.json_schema())


def sg2_snapshot_schema() -> dict[str, Any]:
    return _canonical_schema(CapabilitySnapshot.model_json_schema())


def sg2_catalog_schema() -> dict[str, Any]:
    return _canonical_schema(Catalog.model_json_schema())


def sg2_all_schemas() -> dict[str, dict[str, Any]]:
    return {
        "input": sg2_input_schema(),
        "result": sg2_result_schema(),
        "snapshot": sg2_snapshot_schema(),
        "catalog": sg2_catalog_schema(),
    }


def export_sg2_schemas(directory: Path) -> dict[str, dict[str, Any]]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    schemas = sg2_all_schemas()
    for name, schema in schemas.items():
        text = json.dumps(schema, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        (directory / f"sg2_{name}.json").write_text(text, encoding="utf-8")
    return schemas


# ---------------------------------------------------------------------------
# v1 schemas (separate from sg-1/sg-2 export keys)
# ---------------------------------------------------------------------------


def v1_input_schema() -> dict[str, Any]:
    return _canonical_schema(V1PublicCase.model_json_schema())


def v1_result_schema() -> dict[str, Any]:
    return _canonical_schema(result_schema_v1())


def v1_catalog_schema() -> dict[str, Any]:
    return _canonical_schema(V1Catalog.model_json_schema())


def v1_example_schema() -> dict[str, Any]:
    return _canonical_schema(V1Example.model_json_schema())


def v1_private_schema() -> dict[str, Any]:
    return _canonical_schema(V1Private.model_json_schema())


def v1_all_schemas() -> dict[str, dict[str, Any]]:
    return {
        "input": v1_input_schema(),
        "result": v1_result_schema(),
        "catalog": v1_catalog_schema(),
        "example": v1_example_schema(),
        "private": v1_private_schema(),
    }


def export_v1_schemas(directory: Path) -> dict[str, dict[str, Any]]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    schemas = v1_all_schemas()
    for name, schema in schemas.items():
        text = json.dumps(schema, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
        (directory / f"v1_{name}.json").write_text(text, encoding="utf-8")
    return schemas
