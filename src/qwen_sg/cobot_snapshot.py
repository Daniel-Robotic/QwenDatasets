"""Offline importer for locally captured Cobot ``/api/v1`` documents.

The real Lightweight Cobot installation serves MoveIt/capability data under
``/api/v1`` (``planners``, ``planners/pipelines``, ``positions``, ``tools``,
``robot/limits``, ``robot/frames``).  This module never calls HTTP, ROS,
MoveIt or any SDK: the operator first saves the responses locally (for example
with ``curl``/``MoveIt`` tooling on the installation) and then imports those
files into a versioned, hash-verified capability snapshot.

Security properties:

* only whitelisted fields are copied into the snapshot; raw secrets
  (``api_key``, ``token``, ``password``, ``authorization`` etc.) are never
  written anywhere and only their field names/counts may be reported;
* coordinates/joint positions from ``/positions`` are not copied, only the
  named target metadata;
* output is deterministic, hash-addressed and read-only unless explicitly
  overwritten with a new profile version;
* ``source_documents`` records the SHA-256 of every raw local document.

The expected document shapes are documented in ``README.md`` and exercised by
``tests/fixtures/cobot_api_sample``.  Unknown algorithm names are never
invented; all names come from the local documents.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field

from qwen_sg.models import StrictModel
from qwen_sg.registry import (
    ALL_GOAL_TYPES,
    MOVIT_BENCHMARK_IDS,
    CapabilitySnapshot,
    FrameSpec,
    MotionProfileEntry,
    ParameterSpec,
    RegistryConstraints,
    canonical_pipeline_id,
    normalize_pair_id,
    verify_snapshot_hash,
)

ENDPOINTS: tuple[str, ...] = (
    "planners",
    "planners/pipelines",
    "positions",
    "tools",
    "robot/limits",
    "robot/frames",
)

_ENDPOINT_FILES: dict[str, tuple[str, ...]] = {
    "planners": ("planners.json",),
    "planners/pipelines": (
        "planners_pipelines.json",
        "planners-pipelines.json",
        "pipelines.json",
    ),
    "positions": ("positions.json",),
    "tools": ("tools.json",),
    "robot/limits": ("robot_limits.json", "limits.json"),
    "robot/frames": ("robot_frames.json", "frames.json"),
}

_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|secret|password|passwd|authorization|cookie|credential|bearer|token)"
)
_SOURCE_SENSITIVE_RE = re.compile(
    r"(?i)(?:bearer\s|token\s*=|api[_-]?key\s*=|password\s*=|://[^/\s]*@|(?:\?|&)(?:token|key|secret|password)=)"
)

_KNOWN_PAIR_GOALS: dict[str, tuple[str, ...]] = {
    "pilz/PTP": ("joints", "pose", "named", "relative"),
    "pilz/LIN": ("pose", "relative", "named"),
    "pilz/CIRC": ("pose", "circular"),
    "pilz/SEQUENCE": ("sequence",),
    "ompl/RRTConnect": ("joints", "pose", "named", "relative", "cartesian"),
}

_STANDARD_PARAMETERS: dict[str, dict[str, Any]] = {
    "velocity_scale": {
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "unit": "ratio",
        "required": False,
        "default": None,
        "overridable": True,
    },
    "acceleration_scale": {
        "type": "number",
        "min": 0.0,
        "max": 1.0,
        "unit": "ratio",
        "required": False,
        "default": None,
        "overridable": True,
    },
    "planning_time": {
        "type": "number",
        "min": 0.0,
        "max": 60.0,
        "unit": "s",
        "required": False,
        "default": None,
        "overridable": True,
    },
}

_DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "normal": {
        "velocity_scale": 0.5,
        "acceleration_scale": 0.5,
        "planning_time": 10.0,
        "timeout": 10.0,
    },
    "slow": {
        "velocity_scale": 0.2,
        "acceleration_scale": 0.2,
        "planning_time": 20.0,
        "timeout": 20.0,
    },
    "compare": {
        "velocity_scale": 0.3,
        "acceleration_scale": 0.3,
        "planning_time": 15.0,
        "timeout": 15.0,
    },
}


class SnapshotImportError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class SnapshotWriteError(SnapshotImportError):
    pass


@dataclass(frozen=True)
class ApiDocumentBundle:
    documents: dict[str, Any]
    file_names: dict[str, str]
    hashes: dict[str, str]


class SnapshotImportResult(StrictModel):
    version: str = "cobot-snapshot-import-1"
    snapshot: CapabilitySnapshot
    docs_dir: str | None = None
    source_documents: dict[str, str]
    sensitive_fields_ignored: int = 0
    warnings: list[str] = Field(default_factory=list)

    physical_feasibility: str = "not_evaluated"
    network_requests: int = 0


# ---------------------------------------------------------------------------
# Local document loading
# ---------------------------------------------------------------------------


def _find_endpoint_file(docs_dir: Path, endpoint: str) -> Path | None:
    for name in _ENDPOINT_FILES[endpoint]:
        candidate = docs_dir / name
        if candidate.is_file():
            return candidate
    # Also accept nested endpoint paths (api/v1/... or planners/pipelines.json).
    relative = endpoint.replace("/", os.sep)
    for suffix in (".json", ".json.tmp"):
        candidate = docs_dir / f"{relative}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def load_api_documents(docs_dir: Path | str) -> ApiDocumentBundle:
    base = Path(docs_dir)
    if not base.is_dir():
        raise SnapshotImportError(
            "docs_dir_not_found", f"local Cobot API document directory not found: {base}"
        )
    documents: dict[str, Any] = {}
    file_names: dict[str, str] = {}
    hashes: dict[str, str] = {}
    missing: list[str] = []
    for endpoint in ENDPOINTS:
        path = _find_endpoint_file(base, endpoint)
        if path is None:
            missing.append(endpoint)
            continue
        raw = path.read_bytes()
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SnapshotImportError(
                "invalid_api_document",
                f"{path.name} is not valid UTF-8 JSON: {type(exc).__name__}",
            ) from None
        documents[endpoint] = parsed
        file_names[endpoint] = path.name
        hashes[endpoint] = "sha256:" + hashlib.sha256(raw).hexdigest()
    if missing:
        raise SnapshotImportError(
            "missing_api_document",
            "missing local API documents for: " + ", ".join(missing),
        )
    return ApiDocumentBundle(
        documents=documents, file_names=file_names, hashes=hashes
    )


def _validate_source(source: str) -> str:
    if not isinstance(source, str) or not source.strip():
        raise SnapshotImportError("invalid_source", "source must be a non-empty local label")
    if _SOURCE_SENSITIVE_RE.search(source):
        raise SnapshotImportError(
            "source_contains_secret_like_data",
            "source label must not contain credentials, tokens or query secrets",
        )
    if len(source) > 512:
        raise SnapshotImportError("invalid_source", "source label is too long (max 512)")
    return source


# ---------------------------------------------------------------------------
# Secret accounting (values are never persisted or returned)
# ---------------------------------------------------------------------------


def _count_sensitive_fields(value: Any) -> int:
    count = 0
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and _SENSITIVE_KEY_RE.search(key):
                count += 1
                continue
            count += _count_sensitive_fields(item)
    elif isinstance(value, list):
        for item in value:
            count += _count_sensitive_fields(item)
    return count


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _goal_list(value: Any, context: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise SnapshotImportError(
            "invalid_goal_type", f"{context}: goals must be a list of strings"
        )
    for item in value:
        if item not in ALL_GOAL_TYPES:
            raise SnapshotImportError(
                "invalid_goal_type", f"{context}: unknown goal_type {item!r}"
            )
    return list(dict.fromkeys(value))


def _string_list(value: Any, context: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise SnapshotImportError(
            "invalid_list", f"{context}: expected a list of non-empty strings"
        )
    return list(dict.fromkeys(value))


def _parse_parameter_spec(
    name: str, value: Any, warnings: list[str]
) -> ParameterSpec:
    if name in _STANDARD_PARAMETERS and value in (None, {}, []):
        return ParameterSpec.model_validate(_STANDARD_PARAMETERS[name])
    if isinstance(value, dict):
        allowed = set(ParameterSpec.model_fields)
        filtered = {key: item for key, item in value.items() if key in allowed}
        try:
            return ParameterSpec.model_validate(filtered)
        except Exception as exc:  # noqa: BLE001
            raise SnapshotImportError(
                "invalid_parameter_spec", f"parameter {name!r}: {exc}"
            ) from None
    if isinstance(value, list) and len(value) == 2 and all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    ):
        return ParameterSpec.model_validate(
            {"type": "number", "min": float(value[0]), "max": float(value[1])}
        )
    if value is None:
        warnings.append(f"parameter_spec_defaulted:{name}")
        if name in _STANDARD_PARAMETERS:
            return ParameterSpec.model_validate(_STANDARD_PARAMETERS[name])
        return ParameterSpec()
    raise SnapshotImportError(
        "invalid_parameter_spec", f"parameter {name!r} has unsupported definition"
    )


def _parse_pipeline_planners(
    entry_planners: Any, context: str
) -> dict[str, dict[str, Any]]:
    """Return planner_id -> metadata mapping from a pipeline document entry."""
    out: dict[str, dict[str, Any]] = {}
    if entry_planners is None:
        return out
    if isinstance(entry_planners, str):
        out[entry_planners] = {}
        return out
    if isinstance(entry_planners, list):
        for item in entry_planners:
            if isinstance(item, str) and item:
                out[item.split("/", 1)[-1]] = {}
            elif isinstance(item, dict):
                name = (
                    item.get("planner")
                    or item.get("planner_id")
                    or item.get("planner_name")
                    or item.get("name")
                    or item.get("id")
                )
                if not isinstance(name, str) or not name:
                    raise SnapshotImportError(
                        "invalid_planners_document",
                        f"{context}: planner entry has no name",
                    )
                out[name.split("/", 1)[-1]] = dict(item)
            else:
                raise SnapshotImportError(
                    "invalid_planners_document",
                    f"{context}: unsupported planner entry",
                )
        return out
    if isinstance(entry_planners, dict):
        for key, item in entry_planners.items():
            if not isinstance(key, str) or not key:
                raise SnapshotImportError(
                    "invalid_planners_document", f"{context}: bad planner key"
                )
            name = key.split("/", 1)[-1]
            out[name] = dict(item) if isinstance(item, dict) else {}
        return out
    raise SnapshotImportError(
        "invalid_planners_document", f"{context}: unsupported planners field"
    )


def _extract_global_parameters(
    value: Any, warnings: list[str], context: str
) -> dict[str, ParameterSpec]:
    out: dict[str, ParameterSpec] = {}
    if value is None:
        return out
    if isinstance(value, list):
        for name in value:
            if not isinstance(name, str) or not name:
                raise SnapshotImportError(
                    "invalid_parameters_document",
                    f"{context}: parameter names must be strings",
                )
            out[name] = _parse_parameter_spec(name, None, warnings)
        return out
    if isinstance(value, dict):
        for name, spec in value.items():
            if not isinstance(name, str) or not name:
                raise SnapshotImportError(
                    "invalid_parameters_document", f"{context}: bad parameter name"
                )
            out[name] = _parse_parameter_spec(name, spec, warnings)
        return out
    raise SnapshotImportError(
        "invalid_parameters_document", f"{context}: unsupported parameters shape"
    )


def _collect_pipelines(
    pipeline_doc: Any,
    warnings: list[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, ParameterSpec], dict[str, Any]]:
    """Return normalized pipeline records, parameter specs and raw profiles."""
    pipelines: dict[str, dict[str, Any]] = {}
    parameters: dict[str, ParameterSpec] = {}
    raw_profiles: dict[str, Any] = {}

    if isinstance(pipeline_doc, dict):
        if isinstance(pipeline_doc.get("parameters"), (dict, list)):
            parameters.update(
                _extract_global_parameters(
                    pipeline_doc.get("parameters"), warnings, "planners/pipelines"
                )
            )
        if isinstance(pipeline_doc.get("profiles"), dict):
            raw_profiles.update(copy.deepcopy(pipeline_doc["profiles"]))
        entries: Any = pipeline_doc.get("pipelines", pipeline_doc)
    else:
        entries = pipeline_doc

    def add_pipeline(raw_id: str, info: Any) -> None:
        context = f"pipeline {raw_id!r}"
        meta = dict(info) if isinstance(info, dict) else {}
        if info is not None and not isinstance(info, (dict, list)):
            raise SnapshotImportError(
                "invalid_pipelines_document", f"{context}: unsupported value"
            )
        canonical = canonical_pipeline_id(raw_id)
        if not canonical.replace("_", "").isalnum():
            raise SnapshotImportError(
                "invalid_pipelines_document", f"{context}: invalid pipeline id"
            )
        record = pipelines.setdefault(
            canonical,
            {
                "original_ids": [],
                "planners": {},
                "goals": [],
                "capabilities": [],
                "parameters": [],
            },
        )
        if raw_id not in record["original_ids"]:
            record["original_ids"].append(raw_id)
        entry_planners = meta.get("planners")
        if entry_planners is None and isinstance(info, list):
            entry_planners = info
        parsed_planners = _parse_pipeline_planners(
            entry_planners, context
        ) if entry_planners is not None else {}
        for name, item in parsed_planners.items():
            merged = record["planners"].setdefault(name, {})
            merged.update(item)
        if "parameters" in meta:
            local_params = _extract_global_parameters(
                meta.get("parameters"), warnings, context
            )
            parameters.update(local_params)
            record["parameters"].extend(local_params)
        if meta.get("supported_goals") is not None:
            record["goals"].extend(
                _goal_list(meta.get("supported_goals"), context)
            )
        elif meta.get("goal_types") is not None:
            record["goals"].extend(_goal_list(meta.get("goal_types"), context))
        if meta.get("capabilities") is not None:
            record["capabilities"].extend(
                _string_list(meta.get("capabilities"), context)
            )

    if isinstance(entries, list):
        for item in entries:
            if isinstance(item, str):
                add_pipeline(item, {})
            elif isinstance(item, dict):
                raw_id = (
                    item.get("id")
                    or item.get("name")
                    or item.get("pipeline")
                    or item.get("pipeline_id")
                )
                if not isinstance(raw_id, str) or not raw_id:
                    raise SnapshotImportError(
                        "invalid_pipelines_document",
                        "pipeline entry has no id/name",
                    )
                add_pipeline(raw_id, item)
            else:
                raise SnapshotImportError(
                    "invalid_pipelines_document", "unsupported pipeline entry"
                )
    elif isinstance(entries, dict):
        # If the doc has explicit pipeline id fields at top level, treat as one entry.
        if any(
            key in entries
            for key in ("planners", "pipeline", "pipeline_id", "supported_goals", "capabilities")
        ) and not any(
            isinstance(value, (dict, list)) and key not in {"planners", "parameters", "profiles"}
            for key, value in entries.items()
        ):
            raw_id = (
                entries.get("id")
                or entries.get("name")
                or entries.get("pipeline")
                or entries.get("pipeline_id")
            )
            if isinstance(raw_id, str) and raw_id:
                add_pipeline(raw_id, entries)
        else:
            for key, value in entries.items():
                if key in {"parameters", "profiles", "version", "source", "schema_version"}:
                    continue
                if not isinstance(key, str) or not key:
                    continue
                if isinstance(value, dict):
                    raw_id = (
                        value.get("id")
                        or value.get("pipeline")
                        or value.get("pipeline_id")
                        or key
                    )
                    if not isinstance(raw_id, str):
                        raw_id = key
                    add_pipeline(raw_id, value)
                elif isinstance(value, list):
                    add_pipeline(key, value)
                elif value is None:
                    add_pipeline(key, {})
    else:
        raise SnapshotImportError(
            "invalid_pipelines_document", "unsupported planners/pipelines document"
        )
    return pipelines, parameters, raw_profiles


def _pair_entries_from_planners_doc(
    planners_doc: Any,
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Return (raw_pipeline, planner, raw_pair_id, metadata) candidates."""
    entries: list[tuple[str, str, str, dict[str, Any]]] = []

    def add_from_string(value: str) -> None:
        if "/" not in value:
            raise SnapshotImportError(
                "invalid_planners_document",
                f"planner {value!r} has no pipeline prefix pipeline/planner",
            )
        pipeline, planner = value.split("/", 1)
        if not pipeline or not planner:
            raise SnapshotImportError(
                "invalid_planners_document", f"bad pair id {value!r}"
            )
        entries.append((pipeline, planner, value, {}))

    def add_from_dict(item: dict[str, Any], fallback_pair: str | None = None) -> None:
        raw_pair = (
            item.get("pair_id")
            or item.get("id")
            or (item.get("name") if isinstance(item.get("name"), str) and "/" in item.get("name", "") else None)
            or fallback_pair
        )
        if isinstance(raw_pair, str) and "/" in raw_pair:
            pipeline, planner = raw_pair.split("/", 1)
            if fallback_pair and raw_pair == fallback_pair:
                # Mapping key is the source identifier.
                pass
            entries.append((pipeline, planner, raw_pair, dict(item)))
            return
        pipeline = (
            item.get("pipeline")
            or item.get("pipeline_id")
            or item.get("planner_pipeline")
        )
        planner = (
            item.get("planner")
            or item.get("planner_id")
            or item.get("planner_name")
            or item.get("name")
            or item.get("id")
        )
        if not isinstance(pipeline, str) or not pipeline or not isinstance(planner, str) or not planner:
            raise SnapshotImportError(
                "invalid_planners_document",
                f"planner entry {item!r} lacks pipeline/planner identifiers",
            )
        raw_pair = f"{pipeline}/{planner}"
        entries.append((pipeline, planner, raw_pair, dict(item)))

    if isinstance(planners_doc, list):
        for item in planners_doc:
            if isinstance(item, str):
                add_from_string(item)
            elif isinstance(item, dict):
                add_from_dict(item)
            else:
                raise SnapshotImportError(
                    "invalid_planners_document", "unsupported planner entry"
                )
        return entries
    if isinstance(planners_doc, dict):
        if "planners" in planners_doc and isinstance(
            planners_doc["planners"], (list, dict)
        ):
            inner = planners_doc["planners"]
            if isinstance(inner, list):
                for item in inner:
                    if isinstance(item, str):
                        add_from_string(item)
                    elif isinstance(item, dict):
                        add_from_dict(item)
                    else:
                        raise SnapshotImportError(
                            "invalid_planners_document",
                            "unsupported planner entry",
                        )
                return entries
            for key, value in inner.items():
                if "/" in key:
                    entries.append(
                        (
                            key.split("/", 1)[0],
                            key.split("/", 1)[1],
                            key,
                            dict(value) if isinstance(value, dict) else {},
                        )
                    )
                elif isinstance(value, str):
                    add_from_string(value)
                elif isinstance(value, dict):
                    add_from_dict(value, fallback_pair=None)
                else:
                    raise SnapshotImportError(
                        "invalid_planners_document",
                        f"unsupported planner mapping value for {key!r}",
                    )
            return entries
        # Mapping pipeline -> list/planners or pair id -> metadata.
        for key, value in planners_doc.items():
            if key in {"version", "source", "schema_version"}:
                continue
            if "/" in key:
                pipeline, planner = key.split("/", 1)
                if not pipeline or not planner:
                    raise SnapshotImportError(
                        "invalid_planners_document", f"bad pair key {key!r}"
                    )
                entries.append(
                    (pipeline, planner, key, dict(value) if isinstance(value, dict) else {})
                )
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str):
                        name = item.split("/", 1)[-1]
                        entries.append((key, name, f"{key}/{name}", {}))
                    elif isinstance(item, dict):
                        meta = dict(item)
                        planner = (
                            meta.get("planner")
                            or meta.get("planner_id")
                            or meta.get("name")
                            or meta.get("id")
                        )
                        if not isinstance(planner, str) or not planner:
                            raise SnapshotImportError(
                                "invalid_planners_document",
                                f"planner under {key!r} has no name",
                            )
                        planner = planner.split("/", 1)[-1]
                        entries.append((key, planner, f"{key}/{planner}", meta))
                    else:
                        raise SnapshotImportError(
                            "invalid_planners_document",
                            f"unsupported planner entry under {key!r}",
                        )
            elif isinstance(value, dict):
                if any(k in value for k in ("planner", "planner_id", "name")):
                    add_from_dict(
                        {**value, "pipeline": value.get("pipeline") or key}
                    )
                else:
                    for planner, meta in value.items():
                        entries.append(
                            (
                                key,
                                planner,
                                f"{key}/{planner}",
                                dict(meta) if isinstance(meta, dict) else {},
                            )
                        )
            elif isinstance(value, str):
                if "/" in value:
                    add_from_string(value)
                else:
                    entries.append((key, value, f"{key}/{value}", {}))
        return entries
    raise SnapshotImportError(
        "invalid_planners_document", "unsupported planners document"
    )


def _collect_pairs(
    planners_doc: Any,
    pipelines: dict[str, dict[str, Any]],
    parameters: dict[str, ParameterSpec],
    warnings: list[str],
) -> dict[str, dict[str, Any]]:
    raw_pairs: dict[str, dict[str, Any]] = {}
    for raw_pipeline, planner, raw_pair, meta in _pair_entries_from_planners_doc(
        planners_doc
    ):
        canonical_pipeline = canonical_pipeline_id(raw_pipeline)
        try:
            canonical_pair, pipeline, planner = normalize_pair_id(
                f"{canonical_pipeline}/{planner}"
            )
        except Exception as exc:  # noqa: BLE001
            raise SnapshotImportError(
                "invalid_pair_id", f"{raw_pair!r}: {exc}"
            ) from None
        pipeline_record = pipelines.get(pipeline, {})
        pipeline_meta = pipeline_record.get("planners", {}).get(planner, {})
        combined = {**pipeline_meta, **meta}
        record = raw_pairs.setdefault(
            canonical_pair,
            {
                "pipeline": pipeline,
                "planner": planner,
                "original_pipeline_id": raw_pipeline,
                "original_pair_id": raw_pair,
                "goals": [],
                "capabilities": [],
                "parameters": [],
            },
        )
        if raw_pipeline not in {record["original_pipeline_id"], pipeline}:
            record["original_pipeline_id"] = raw_pipeline
        # Preserve the first source identifier unless the later one is explicit alias.
        if "/" in raw_pair:
            record["original_pair_id"] = raw_pair
        explicit_goals = None
        for key in ("supported_goals", "goal_types", "goals"):
            if combined.get(key) is not None:
                explicit_goals = _goal_list(combined[key], canonical_pair)
                break
        if explicit_goals is not None:
            record["goals"].extend(explicit_goals)
        elif pipeline_record.get("goals"):
            record["goals"].extend(pipeline_record["goals"])
        if combined.get("capabilities") is not None:
            record["capabilities"].extend(
                _string_list(combined.get("capabilities"), canonical_pair)
            )
        elif pipeline_record.get("capabilities"):
            record["capabilities"].extend(pipeline_record["capabilities"])
        pair_params = None
        for key in ("parameters", "allowed_parameters"):
            if combined.get(key) is not None:
                if isinstance(combined[key], dict):
                    local = _extract_global_parameters(
                        combined[key], warnings, canonical_pair
                    )
                    parameters.update(local)
                    pair_params = list(local)
                else:
                    pair_params = _string_list(combined[key], canonical_pair)
                break
        if pair_params is None and pipeline_record.get("parameters"):
            pair_params = list(pipeline_record["parameters"])
        if pair_params:
            record["parameters"].extend(pair_params)

    # Pipelines may also declare planners directly without a separate planners list.
    for canonical_pipeline, pipeline_record in pipelines.items():
        for planner, pmeta in pipeline_record.get("planners", {}).items():
            canonical_pair = f"{canonical_pipeline}/{planner}"
            if canonical_pair in raw_pairs:
                continue
            raw_pipeline = next(iter(pipeline_record.get("original_ids") or [canonical_pipeline]))
            raw_pair = f"{raw_pipeline}/{planner}"
            combined = {**pmeta}
            record = raw_pairs.setdefault(
                canonical_pair,
                {
                    "pipeline": canonical_pipeline,
                    "planner": planner,
                    "original_pipeline_id": raw_pipeline,
                    "original_pair_id": raw_pair,
                    "goals": [],
                    "capabilities": [],
                    "parameters": [],
                },
            )
            explicit_goals = None
            for key in ("supported_goals", "goal_types", "goals"):
                if combined.get(key) is not None:
                    explicit_goals = _goal_list(combined[key], canonical_pair)
                    break
            if explicit_goals is not None:
                record["goals"].extend(explicit_goals)
            elif pipeline_record.get("goals"):
                record["goals"].extend(pipeline_record["goals"])
            if combined.get("capabilities") is not None:
                record["capabilities"].extend(
                    _string_list(combined.get("capabilities"), canonical_pair)
                )
            elif pipeline_record.get("capabilities"):
                record["capabilities"].extend(pipeline_record["capabilities"])
            if combined.get("parameters") is not None:
                local = _extract_global_parameters(
                    combined["parameters"], warnings, canonical_pair
                )
                parameters.update(local)
                record["parameters"].extend(local)
            elif pipeline_record.get("parameters"):
                record["parameters"].extend(pipeline_record["parameters"])

    if not raw_pairs:
        raise SnapshotImportError(
            "no_planners", "planners documents contain no pipeline/planner pairs"
        )

    for pair_id, record in raw_pairs.items():
        goals = list(dict.fromkeys(record["goals"]))
        if not goals:
            known = _KNOWN_PAIR_GOALS.get(pair_id)
            if known is not None:
                goals = list(known)
                warnings.append(f"goals_defaulted_known_mapping:{pair_id}")
            else:
                goals = ["pose"]
                warnings.append(f"goals_defaulted_pose:{pair_id}")
        record["goals"] = [goal for goal in ALL_GOAL_TYPES if goal in goals]
        capabilities = list(dict.fromkeys(record["capabilities"])) or ["plan"]
        record["capabilities"] = capabilities
        params = list(dict.fromkeys(record["parameters"]))
        if not params:
            params = list(_STANDARD_PARAMETERS)
            warnings.append(f"parameters_defaulted_standard:{pair_id}")
        record["parameters"] = params
        for name in params:
            if name not in parameters:
                parameters[name] = _parse_parameter_spec(name, None, warnings)

    for name, spec in list(_STANDARD_PARAMETERS.items()):
        parameters.setdefault(name, ParameterSpec.model_validate(spec))
    return raw_pairs


def _parse_profiles(
    raw_profiles: Any, parameters: dict[str, ParameterSpec], warnings: list[str]
) -> dict[str, MotionProfileEntry]:
    profiles: dict[str, MotionProfileEntry] = {}
    source = raw_profiles if isinstance(raw_profiles, dict) else {}
    names = sorted(set(source) | set(_DEFAULT_PROFILES))
    for name in names:
        if name in source and isinstance(source[name], dict):
            raw = {**source[name]}
            allowed = raw.get("allowed_parameters")
            if allowed is None:
                raw["allowed_parameters"] = list(parameters)
            else:
                raw["allowed_parameters"] = _string_list(
                    allowed, f"profile {name!r}"
                )
            try:
                entry = MotionProfileEntry.model_validate(raw)
            except Exception as exc:  # noqa: BLE001
                raise SnapshotImportError(
                    "invalid_profile", f"profile {name!r}: {exc}"
                ) from None
        elif name in _DEFAULT_PROFILES:
            defaults = dict(_DEFAULT_PROFILES[name])
            defaults["allowed_parameters"] = list(parameters)
            entry = MotionProfileEntry.model_validate(defaults)
            if name not in source:
                warnings.append(f"profile_defaulted:{name}")
        else:
            raise SnapshotImportError(
                "invalid_profile", f"profile {name!r} must be a mapping"
            )
        for param in entry.allowed_parameters:
            if param not in parameters:
                raise SnapshotImportError(
                    "invalid_profile",
                    f"profile {name!r} allows unknown parameter {param!r}",
                )
        profiles[name] = entry
    return profiles


def _parse_tools(tools_doc: Any) -> list[str]:
    def extract(item: Any, context: str) -> str:
        if isinstance(item, str) and item:
            return item
        if isinstance(item, dict):
            for key in ("name", "id", "tool", "tool_name"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    return value
        raise SnapshotImportError(
            "invalid_tools_document", f"{context}: expected tool name"
        )

    container = tools_doc
    if isinstance(tools_doc, dict):
        for key in ("tools", "items"):
            if key in tools_doc:
                container = tools_doc[key]
                break
    names: list[str] = []
    if isinstance(container, list):
        for index, item in enumerate(container):
            names.append(extract(item, f"tools[{index}]"))
    elif isinstance(container, dict):
        for key, value in container.items():
            if not isinstance(key, str) or not key:
                raise SnapshotImportError(
                    "invalid_tools_document", "tool keys must be non-empty strings"
                )
            if isinstance(value, dict) and any(
                k in value for k in ("name", "id", "tool_name")
            ):
                names.append(extract(value, f"tools.{key}"))
            else:
                names.append(key)
    else:
        raise SnapshotImportError(
            "invalid_tools_document", "unsupported tools document shape"
        )
    return sorted(dict.fromkeys(names))


def _parse_frames(frames_doc: Any, warnings: list[str]) -> dict[str, FrameSpec]:
    container = frames_doc
    if isinstance(frames_doc, dict):
        for key in ("frames", "items"):
            if key in frames_doc:
                container = frames_doc[key]
                break
    entries: list[tuple[str, Any]] = []
    if isinstance(container, list):
        for index, item in enumerate(container):
            if isinstance(item, str):
                entries.append((item, {}))
            elif isinstance(item, dict):
                name = item.get("name") or item.get("id") or item.get("frame_id")
                if not isinstance(name, str) or not name:
                    raise SnapshotImportError(
                        "invalid_frames_document", f"frame[{index}] has no name"
                    )
                entries.append((name, item))
            else:
                raise SnapshotImportError(
                    "invalid_frames_document", "unsupported frame entry"
                )
    elif isinstance(container, dict):
        for key, value in container.items():
            if not isinstance(key, str) or not key:
                continue
            if isinstance(value, dict):
                entries.append((key, value))
            elif value is None or isinstance(value, str):
                entries.append((key, {"parent": value} if isinstance(value, str) else {}))
            else:
                raise SnapshotImportError(
                    "invalid_frames_document", f"unsupported frame {key!r}"
                )
    else:
        raise SnapshotImportError(
            "invalid_frames_document", "unsupported frames document shape"
        )
    known_kinds = {"world", "base_link", "tcp", "tool", "sensor", "other"}
    frames: dict[str, FrameSpec] = {}
    for name, info in entries:
        if "." in name or not name.replace("_", "").isalnum():
            raise SnapshotImportError(
                "invalid_frames_document", f"invalid frame name {name!r}"
            )
        raw_kind = info.get("kind") or info.get("type") or info.get("role")
        if isinstance(raw_kind, str) and raw_kind in known_kinds:
            kind = raw_kind
        elif name in known_kinds:
            kind = name
            if raw_kind is not None:
                warnings.append(f"frame_kind_normalized:{name}")
        else:
            kind = "other"
        parent = info.get("parent")
        if parent is None:
            parent = info.get("parent_frame")
        if parent is None:
            parent = info.get("parent_frame_id")
        if parent is not None and not isinstance(parent, str):
            raise SnapshotImportError(
                "invalid_frames_document", f"frame {name!r} parent must be a string"
            )
        try:
            frame = FrameSpec(kind=kind, parent=parent)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            raise SnapshotImportError(
                "invalid_frames_document", f"frame {name!r}: {exc}"
            ) from None
        frames[name] = frame
    if not frames:
        raise SnapshotImportError(
            "invalid_frames_document", "frames document is empty"
        )
    return frames


def _parse_named_targets(
    positions_doc: Any, frames: dict[str, FrameSpec], warnings: list[str]
) -> dict[str, Any]:
    from qwen_sg.registry import TargetSpec

    container = positions_doc
    if isinstance(positions_doc, dict):
        for key in ("positions", "items"):
            if key in positions_doc:
                container = positions_doc[key]
                break
    entries: list[tuple[str, dict[str, Any]]] = []
    if isinstance(container, list):
        for index, item in enumerate(container):
            if isinstance(item, str):
                entries.append((item, {}))
            elif isinstance(item, dict):
                name = item.get("name") or item.get("id") or item.get("position_id")
                if not isinstance(name, str) or not name:
                    raise SnapshotImportError(
                        "invalid_positions_document",
                        f"position[{index}] has no name",
                    )
                entries.append((name, item))
            else:
                raise SnapshotImportError(
                    "invalid_positions_document", "unsupported position entry"
                )
    elif isinstance(container, dict):
        for key, value in container.items():
            if not isinstance(key, str) or not key:
                continue
            if isinstance(value, dict):
                entries.append((key, value))
            else:
                entries.append((key, {}))
    else:
        raise SnapshotImportError(
            "invalid_positions_document", "unsupported positions document shape"
        )
    targets: dict[str, Any] = {}
    default_frame = "base_link" if "base_link" in frames else None
    for name, info in entries:
        frame_id = info.get("frame_id") or info.get("frame") or default_frame
        if isinstance(frame_id, str) and frames and frame_id not in frames:
            warnings.append(f"named_target_frame_unknown:{name}:{frame_id}")
            frame_id = default_frame
        allowed_actions = _string_list(
            info.get("allowed_actions"), f"position {name!r}"
        )
        raw: dict[str, Any] = {
            "kind": "named_position",
            "goal_type": "named",
            "object": None,
            "purpose": "Named position from /api/v1/positions",
            "frame_id": frame_id if isinstance(frame_id, str) else None,
            "available": bool(info.get("available", True)),
            "allowed_actions": allowed_actions,
            "orientation_known": bool(info.get("orientation_known", False)),
            "geometry_flags": _string_list(
                info.get("geometry_flags"), f"position {name!r}"
            ),
            "group": info.get("group") if isinstance(info.get("group"), str) else None,
        }
        try:
            targets[name] = TargetSpec.model_validate(raw)
        except Exception as exc:  # noqa: BLE001
            raise SnapshotImportError(
                "invalid_positions_document", f"position {name!r}: {exc}"
            ) from None
    return targets


def _parse_constraints(
    limits_doc: Any, warnings: list[str]
) -> RegistryConstraints:
    doc = limits_doc
    if isinstance(doc, dict) and isinstance(doc.get("constraints"), dict):
        doc = doc["constraints"]
    if not isinstance(doc, dict):
        raise SnapshotImportError(
            "invalid_limits_document", "robot/limits document must be a mapping"
        )
    raw: dict[str, Any] = {}
    for key in RegistryConstraints.model_fields:
        if key in doc and key != "joint_groups":
            raw[key] = doc[key]
    groups_raw: Any = doc.get("joint_groups")
    if groups_raw is None:
        groups_raw = doc.get("joint_limits")
    if groups_raw is None:
        groups_raw = doc.get("groups")
    joint_groups: dict[str, Any] = {}
    if isinstance(groups_raw, dict):
        for group_name, group_info in groups_raw.items():
            if not isinstance(group_name, str) or not group_name:
                raise SnapshotImportError(
                    "invalid_limits_document", "joint group name must be a string"
                )
            if not isinstance(group_info, dict):
                raise SnapshotImportError(
                    "invalid_limits_document",
                    f"joint group {group_name!r} must be a mapping",
                )
            info = dict(group_info)
            if isinstance(info.get("limits"), dict):
                nested = info.pop("limits")
                info = {**nested, **info}
            names = (
                info.get("joint_names")
                or info.get("joints")
                or info.get("names")
            )
            lower = (
                info.get("lower")
                or info.get("lower_limits")
                or info.get("min")
            )
            upper = (
                info.get("upper")
                or info.get("upper_limits")
                or info.get("max")
            )
            if (
                isinstance(names, list)
                and names
                and isinstance(names[0], dict)
                and lower is None
                and upper is None
            ):
                joint_items = names
                names = [item.get("name") for item in joint_items]
                lower = [item.get("lower") for item in joint_items]
                upper = [item.get("upper") for item in joint_items]
            if names is None or lower is None or upper is None:
                raise SnapshotImportError(
                    "invalid_limits_document",
                    f"joint group {group_name!r} needs joint_names/lower/upper",
                )
            units = info.get("units", "rad")
            joint_groups[group_name] = {
                "joint_names": names,
                "lower": lower,
                "upper": upper,
                "units": units,
            }
    elif isinstance(groups_raw, list) and groups_raw:
        warnings.append("joint_limits_list_ignored:no_group_name")
    if groups_raw is None:
        warnings.append("joint_groups_missing")
    raw["joint_groups"] = joint_groups
    try:
        return RegistryConstraints.model_validate(raw)
    except Exception as exc:  # noqa: BLE001
        raise SnapshotImportError(
            "invalid_limits_document", f"robot/limits invalid: {exc}"
        ) from None


# ---------------------------------------------------------------------------
# Public import API
# ---------------------------------------------------------------------------


def import_cobot_snapshot(
    documents: dict[str, Any] | ApiDocumentBundle,
    *,
    profile_version: str,
    code_version: str,
    source: str,
    docs_dir: str | None = None,
) -> SnapshotImportResult:
    """Build a deterministic, versioned snapshot from local API documents.

    No network, SDK, ROS or MoveIt call is made; ``documents`` must already be
    loaded locally.  Missing endpoint documents are rejected.
    """
    if isinstance(documents, ApiDocumentBundle):
        bundle = documents
    else:
        if not isinstance(documents, dict):
            raise SnapshotImportError(
                "invalid_documents", "documents must map endpoint names to JSON values"
            )
        missing = [endpoint for endpoint in ENDPOINTS if endpoint not in documents]
        if missing:
            raise SnapshotImportError(
                "missing_api_document",
                "missing local API documents for: " + ", ".join(missing),
            )
        copied = {endpoint: copy.deepcopy(documents[endpoint]) for endpoint in ENDPOINTS}
        bundle = ApiDocumentBundle(
            documents=copied,
            file_names={endpoint: f"{endpoint}.json" for endpoint in ENDPOINTS},
            hashes={
                endpoint: "sha256:"
                + hashlib.sha256(
                    json.dumps(
                        copied[endpoint],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                for endpoint in ENDPOINTS
            },
        )
    for field_name, value in (
        ("profile_version", profile_version),
        ("code_version", code_version),
    ):
        if not isinstance(value, str) or not value.strip():
            raise SnapshotImportError(
                "invalid_profile", f"{field_name} must be a non-empty string"
            )
    source_value = _validate_source(source)
    sensitive = sum(_count_sensitive_fields(doc) for doc in bundle.documents.values())
    warnings: list[str] = []
    if sensitive:
        warnings.append(f"sensitive_fields_ignored:{sensitive}")

    pipelines, parameters, raw_profiles = _collect_pipelines(
        bundle.documents["planners/pipelines"], warnings
    )
    raw_pairs = _collect_pairs(
        bundle.documents["planners"], pipelines, parameters, warnings
    )
    profiles = _parse_profiles(raw_profiles, parameters, warnings)
    tools = _parse_tools(bundle.documents["tools"])
    frames = _parse_frames(bundle.documents["robot/frames"], warnings)
    named_targets = _parse_named_targets(
        bundle.documents["positions"], frames, warnings
    )
    constraints = _parse_constraints(bundle.documents["robot/limits"], warnings)

    pair_payload: dict[str, Any] = {}
    capabilities: set[str] = set()
    for canonical_pair, record in sorted(raw_pairs.items()):
        pair_payload[canonical_pair] = {
            "pipeline": record["pipeline"],
            "planner": record["planner"],
            "original_pipeline_id": record["original_pipeline_id"],
            "original_pair_id": record["original_pair_id"],
            "supported_goals": list(record["goals"]),
            "capabilities": list(record["capabilities"]),
            "parameters": list(record["parameters"]),
        }
        capabilities.update(record["capabilities"])
        capabilities.add("plan")
    for record in pipelines.values():
        capabilities.update(record.get("capabilities", []))
    supported_goals = [
        goal for goal in ALL_GOAL_TYPES
        if any(goal in item["supported_goals"] for item in pair_payload.values())
    ]
    pair_ids = set(pair_payload)
    benchmark_ids = set(MOVIT_BENCHMARK_IDS)
    missing_benchmark = sorted(benchmark_ids - pair_ids)
    coverage = "full" if not missing_benchmark else "partial"
    gaps = missing_benchmark if coverage == "partial" else []
    raw_snapshot: dict[str, Any] = {
        "schema_version": "cobot-registry-1",
        "profile_version": profile_version,
        "code_version": code_version,
        "source": source_value,
        "source_documents": dict(sorted(bundle.hashes.items())),
        "pairs": pair_payload,
        "supported_goals": supported_goals,
        "capabilities": sorted(capabilities),
        "parameters": {
            name: spec.model_dump(mode="json")
            for name, spec in sorted(parameters.items())
        },
        "constraints": constraints.model_dump(mode="json"),
        "frames": {
            name: frame.model_dump(mode="json")
            for name, frame in sorted(frames.items())
        },
        "tools": tools,
        "named_targets": {
            name: target.model_dump(mode="json")
            for name, target in sorted(named_targets.items())
        },
        "profiles": {
            name: profile.model_dump(mode="json")
            for name, profile in sorted(profiles.items())
        },
        "coverage": coverage,
        "gaps": gaps,
    }
    try:
        snapshot = CapabilitySnapshot.model_validate(raw_snapshot).with_computed_hash()
    except Exception as exc:  # noqa: BLE001
        raise SnapshotImportError(
            "invalid_snapshot", f"normalized snapshot failed validation: {exc}"
        ) from None
    if not verify_snapshot_hash(snapshot):
        raise SnapshotImportError("snapshot_hash_mismatch", "computed hash failed")
    return SnapshotImportResult(
        snapshot=snapshot,
        docs_dir=docs_dir,
        source_documents=dict(sorted(bundle.hashes.items())),
        sensitive_fields_ignored=sensitive,
        warnings=sorted(set(warnings)),
    )


def import_cobot_snapshot_from_dir(
    docs_dir: Path | str,
    *,
    profile_version: str,
    code_version: str,
    source: str | None = None,
) -> SnapshotImportResult:
    base = Path(docs_dir)
    bundle = load_api_documents(base)
    resolved_source = source or f"local-api-docs:{base}"
    return import_cobot_snapshot(
        bundle,
        profile_version=profile_version,
        code_version=code_version,
        source=resolved_source,
        docs_dir=str(base),
    )


def snapshot_yaml_bytes(snapshot: CapabilitySnapshot) -> bytes:
    text = yaml.safe_dump(
        snapshot.model_dump(mode="json"),
        allow_unicode=True,
        sort_keys=False,
    )
    if not text.endswith("\n"):
        text += "\n"
    return text.encode("utf-8")


def write_snapshot(
    snapshot: CapabilitySnapshot,
    out: Path | str,
    *,
    overwrite: bool = False,
) -> bool:
    """Write an immutable snapshot; returns False if identical file exists."""
    if not verify_snapshot_hash(snapshot) or not snapshot.hash:
        raise SnapshotWriteError(
            "snapshot_hash_mismatch", "refusing to write a snapshot with invalid hash"
        )
    target = Path(out)
    data = snapshot_yaml_bytes(snapshot)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing = target.read_bytes()
        if existing == data:
            return False
        if not overwrite:
            raise SnapshotWriteError(
                "snapshot_exists",
                f"{target} already exists with different content; "
                "use a new path and increment profile_version",
            )
        try:
            target.chmod(0o644)
        except OSError:
            pass
    temp = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    try:
        temp.write_bytes(data)
        temp.chmod(0o444)
        os.replace(temp, target)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass
    return True


__all__ = [
    "ENDPOINTS",
    "ApiDocumentBundle",
    "SnapshotImportError",
    "SnapshotImportResult",
    "SnapshotWriteError",
    "import_cobot_snapshot",
    "import_cobot_snapshot_from_dir",
    "load_api_documents",
    "snapshot_yaml_bytes",
    "write_snapshot",
]
