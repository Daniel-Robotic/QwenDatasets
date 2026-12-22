from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, PrivateAttr, field_validator, model_validator

from qwen_sg.models import StrictModel
from qwen_sg.predicates import PredicateError, parse_predicate
from qwen_sg.registry import CapabilitySnapshot, GoalTypeName, TargetSpec

_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

ParamType = Literal["integer", "number", "boolean", "string"]
PredicateArgType = Literal["object", "identifier", "string", "integer", "number", "boolean", "any"]


def _ident(value: str, what: str) -> str:
    if not isinstance(value, str) or not _IDENT_RE.fullmatch(value):
        raise ValueError(f"{what} must be an ASCII identifier, got {value!r}")
    return value


def _finite(value: Any, what: str) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what}: non-finite number")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(f"{what}: expected a scalar")


class ParamSpec(StrictModel):
    type: ParamType
    required: bool = False
    default: Any = None
    min: float | None = None
    max: float | None = None
    overridable: bool = False
    unit: str | None = None

    @field_validator("default")
    @classmethod
    def _default(cls, value: Any) -> Any:
        return _finite(value, "param default")

    @model_validator(mode="after")
    def _bounds(self) -> ParamSpec:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("param min cannot exceed max")
        return self


class ProfileParam(StrictModel):
    value: Any = None
    unit: str | None = None
    min: float | None = None
    max: float | None = None
    overridable: bool = False

    @field_validator("value")
    @classmethod
    def _value(cls, value: Any) -> Any:
        return _finite(value, "profile value")

    @model_validator(mode="after")
    def _bounds(self) -> ProfileParam:
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("profile min cannot exceed max")
        return self


class ActionSpec(StrictModel):
    purpose: str
    target_required: bool = True
    target_types: list[str] = Field(default_factory=list)
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    planners: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    confirmation: str = ""
    duration_ticks: int = Field(default=1, ge=1)
    pause_policy: str = "safe_point"
    reentry_policy: str = "restart_task"
    # sg-2 metadata (kept out of the legacy sg-1 public payload).
    goal_types: list[GoalTypeName] = Field(default_factory=list, exclude=True)
    motion_policy: Literal["required", "forbidden", "optional"] | None = Field(
        default=None, exclude=True
    )

    @field_validator("target_types")
    @classmethod
    def _target_types(cls, values: list[str]) -> list[str]:
        for value in values:
            _ident(value, "target type")
        return values

    @field_validator("params")
    @classmethod
    def _params(cls, values: dict[str, ParamSpec]) -> dict[str, ParamSpec]:
        for key in values:
            _ident(key, "param name")
        return values


class PlannerSpec(StrictModel):
    purpose: str
    constraints: list[str] = Field(default_factory=list)


class ControlSpec(StrictModel):
    """Closed catalog description of a control action."""

    description: str = ""
    target_mode: Literal["none", "task", "object", "catalog", "servo_profile"] = "none"
    target_required: bool = False
    requires_permission: str | None = None


class PredicateSpec(StrictModel):
    arg_types: list[PredicateArgType] = Field(default_factory=list)
    description: str = ""


class Catalog(StrictModel):
    name: str = "handover_v1"
    actions: dict[str, ActionSpec]
    planners: dict[str, PlannerSpec]
    predicates: dict[str, PredicateSpec]
    profiles: dict[str, dict[str, ProfileParam]] = Field(default_factory=dict)
    # sg-2 public extensions: absent/empty sections are omitted from the
    # public payload so legacy sg-1 catalog bytes stay unchanged.
    motion_profile: CapabilitySnapshot | None = None
    targets: dict[str, TargetSpec] = Field(default_factory=dict)
    controls: dict[str, ControlSpec] = Field(default_factory=dict)

    _payload_cache: Any = PrivateAttr(default=None)
    _payload_json_cache: str | None = PrivateAttr(default=None)

    def public_payload(self) -> dict[str, Any]:
        """Cached JSON-compatible catalog payload (safe read-only)."""
        if self._payload_cache is None:
            payload = self.model_dump(mode="json")
            if self.motion_profile is None:
                payload.pop("motion_profile", None)
            if not self.targets:
                payload.pop("targets", None)
            else:
                # Raw stream payloads and file/resource internals stay inside
                # the trusted compiler; the public prompt only sees the closed
                # target metadata and identifiers.
                private_keys = {
                    "joint_names",
                    "velocities",
                    "offsets",
                    "linear",
                    "angular",
                    "pose_ref",
                    "returned_versions",
                }
                def _strip_targets(collection: Any) -> None:
                    if not isinstance(collection, dict):
                        return
                    for target in collection.values():
                        if isinstance(target, dict):
                            for key in private_keys:
                                target.pop(key, None)
                            for key in list(target):
                                if target[key] == [] and key in {
                                    "joint_names", "velocities", "offsets",
                                    "linear", "angular", "pose_ref",
                                    "returned_versions",
                                }:
                                    target.pop(key)

                _strip_targets(payload.get("targets"))
                profile = payload.get("motion_profile")
                if isinstance(profile, dict):
                    _strip_targets(profile.get("named_targets"))
            if not self.controls:
                payload.pop("controls", None)
            self._payload_cache = payload
        return self._payload_cache

    def public_payload_json(self) -> str:
        """Cached canonical JSON of the catalog for prompt rendering."""
        if self._payload_json_cache is None:
            self._payload_json_cache = json.dumps(
                self.public_payload(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        return self._payload_json_cache

    @model_validator(mode="after")
    def _consistent(self) -> Catalog:
        _ident(self.name, "catalog name")
        if not self.actions:
            raise ValueError("catalog.actions must not be empty")
        if not self.planners:
            raise ValueError("catalog.planners must not be empty")
        if not self.predicates:
            raise ValueError("catalog.predicates must not be empty")
        for name, action in self.actions.items():
            _ident(name, "action name")
            for planner in action.planners:
                if planner not in self.planners:
                    raise ValueError(f"action {name} uses unknown planner {planner!r}")
            for template in (*action.preconditions, *action.effects, action.confirmation):
                if not template:
                    continue
                try:
                    call = parse_predicate(template)
                except PredicateError as exc:
                    raise ValueError(f"action {name} template {template!r}: {exc}") from exc
                if call.name not in self.predicates:
                    raise ValueError(f"action {name} uses unknown predicate {call.name!r}")
                spec = self.predicates[call.name]
                if len(call.args) != len(spec.arg_types):
                    raise ValueError(f"action {name} template {template!r} arity mismatch")
        for name, params in self.profiles.items():
            _ident(name, "profile name")
            for key, entry in params.items():
                _ident(key, "profile parameter")
                if entry.min is not None and entry.max is not None and entry.min > entry.max:
                    raise ValueError(f"profile {name}.{key}: empty constraint interval")
        for name, target in self.targets.items():
            _ident(name, "target name")
            for ref in target.contour_refs + target.cycle_refs:
                if ref not in self.targets:
                    raise ValueError(f"target {name!r} references unknown target {ref!r}")
            if target.pose_ref is not None and target.pose_ref not in self.targets:
                raise ValueError(f"target {name!r} references unknown pose_ref {target.pose_ref!r}")
            if target.profile_ref is not None and target.profile_ref not in self.targets:
                raise ValueError(
                    f"target {name!r} references unknown profile_ref {target.profile_ref!r}"
                )
            for action in target.allowed_actions:
                if self.actions and action not in self.actions:
                    raise ValueError(
                        f"target {name!r} allows unknown action {action!r}"
                    )
        for name in self.controls:
            _ident(name, "control action")
            if name not in self.actions:
                raise ValueError(f"control {name!r} is not declared in actions")
        return self


def load_catalog(path: Path) -> Catalog:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("catalog YAML must contain a mapping")
    return Catalog.model_validate(raw)


def default_catalog_path(name: str = "handover_v1") -> Path:
    return Path(__file__).resolve().parent / "catalogs" / f"{name}.yaml"


@lru_cache(maxsize=8)
def load_default_catalog(name: str = "handover_v1") -> Catalog:
    return load_catalog(default_catalog_path(name))
