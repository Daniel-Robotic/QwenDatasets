"""Strict v1 data contract (revision 1.0).

Covers the public input (``mode=initial`` and ``mode=replan`` with
``progress``), the closed private scenario/tests, and the answer graph schema
from ``openspec/changes/generate-v1-graphs/schemas/answer.json``.

All models forbid unknown fields and never coerce scalar types.  JSON is
parsed by a strict parser that rejects duplicate keys, NaN/Infinity and
trailing data.  Nothing here calls a model, robot or network.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from qwen_sg.models import AnswerParseError

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,95}$")
_TEXT_RE = re.compile(r"\S")
_FACT_RE = re.compile(
    r"^[a-z][a-z0-9_]*\(([A-Za-z][A-Za-z0-9_.-]*(,[A-Za-z][A-Za-z0-9_.-]*)*)?\)$"
)
_LOCATION_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_.-]{0,95}|held|unknown)$")
_FORBIDDEN_KEYS = {
    "x", "y", "z", "xyz", "quaternion", "rpy", "coordinates", "coords",
    "position", "orientation", "joint_values", "angle", "angles",
    "hidden_rating", "winner", "score", "weights", "api_url", "url",
    "password", "secret", "token", "file_content", "raw_params",
}
_COORD_KEY_RE = re.compile(r"^(?:[xyzabc]|joint_[1-9][0-9]*|[q][0-9]*)$", re.IGNORECASE)

TriBool = Union[bool, Literal["unknown"]]
SCALAR = Union[bool, int, float, str, None]


class V1ParseError(AnswerParseError):
    """Machine-readable strict parse/validation error with JSON path."""

    def __init__(
        self,
        code: str,
        path: list[str | int],
        message: str,
        issues: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(code, path, message)
        self.issues = list(issues or [])


# Alias used by graph/corpus validators.
V1ValidationError = V1ParseError


class V1StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        populate_by_name=True,
    )

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        kwargs.setdefault("exclude_none", True)
        kwargs.setdefault("by_alias", True)
        return super().model_dump(*args, **kwargs)


def _check_id(value: str, what: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{what} must match {_ID_RE.pattern!r}, got {value!r}")
    return value


def _check_fact(value: str, what: str) -> str:
    if not isinstance(value, str) or not _FACT_RE.fullmatch(value):
        raise ValueError(f"{what} is not a registered fact expression: {value!r}")
    return value


def _check_text(value: str, what: str) -> str:
    if not isinstance(value, str) or not (1 <= len(value) <= 512) or not _TEXT_RE.search(value):
        raise ValueError(f"{what} must be non-empty text (1..512 chars with non-space)")
    return value


def _finite_scalar(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite number")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError("only finite scalars are allowed in public properties")


def _reject_coordinate_keys(data: Any, path: list[str | int] = []) -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            key_text = str(key)
            if key_text in _FORBIDDEN_KEYS or _COORD_KEY_RE.fullmatch(key_text):
                raise ValueError(f"coordinate/unsafe key {key_text!r} is forbidden")
            _reject_coordinate_keys(value, [*path, key_text])
    elif isinstance(data, list):
        for index, value in enumerate(data):
            _reject_coordinate_keys(value, [*path, index])


# ---------------------------------------------------------------------------
# Public input models
# ---------------------------------------------------------------------------


class V1Object(V1StrictModel):
    id: str
    type: str
    zone: str
    color: str | None = None
    name: str | None = None
    label: str | None = None
    graspable: TriBool | None = None
    available: TriBool | None = None
    installed: TriBool | None = None
    reachable: TriBool | None = None
    held: TriBool | None = None
    role: str | None = None
    properties: dict[str, SCALAR] = Field(default_factory=dict)

    @field_validator("id", "zone", "type", "color", "role", "name", "label")
    @classmethod
    def _strings(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return value
        if info.field_name == "zone":
            if not _LOCATION_RE.fullmatch(value):
                raise ValueError("object zone must be a zone id, held or unknown")
            return value
        if info.field_name in {"name", "label"}:
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError("object name/label must be non-empty text up to 256 chars")
            if "\n" in value or "\r" in value:
                raise ValueError("object name/label must be single-line")
            return value
        return _check_id(value, str(info.field_name))

    @field_validator("properties")
    @classmethod
    def _props(cls, values: dict[str, SCALAR]) -> dict[str, SCALAR]:
        out: dict[str, SCALAR] = {}
        for key, value in values.items():
            if key in _FORBIDDEN_KEYS or _COORD_KEY_RE.fullmatch(key):
                raise ValueError(f"coordinate/unsafe property {key!r} is forbidden")
            if not _ID_RE.fullmatch(key):
                raise ValueError(f"property name must be an identifier: {key!r}")
            out[key] = _finite_scalar(value)
        return out


class V1Zone(V1StrictModel):
    id: str
    occupied: TriBool
    clear: TriBool | None = None

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _check_id(value, "zone id")


class V1Relation(V1StrictModel):
    from_: str = Field(alias="from")
    to: str
    direct: TriBool
    detour: TriBool
    shared: TriBool
    clearance: str
    obstacle: str = "none"
    fresh: TriBool = True
    temporary_reason: str | None = None

    @field_validator("from_", "to")
    @classmethod
    def _ids(cls, value: str) -> str:
        if value == "current":
            return value
        return _check_id(value, "relation endpoint")

    @field_validator("clearance", "obstacle")
    @classmethod
    def _labels(cls, value: str) -> str:
        if not isinstance(value, str) or not value or not value.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"invalid relation descriptor {value!r}")
        return value


class V1Scene(V1StrictModel):
    revision: int = Field(ge=0)
    fresh: TriBool
    objects: list[V1Object] = Field(min_length=1)
    zones: list[V1Zone] = Field(min_length=1)
    relations: list[V1Relation]

    @field_validator("revision", mode="before")
    @classmethod
    def _rev_type(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("scene.revision must be an integer (no string coercion)")
        return value


class V1Robot(V1StrictModel):
    state: str
    holding: str | None
    active_tool: str | None
    motion_permitted: TriBool
    stop_confirmed: TriBool | None = None

    @field_validator("state")
    @classmethod
    def _state(cls, value: str) -> str:
        if not isinstance(value, str) or not value or not value.replace("_", "").isalnum():
            raise ValueError("robot.state must be an identifier")
        return value

    @field_validator("holding")
    @classmethod
    def _holding(cls, value: str | None) -> str | None:
        if value is None or value == "unknown":
            return value
        return _check_id(value, "robot.holding")

    @field_validator("active_tool")
    @classmethod
    def _tool(cls, value: str | None) -> str | None:
        if value is None or value == "unknown":
            return value
        return _check_id(value, "robot.active_tool")


class V1Tool(V1StrictModel):
    id: str
    available: TriBool
    installed: TriBool
    capabilities: list[str]
    change_method: str | None = None
    # Explicit external permission for a tool change and explicit shared-mount
    # configuration.  A non-empty change_method alone never grants permission.
    change_permission: TriBool | None = None
    shared_mount: bool | None = None

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _check_id(value, "tool id")

    @field_validator("capabilities")
    @classmethod
    def _caps(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("tool capabilities must be unique")
        for value in values:
            _check_id(value, "tool capability")
        return values

    @field_validator("change_method")
    @classmethod
    def _method(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not value or not value.replace("_", "").replace("-", "").isalnum():
            raise ValueError("change_method must be an identifier")
        return value


class V1SectionFacts(V1StrictModel):
    """Versioned public facts about the current section and query budget."""

    version: Literal["v1-section-facts-1"] = "v1-section-facts-1"
    path_shape: Literal["free", "linear", "circular", "sequence", "unknown"] = "unknown"
    sufficient_time: TriBool = "unknown"
    single_query: TriBool = "unknown"
    repeated_queries: TriBool = "unknown"
    same_scene: TriBool = "unknown"
    expensive_validation_checks: TriBool = "unknown"
    detour_allowed: TriBool = "unknown"
    detour_required: TriBool = "unknown"
    # Simulated installation/launch condition for this section.  Unknown or
    # absent facts are never promoted to confirmed.
    zero_start_velocity: TriBool = "unknown"
    source: Literal["simulation_condition"] | None = None

    @model_validator(mode="after")
    def _consistent(self) -> V1SectionFacts:
        if self.single_query is True and self.repeated_queries is True:
            raise ValueError("section facts cannot be single_query and repeated_queries together")
        if self.detour_required is True and self.detour_allowed is False:
            raise ValueError("section facts detour_required contradicts detour_allowed=false")
        return self


class V1PlanningCapabilities(V1StrictModel):
    """Versioned public capabilities of the configured profile for this input."""

    version: Literal["v1-planning-capabilities-1"] = "v1-planning-capabilities-1"
    projection_available: TriBool = "unknown"
    state_space_metric: TriBool = "unknown"
    cost_function_available: TriBool = "unknown"
    initial_trajectory_available: TriBool = "unknown"
    map_persistence_available: TriBool = "unknown"
    path_shortening_support: TriBool = "unknown"
    sampling_batch_budget: TriBool = "unknown"
    reverse_goal_available: TriBool = "unknown"
    iteration_budget_available: TriBool = "unknown"
    lazy_validation_allowed: TriBool = "unknown"
    # Simulated installation/profile conditions.  They are separate from
    # availability of planner pairs and are confirmed only by explicit true
    # with source=simulation_condition.
    configured_pilz_pipeline: TriBool = "unknown"
    configured_ompl_pipeline: TriBool = "unknown"
    configured_chomp_pipeline: TriBool = "unknown"
    configured_stomp_pipeline: TriBool = "unknown"
    cartesian_limits: TriBool = "unknown"
    source: Literal["simulation_condition"] | None = None


class V1Requirements(V1StrictModel):
    linear: list[str] = Field(default_factory=list)
    preference: str | None = None
    direct: bool | None = None
    approach: str | None = None
    orientation: str | None = None
    servo_profile: str | None = None
    trajectory_ref: str | None = None
    constraints: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    planning_facts: V1SectionFacts | None = None

    @field_validator("linear", "constraints", "preferences")
    @classmethod
    def _lists(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("requirement lists must not repeat")
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("requirement entries must be non-empty strings")
        return values


class V1MarkPoint(V1StrictModel):
    id: str
    detail: str
    point: str
    frame: str

    @field_validator("id", "detail", "point", "frame")
    @classmethod
    def _ids(cls, value: str, info: Any) -> str:
        return _check_id(value, f"mark_point.{info.field_name}")


class V1Catalog(V1StrictModel):
    vocabulary: str
    pairs: list[str]
    actions: list[str]
    goals: dict[str, list[str]]
    mark_points: list[V1MarkPoint] | None = None
    events: list[str] | None = None
    conditions: list[str] | None = None
    profile_permissions: list[str] | None = None
    planning_capabilities: V1PlanningCapabilities | None = None

    @field_validator("vocabulary")
    @classmethod
    def _vocab(cls, value: str) -> str:
        return _check_id(value, "catalog.vocabulary")

    @field_validator("pairs")
    @classmethod
    def _pairs(cls, values: list[str]) -> list[str]:
        if not values or len(values) != len(set(values)):
            raise ValueError("catalog.pairs must be non-empty and unique")
        for value in values:
            if not isinstance(value, str) or value.count("/") != 1:
                raise ValueError(f"invalid pair id {value!r}")
            pipeline, planner = value.split("/", 1)
            if not re.fullmatch(r"[a-z][a-z0-9_]*", pipeline) or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]*", planner
            ):
                raise ValueError(f"invalid pair id {value!r}")
        return values

    @field_validator("actions")
    @classmethod
    def _actions(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("catalog.actions must not repeat")
        for value in values:
            _check_id(value, "catalog action")
        return values

    @field_validator("goals")
    @classmethod
    def _goals(cls, values: dict[str, list[str]]) -> dict[str, list[str]]:
        for key, entry in values.items():
            _check_id(key, "goal_ref")
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError(f"goal {key!r} must be [goal_type,target,purpose]")
            if not all(isinstance(item, str) and item for item in entry):
                raise ValueError(f"goal {key!r} fields must be non-empty strings")
        return values


class V1Change(V1StrictModel):
    type: str
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    source: str
    target: str | None = None
    reason: str | None = None
    fact: str | None = None


class V1Attempt(V1StrictModel):
    action: str
    target: str
    goal_ref: str | None
    revision: int = Field(ge=0)
    tool: str | None
    outcome: str
    reason: str | None
    pipeline: str | None = None
    planner: str | None = None

    @field_validator("action", "target", "outcome")
    @classmethod
    def _ids(cls, value: str, info: Any) -> str:
        return _check_id(value, f"attempt.{info.field_name}")

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError("attempt reason must be non-empty or null")
        return value


class V1Exhausted(V1StrictModel):
    action: str
    target: str
    goal_ref: str | None = None
    tool: str | None = None
    pipeline: str | None = None
    planner: str | None = None
    method: str | None = None
    strategy: str | None = None
    conditions: list[str] = Field(default_factory=list)
    reason: str | None = None
    revision: int | None = Field(default=None, ge=0)

    @field_validator("action", "target")
    @classmethod
    def _ids(cls, value: str, info: Any) -> str:
        return _check_id(value, f"exhausted.{info.field_name}")

    @field_validator("conditions")
    @classmethod
    def _facts(cls, values: list[str]) -> list[str]:
        for value in values:
            _check_fact(value, "exhausted condition")
        return values


class V1Progress(V1StrictModel):
    original_goal: str
    completed: list[str]
    holding: str | None
    interrupted_node: str
    stop_confirmed: bool
    reason: str
    changes: list[V1Change]
    remaining: list[str]
    remaining_replans: int = Field(ge=0, le=2)
    attempts: list[V1Attempt]
    exhausted: list[V1Exhausted]

    @field_validator("original_goal")
    @classmethod
    def _orig(cls, value: str) -> str:
        return _check_fact(value, "progress.original_goal")

    @field_validator("completed", "remaining")
    @classmethod
    def _facts(cls, values: list[str]) -> list[str]:
        for value in values:
            _check_fact(value, "progress fact")
        return values

    @field_validator("holding")
    @classmethod
    def _holding(cls, value: str | None) -> str | None:
        if value is None or value == "unknown":
            return value
        return _check_id(value, "progress.holding")

    @field_validator("interrupted_node")
    @classmethod
    def _node(cls, value: str) -> str:
        return _check_id(value, "progress.interrupted_node")

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("progress.reason must not be blank")
        return value

    @model_validator(mode="after")
    def _attempt_motion_fields(self) -> V1Progress:
        for attempt in self.attempts:
            # Movement attempts carry pipeline/planner; non-motion actions do
            # not.  This structural check does not hardcode action names:
            # either both motion fields are present or neither is.
            if (attempt.pipeline is None) != (attempt.planner is None):
                raise ValueError("motion attempt requires both pipeline and planner")
        return self


class V1PublicCase(V1StrictModel):
    mode: Literal["initial", "replan"]
    instruction: str
    scene: V1Scene
    robot: V1Robot
    tools: list[V1Tool]
    requirements: V1Requirements
    catalog: V1Catalog
    progress: V1Progress | None = None

    @field_validator("instruction")
    @classmethod
    def _instruction(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("instruction must not be blank")
        if len(value) > 4096:
            raise ValueError("instruction is too long")
        return value

    @field_validator("tools")
    @classmethod
    def _unique_tools(cls, values: list[V1Tool]) -> list[V1Tool]:
        ids = [tool.id for tool in values]
        if len(ids) != len(set(ids)):
            raise ValueError("tool ids must be unique")
        return values

    @model_validator(mode="before")
    @classmethod
    def _forbid_progress_key_initial(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("mode") == "initial" and "progress" in data:
            raise ValueError("progress key is forbidden in initial mode")
        return data

    @model_validator(mode="after")
    def _identity_and_mode(self) -> V1PublicCase:
        object_ids = [obj.id for obj in self.scene.objects]
        zone_ids = [zone.id for zone in self.scene.zones]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("object ids must be unique")
        if len(zone_ids) != len(set(zone_ids)):
            raise ValueError("zone ids must be unique")
        if set(object_ids) & set(zone_ids):
            raise ValueError("object and zone ids must not overlap")
        tool_ids = {tool.id for tool in self.tools}
        if set(object_ids) & tool_ids or set(zone_ids) & tool_ids:
            raise ValueError("tool ids must not overlap object/zone ids")
        known_places = set(zone_ids) | set(object_ids) | {"held", "unknown", "current"}
        for obj in self.scene.objects:
            if obj.zone not in known_places:
                raise ValueError(f"object {obj.id!r} references unknown zone {obj.zone!r}")
        for rel in self.scene.relations:
            if rel.from_ not in known_places:
                raise ValueError(f"relation references unknown from {rel.from_!r}")
            if rel.to not in known_places:
                raise ValueError(f"relation references unknown to {rel.to!r}")
        if self.robot.holding not in (None, "unknown"):
            if self.robot.holding not in object_ids:
                raise ValueError(f"robot.holding references unknown object {self.robot.holding!r}")
        if self.robot.active_tool not in (None, "unknown"):
            if self.robot.active_tool not in tool_ids:
                raise ValueError(
                    f"robot.active_tool references unknown tool {self.robot.active_tool!r}"
                )
        if self.catalog.mark_points:
            point_ids = [item.id for item in self.catalog.mark_points]
            if len(point_ids) != len(set(point_ids)):
                raise ValueError("mark point ids must be unique")
            for item in self.catalog.mark_points:
                if item.detail not in object_ids:
                    raise ValueError(
                        f"mark point {item.id!r} references unknown detail {item.detail!r}"
                    )
        if self.mode == "initial" and self.progress is not None:
            raise ValueError("progress is forbidden in initial mode")
        if self.mode == "replan" and self.progress is None:
            raise ValueError("progress is required in replan mode")
        if self.progress is not None:
            goal_owner = self.robot.holding
            if self.progress.holding != goal_owner and self.progress.holding not in {
                "unknown",
                None,
            }:
                if self.progress.holding != self.robot.holding:
                    raise ValueError(
                        "progress.holding contradicts robot.holding observed state"
                    )
        # Unknown keys in any nested object were already rejected by extra=forbid.
        return self

    def public_dict(self) -> dict[str, Any]:
        """Normalized public input preserving required null fields.

        Optional fields that are unset/default are omitted so the serialized
        message mirrors the public contract shown in the example.
        """
        data = self.model_dump(mode="json", exclude_none=False, by_alias=True)
        # Required nullable robot fields stay even when null.
        for obj in data.get("scene", {}).get("objects", []):
            for key in ("color", "name", "label", "graspable", "available", "installed", "reachable", "held", "role"):
                if obj.get(key) is None:
                    obj.pop(key, None)
            if not obj.get("properties"):
                obj.pop("properties", None)
        for zone in data.get("scene", {}).get("zones", []):
            if zone.get("clear") is None:
                zone.pop("clear", None)
        for rel in data.get("scene", {}).get("relations", []):
            if rel.get("obstacle") == "none":
                rel.pop("obstacle", None)
            if rel.get("fresh") is True:
                rel.pop("fresh", None)
            if rel.get("temporary_reason") is None:
                rel.pop("temporary_reason", None)
        for tool in data.get("tools", []):
            for key in ("change_method", "change_permission", "shared_mount"):
                if tool.get(key) is None:
                    tool.pop(key, None)
        req = data.get("requirements", {})
        for key in (
            "direct", "approach", "orientation", "servo_profile",
            "trajectory_ref", "planning_facts",
        ):
            if req.get(key) is None:
                req.pop(key, None)
        section_facts = self.requirements.planning_facts
        if section_facts is not None and isinstance(req.get("planning_facts"), dict):
            facts_data = req["planning_facts"]
            if "zero_start_velocity" not in section_facts.model_fields_set:
                facts_data.pop("zero_start_velocity", None)
            if "source" not in section_facts.model_fields_set:
                facts_data.pop("source", None)
            if facts_data.get("source") is None:
                facts_data.pop("source", None)
        for key in ("constraints", "preferences"):
            if not req.get(key):
                req.pop(key, None)
        if data.get("robot", {}).get("stop_confirmed") is None:
            data.get("robot", {}).pop("stop_confirmed", None)
        catalog = data.get("catalog", {})
        for key in (
            "mark_points", "events", "conditions", "profile_permissions",
            "planning_capabilities",
        ):
            if catalog.get(key) is None:
                catalog.pop(key, None)
        capabilities = self.catalog.planning_capabilities
        if capabilities is not None and isinstance(catalog.get("planning_capabilities"), dict):
            caps_data = catalog["planning_capabilities"]
            for key in (
                "configured_pilz_pipeline",
                "configured_ompl_pipeline",
                "configured_chomp_pipeline",
                "configured_stomp_pipeline",
                "cartesian_limits",
                "source",
            ):
                if key not in capabilities.model_fields_set:
                    caps_data.pop(key, None)
            if caps_data.get("source") is None:
                caps_data.pop("source", None)
        progress = data.get("progress")
        if progress is None:
            data.pop("progress", None)
        else:
            for attempt in progress.get("attempts", []):
                for key in ("pipeline", "planner"):
                    if attempt.get(key) is None:
                        attempt.pop(key, None)
            for change in progress.get("changes", []):
                for key in ("target", "reason", "fact"):
                    if change.get(key) is None:
                        change.pop(key, None)
            for exhausted in progress.get("exhausted", []):
                for key in (
                    "goal_ref", "tool", "pipeline", "planner", "method",
                    "strategy", "reason", "revision",
                ):
                    if exhausted.get(key) is None:
                        exhausted.pop(key, None)
                if not exhausted.get("conditions"):
                    exhausted.pop("conditions", None)
        return data


# ---------------------------------------------------------------------------
# Answer graph models (mirrors schemas/answer.json exactly)
# ---------------------------------------------------------------------------


class V1Segment(V1StrictModel):
    motion: Literal["ptp", "lin", "circ"]
    goal_type: Literal["joints", "pose"]
    goal_ref: str
    blend: Literal["stop", "profile"]
    aux_ref: str | None = None

    @field_validator("goal_ref", "aux_ref")
    @classmethod
    def _ids(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _check_id(value, "segment goal_ref/aux_ref")


class _NodeBase(V1StrictModel):
    id: str
    type: str

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _check_id(value, "node id")


class V1MotionNode(_NodeBase):
    type: Literal["motion"]
    action: str
    target: str
    goal_type: Literal[
        "pose", "named", "joints", "relative", "cartesian", "circular", "sequence"
    ]
    goal_ref: str
    pipeline: Literal["pilz_industrial_motion_planner", "ompl", "chomp", "stomp"]
    planner: str
    profile: str | None = None
    aux_ref: str | None = None
    segments: list[V1Segment] | None = Field(default=None, min_length=1, max_length=24)

    @field_validator("action", "target", "goal_ref", "profile", "aux_ref")
    @classmethod
    def _ids(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_id(value, "motion field")

    @field_validator("planner")
    @classmethod
    def _planner(cls, value: str) -> str:
        return _check_id(value, "planner")


class V1ParallelNode(_NodeBase):
    type: Literal["parallel"]
    goal_ref: str
    planners: list[str] = Field(min_length=2)

    @field_validator("goal_ref")
    @classmethod
    def _goal(cls, value: str) -> str:
        return _check_id(value, "parallel.goal_ref")

    @field_validator("planners")
    @classmethod
    def _planners(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("parallel planners must be unique")
        pattern = re.compile(r"^[a-z_]+/[A-Za-z0-9_]+$")
        for value in values:
            if not isinstance(value, str) or not pattern.fullmatch(value):
                raise ValueError(f"invalid parallel pair id {value!r}")
        return values


class V1ActionNode(_NodeBase):
    type: Literal["action"]
    action: str
    target: str
    profile: str | None = None

    @field_validator("action", "target", "profile")
    @classmethod
    def _ids(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _check_id(value, "action field")


class V1ObserveNode(_NodeBase):
    type: Literal["observe"]
    action: str

    @field_validator("action")
    @classmethod
    def _action(cls, value: str) -> str:
        return _check_id(value, "observe.action")


class V1ConditionNode(_NodeBase):
    type: Literal["condition"]
    condition: str

    @field_validator("condition")
    @classmethod
    def _fact(cls, value: str) -> str:
        return _check_fact(value, "condition.condition")


class V1WaitNode(_NodeBase):
    type: Literal["wait"]
    condition: str
    max_ticks: int = Field(ge=1, le=32)

    @field_validator("condition")
    @classmethod
    def _fact(cls, value: str) -> str:
        return _check_fact(value, "wait.condition")

    @field_validator("max_ticks", mode="before")
    @classmethod
    def _strict_int(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("max_ticks must be an integer")
        return value


class V1ReasonNode(_NodeBase):
    type: Literal["operator", "failure", "replan"]
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str) -> str:
        return _check_text(value, "reason")


class V1SuccessNode(_NodeBase):
    type: Literal["success"]
    result: str

    @field_validator("result")
    @classmethod
    def _fact(cls, value: str) -> str:
        return _check_fact(value, "success.result")


V1Node = Annotated[
    Union[
        V1MotionNode,
        V1ParallelNode,
        V1ActionNode,
        V1ObserveNode,
        V1ConditionNode,
        V1WaitNode,
        V1ReasonNode,
        V1SuccessNode,
    ],
    Field(discriminator="type"),
]


class V1Edge(V1StrictModel):
    from_: str = Field(alias="from")
    on: str
    to: str
    priority: int = Field(default=100, ge=0, le=255)
    when: list[str] | None = Field(default=None, min_length=1)
    max_visits: int | None = Field(default=None, ge=1, le=32)
    exhausted_to: str | None = None

    @field_validator("from_")
    @classmethod
    def _from(cls, value: str) -> str:
        if value == "*":
            return value
        return _check_id(value, "edge.from")

    @field_validator("on", "to", "exhausted_to")
    @classmethod
    def _ids(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _check_id(value, "edge field")

    @field_validator("priority", "max_visits", mode="before")
    @classmethod
    def _strict_int(cls, value: Any) -> Any:
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("edge numeric fields must be integers")
        return value

    @field_validator("when")
    @classmethod
    def _when(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        if len(values) != len(set(values)):
            raise ValueError("edge when facts must be unique")
        for value in values:
            _check_fact(value, "edge when")
        return values

    @model_validator(mode="after")
    def _dependent(self) -> V1Edge:
        if (self.max_visits is None) != (self.exhausted_to is None):
            raise ValueError("max_visits and exhausted_to are required together")
        return self


class V1Ready(V1StrictModel):
    version: Literal["v1"]
    status: Literal["ready"]
    entry: str
    nodes: list[V1Node] = Field(min_length=1, max_length=96)
    edges: list[V1Edge] = Field(max_length=384)

    @field_validator("entry")
    @classmethod
    def _entry(cls, value: str) -> str:
        return _check_id(value, "entry")

    @model_validator(mode="after")
    def _unique_nodes(self) -> V1Ready:
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("node ids must be unique")
        return self

    def node_map(self) -> dict[str, V1Node]:
        return {node.id: node for node in self.nodes}


class V1Blocked(V1StrictModel):
    version: Literal["v1"]
    status: Literal["blocked"]
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str) -> str:
        return _check_text(value, "blocked.reason")


class V1ClarificationRequired(V1StrictModel):
    version: Literal["v1"]
    status: Literal["clarification_required"]
    question: str

    @field_validator("question")
    @classmethod
    def _question(cls, value: str) -> str:
        return _check_text(value, "clarification.question")


V1Answer = Annotated[
    Union[V1Ready, V1Blocked, V1ClarificationRequired],
    Field(discriminator="status"),
]
_V1_ANSWER_ADAPTER: TypeAdapter[V1Answer] = TypeAdapter(V1Answer)

# Convenient aliases mirroring sg2 exports.
ReadyV1 = V1Ready
BlockedV1 = V1Blocked
ClarificationRequiredV1 = V1ClarificationRequired
AnswerV1 = V1Answer


# ---------------------------------------------------------------------------
# Closed private scenario / cube example
# ---------------------------------------------------------------------------


class V1PrivateTest(V1StrictModel):
    event: str
    path: list[str] = Field(min_length=1)
    after: str | None = None
    continuation_path: list[str] | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    expect: dict[str, Any] = Field(default_factory=dict)

    @field_validator("event")
    @classmethod
    def _event(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", value):
            raise ValueError(f"invalid test event name {value!r}")
        return value

    @field_validator("path", "continuation_path")
    @classmethod
    def _path_ids(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return values
        for value in values:
            _check_id(value, "trace path node id")
        return values


class V1Private(V1StrictModel):
    group_id: str
    tests: list[V1PrivateTest] = Field(min_length=1)

    @field_validator("group_id")
    @classmethod
    def _group(cls, value: str) -> str:
        return _check_id(value, "private.group_id")


class V1ExampleCase(V1StrictModel):
    public: V1PublicCase
    answer: V1Answer


class V1Example(V1StrictModel):
    initial: V1ExampleCase
    continuation: V1ExampleCase
    private: V1Private

    @model_validator(mode="after")
    def _modes(self) -> V1Example:
        if self.initial.public.mode != "initial":
            raise ValueError("example initial.public.mode must be initial")
        if self.continuation.public.mode != "replan":
            raise ValueError("example continuation.public.mode must be replan")
        return self


# ---------------------------------------------------------------------------
# Strict parsing helpers
# ---------------------------------------------------------------------------


class _DuplicateKey(Exception):
    pass


class _NonFinite(Exception):
    pass


def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _parse_constant(token: str) -> Any:
    raise _NonFinite(token)


def _parse_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise _NonFinite(token)
    return value


def _parse_int(token: str) -> int:
    # Reject Python's underscore-only edge cases; JSON parser already passes
    # only valid JSON integer tokens.  No float/int coercion from strings.
    return int(token)


def loads_strict_json(raw: str, *, what: str = "JSON") -> Any:
    if not isinstance(raw, str):
        raise V1ParseError("INVALID_JSON", ["$"], f"{what} must be a JSON string")
    try:
        return json.loads(
            raw,
            object_pairs_hook=_pairs_hook,
            parse_constant=_parse_constant,
            parse_float=_parse_float,
            parse_int=_parse_int,
        )
    except _DuplicateKey as exc:
        raise V1ParseError(
            "DUPLICATE_KEY", ["$", exc.args[0]], f"duplicate JSON key {exc.args[0]!r}"
        ) from exc
    except _NonFinite as exc:
        raise V1ParseError(
            "NON_FINITE", ["$"], f"non-finite JSON number {exc.args[0]!r}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise V1ParseError("INVALID_JSON", ["$"], str(exc)) from exc


def _validation_issue_path(exc: ValidationError) -> tuple[str, list[str | int], str, list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    first = exc.errors()[0]
    for item in exc.errors():
        loc = ["$", *list(item.get("loc", ()))]
        issues.append(
            {
                "code": "SCHEMA_ERROR",
                "path": loc,
                "message": str(item.get("msg", "validation error")),
            }
        )
    code = "SCHEMA_ERROR"
    msg = str(first.get("msg", "validation error"))
    if "coordinate/unsafe" in msg:
        code = "FORBIDDEN_ATTRIBUTE"
    elif "coordinate/unsafe property" in msg or "controller" in msg:
        code = "FORBIDDEN_ATTRIBUTE"
    return code, ["$", *list(first.get("loc", ()))], msg, issues


def validate_v1_data(data: dict[str, Any]) -> V1Answer:
    if not isinstance(data, dict):
        raise V1ParseError("INVALID_JSON", ["$"], "answer must be one JSON object")
    try:
        return _V1_ANSWER_ADAPTER.validate_python(data)
    except ValidationError as exc:
        code, path, msg, issues = _validation_issue_path(exc)
        raise V1ParseError(code, path, msg, issues) from exc


def parse_v1_answer(raw: str) -> V1Answer:
    data = loads_strict_json(raw, what="v1 answer")
    if not isinstance(data, dict):
        raise V1ParseError("INVALID_JSON", ["$"], "answer must be one JSON object")
    try:
        return validate_v1_data(data)
    except V1ParseError:
        raise


def parse_v1_public(data: Any) -> V1PublicCase:
    if isinstance(data, V1PublicCase):
        return data
    if isinstance(data, str):
        parsed = loads_strict_json(data, what="v1 public input")
    else:
        parsed = data
    if not isinstance(parsed, dict):
        raise V1ParseError("INVALID_JSON", ["$"], "public input must be an object")
    try:
        return V1PublicCase.model_validate(parsed)
    except ValidationError as exc:
        code, path, msg, issues = _validation_issue_path(exc)
        raise V1ParseError(code, path, msg, issues) from exc


def parse_v1_example(raw: str | dict[str, Any] | V1Example) -> V1Example:
    if isinstance(raw, V1Example):
        return raw
    if isinstance(raw, str):
        value = loads_strict_json(raw, what="v1 example")
    else:
        value = raw
    if not isinstance(value, dict):
        raise V1ParseError("INVALID_JSON", ["$"], "example must be an object")
    try:
        return V1Example.model_validate(value)
    except ValidationError as exc:
        code, path, msg, issues = _validation_issue_path(exc)
        raise V1ParseError(code, path, msg, issues) from exc


def default_cube_example_path() -> Path:
    repo = Path(__file__).resolve().parents[2]
    candidates = [
        repo / "openspec/changes/generate-v1-graphs/examples/cube.json",
        Path(__file__).resolve().parent / "v1_schemas/cube.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_cube_example(path: Path | str | None = None) -> V1Example:
    target = Path(path) if path is not None else default_cube_example_path()
    return parse_v1_example(target.read_text(encoding="utf-8"))


def v1_result_schema() -> dict[str, Any]:
    packaged = Path(__file__).resolve().parent / "v1_schemas/answer.json"
    repo = Path(__file__).resolve().parents[2] / "openspec/changes/generate-v1-graphs/schemas/answer.json"
    for candidate in (packaged, repo):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return _V1_ANSWER_ADAPTER.json_schema()


def canonical_v1_json(value: Any) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


__all__ = [
    "AnswerV1",
    "BlockedV1",
    "ClarificationRequiredV1",
    "ReadyV1",
    "V1ActionNode",
    "V1Answer",
    "V1Attempt",
    "V1Blocked",
    "V1Catalog",
    "V1Change",
    "V1ClarificationRequired",
    "V1ConditionNode",
    "V1Edge",
    "V1Example",
    "V1ExampleCase",
    "V1Exhausted",
    "V1MarkPoint",
    "V1MotionNode",
    "V1Node",
    "V1Object",
    "V1ObserveNode",
    "V1ParallelNode",
    "V1ParseError",
    "V1Private",
    "V1PrivateTest",
    "V1PlanningCapabilities",
    "V1Progress",
    "V1PublicCase",
    "V1Ready",
    "V1ReasonNode",
    "V1Relation",
    "V1Requirements",
    "V1Robot",
    "V1Scene",
    "V1SectionFacts",
    "V1Segment",
    "V1SuccessNode",
    "V1Tool",
    "V1ValidationError",
    "V1WaitNode",
    "V1Zone",
    "TriBool",
    "canonical_v1_json",
    "default_cube_example_path",
    "load_cube_example",
    "loads_strict_json",
    "parse_v1_answer",
    "parse_v1_example",
    "parse_v1_public",
    "v1_result_schema",
    "validate_v1_data",
]
