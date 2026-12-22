"""Strict sg-2 response and public-context models.

The sg-1 models in :mod:`qwen_sg.models` are intentionally left untouched.
``parse_answer`` first reads the JSON object, inspects ``version`` and only
then validates against either the sg-1 or the sg-2 discriminated union.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from qwen_sg.models import (
    AnswerParseError,
    ExecutionState,
    IdlePolicy,
    RobotState,
    SceneObject,
    StrictModel,
    Technology,
    _check_predicate_syntax,
    _check_predicates,
    _check_scalar,
    _identifier,
)
from qwen_sg.predicates import PredicateError, parse_predicate
from qwen_sg.registry import GoalTypeName

_API_RE = re.compile(
    r"(?:https?://|file://|dds://|ros://|/api/|api/v1|/v1/|/planners\b|/positions\b)",
    re.IGNORECASE,
)
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_SYSTEM_ID_RE = re.compile(r"^(?:cmd|plan|trace|stream|traj|trajectory)[-_][0-9a-fA-F-]+$")
_PAIR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*/[A-Za-z][A-Za-z0-9_]*$")

_FORBIDDEN_PARAM_KEYS = {
    "x", "y", "z", "a", "b", "c", "xyz", "abc", "position", "pose", "coordinates",
    "coords", "joint_values", "joints", "payload", "raw", "raw_params", "header",
    "stream_id", "task_id", "plan_id", "trajectory_id", "trace_id", "session_id",
    "file_content", "file_contents", "content", "contents", "bytes", "data",
    "secret", "password", "token", "url", "uri", "address", "api", "endpoint",
    "host", "port", "target_pose", "quaternion", "q", "rpy",
}


def _reject_unsafe_string(value: str, path: str) -> None:
    if not isinstance(value, str):
        return
    if _API_RE.search(value):
        raise ValueError(f"{path}: API addresses/URLs are forbidden in model answers")
    if "\n" in value or "\r" in value or "\t" in value:
        raise ValueError(f"{path}: control characters/file contents are forbidden")
    if _UUID_RE.fullmatch(value) or _SYSTEM_ID_RE.fullmatch(value):
        raise ValueError(f"{path}: system identifiers are forbidden in model answers")


def _check_sg2_params(values: dict[str, Any], path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in values.items():
        _identifier(key, "parameter name")
        if key.lower() in _FORBIDDEN_PARAM_KEYS:
            raise ValueError(f"{path}.{key}: raw parameters/coordinates/system fields are forbidden")
        checked = _check_scalar(value, f"{path}.{key}")
        if isinstance(checked, str):
            if "$" in checked:
                if not re.fullmatch(r"\$[A-Za-z][A-Za-z0-9_]*", checked):
                    raise ValueError(f"{path}.{key}: variable reference must be a whole argument")
            else:
                _reject_unsafe_string(checked, f"{path}.{key}")
        out[key] = checked
    return out


def _check_identifier_field(value: str, what: str) -> str:
    _reject_unsafe_string(value, what)
    return _identifier(value, what)


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected a finite number")  # noqa: TRY004
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path}: non-finite number")
    return result


class PublicContextFreshness(StrictModel):
    age_s: float = Field(default=0.0, ge=0.0)
    ttl_s: float = Field(default=1.0, gt=0.0)
    source: str = "observed"


class PublicObservedState(StrictModel):
    robot_status: str = "IDLE"
    revision: int = Field(default=0, ge=0)
    motion_epoch: int = Field(default=0, ge=0)
    fault: bool = False
    locked: bool = False
    controllers_ok: bool = True
    at_rest: bool = True
    cause_cleared: bool = True
    tool_fingerprint: str | None = None
    facts: dict[str, bool | Literal["unknown"]] = Field(default_factory=dict)

    @field_validator("robot_status")
    @classmethod
    def _status(cls, value: str) -> str:
        if not isinstance(value, str) or not value.replace("_", "").isalnum():
            raise ValueError("robot_status must be an identifier")
        return value

    @field_validator("facts")
    @classmethod
    def _facts(cls, values: dict[str, bool | Literal["unknown"]]) -> dict[str, bool | Literal["unknown"]]:
        out: dict[str, bool | Literal["unknown"]] = {}
        for key, value in values.items():
            try:
                call = parse_predicate(key)
            except PredicateError as exc:
                raise ValueError(f"invalid fact predicate {key!r}: {exc.message}") from exc
            out[call.canonical()] = value
        return out


class PublicOccupancy(StrictModel):
    occupied: list[str] = Field(default_factory=list)
    busy: bool = False
    zones: list[str] = Field(default_factory=list)


class PublicSceneChange(StrictModel):
    epoch: int = Field(default=0, ge=0)
    motion_epoch: int = Field(default=0, ge=0)
    revision: int = Field(default=0, ge=0)
    changed_objects: list[str] = Field(default_factory=list)
    tool_fingerprint: str | None = None


class PublicPermissions(StrictModel):
    plan_only: bool = True
    plan_and_execute: bool = False
    execute_trajectory: bool = False
    servo: bool = False
    operator_reset: bool = False
    stop_controls: bool = True


class PublicServoContext(StrictModel):
    active: bool = False
    stream_id: str | None = None
    sequence: int = Field(default=0, ge=0)
    last_sequence: int = Field(default=0, ge=0)
    freshness_s: float = Field(default=0.0, ge=0.0)
    ttl_s: float = Field(default=1.0, ge=0.0)
    timeout_s: float = Field(default=1.0, ge=0.0)
    frame_id: str | None = None
    profile_ref: str | None = None
    tool_fingerprint: str | None = None
    motion_epoch: int = Field(default=0, ge=0)

    @field_validator("stream_id")
    @classmethod
    def _stream(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_\-]*", value):
            raise ValueError("stream_id must be an identifier")
        return value


class PublicTrajectoryCheck(StrictModel):
    version: str = "v1"
    structure_ok: bool = True
    time_ok: bool = True
    limits_ok: bool = True
    collisions_free: bool = True
    start_ok: bool = True
    validated: bool = True
    revision: int = Field(default=0, ge=0)
    epoch: int = Field(default=0, ge=0)
    tool_fingerprint: str | None = None
    motion_epoch: int = Field(default=0, ge=0)
    freshness_s: float = Field(default=0.0, ge=0.0)
    ttl_s: float = Field(default=1.0, gt=0.0)


class PublicTrajectoryContext(StrictModel):
    version: str = "v1"
    checks: dict[str, PublicTrajectoryCheck] = Field(default_factory=dict)


class Sg2Context(StrictModel):
    """Public observed context for sg-2 (no geometry, markup or future events)."""

    observed: PublicObservedState = Field(default_factory=PublicObservedState)
    occupancy: PublicOccupancy = Field(default_factory=PublicOccupancy)
    freshness: dict[str, PublicContextFreshness] = Field(default_factory=dict)
    scene_change: PublicSceneChange = Field(default_factory=PublicSceneChange)
    permissions: PublicPermissions = Field(default_factory=PublicPermissions)
    servo: PublicServoContext | None = None
    trajectories: dict[str, PublicTrajectoryContext] = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, raw: Any) -> Sg2Context:
        if isinstance(raw, Sg2Context):
            return raw
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise TypeError("context must be a mapping")
        clean: dict[str, Any] = {}
        for key in (
            "observed", "occupancy", "freshness", "scene_change", "permissions",
            "servo", "trajectories",
        ):
            if key not in raw:
                continue
            value = raw[key]
            if isinstance(value, dict):
                if key == "observed":
                    allowed = set(PublicObservedState.model_fields)
                    clean[key] = {k: v for k, v in value.items() if k in allowed}
                elif key == "occupancy":
                    allowed = set(PublicOccupancy.model_fields)
                    clean[key] = {k: v for k, v in value.items() if k in allowed}
                elif key == "scene_change":
                    allowed = set(PublicSceneChange.model_fields)
                    clean[key] = {k: v for k, v in value.items() if k in allowed}
                elif key == "permissions":
                    allowed = set(PublicPermissions.model_fields)
                    clean[key] = {k: v for k, v in value.items() if k in allowed}
                elif key == "servo":
                    allowed = set(PublicServoContext.model_fields)
                    clean[key] = {k: v for k, v in value.items() if k in allowed}
                elif key == "freshness":
                    clean[key] = {
                        name: (
                            {
                                k: v
                                for k, v in entry.items()
                                if k in PublicContextFreshness.model_fields
                            }
                            if isinstance(entry, dict)
                            else entry
                        )
                        for name, entry in value.items()
                    }
                elif key == "trajectories":
                    cleaned_traj: dict[str, Any] = {}
                    for name, entry in value.items():
                        if not isinstance(entry, dict):
                            cleaned_traj[name] = entry
                            continue
                        item = {
                            k: v
                            for k, v in entry.items()
                            if k in PublicTrajectoryContext.model_fields
                        }
                        if isinstance(item.get("checks"), dict):
                            item["checks"] = {
                                cname: (
                                    {
                                        k: v
                                        for k, v in check.items()
                                        if k in PublicTrajectoryCheck.model_fields
                                    }
                                    if isinstance(check, dict)
                                    else check
                                )
                                for cname, check in item["checks"].items()
                            }
                        cleaned_traj[name] = item
                    clean[key] = cleaned_traj
            else:
                clean[key] = value
        return cls.model_validate(clean)


class Sg2PublicCase(StrictModel):
    version: Literal["sg-2"] = "sg-2"
    task: str
    catalog: str
    objects: list[SceneObject] = Field(min_length=1)
    robot: RobotState = Field(default_factory=RobotState)
    technology: Technology = Field(default_factory=Technology)
    execution_state: ExecutionState | None = None
    context: Sg2Context = Field(default_factory=Sg2Context)

    @field_validator("task")
    @classmethod
    def _task(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("task must not be blank")
        return value

    @field_validator("catalog")
    @classmethod
    def _catalog(cls, value: str) -> str:
        return _identifier(value, "catalog name")

    @model_validator(mode="after")
    def _unique_objects(self) -> Sg2PublicCase:
        ids = [obj.id for obj in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate object id")
        return self

    @classmethod
    def from_raw(cls, raw: Any) -> Sg2PublicCase:
        if isinstance(raw, Sg2PublicCase):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("case document must be a mapping")
        source = raw.get("public", raw)
        if not isinstance(source, dict):
            raise TypeError("case.public must be a mapping")
        clean: dict[str, Any] = {"version": "sg-2"}
        for key in ("task", "catalog"):
            if key in source:
                clean[key] = source[key]
        if "objects" in source:
            objects = []
            for obj in source["objects"]:
                if not isinstance(obj, dict):
                    objects.append(obj)
                    continue
                objects.append({k: obj[k] for k in ("id", "type", "color") if k in obj})
            clean["objects"] = objects
        if "robot" in source:
            robot = source["robot"]
            if isinstance(robot, dict):
                clean["robot"] = {k: robot[k] for k in ("tool", "holding") if k in robot}
            else:
                clean["robot"] = robot
        if "technology" in source:
            tech = source["technology"]
            if isinstance(tech, dict):
                clean["technology"] = {
                    k: tech[k]
                    for k in ("requires", "preferences", "parameters", "dependencies")
                    if k in tech
                }
            else:
                clean["technology"] = tech
        if "execution_state" in source and source["execution_state"] is not None:
            state = source["execution_state"]
            if isinstance(state, dict):
                clean["execution_state"] = {
                    k: state[k]
                    for k in (
                        "revision", "achieved", "remaining", "holding", "tool",
                        "interrupted", "facts", "pending_exit", "replans",
                    )
                    if k in state
                }
            else:
                clean["execution_state"] = state
        if "context" in source:
            clean["context"] = Sg2Context.from_raw(source["context"])
        return cls.model_validate(clean)

    def public_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude={"task"}, mode="json")


# ---------------------------------------------------------------------------
# sg-2 response contract
# ---------------------------------------------------------------------------


class Sg2Segment(StrictModel):
    motion: Literal["ptp", "lin", "circ"]
    goal_type: Literal["joints", "pose"]
    goal_ref: str
    blend: float | Literal["stop"]
    profile: str | None = None
    velocity_scale: float | None = None
    acceleration_scale: float | None = None
    planning_time: float | None = None
    frame_id: str | None = None
    center_ref: str | None = None
    intermediate_ref: str | None = None
    preserve_orientation: bool = False
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("goal_ref")
    @classmethod
    def _goal_ref(cls, value: str) -> str:
        return _check_identifier_field(value, "goal_ref")

    @field_validator("profile", "frame_id", "center_ref", "intermediate_ref")
    @classmethod
    def _optional_ident(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_identifier_field(value, "reference")

    @field_validator("blend", mode="before")
    @classmethod
    def _blend(cls, value: Any) -> Any:
        if value == "stop":
            return "stop"
        number = _finite_number(value, "blend")
        if number < 0:
            raise ValueError("blend must be non-negative or 'stop'")
        return number

    @field_validator("velocity_scale", "acceleration_scale", "planning_time", mode="before")
    @classmethod
    def _optional_number(cls, value: Any, info: Any) -> Any:
        if value is None:
            return None
        return _finite_number(value, info.field_name)

    @field_validator("params")
    @classmethod
    def _params(cls, values: dict[str, Any]) -> dict[str, Any]:
        return _check_sg2_params(values, "segment.params")

    @model_serializer(mode="wrap")
    def _serialize_motion_fields(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        if self.motion != "circ":
            data.pop("center_ref", None)
            data.pop("intermediate_ref", None)
        return data

    @model_validator(mode="after")
    def _shape(self) -> Sg2Segment:
        if self.motion != "circ" and (
            self.center_ref is not None
            or self.intermediate_ref is not None
            or "center_ref" in self.model_fields_set
            or "intermediate_ref" in self.model_fields_set
        ):
            raise ValueError("center_ref/intermediate_ref are only valid for circ segments")
        if self.motion == "circ" and self.goal_type != "pose":
            raise ValueError("circ segment requires pose goal_type")
        if self.motion == "lin" and self.goal_type != "pose":
            raise ValueError("lin segment requires pose goal_type")
        if self.params and self.planning_time is not None:
            raise ValueError("params and explicit planning_time cannot be combined ambiguously")
        return self


class Sg2MotionPlan(StrictModel):
    kind: Literal["plan"]
    goal_type: GoalTypeName
    goal_ref: str
    pipeline: str
    planner: str
    profile: str
    when: list[str] = Field(default_factory=list)
    velocity_scale: float | None = None
    acceleration_scale: float | None = None
    planning_time: float | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    # goal-specific fields (checked by the model validator below)
    frame_id: str | None = None
    group: str | None = None
    preserve_orientation: bool = False
    relative: str | None = None
    center_ref: str | None = None
    intermediate_ref: str | None = None
    segments: list[Sg2Segment] | None = None

    @field_validator("goal_ref", "pipeline", "planner", "profile")
    @classmethod
    def _idents(cls, value: str, info: Any) -> str:
        return _check_identifier_field(value, info.field_name)

    @field_validator("frame_id", "group", "relative", "center_ref", "intermediate_ref")
    @classmethod
    def _optional_idents(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _check_identifier_field(value, "reference")

    @field_validator("when")
    @classmethod
    def _when(cls, values: list[str]) -> list[str]:
        return _check_predicates(values, "when")

    @field_validator("velocity_scale", "acceleration_scale", "planning_time", mode="before")
    @classmethod
    def _optional_number(cls, value: Any, info: Any) -> Any:
        if value is None:
            return None
        return _finite_number(value, info.field_name)

    @field_validator("params")
    @classmethod
    def _params(cls, values: dict[str, Any]) -> dict[str, Any]:
        return _check_sg2_params(values, "motion.params")

    @field_validator("segments")
    @classmethod
    def _segments_nonempty(cls, values: list[Sg2Segment] | None) -> list[Sg2Segment] | None:
        if values is not None and not values:
            raise ValueError("segments must not be empty")
        return values

    @staticmethod
    def _allowed_fields(goal_type: str) -> set[str]:
        base = {
            "kind", "goal_type", "goal_ref", "pipeline", "planner", "profile", "when",
            "velocity_scale", "acceleration_scale", "planning_time", "params",
        }
        extra_allowed: dict[str, set[str]] = {
            "joints": {"group"},
            "named": set(),
            "pose": {"frame_id", "preserve_orientation"},
            "relative": {"frame_id", "relative", "preserve_orientation"},
            "cartesian": {"frame_id"},
            "circular": {"frame_id", "center_ref", "intermediate_ref", "preserve_orientation"},
            "sequence": {"segments"},
        }
        return base | extra_allowed[goal_type]

    @model_serializer(mode="wrap")
    def _serialize_allowed(self, handler: Any) -> dict[str, Any]:
        data = handler(self)
        allowed = self._allowed_fields(self.goal_type)
        return {key: value for key, value in data.items() if key in allowed}

    @model_validator(mode="after")
    def _allowed_by_goal(self) -> Sg2MotionPlan:
        allowed = self._allowed_fields(self.goal_type)
        # Defaults that were not explicitly set are fine; explicit fields on a
        # goal type that does not define them are rejected (even false/None
        # valued protocol fields count as unknown for that goal type).
        provided = set(self.model_fields_set)
        unknown = provided - allowed
        if unknown:
            raise ValueError(
                f"fields {sorted(unknown)} are not allowed for goal_type {self.goal_type!r}"
            )
        if self.goal_type == "sequence" and self.segments is None:
            raise ValueError("sequence goal requires non-empty segments")
        return self


class Sg2MotionParallel(StrictModel):
    kind: Literal["parallel"]
    goal_type: Literal["joints", "pose", "named"]
    goal_ref: str
    planners: list[str] = Field(min_length=1)
    profile: str
    when: list[str] = Field(default_factory=list)

    @field_validator("goal_ref", "profile")
    @classmethod
    def _idents(cls, value: str, info: Any) -> str:
        return _check_identifier_field(value, info.field_name)

    @field_validator("planners")
    @classmethod
    def _planners(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("parallel planners must be unique")
        for value in values:
            if not isinstance(value, str) or not _PAIR_RE.fullmatch(value):
                raise ValueError(
                    f"parallel planner must be a full pipeline/planner_id, got {value!r}"
                )
            _reject_unsafe_string(value, "planners")
        return values

    @field_validator("when")
    @classmethod
    def _when(cls, values: list[str]) -> list[str]:
        return _check_predicates(values, "when")


Sg2Motion = Annotated[Sg2MotionPlan | Sg2MotionParallel, Field(discriminator="kind")]


class Sg2Stage(StrictModel):
    action: str
    target: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    motion: list[Sg2Motion] | None = None
    on_failure: Literal["suspend", "replan", "operator"] = "replan"

    @field_validator("action")
    @classmethod
    def _action(cls, value: str) -> str:
        return _check_identifier_field(value, "action")

    @field_validator("target")
    @classmethod
    def _target(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError("target must be a non-empty string")
        if value.startswith("$"):
            if not re.fullmatch(r"\$[A-Za-z][A-Za-z0-9_]*", value):
                raise ValueError("variable references must be a whole argument")
            return value
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*@?[A-Za-z0-9_]*", value):
            raise ValueError("target must be an object id or a resource reference with @version")
        _reject_unsafe_string(value, "target")
        return value

    @field_validator("params")
    @classmethod
    def _params(cls, values: dict[str, Any]) -> dict[str, Any]:
        return _check_sg2_params(values, "stage.params")

    @model_validator(mode="after")
    def _motion_present(self) -> Sg2Stage:
        if "motion" not in self.model_fields_set:
            raise ValueError("stage requires explicit motion (use null for actions without motion)")
        for index, option in enumerate(self.motion or []):
            if isinstance(option, Sg2MotionPlan) and option.profile is None:
                raise ValueError(f"motion[{index}] requires profile")
        return self


class Sg2Procedure(StrictModel):
    parameters: list[str] = Field(default_factory=list)
    steps: list[Sg2Stage] | None = None
    call: str | None = None
    args: dict[str, Any] | None = None

    @field_validator("parameters")
    @classmethod
    def _parameters(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        for value in values:
            _identifier(value, "procedure parameter")
            if value in seen:
                raise ValueError(f"duplicate procedure parameter {value!r}")
            seen.add(value)
        return values

    @field_validator("call")
    @classmethod
    def _call(cls, value: str | None) -> str | None:
        if value is not None:
            _identifier(value, "procedure call")
        return value

    @field_validator("args")
    @classmethod
    def _args(cls, values: dict[str, Any] | None) -> dict[str, Any] | None:
        if values is None:
            return None
        return _check_sg2_params(values, "procedure.args")

    @model_validator(mode="after")
    def _shape(self) -> Sg2Procedure:
        if self.steps is not None and self.call is not None:
            raise ValueError("procedure must define either steps or call, not both")
        if self.steps is None and self.call is None:
            raise ValueError("procedure must define steps or call")
        if self.steps is not None:
            if not self.steps:
                raise ValueError("procedure steps must not be empty")
            if self.args is not None:
                raise ValueError("args are only valid with call")
        if self.call is not None and self.args is None:
            self.args = {}
        return self


class Sg2Task(StrictModel):
    id: str
    after: list[str] = Field(default_factory=list)
    priority: int
    when: list[str] = Field(default_factory=list)
    result: str
    steps: list[Sg2Stage] | None = None
    call: str | None = None
    args: dict[str, Any] | None = None

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _identifier(value, "task id")

    @field_validator("after")
    @classmethod
    def _after(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        for value in values:
            _identifier(value, "after task id")
            if value in seen:
                raise ValueError(f"duplicate after reference {value!r}")
            seen.add(value)
        return values

    @field_validator("when")
    @classmethod
    def _when(cls, values: list[str]) -> list[str]:
        return _check_predicates(values, "when")

    @field_validator("result")
    @classmethod
    def _result(cls, value: str) -> str:
        return _check_predicate_syntax(value, "result")

    @field_validator("call")
    @classmethod
    def _call(cls, value: str | None) -> str | None:
        if value is not None:
            _identifier(value, "task call")
        return value

    @field_validator("args")
    @classmethod
    def _args(cls, values: dict[str, Any] | None) -> dict[str, Any] | None:
        if values is None:
            return None
        return _check_sg2_params(values, "task.args")

    @model_validator(mode="after")
    def _shape(self) -> Sg2Task:
        if self.steps is not None and self.call is not None:
            raise ValueError("task must define either steps or call, not both")
        if self.steps is None and self.call is None:
            raise ValueError("task must define steps or call")
        if self.steps is not None:
            if not self.steps:
                raise ValueError("task steps must not be empty")
            if self.args is not None:
                raise ValueError("args are only valid with call")
        if self.call is not None and self.args is None:
            self.args = {}
        return self


class Sg2Ready(StrictModel):
    version: Literal["sg-2"]
    status: Literal["ready"]
    goals: list[str] = Field(min_length=1)
    procedures: dict[str, Sg2Procedure]
    tasks: list[Sg2Task]
    on_idle: IdlePolicy

    @field_validator("procedures")
    @classmethod
    def _procedures(cls, value: dict[str, Sg2Procedure]) -> dict[str, Sg2Procedure]:
        for name in value:
            _identifier(name, "procedure name")
        return value

    @field_validator("goals")
    @classmethod
    def _goals(cls, values: list[str]) -> list[str]:
        _check_predicates(values, "goals")
        canonical: set[str] = set()
        for value in values:
            c = parse_predicate(value).canonical()
            if c in canonical:
                raise ValueError(f"duplicate goal {c!r}")
            canonical.add(c)
        return values

    @model_validator(mode="after")
    def _tasks(self) -> Sg2Ready:
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise ValueError(f"duplicate task id {task.id!r}")
            seen.add(task.id)
        return self


class Sg2ClarificationRequired(StrictModel):
    version: Literal["sg-2"]
    status: Literal["clarification_required"]
    question: str = Field(min_length=1)
    missing: list[str] = Field(min_length=1)

    @field_validator("question")
    @classmethod
    def _question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("missing")
    @classmethod
    def _missing(cls, values: list[str]) -> list[str]:
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError("missing items must be non-empty strings")
        if len(set(values)) != len(values):
            raise ValueError("missing items must be unique")
        return values


class Sg2Blocked(StrictModel):
    version: Literal["sg-2"]
    status: Literal["blocked"]
    # A one-character reason is not a valid operational explanation; this
    # also keeps the historic sg-1 negative fixture rejecting bare sg-2 data.
    reason: str = Field(min_length=3)
    evidence: list[str] = Field(min_length=1)

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be blank")
        return value

    @field_validator("evidence")
    @classmethod
    def _evidence(cls, values: list[str]) -> list[str]:
        _check_predicates(values, "evidence")
        return values


Sg2Answer = Annotated[
    Sg2Ready | Sg2ClarificationRequired | Sg2Blocked,
    Field(discriminator="status"),
]
_SG2_ANSWER_ADAPTER: TypeAdapter[Sg2Answer] = TypeAdapter(Sg2Answer)

# Convenient aliases used in tests and stage-2/3 integration.
ReadySg2 = Sg2Ready
BlockedSg2 = Sg2Blocked
ClarificationRequiredSg2 = Sg2ClarificationRequired
AnswerSg2 = Sg2Answer
Sg2MotionOption = Sg2MotionPlan | Sg2MotionParallel


def validate_sg2_data(data: dict[str, Any]) -> Sg2Answer:
    try:
        return _SG2_ANSWER_ADAPTER.validate_python(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        err_type = str(first.get("type", "VALIDATION_ERROR"))
        code = (
            err_type
            if err_type in {"INVALID_PREDICATE", "INVALID_VARIABLE_REFERENCE"}
            else "VALIDATION_ERROR"
        )
        path = ["$", *list(first.get("loc", ()))]
        raise AnswerParseError(code, path, first.get("msg", str(exc))) from exc


def sg2_answer_schema() -> dict[str, Any]:
    return _SG2_ANSWER_ADAPTER.json_schema()
