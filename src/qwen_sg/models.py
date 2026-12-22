"""Strict sg-1 data contract.

All models forbid extra fields, reject duplicate keys (JSON parsing), NaN and
infinities, and never coerce scalar types.  Coordinates and any private world
data are removed when the public view is built.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from qwen_sg.predicates import PredicateError, parse_predicate

_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_VAR_RE = re.compile(r"^\$([A-Za-z][A-Za-z0-9_]*)$")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _identifier(value: str, what: str) -> str:
    if not isinstance(value, str) or not _IDENT_RE.fullmatch(value):
        raise ValueError(f"{what} must be an ASCII snake_case identifier, got {value!r}")
    return value


def _check_scalar(value: Any, path: str = "value") -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path}: non-finite number")
        return value
    if isinstance(value, str):
        if "$" in value and not _VAR_RE.fullmatch(value):
            raise PydanticCustomError(
                "INVALID_VARIABLE_REFERENCE",
                f"{path}: variable references must be a whole argument: {value!r}",
            )
        return value
    raise ValueError(f"{path}: parameters and arguments must be finite scalars")


def _check_predicate_syntax(text: str, path: str = "predicate") -> str:
    if not isinstance(text, str) or not text.strip():
        raise PydanticCustomError("INVALID_PREDICATE", f"{path}: empty predicate")
    try:
        parse_predicate(text)
    except PredicateError as exc:
        code = exc.code if exc.code in {"INVALID_PREDICATE", "INVALID_VARIABLE_REFERENCE"} else "INVALID_PREDICATE"
        raise PydanticCustomError(code, f"{path}: {exc.message}") from exc
    return text


def _check_predicates(values: list[str], path: str) -> list[str]:
    for i, value in enumerate(values):
        _check_predicate_syntax(value, f"{path}[{i}]")
    return values


class MotionOption(StrictModel):
    planner: str
    when: list[str] = Field(default_factory=list)

    @field_validator("planner")
    @classmethod
    def _planner(cls, value: str) -> str:
        return _identifier(value, "planner")

    @field_validator("when")
    @classmethod
    def _when(cls, values: list[str]) -> list[str]:
        return _check_predicates(values, "when")


class Stage(StrictModel):
    action: str
    target: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    motion: list[MotionOption] | None = None
    on_failure: Literal["suspend", "replan", "operator"] = "replan"

    @field_validator("action")
    @classmethod
    def _action(cls, value: str) -> str:
        return _identifier(value, "action")

    @field_validator("target")
    @classmethod
    def _target(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value:
            raise ValueError("target must be a non-empty string")
        if "$" in value and not _VAR_RE.fullmatch(value):
            raise PydanticCustomError(
                "INVALID_VARIABLE_REFERENCE",
                f"target: variable references must be a whole argument: {value!r}",
            )
        return value

    @field_validator("params")
    @classmethod
    def _params(cls, values: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in values.items():
            _identifier(key, "parameter name")
            out[key] = _check_scalar(value, f"params.{key}")
        return out


class Procedure(StrictModel):
    parameters: list[str] = Field(default_factory=list)
    steps: list[Stage] | None = None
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
        out: dict[str, Any] = {}
        for key, value in values.items():
            _identifier(key, "procedure call argument")
            out[key] = _check_scalar(value, f"args.{key}")
        return out

    @model_validator(mode="after")
    def _shape(self) -> Procedure:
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


class Task(StrictModel):
    id: str
    after: list[str] = Field(default_factory=list)
    priority: int
    when: list[str] = Field(default_factory=list)
    result: str
    steps: list[Stage] | None = None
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
        out: dict[str, Any] = {}
        for key, value in values.items():
            _identifier(key, "task call argument")
            out[key] = _check_scalar(value, f"args.{key}")
        return out

    @model_validator(mode="after")
    def _shape(self) -> Task:
        if self.steps is not None and self.call is not None:
            raise ValueError("task must define either steps or call, not both")
        if self.steps is None and self.call is None:
            raise ValueError("task must define steps or call")
        if self.steps is not None:
            if not self.steps:
                raise ValueError("task steps must not be empty")
            if self.args is not None:
                raise ValueError("errors: args are only valid with call")
        if self.call is not None and self.args is None:
            self.args = {}
        return self


class IdlePolicy(StrictModel):
    wait_ticks: int = Field(ge=1)
    then: Literal["replan", "operator"]


class Ready(StrictModel):
    version: Literal["sg-1"]
    status: Literal["ready"]
    goals: list[str] = Field(min_length=1)
    procedures: dict[str, Procedure]
    tasks: list[Task]
    on_idle: IdlePolicy

    @field_validator("procedures")
    @classmethod
    def _procedures(cls, value: dict[str, Procedure]) -> dict[str, Procedure]:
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
    def _tasks(self) -> Ready:
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise ValueError(f"duplicate task id {task.id!r}")
            seen.add(task.id)
        return self


class ClarificationRequired(StrictModel):
    version: Literal["sg-1"]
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


class Blocked(StrictModel):
    version: Literal["sg-1"]
    status: Literal["blocked"]
    reason: str = Field(min_length=1)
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


Answer = Annotated[
    Ready | ClarificationRequired | Blocked,
    Field(discriminator="status"),
]
_ANSWER_ADAPTER: TypeAdapter[Answer] = TypeAdapter(Answer)


class AnswerParseError(ValueError):
    def __init__(self, code: str, path: list[str | int], message: str) -> None:
        super().__init__(f"{code} at {path}: {message}")
        self.code = code
        self.path = path
        self.message = message


class _DuplicateKey(Exception):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


class _NonFinite(Exception):
    def __init__(self, token: str) -> None:
        super().__init__(token)
        self.token = token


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


def parse_answer(raw: str) -> Answer:
    if not isinstance(raw, str):
        raise AnswerParseError("INVALID_JSON", ["$"], "raw answer must be a JSON string")
    try:
        data = json.loads(
            raw,
            object_pairs_hook=_pairs_hook,
            parse_constant=_parse_constant,
            parse_float=_parse_float,
        )
    except _DuplicateKey as exc:
        raise AnswerParseError(
            "DUPLICATE_KEY", ["$", exc.key], f"duplicate JSON key {exc.key!r}"
        ) from exc
    except _NonFinite as exc:
        raise AnswerParseError(
            "NON_FINITE", ["$"], f"non-finite JSON number {exc.token!r}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise AnswerParseError("INVALID_JSON", ["$"], str(exc)) from exc
    if not isinstance(data, dict):
        raise AnswerParseError("INVALID_JSON", ["$"], "answer must be one JSON object")
    version = data.get("version")
    if version == "sg-2":
        from qwen_sg.sg2_models import validate_sg2_data

        return validate_sg2_data(data)
    if version == "v1":
        from qwen_sg.v1_models import validate_v1_data

        return validate_v1_data(data)
    if version != "sg-1":
        raise AnswerParseError(
            "VALIDATION_ERROR", ["$", "version"], f"unsupported answer version {version!r}"
        )
    try:
        return _ANSWER_ADAPTER.validate_python(data)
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


class RobotState(StrictModel):
    tool: str | None = None
    holding: str | None = None

    @field_validator("tool")
    @classmethod
    def _tool(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _identifier(value, "robot tool")

    @field_validator("holding")
    @classmethod
    def _holding(cls, value: str | None) -> str | None:
        if value is None or value == "unknown":
            return value
        return _identifier(value, "robot holding")


class Dependency(StrictModel):
    before: str
    after: str

    @field_validator("before", "after")
    @classmethod
    def _predicate(cls, value: str) -> str:
        return _check_predicate_syntax(value, "dependency")


class Technology(StrictModel):
    requires: list[str] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dependencies: list[Dependency] = Field(default_factory=list)

    @field_validator("requires", "preferences")
    @classmethod
    def _predicates(cls, values: list[str]) -> list[str]:
        return _check_predicates(values, "technology")

    @field_validator("parameters")
    @classmethod
    def _parameters(cls, values: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for action, params in values.items():
            _identifier(action, "technology action")
            checked: dict[str, Any] = {}
            for key, value in params.items():
                _identifier(key, "technology parameter")
                if isinstance(value, str) and "$" in value:
                    raise ValueError("technology parameters cannot contain variables")
                checked[key] = _check_scalar(value, f"technology.parameters.{action}.{key}")
            out[action] = checked
        return out


class SceneObject(StrictModel):
    id: str
    type: str
    color: str | None = None

    @field_validator("id", "type")
    @classmethod
    def _ident(cls, value: str) -> str:
        return _identifier(value, "object field")

    @field_validator("color")
    @classmethod
    def _color(cls, value: str | None) -> str | None:
        if value is not None and not value:
            raise ValueError("color must not be empty")
        return value


class Interrupted(StrictModel):
    task_id: str
    stage_index: int = Field(ge=0)
    reason: str

    @field_validator("task_id")
    @classmethod
    def _task_id(cls, value: str) -> str:
        return _identifier(value, "interrupted task")

    @field_validator("reason")
    @classmethod
    def _reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("interrupted reason must not be blank")
        return value


FactValue = bool | Literal["unknown"]


class ExecutionState(StrictModel):
    revision: int = Field(default=0, ge=0)
    achieved: list[str] = Field(default_factory=list)
    remaining: list[str] = Field(default_factory=list)
    holding: str | None = None
    tool: str | None = None
    interrupted: Interrupted | None = None
    facts: dict[str, FactValue] = Field(default_factory=dict)
    pending_exit: list[str] = Field(default_factory=list)
    replans: int = Field(default=0, ge=0)

    @field_validator("achieved", "remaining")
    @classmethod
    def _goal_lists(cls, values: list[str]) -> list[str]:
        _check_predicates(values, "state goals")
        return values

    @field_validator("holding")
    @classmethod
    def _holding(cls, value: str | None) -> str | None:
        if value is None or value == "unknown":
            return value
        return _identifier(value, "holding")

    @field_validator("tool")
    @classmethod
    def _tool(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _identifier(value, "tool")

    @field_validator("facts")
    @classmethod
    def _facts(cls, values: dict[str, FactValue]) -> dict[str, FactValue]:
        out: dict[str, FactValue] = {}
        for key, value in values.items():
            call = parse_predicate(key)
            out[call.canonical()] = value
        return out

    @field_validator("pending_exit")
    @classmethod
    def _pending_exit(cls, values: list[str]) -> list[str]:
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("pending_exit entries must be non-empty strings")
        return values


class PublicCase(StrictModel):
    task: str
    catalog: str
    objects: list[SceneObject] = Field(min_length=1)
    robot: RobotState = Field(default_factory=RobotState)
    technology: Technology = Field(default_factory=Technology)
    execution_state: ExecutionState | None = None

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
    def _unique_objects(self) -> PublicCase:
        ids = [obj.id for obj in self.objects]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate object id")
        return self

    @classmethod
    def from_raw(cls, raw: Any) -> PublicCase:
        """Build a public case from an example-style document.

        Only public semantic fields are copied; coordinates, robot joints,
        future events, private expectations and other closed-world fields are
        intentionally not part of the public representation.
        """
        if isinstance(raw, PublicCase):
            return raw
        if not isinstance(raw, dict):
            raise TypeError("case document must be a mapping")
        source = raw.get("public", raw)
        if not isinstance(source, dict):
            raise TypeError("case.public must be a mapping")
        clean: dict[str, Any] = {}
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
                        "revision",
                        "achieved",
                        "remaining",
                        "holding",
                        "tool",
                        "interrupted",
                        "facts",
                        "pending_exit",
                        "replans",
                    )
                    if k in state
                }
            else:
                clean["execution_state"] = state
        return cls.model_validate(clean)

    def public_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude={"task"}, mode="json")


def public_case_from_raw(raw: Any) -> Any:
    if isinstance(raw, dict):
        source = raw.get("public", raw)
        if isinstance(source, dict) and source.get("version") == "v1":
            from qwen_sg.v1_models import parse_v1_public

            return parse_v1_public(source)
        if isinstance(source, dict) and (
            source.get("mode") in {"initial", "replan"} and "catalog" in source
        ):
            from qwen_sg.v1_models import parse_v1_public

            return parse_v1_public(source)
        if isinstance(source, dict) and (
            source.get("version") == "sg-2" or "context" in source
        ):
            from qwen_sg.sg2_models import Sg2PublicCase

            return Sg2PublicCase.from_raw(raw)
    return PublicCase.from_raw(raw)


def load_public_case(path: Path) -> Any:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return public_case_from_raw(raw)


class Message(StrictModel):
    role: Literal["system", "user"]
    content: str


CaseStatus = Literal["ready", "blocked", "clarification_required"]
SplitName = Literal["train", "validation", "test"]


class Case(StrictModel):
    """One stored/generated dataset case used by split, export and evaluation."""

    case_id: str
    group_id: str
    family: str
    status: CaseStatus
    public: PublicCase
    answer_json: str | None = None
    program_json: str | None = None
    rationale: str | None = None
    patterns: list[str] = Field(default_factory=list)
    test_only: bool = False
    operation: str | None = None
    secondary_family: str | None = None
    traces: list[dict[str, Any]] = Field(default_factory=list)
    assembly_checks: list[dict[str, Any]] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None
    decision: Literal["accepted", "rejected"] = "accepted"

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "case_id" not in data and "id" in data:
            data["case_id"] = data["id"]
        if "status" not in data and "answer_status" in data:
            data["status"] = data["answer_status"]
        if "public" not in data and "public_case" in data:
            data["public"] = data["public_case"]
        return data

    @property
    def task(self) -> str:
        return self.public.task

    @property
    def answer(self) -> Answer | None:
        if not self.answer_json:
            return None
        return parse_answer(self.answer_json)

    @classmethod
    def from_scenario(cls, scenario: Any) -> Case:
        from_scenario = scenario.public_case()
        answer_json = json.dumps(
            scenario.answer,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        traces: list[dict[str, Any]] = []
        for trace in scenario.traces:
            expected = trace.expected.model_dump(mode="json")
            traces.append(
                {
                    "trace_id": trace.id,
                    "passed": True,
                    "terminal": trace.expected.terminal,
                    "expected": expected,
                    "events": [event.model_dump(mode="json") for event in trace.events],
                    "payload": {
                        "verdict": {
                            "passed": True,
                            "expected_terminal": expected.get("terminal"),
                            "expected_order": expected.get("order", []),
                        },
                        "trace": {
                            "terminal": expected.get("terminal"),
                            "order": expected.get("order", []),
                            "first_planner": expected.get("first_planner"),
                            "pauses": expected.get("pauses") or 0,
                            "commands": [],
                            "records": [],
                        },
                    },
                }
            )
        meta = {
            "family": scenario.family,
            "status": scenario.status,
            "patterns": list(scenario.patterns),
            "test_only": scenario.test_only,
            "operation": scenario.operation,
            "secondary_family": scenario.secondary_family,
            "required": list(scenario.required),
            "required_dependencies": [
                dep.model_dump(mode="json") for dep in scenario.required_dependencies
            ],
            "world_facts": dict(scenario.world_facts),
            "traces": [
                {
                    "id": trace.id,
                    "events": [event.model_dump(mode="json") for event in trace.events],
                    "expected": trace.expected.model_dump(mode="json"),
                }
                for trace in scenario.traces
            ],
        }
        return cls(
            case_id=scenario.id,
            group_id=scenario.group_id,
            family=scenario.family,
            status=scenario.status,
            public=from_scenario,
            answer_json=answer_json,
            program_json=answer_json,
            rationale=None,
            patterns=list(scenario.patterns),
            test_only=bool(scenario.test_only),
            operation=scenario.operation,
            secondary_family=scenario.secondary_family,
            traces=traces,
            assembly_checks=[],
            meta=meta,
        )

    @classmethod
    def from_store_row(
        cls,
        row: dict[str, Any],
        *,
        traces: list[dict[str, Any]] | None = None,
        checks: list[dict[str, Any]] | None = None,
    ) -> Case:
        if not row.get("public_json"):
            raise ValueError(f"case {row.get('case_id')!r} has no public_json")
        public = PublicCase.model_validate_json(row["public_json"])
        patterns: list[str] = []
        if row.get("patterns_json"):
            try:
                loaded = json.loads(row["patterns_json"])
                if isinstance(loaded, list):
                    patterns = [str(item) for item in loaded]
            except (TypeError, ValueError, json.JSONDecodeError):
                patterns = []
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                loaded_meta = json.loads(row["meta_json"])
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta
            except (TypeError, ValueError, json.JSONDecodeError):
                meta = {}
        answer_status = row.get("answer_status") or meta.get("status")
        if answer_status not in {"ready", "blocked", "clarification_required"}:
            raise ValueError(
                f"case {row.get('case_id')!r} has no valid answer status"
            )
        return cls(
            case_id=row["case_id"],
            group_id=row["group_id"],
            family=row["family"],
            status=answer_status,
            public=public,
            answer_json=row.get("answer_json"),
            program_json=row.get("program_json"),
            rationale=row.get("rationale"),
            patterns=patterns,
            test_only=bool(row.get("test_only") or meta.get("test_only")),
            operation=row.get("operation") or meta.get("operation"),
            secondary_family=row.get("secondary_family")
            or meta.get("secondary_family"),
            traces=list(traces or []),
            assembly_checks=list(checks or []),
            meta=meta,
            reason=row.get("reason"),
            decision="accepted" if row.get("status") == "accepted" else "rejected",
        )
