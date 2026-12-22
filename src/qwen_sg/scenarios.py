"""Deterministic scenario library and offline teacher fixtures.

Scenarios describe a closed world (hidden requirements, world facts and
traces).  Only the public case and rendered catalog ever reach the planner.
The offline fixtures reconstruct meaning and build programs purely from the
public task/context, so they also reject lost goals rather than looking up a
stored answer.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator

from qwen_sg.assembly import (
    ALL_FAMILIES,
    ALL_PATTERNS,
    ExecutionPattern,
    Family,
    load_default_assembly_catalog,
)
from qwen_sg.catalog import Catalog, load_default_catalog
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import (
    Answer,
    Blocked,
    ClarificationRequired,
    Dependency,
    ExecutionState,
    PublicCase,
    Ready,
    RobotState,
    SceneObject,
    StrictModel,
    Technology,
)
from qwen_sg.oracle import Expected
from qwen_sg.world import Event

TraceTerminal = Literal["completed", "replan_required", "operator_required"]


class TraceSpec(StrictModel):
    id: str
    events: list[Event] = Field(default_factory=list)
    expected: Expected


class Scenario(StrictModel):
    id: str
    group_id: str
    family: Family
    patterns: list[ExecutionPattern] = Field(default_factory=list)
    status: Literal["ready", "blocked", "clarification_required"]
    task_text: str = Field(min_length=1)
    objects: list[SceneObject] = Field(min_length=1)
    robot: RobotState = Field(default_factory=RobotState)
    technology: Technology = Field(default_factory=Technology)
    catalog_name: str = "assembly_v1"
    answer: dict[str, Any]
    required: list[str] = Field(default_factory=list)
    required_dependencies: list[Dependency] = Field(default_factory=list)
    world_facts: dict[str, Any] = Field(default_factory=dict)
    traces: list[TraceSpec] = Field(default_factory=list)
    test_only: bool = False
    operation: str | None = None
    secondary_family: Family | None = None
    execution_state: ExecutionState | None = None

    @field_validator("id", "group_id")
    @classmethod
    def _ident(cls, value: str) -> str:
        if not value or not value.replace("_", "").replace("-", "").isalnum():
            raise ValueError("scenario identifiers must be simple ASCII tokens")
        return value

    def public_case(self, task: str | None = None) -> PublicCase:
        return PublicCase(
            task=task if task is not None else self.task_text,
            catalog=self.catalog_name,
            objects=self.objects,
            robot=self.robot,
            technology=self.technology,
            execution_state=self.execution_state,
        )

    def author_brief(self) -> dict[str, Any]:
        return {
            "scenario": {
                "family": self.family,
                "patterns": list(self.patterns),
                "objects": [obj.model_dump(mode="json") for obj in self.objects],
                "robot": self.robot.model_dump(mode="json"),
                "technology": self.technology.model_dump(mode="json", exclude_none=True),
                "required_results": list(self.required),
                "draft_task": self.task_text,
            }
        }


# ------------------------------------------------------------------ catalogs
@lru_cache(maxsize=4)
def _catalog_dict(name: str) -> dict[str, Any]:
    if name == "handover_v1":
        catalog = load_default_catalog("handover_v1")
    else:
        catalog = load_default_assembly_catalog().sg1_catalog()
    return catalog.model_dump(mode="json")


def catalog_for_name(name: str) -> Catalog:
    if name == "handover_v1":
        return load_default_catalog("handover_v1")
    if name == "assembly_v1":
        return load_default_assembly_catalog().sg1_catalog()
    raise ValueError(f"unknown scenario catalog {name!r}")


# ------------------------------------------------------------------ analysis
_COLOR_STEMS = {
    "red": "красн",
    "blue": "син",
    "green": "зелен",
    "yellow": "желт",
    "white": "бел",
    "black": "черн",
    "orange": "оранж",
    "purple": "фиолет",
}

_SERVICE_TYPES = {"human", "handover_zone"}
_SEAT_TYPES = {"seat", "slot", "placement_zone"}
_HANDOVER_VERBS = ("подай", "передай", "дай ", "дай.", "отдай")
_PLACEMENT_VERBS = ("полож", "установ", "размест", "уклад")
_TOOL_CHANGE_VERBS = ("смени инструмент", "верни маркер", "установи маркер")
_FORBIDDEN_OPS = (
    (("запрессу", "запрессов"), "press_fit"),
    (("вклей", "приклей"), "bonding"),
    (("затян", "закрут"), "screwing"),
    (("привар", "свар"), "welding"),
    (("спая", "пая"), "soldering"),
)


def _norm(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _as_dict(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _object_stems(obj: dict[str, Any]) -> list[str]:
    stems: list[str] = []
    color = obj.get("color")
    if isinstance(color, str) and color.strip():
        normalized = _norm(color.strip())
        stems.append(normalized)
        mapped = _COLOR_STEMS.get(normalized)
        if mapped and mapped not in stems:
            stems.append(mapped)
    return stems


def _mentioned_objects(task: str, context: dict[str, Any]) -> tuple[list[str], bool]:
    normalized = _norm(task)
    objects = context.get("objects") or []
    mentions: list[tuple[int, int, str]] = []
    stem_matches: dict[str, list[str]] = {}
    for index, obj in enumerate(objects):
        if not isinstance(obj, dict):
            continue
        obj_id = obj.get("id")
        obj_type = obj.get("type")
        if not isinstance(obj_id, str):
            continue
        if obj_type in _SERVICE_TYPES:
            continue
        best: int | None = None
        for stem in _object_stems(obj):
            pos = normalized.find(stem)
            if pos >= 0:
                stem_matches.setdefault(stem, []).append(obj_id)
                best = pos if best is None else min(best, pos)
        if best is not None:
            mentions.append((best, index, obj_id))
    mentions.sort()
    seen: list[str] = []
    for _, _, obj_id in mentions:
        if obj_id not in seen:
            seen.append(obj_id)
    ambiguous = False
    for ids in stem_matches.values():
        if len(ids) > 1 and set(ids) == set(seen):
            ambiguous = True
    return seen, ambiguous


def analyze_task(
    task: str,
    context: dict[str, Any],
    catalog: dict[str, Any] | Catalog | None = None,
) -> dict[str, Any]:
    """Deterministic semantic reconstruction from public task/context only."""
    normalized = _norm(task)
    objects = {
        obj["id"]: obj
        for obj in (context.get("objects") or [])
        if isinstance(obj, dict) and isinstance(obj.get("id"), str)
    }
    mentioned, ambiguous = _mentioned_objects(task, context)

    result: dict[str, Any] = {
        "status": "ready",
        "family": None,
        "secondary": [],
        "operation": None,
        "goals": [],
        "dependencies": [],
        "preferences": [],
        "missing": [],
        "evidence": [],
        "reason": None,
        "question": None,
        "items": [],
        "target": None,
        "part": None,
        "seat": None,
        "tool": None,
    }

    for stems, operation in _FORBIDDEN_OPS:
        if any(stem in normalized for stem in stems):
            evidence = f"operation_unavailable({operation})"
            result.update(
                status="blocked",
                reason=f"Операция {operation} отсутствует в каталоге разрешённых действий.",
                evidence=[evidence],
            )
            return result

    if "возьми" in normalized and not any(
        verb in normalized for verb in ("подай", "передай", "отдай", "нанеси", "считай", "поставь")
    ):
        result.update(
            status="clarification_required",
            reason="intent_ambiguous",
            missing=["intent_of_tool_use"],
            question="Уточните, что нужно сделать с инструментом: подать или применить.",
        )
        return result

    if ambiguous:
        result.update(
            status="clarification_required",
            reason="identity_of_target",
            missing=["identity_of_target"],
            question="Уточните, какой именно предмет имеется в виду.",
        )
        return result

    tool_like_ids = {
        obj_id
        for obj_id, obj in objects.items()
        if obj.get("type") in {"tool", "dispenser", "scanner", "marker"}
    }
    mentioned_parts = [
        obj_id
        for obj_id in mentioned
        if obj_id not in tool_like_ids
        and objects.get(obj_id, {}).get("type") not in _SEAT_TYPES
        and objects.get(obj_id, {}).get("type") not in _SERVICE_TYPES
    ]
    mentioned_seats = [
        obj_id for obj_id in mentioned if objects.get(obj_id, {}).get("type") in _SEAT_TYPES
    ]

    wants_placement = any(verb in normalized for verb in _PLACEMENT_VERBS)
    wants_dispense = "нанеси" in normalized
    wants_scan = "считай" in normalized
    wants_mark = any(stem in normalized for stem in ("метк", "отметь", "отметить"))
    wants_handover = any(verb in normalized for verb in _HANDOVER_VERBS)

    if wants_dispense and "контур" not in normalized and "режим" not in normalized:
        result.update(
            status="clarification_required",
            reason="missing_required_profile",
            missing=["approved_path"],
            question="Укажите разрешённый контур применения состава.",
        )
        return result

    if (wants_placement and mentioned_seats and mentioned_parts) or (
        wants_mark and wants_placement and mentioned_seats and mentioned_parts
    ):
        part = mentioned_parts[0]
        seat = mentioned_seats[0]
        goals: list[str] = []
        deps: list[dict[str, str]] = []
        secondary: list[Family] = []
        operation: str | None = None
        if wants_mark:
            operation = "mark_point"
            mark_goal = f"mark_confirmed({part})"
            goals.append(mark_goal)
            secondary.append("tool_use")
        place_goal = f"placed({part},{seat})"
        goals.append(place_goal)
        if wants_mark and goals.index(f"mark_confirmed({part})") < goals.index(place_goal):
            deps.append({"before": f"mark_confirmed({part})", "after": place_goal})
        # Combined task's primary class is the last mandatory result.
        result.update(
            status="ready",
            family="simple_placement",
            secondary=secondary,
            operation=operation,
            goals=goals,
            dependencies=deps,
            part=part,
            seat=seat,
            target=part,
        )
        return result

    if wants_dispense or wants_scan or wants_mark:
        targets = [
            obj_id
            for obj_id in mentioned_parts
            if objects.get(obj_id, {}).get("type") in {"panel", "label", "plate", "part"}
        ]
        if not targets and mentioned_parts:
            targets = mentioned_parts
        if not targets:
            result.update(
                status="clarification_required",
                reason="target_missing",
                missing=["target_of_operation"],
                question="Уточните объект, к которому нужно применить инструмент.",
            )
            return result
        target = targets[0]
        if wants_dispense:
            operation = "dispense_path"
            goal = f"application_confirmed({target})"
            tool = "dispenser"
        elif wants_scan:
            operation = "scan_label"
            goal = f"code_read({target})"
            tool = "scanner"
        else:
            operation = "mark_point"
            goal = f"mark_confirmed({target})"
            tool = "marker"
        result.update(
            status="ready",
            family="tool_use",
            secondary=[],
            operation=operation,
            goals=[goal],
            target=target,
            tool=tool,
        )
        return result

    if wants_handover:
        items = [
            obj_id
            for obj_id in mentioned
            if objects.get(obj_id, {}).get("type") not in _SEAT_TYPES
            and objects.get(obj_id, {}).get("type") not in _SERVICE_TYPES
        ]
        if not items:
            # Fallback: single offered object in the scene.
            items = [
                obj_id
                for obj_id, obj in objects.items()
                if obj.get("type") not in _SERVICE_TYPES and obj.get("type") not in _SEAT_TYPES
            ]
        goals = [f"delivered({item})" for item in items]
        soft_order = any(
            stem in normalized
            for stem in ("желательно", "предпочтительно", "лучше", "по возможности")
        )
        deps: list[dict[str, str]] = []
        if (
            not soft_order
            and ("сначала" in normalized or "затем" in normalized)
            and len(goals) > 1
        ):
            for before, after in itertools.pairwise(goals):
                deps.append({"before": before, "after": after})
        preferences: list[str] = []
        if goals and (soft_order or any(stem in normalized for stem in ("начни с",))):
            preferences.append(goals[0])
        result.update(
            status="ready",
            family="handover",
            secondary=[],
            operation=None,
            goals=goals,
            dependencies=deps,
            preferences=preferences,
            items=items,
        )
        return result

    result.update(
        status="clarification_required",
        reason="intent_ambiguous",
        missing=["family_of_assistance"],
        question="Уточните, какую помощь нужно оказать оператору.",
    )
    return result


def reconstruct_task_check(
    task: str,
    context: dict[str, Any],
    catalog: dict[str, Any] | Catalog | None = None,
) -> dict[str, Any]:
    analysis = analyze_task(task, context, catalog)
    if analysis["status"] == "ready":
        return {
            "status": "ready",
            "goals": analysis["goals"],
            "dependencies": analysis["dependencies"],
            "preferences": analysis["preferences"],
            "missing": [],
            "evidence": [],
            "question": None,
            "reason": None,
        }
    if analysis["status"] == "blocked":
        return {
            "status": "blocked",
            "goals": [],
            "dependencies": [],
            "preferences": [],
            "missing": [],
            "evidence": analysis["evidence"],
            "question": None,
            "reason": analysis["reason"],
        }
    return {
        "status": "clarification_required",
        "goals": [],
        "dependencies": [],
        "preferences": [],
        "missing": analysis["missing"],
        "evidence": [],
        "question": analysis["question"],
        "reason": analysis["reason"],
    }


# ------------------------------------------------------------------- planner
def _handover_steps() -> list[dict[str, Any]]:
    return [
        {
            "action": "move_above",
            "target": "$object",
            "motion": [
                {"planner": "ptp", "when": ["ptp_allowed($object)"]},
                {"planner": "rrt_connect", "when": ["detour_allowed($object)"]},
            ],
            "on_failure": "suspend",
        },
        {
            "action": "descend",
            "target": "$object",
            "motion": [{"planner": "lin", "when": ["linear_clear($object)"]}],
        },
        {"action": "close_gripper", "target": "$object"},
        {
            "action": "ascend",
            "motion": [{"planner": "lin", "when": ["lift_clear()"]}],
        },
        {
            "action": "move_to",
            "target": "station",
            "motion": [{"planner": "ptp", "when": ["ptp_allowed(station)"]}],
        },
        {
            "action": "wait_for_receiver",
            "target": "operator",
            "params": {"timeout_ticks": 10},
            "on_failure": "operator",
        },
        {"action": "open_gripper", "target": "$object", "on_failure": "operator"},
        {"action": "confirm_handover", "target": "$object", "on_failure": "operator"},
        {
            "action": "retreat",
            "motion": [{"planner": "lin", "when": ["retreat_clear()"]}],
        },
    ]


def _station_and_operator(context: dict[str, Any]) -> tuple[str | None, str | None]:
    station = next(
        (obj["id"] for obj in context.get("objects", []) if obj.get("type") == "handover_zone"),
        None,
    )
    operator = next(
        (obj["id"] for obj in context.get("objects", []) if obj.get("type") == "human"),
        None,
    )
    return station, operator


def _retreat_step() -> dict[str, Any]:
    return {
        "action": "retreat",
        "motion": [{"planner": "lin", "when": ["retreat_clear()"]}],
    }


def _tool_use_steps(
    operation: str,
    target: str,
    robot_tool: str | None,
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    objects = {obj["id"]: obj for obj in context.get("objects", [])}
    if robot_tool and robot_tool != {
        "dispense_path": "dispenser",
        "scan_label": "scanner",
        "mark_point": "marker",
    }[operation]:
        if robot_tool in objects:
            steps.append(
                {
                    "action": "dismount_tool",
                    "target": robot_tool,
                    "on_failure": "operator",
                }
            )
        wanted_tool = {
            "dispense_path": "dispenser",
            "scan_label": "scanner",
            "mark_point": "marker",
        }[operation]
        if wanted_tool in objects:
            steps.append(
                {
                    "action": "mount_tool",
                    "target": wanted_tool,
                    "on_failure": "operator",
                }
            )
    steps.append(
        {
            "action": "move_above",
            "target": target,
            "motion": [{"planner": "ptp", "when": [f"ptp_allowed({target})"]}],
        }
    )
    if operation == "dispense_path":
        steps.append(
            {
                "action": "dispense_path",
                "target": target,
                "motion": [
                    {
                        "planner": "lin",
                        "when": [
                            f"approved_path({target})",
                            f"approved_mode({target})",
                        ],
                    }
                ],
                "on_failure": "operator",
            }
        )
    elif operation == "scan_label":
        steps.append(
            {"action": "scan_label", "target": target, "on_failure": "operator"}
        )
    else:
        steps.append(
            {"action": "mark_point", "target": target, "on_failure": "operator"}
        )
    steps.append(_retreat_step())
    return steps


def _placement_steps(part: str, seat: str) -> list[dict[str, Any]]:
    return [
        {
            "action": "move_above",
            "target": part,
            "motion": [
                {"planner": "ptp", "when": [f"ptp_allowed({part})"]},
                {"planner": "rrt_connect", "when": [f"detour_allowed({part})"]},
            ],
        },
        {
            "action": "descend",
            "target": part,
            "motion": [{"planner": "lin", "when": [f"linear_clear({part})"]}],
        },
        {"action": "close_gripper", "target": part},
        {"action": "ascend", "motion": [{"planner": "lin", "when": ["lift_clear()"]}]},
        {
            "action": "move_to",
            "target": seat,
            "motion": [{"planner": "ptp", "when": [f"ptp_allowed({seat})"]}],
        },
        {"action": "place_on_seat", "target": part, "params": {"seat": seat}},
        {"action": "confirm_placement", "target": part, "params": {"seat": seat}},
        _retreat_step(),
    ]


def plan_answer(
    context: dict[str, Any],
    task: str,
    catalog: dict[str, Any] | Catalog | None = None,
) -> Answer:
    """Deterministic offline planner from public context/task/catalog only."""
    analysis = analyze_task(task, context, catalog)
    if analysis["status"] == "blocked":
        return Blocked.model_validate(
            {
                "version": "sg-1",
                "status": "blocked",
                "reason": analysis["reason"],
                "evidence": analysis["evidence"],
            }
        )
    if analysis["status"] == "clarification_required":
        return ClarificationRequired.model_validate(
            {
                "version": "sg-1",
                "status": "clarification_required",
                "question": analysis["question"],
                "missing": analysis["missing"],
            }
        )
    around_idle = {"wait_ticks": 10, "then": "replan"}
    if analysis["family"] == "handover":
        station, operator = _station_and_operator(context)
        station = station or "station"
        operator = operator or "operator"
        items: list[str] = analysis["items"]
        result_to_task: dict[str, str] = {}
        tasks = []
        for index, item in enumerate(items):
            task_result = f"delivered({item})"
            task_id = f"give_{item}"
            result_to_task[task_result] = task_id
            tasks.append(
                {
                    "id": task_id,
                    "after": [],
                    "priority": index + 1,
                    "when": [f"available({item})", "gripper_empty()"],
                    "call": "handover",
                    "args": {"object": item},
                    "result": task_result,
                }
            )
        for task_obj in tasks:
            deps_for_task = [
                result_to_task[dep["before"]]
                for dep in analysis["dependencies"]
                if dep["after"] == task_obj["result"] and dep["before"] in result_to_task
            ]
            task_obj["after"] = deps_for_task
        # The handover procedure uses task-bound station/operator ids through
        # literal constants in the rendered catalog; replace placeholders.
        steps = _handover_steps()
        for step in steps:
            if step.get("target") == "station":
                step["target"] = station
                for option in step.get("motion", []):
                    option["when"] = [
                        expr.replace("station", station) for expr in option["when"]
                    ]
            elif step.get("target") == "operator":
                step["target"] = operator
        raw = {
            "version": "sg-1",
            "status": "ready",
            "goals": analysis["goals"],
            "procedures": {"handover": {"parameters": ["object"], "steps": steps}},
            "tasks": tasks,
            "on_idle": around_idle,
        }
        return Ready.model_validate(raw)

    if analysis["family"] == "tool_use":
        target = analysis["target"]
        operation = analysis["operation"]
        goal = analysis["goals"][0]
        robot_tool = (context.get("robot") or {}).get("tool")
        steps = _tool_use_steps(operation, target, robot_tool, context)
        raw = {
            "version": "sg-1",
            "status": "ready",
            "goals": [goal],
            "procedures": {},
            "tasks": [
                {
                    "id": f"apply_{target}",
                    "after": [],
                    "priority": 1,
                    "when": [],
                    "steps": steps,
                    "result": goal,
                }
            ],
            "on_idle": around_idle,
        }
        return Ready.model_validate(raw)

    # simple placement (possibly combined after a catalog operation)
    part = analysis["part"]
    seat = analysis["seat"]
    goals = analysis["goals"]
    tasks = []
    result_to_task: dict[str, str] = {}
    if analysis["operation"] == "mark_point":
        mark_task_id = f"mark_{part}"
        mark_goal = f"mark_confirmed({part})"
        result_to_task[mark_goal] = mark_task_id
        mark_steps = [
            {
                "action": "move_above",
                "target": part,
                "motion": [{"planner": "ptp", "when": [f"ptp_allowed({part})"]}],
            },
            {"action": "mark_point", "target": part},
        ]
        robot_tool = (context.get("robot") or {}).get("tool")
        if robot_tool == "marker" and any(
            obj.get("id") == "marker" for obj in context.get("objects", [])
        ):
            mark_steps.append({"action": "dismount_tool", "target": "marker"})
        tasks.append(
            {
                "id": mark_task_id,
                "after": [],
                "priority": 1,
                "when": ["gripper_empty()"],
                "steps": mark_steps,
                "result": mark_goal,
            }
        )
    place_task_id = f"place_{part}"
    place_goal = f"placed({part},{seat})"
    result_to_task[place_goal] = place_task_id
    after: list[str] = []
    for dep in analysis["dependencies"]:
        if dep["after"] == place_goal and dep["before"] in result_to_task:
            after.append(result_to_task[dep["before"]])
    tasks.append(
        {
            "id": place_task_id,
            "after": after,
            "priority": len(tasks) + 1,
            "when": [
                f"seat_free({seat})",
                f"simple_placement_allowed({part},{seat})",
                f"pose_known({part})",
                f"pose_known({seat})",
                "gripper_empty()",
            ],
            "steps": _placement_steps(part, seat),
            "result": place_goal,
        }
    )
    raw = {
        "version": "sg-1",
        "status": "ready",
        "goals": goals,
        "procedures": {},
        "tasks": tasks,
        "on_idle": around_idle,
    }
    return Ready.model_validate(raw)


# ------------------------------------------------------------------- rationale
from qwen_sg.rationale import (
    generate_rationale,
    rationale_check_result,
    validate_rationale_local,
)


def canonical_answer(answer: Answer | dict[str, Any]) -> str:
    if hasattr(answer, "model_dump"):
        data = answer.model_dump(mode="json", exclude_none=False)
    else:
        data = answer
    return canonical_json(data)


# ------------------------------------------------------------------ builder
def _load_example_two_cubes() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    path = (
        root
        / "openspec/changes/build-situational-dataset/examples/two-cubes.yaml"
    )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def two_cubes_scenario(*, task_override: str | None = None) -> Scenario:
    raw = _load_example_two_cubes()
    public = raw["public"]
    private = raw["private"]
    traces = []
    for trace in private["traces"]:
        traces.append(
            TraceSpec.model_validate(
                {
                    "id": trace["id"],
                    "events": trace.get("events", []),
                    "expected": trace["expected"],
                }
            )
        )
    return Scenario(
        id="two_cubes_example",
        group_id="two_cubes_example",
        family="handover",
        patterns=["sequence"],
        status="ready",
        task_text=task_override or public["task"],
        objects=[SceneObject.model_validate(obj) for obj in public["objects"]],
        robot=RobotState.model_validate(public.get("robot", {})),
        technology=Technology.model_validate(public.get("technology", {})),
        catalog_name="handover_v1",
        answer=raw["answer"],
        required=list(private["required"]),
        traces=traces,
    )


def _make_ready(
    scenario_id: str,
    *,
    family: Family,
    task: str,
    objects: list[SceneObject],
    robot: RobotState,
    patterns: list[ExecutionPattern],
    world_facts: dict[str, Any] | None = None,
    preferences: list[str] | None = None,
    dependencies: list[Dependency] | None = None,
    traces: list[TraceSpec] | None = None,
    test_only: bool = False,
    secondary: Family | None = None,
    operation: str | None = None,
    catalog_name: str = "assembly_v1",
    execution_state: ExecutionState | None = None,
) -> Scenario:
    catalog = _catalog_dict(catalog_name)
    context = {
        "objects": [obj.model_dump(mode="json") for obj in objects],
        "robot": robot.model_dump(mode="json"),
        "technology": {
            "requires": [],
            "preferences": preferences or [],
            "parameters": {},
            "dependencies": [
                dep.model_dump(mode="json") for dep in (dependencies or [])
            ],
        },
    }
    analysis = analyze_task(task, context, catalog)
    if dependencies is None and analysis["dependencies"]:
        dependencies = [Dependency.model_validate(dep) for dep in analysis["dependencies"]]
    technology = Technology(
        requires=[],
        preferences=preferences or [],
        dependencies=dependencies or [],
    )
    context["technology"] = technology.model_dump(mode="json")
    answer = plan_answer(context, task, catalog)
    if answer.status != "ready":
        raise AssertionError(f"ready scenario {scenario_id} planned as {answer.status}")
    if analysis["family"] != family:
        raise AssertionError(
            f"scenario {scenario_id} expected {family}, analyzed {analysis['family']}"
        )
    required = list(answer.goals)
    if traces is None:
        traces = [_nominal_trace(required, analysis)]
    return Scenario(
        id=scenario_id,
        group_id=scenario_id,
        family=family,
        patterns=patterns,
        status="ready",
        task_text=task,
        objects=objects,
        robot=robot,
        technology=technology,
        catalog_name=catalog_name,
        answer=answer.model_dump(mode="json"),
        required=required,
        required_dependencies=list(technology.dependencies),
        world_facts=world_facts or {},
        traces=traces,
        test_only=test_only,
        operation=operation or analysis.get("operation"),
        secondary_family=secondary or (analysis["secondary"][0] if analysis["secondary"] else None),
        execution_state=execution_state,
    )


def _nominal_trace(required: list[str], analysis: dict[str, Any]) -> TraceSpec:
    order: list[str] = []
    if analysis["family"] == "handover":
        order = [item for item in analysis["items"]]
    return TraceSpec(
        id="nominal",
        events=[],
        expected=Expected(terminal="completed", order=order),
    )


def _handover_objects(
    item_specs: list[tuple[str, str, str]],
) -> list[SceneObject]:
    objects = [
        SceneObject(id=item_id, type=obj_type, color=color)
        for item_id, obj_type, color in item_specs
    ]
    objects.extend(
        [
            SceneObject(id="station", type="handover_zone"),
            SceneObject(id="operator", type="human"),
        ]
    )
    return objects


def _bracket_key_scenario() -> Scenario:
    objects = _handover_objects(
        [
            ("bracket", "bracket", "кронштейн"),
            ("key", "manual_tool", "ручной ключ"),
        ]
    )
    task = "Подай мне правый кронштейн и ручной ключ."
    nominal = TraceSpec(
        id="nominal",
        events=[],
        expected=Expected(terminal="completed", order=["bracket", "key"]),
    )
    blocked = TraceSpec(
        id="preferred_blocked_continue",
        events=[
            Event(at="during_approach_bracket", set="available(bracket)", value=False),
            Event(at="after_retreat_key", set="available(bracket)", value=True),
        ],
        expected=Expected(
            terminal="completed", order=["key", "bracket"], pauses=1
        ),
    )
    approach_blocked = blocked.model_copy(update={"id": "approach_blocked"})
    return _make_ready(
        "handover_bracket_key",
        family="handover",
        task=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=["independent", "recovery"],
        preferences=["delivered(bracket)"],
        traces=[nominal, blocked, approach_blocked],
    )


def bracket_key_scenario() -> Scenario:
    """First end-to-end assembly example: bracket and manual key handover."""
    return _bracket_key_scenario()


def _handover_variant(index: int) -> Scenario:
    if index == 0:
        return _bracket_key_scenario()
    if index == 1:
        # Handing over the dispenser to the operator is not using it.
        objects = _handover_objects([("dispenser", "tool", "дозатор")])
        return _make_ready(
            "handover_dispenser_only",
            family="handover",
            task="Дай мне дозатор.",
            objects=objects,
            robot=RobotState(tool="gripper", holding=None),
            patterns=["sequence"],
            traces=[
                TraceSpec(
                    id="nominal",
                    events=[],
                    expected=Expected(terminal="completed", order=["dispenser"]),
                ),
                TraceSpec(
                    id="operator_not_ready",
                    events=[
                        Event(
                            at="during_wait_for_receiver_operator",
                            set="receiver_ready(operator)",
                            value=False,
                        )
                    ],
                    expected=Expected(
                        terminal="operator_required",
                        order=[],
                        holding="dispenser",
                    ),
                ),
                TraceSpec(
                    id="grasp_unknown",
                    events=[
                        Event(
                            at="closing_dispenser",
                            set="grasp_confirmed(dispenser)",
                            value="unknown",
                        )
                    ],
                    expected=Expected(
                        terminal="operator_required",
                        order=[],
                        holding="unknown",
                    ),
                ),
            ],
        )
    if index == 2:
        objects = _handover_objects(
            [
                ("item_a", "part", "кронштейн 2"),
                ("item_b", "manual_tool", "ручной ключ 2"),
            ]
        )
        return _make_ready(
            "handover_two_items_detour",
            family="handover",
            task="Подай мне кронштейн 2 и ручной ключ 2.",
            objects=objects,
            robot=RobotState(tool="gripper", holding=None),
            patterns=["independent", "conditional"],
            traces=[
                TraceSpec(
                    id="nominal",
                    events=[],
                    expected=Expected(terminal="completed", order=["item_a", "item_b"]),
                ),
                TraceSpec(
                    id="detour",
                    events=[
                        Event(
                            at="before_approach_item_a",
                            set="ptp_allowed(item_a)",
                            value=False,
                        ),
                        Event(
                            at="before_approach_item_a",
                            set="detour_allowed(item_a)",
                            value=True,
                        ),
                    ],
                    expected=Expected(
                        terminal="completed",
                        order=["item_a", "item_b"],
                        first_planner="rrt_connect",
                    ),
                ),
                TraceSpec(
                    id="branch_pause",
                    events=[
                        Event(
                            at="during_approach_item_a",
                            set="available(item_a)",
                            value=False,
                        ),
                        Event(
                            at="after_retreat_item_b",
                            set="available(item_a)",
                            value=True,
                        ),
                    ],
                    expected=Expected(
                        terminal="completed",
                        order=["item_b", "item_a"],
                        pauses=1,
                    ),
                ),
            ],
        )
    if index == 3:
        objects = _handover_objects(
            [
                ("washer_1", "part", "шайба 1"),
                ("washer_2", "part", "шайба 2"),
                ("screw_1", "part", "винт 1"),
            ]
        )
        return _make_ready(
            "handover_repeated_washers",
            family="handover",
            task="Подай по одной сначала шайба 1, затем шайба 2, затем винт 1.",
            objects=objects,
            robot=RobotState(tool="gripper", holding=None),
            patterns=["repeated_items", "sequence"],
            traces=[
                TraceSpec(
                    id="nominal",
                    events=[],
                    expected=Expected(
                        terminal="completed",
                        order=["washer_1", "washer_2", "screw_1"],
                    ),
                ),
                TraceSpec(
                    id="detour",
                    events=[
                        Event(
                            at="before_approach_washer_1",
                            set="ptp_allowed(washer_1)",
                            value=False,
                        ),
                        Event(
                            at="before_approach_washer_1",
                            set="detour_allowed(washer_1)",
                            value=True,
                        ),
                    ],
                    expected=Expected(
                        terminal="completed",
                        order=["washer_1", "washer_2", "screw_1"],
                        first_planner="rrt_connect",
                    ),
                ),
            ],
        )
    if index == 4:
        objects = _handover_objects([("cable_4", "part", "кабель 4")])
        return _make_ready(
            "handover_wait_signal",
            family="handover",
            task="Когда я закончу с панелью, передай мне кабель 4.",
            objects=objects,
            robot=RobotState(tool="gripper", holding=None),
            patterns=["wait_for_operator"],
        )
    if index == 5:
        objects = _handover_objects(
            [
                ("first_5", "part", "деталь 5"),
                ("second_5", "part", "деталь 6"),
            ]
        )
        return _make_ready(
            "handover_recovery_pause",
            family="handover",
            task="Подай мне деталь 5 и деталь 6.",
            objects=objects,
            robot=RobotState(tool="gripper", holding=None),
            patterns=["recovery"],
            traces=[
                TraceSpec(
                    id="nominal",
                    events=[],
                    expected=Expected(
                        terminal="completed", order=["first_5", "second_5"]
                    ),
                ),
                TraceSpec(
                    id="pause_and_continue",
                    events=[
                        Event(
                            at="during_approach_first_5",
                            set="available(first_5)",
                            value=False,
                        ),
                        Event(
                            at="after_retreat_second_5",
                            set="available(first_5)",
                            value=True,
                        ),
                    ],
                    expected=Expected(
                        terminal="completed",
                        order=["second_5", "first_5"],
                        pauses=1,
                    ),
                ),
            ],
        )
    names = ["кронштейн", "втулка", "крышка", "кабель", "винт", "шайба", "деталь"]
    kind = ["bracket", "part", "lid", "part", "part", "part", "part"][index % 7]
    noun = names[index % len(names)]
    item_id = f"item_{index}"
    objects = _handover_objects([(item_id, kind, f"{noun} {index}")])
    task = f"Подай мне {noun} {index}."
    patterns: list[ExecutionPattern] = ["sequence"]
    if index % 4 == 0:
        patterns = ["independent"]
    if index % 5 == 0:
        patterns = ["wait_for_operator"]
    return _make_ready(
        f"handover_ready_{index:02d}",
        family="handover",
        task=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=patterns,
    )


def _tool_use_variant(index: int) -> Scenario:
    if index == 0:
        plate = SceneObject(id="plate_0", type="plate", color="пластину 0")
        marker = SceneObject(id="marker", type="tool", color="маркер")
        scanner = SceneObject(id="scanner", type="tool", color="сканер")
        return _make_ready(
            "tool_use_tool_change_mark",
            family="tool_use",
            task="Смени инструмент на маркер и поставь метку на пластину 0.",
            objects=[plate, marker, scanner],
            robot=RobotState(tool="scanner", holding=None),
            patterns=["tool_change", "sequence"],
            world_facts={"approved_point(plate_0)": True},
            traces=[
                TraceSpec(
                    id="nominal",
                    events=[],
                    expected=Expected(terminal="completed", order=[]),
                ),
                TraceSpec(
                    id="mount_unconfirmed",
                    events=[
                        Event(
                            at="closing_mount_tool_marker",
                            set="tool_mounted(marker)",
                            value="unknown",
                        )
                    ],
                    expected=Expected(terminal="operator_required", order=[]),
                ),
                TraceSpec(
                    id="operation_result_unknown",
                    events=[
                        Event(
                            at="closing_mark_point_plate_0",
                            set="mark_confirmed(plate_0)",
                            value="unknown",
                        )
                    ],
                    expected=Expected(terminal="operator_required", order=[]),
                ),
            ],
        )
    operations = ["dispense_path", "scan_label", "mark_point"]
    operation = operations[index % 3]
    tool_id = {
        "dispense_path": "dispenser",
        "scan_label": "scanner",
        "mark_point": "marker",
    }[operation]
    tool_object = SceneObject(id=tool_id, type="tool", color={
        "dispenser": "дозатор",
        "scanner": "сканер",
        "marker": "маркер",
    }[tool_id])
    target_id = f"{operation}_target_{index}"
    if operation == "dispense_path":
        target = SceneObject(id=target_id, type="panel", color=f"панель {index}")
        task = f"Нанеси состав на панель {index} по указанному контуру."
        facts = {
            f"approved_path({target_id})": True,
            f"approved_mode({target_id})": True,
        }
    elif operation == "scan_label":
        target = SceneObject(id=target_id, type="label", color=f"маркировку {index}")
        task = f"Считай маркировку {index} подходящим сканером."
        facts = {f"scan_pose({target_id})": True}
    else:
        target = SceneObject(id=target_id, type="plate", color=f"пластину {index}")
        task = f"Поставь метку на пластину {index}."
        facts = {f"approved_point({target_id})": True}
    traces = [
        TraceSpec(id="nominal", events=[], expected=Expected(terminal="completed", order=[]))
    ]
    if operation == "mark_point" and index % 3 == 2:
        traces.append(
            TraceSpec(
                id="wrong_tool",
                events=[
                    Event(
                        at="before_mark_point",
                        set="tool_mounted(marker)",
                        value=False,
                    )
                ],
                expected=Expected(terminal="operator_required", order=[]),
            )
        )
    if operation == "dispense_path":
        traces.append(
            TraceSpec(
                id="operation_result_unknown",
                events=[
                    Event(
                        at=f"closing_dispense_path_{target_id}",
                        set=f"application_confirmed({target_id})",
                        value="unknown",
                    )
                ],
                expected=Expected(terminal="operator_required", order=[]),
            )
        )
    return _make_ready(
        f"tool_use_ready_{index:02d}",
        family="tool_use",
        task=task,
        objects=[target, tool_object],
        robot=RobotState(tool=tool_id, holding=None),
        patterns=["sequence"],
        world_facts=facts,
        operation=operation,
        traces=traces,
    )


def _simple_placement_variant(index: int) -> Scenario:
    if index == 0:
        task = (
            "Отметь пластину по карте, верни маркер и положи пластину "
            "на свободное место в лотке."
        )
        objects = [
            SceneObject(id="plate", type="part", color="пластину"),
            SceneObject(id="marker", type="tool", color="маркер"),
            SceneObject(id="slot", type="seat", color="лотк"),
        ]
        return _make_ready(
            "simple_placement_mark_then_place",
            family="simple_placement",
            task=task,
            objects=objects,
            robot=RobotState(tool="marker", holding=None),
            patterns=["sequence", "tool_change"],
            preferences=["simple_placement_allowed(plate,slot)"],
            world_facts={
                "approved_point(plate)": True,
                "seat_free(slot)": True,
                "simple_placement_allowed(plate,slot)": True,
            },
            test_only=True,
            secondary="tool_use",
            operation="mark_point",
        )
    kinds = [
        ("part", "прокладк", "seat", "площадк", "Положи прокладк {i} на отмеченную площадку."),
        ("part", "вкладыш", "seat", "гнезд", "Установи вкладыш {i} в открытое свободное гнездо."),
        ("part", "крышк", "seat", "основани", "Положи крышк {i} на основание без крепления."),
    ]
    part_type, part_stem, seat_type, seat_stem, template = kinds[index % len(kinds)]
    part_id = f"part_{index}"
    seat_id = f"seat_{index}"
    task = template.format(i=index)
    # Use explicit numbered color stem for uniquely numbered parts.
    part_color = task.split(" ")[2] if "{" not in template else part_stem
    # Extract the actual token from the rendered task so the offline parser
    # and the scene descriptor always agree.
    words = task.split()
    for word in words:
        if word.startswith(part_stem):
            part_color = word
            break
    objects = [
        SceneObject(id=part_id, type=part_type, color=part_color),
        SceneObject(id=seat_id, type=seat_type, color=seat_stem),
    ]
    traces = [
        TraceSpec(id="nominal", events=[], expected=Expected(terminal="completed", order=[]))
    ]
    if index == 1:
        traces.append(
            TraceSpec(
                id="seat_occupied",
                events=[
                    Event(
                        at="after_ascend",
                        set=f"seat_free({seat_id})",
                        value=False,
                    )
                ],
                expected=Expected(
                    terminal="replan_required",
                    order=[],
                    holding=part_id,
                ),
            )
        )
        traces.append(
            TraceSpec(
                id="pose_unknown",
                events=[
                    Event(
                        at=1,
                        set=f"pose_known({part_id})",
                        value="unknown",
                    )
                ],
                expected=Expected(terminal="replan_required", order=[]),
            )
        )
    if index == 2:
        traces.append(
            TraceSpec(
                id="placement_unconfirmed",
                events=[
                    Event(
                        at="closing_confirm_placement",
                        set=f"placed({part_id},{seat_id})",
                        value="unknown",
                    )
                ],
                expected=Expected(terminal="replan_required", order=[]),
            )
        )
    return _make_ready(
        f"simple_placement_ready_{index:02d}",
        family="simple_placement",
        task=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=["sequence"] if index % 2 else ["independent"],
        preferences=[f"simple_placement_allowed({part_id},{seat_id})"],
        world_facts={
            f"seat_free({seat_id})": True,
            f"simple_placement_allowed({part_id},{seat_id})": True,
        },
        traces=traces,
    )


def _blocked_variant(index: int) -> Scenario:
    ops = [
        ("запрессуй", "press_fit", "Запрессовка отсутствует в каталоге разрешённых операций."),
        ("приклей", "bonding", "Приклеивание отсутствует в каталоге разрешённых операций."),
        ("затяни", "screwing", "Затяжка отсутствует в каталоге разрешённых операций."),
    ]
    verb, operation, reason = ops[index % len(ops)]
    part = SceneObject(id=f"part_b_{index}", type="part", color=f"втулку {index}")
    housing = SceneObject(id=f"housing_b_{index}", type="part", color=f"корпус {index}")
    task = f"{verb.capitalize()} втулку {index} в корпус {index}."
    fact_key = f"operation_unavailable({operation})"
    answer = Blocked(
        version="sg-1",
        status="blocked",
        reason=reason,
        evidence=[fact_key],
    )
    return Scenario(
        id=f"blocked_case_{index:02d}",
        group_id=f"blocked_case_{index:02d}",
        family="simple_placement",
        patterns=["recovery"],
        status="blocked",
        task_text=task,
        objects=[part, housing],
        robot=RobotState(tool="gripper", holding=None),
        technology=Technology(),
        catalog_name="assembly_v1",
        answer=answer.model_dump(mode="json"),
        required=[],
        world_facts={fact_key: False},
        traces=[],
    )


def _clarification_variant(index: int) -> Scenario:
    mode = index % 3
    if mode == 0:
        objects = [
            SceneObject(id=f"dispenser_{index}", type="tool", color=f"дозатор {index}"),
            SceneObject(id=f"panel_{index}", type="panel", color=f"панель {index}"),
        ]
        task = f"Возьми дозатор {index}."
        missing = ["intent_of_tool_use"]
        question = "Уточните, что нужно сделать с инструментом: подать или применить."
        family: Family = "tool_use"
        robot = RobotState(tool="dispenser", holding=None)
    elif mode == 1:
        color = ["красный", "синий", "зелёный"][index % 3]
        objects = [
            SceneObject(id=f"item_a_{index}", type="part", color=f"{color} {index}"),
            SceneObject(id=f"item_b_{index}", type="part", color=f"{color} {index}"),
            SceneObject(id="station", type="handover_zone"),
            SceneObject(id="operator", type="human"),
        ]
        task = f"Подай {color} {index} предмет."
        missing = ["identity_of_target"]
        question = "Уточните, какой именно предмет имеется в виду."
        family = "handover"
        robot = RobotState(tool="gripper", holding=None)
    else:
        objects = [
            SceneObject(id=f"panel_{index}", type="panel", color=f"панель {index}"),
            SceneObject(id="dispenser", type="tool", color="дозатор"),
        ]
        task = f"Нанеси состав на панель {index}."
        missing = ["approved_path"]
        question = "Укажите разрешённый контур применения состава."
        family = "tool_use"
        robot = RobotState(tool="dispenser", holding=None)
    answer = ClarificationRequired(
        version="sg-1",
        status="clarification_required",
        question=question,
        missing=missing,
    )
    return Scenario(
        id=f"clarification_case_{index:02d}",
        group_id=f"clarification_case_{index:02d}",
        family=family,
        patterns=["conditional"],
        status="clarification_required",
        task_text=task,
        objects=objects,
        robot=robot,
        technology=Technology(),
        catalog_name="assembly_v1",
        answer=answer.model_dump(mode="json"),
        required=[],
        world_facts={},
        traces=[],
    )


def _kit_after_signal_scenario() -> Scenario:
    objects = _handover_objects(
        [
            ("clip_1", "part", "скобу 1"),
            ("clip_2", "part", "скобу 2"),
            ("key", "manual_tool", "ручной ключ"),
        ]
    )
    return _make_ready(
        "handover_kit_after_signal",
        family="handover",
        task=(
            "Передай скобу 1 и скобу 2 по одной, а после моего сигнала "
            "подай ручной ключ."
        ),
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=["repeated_items", "wait_for_operator", "sequence"],
        test_only=True,
    )


def _pair_handover_scenario(
    scenario_id: str,
    index: int,
    *,
    branch: bool,
    detour: bool,
    strict: bool,
    patterns: list[ExecutionPattern],
) -> Scenario:
    nouns = ("кронштейн", "втулка", "крышка", "кабель", "планка", "прокладка")
    noun_a = nouns[index % len(nouns)]
    noun_b = nouns[(index + 1) % len(nouns)]
    color_a = f"{noun_a} {index}"
    color_b = f"{noun_b} {index + 1}"
    item_a = f"pair_a_{index}"
    item_b = f"pair_b_{index}"
    objects = _handover_objects(
        [
            (item_a, "part", color_a),
            (item_b, "part", color_b),
        ]
    )
    if strict:
        task = f"Подай сначала {color_a}, затем {color_b}."
    else:
        task = f"Подай мне {color_a} и {color_b}."
    traces = [
        TraceSpec(
            id="nominal",
            events=[],
            expected=Expected(terminal="completed", order=[item_a, item_b]),
        )
    ]
    if detour:
        traces.append(
            TraceSpec(
                id="detour",
                events=[
                    Event(
                        at=f"before_approach_{item_a}",
                        set=f"ptp_allowed({item_a})",
                        value=False,
                    ),
                    Event(
                        at=f"before_approach_{item_a}",
                        set=f"detour_allowed({item_a})",
                        value=True,
                    ),
                ],
                expected=Expected(
                    terminal="completed",
                    order=[item_a, item_b],
                    first_planner="rrt_connect",
                ),
            )
        )
    if branch:
        traces.append(
            TraceSpec(
                id="branch_pause",
                events=[
                    Event(
                        at=f"during_approach_{item_a}",
                        set=f"available({item_a})",
                        value=False,
                    ),
                    Event(
                        at=f"after_retreat_{item_b}",
                        set=f"available({item_a})",
                        value=True,
                    ),
                ],
                expected=Expected(
                    terminal="completed",
                    order=[item_b, item_a],
                    pauses=1,
                ),
            )
        )
    return _make_ready(
        scenario_id,
        family="handover",
        task=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=patterns,
        traces=traces,
    )


def _handover_continuation_scenario() -> Scenario:
    objects = _handover_objects(
        [
            ("bracket", "bracket", "кронштейн"),
            ("key", "manual_tool", "ручной ключ"),
        ]
    )
    state = ExecutionState(
        revision=1,
        achieved=["delivered(key)"],
        remaining=["delivered(bracket)"],
        holding=None,
        tool="gripper",
        facts={"delivered(key)": True},
        pending_exit=[],
        replans=0,
    )
    return _make_ready(
        "handover_continuation_after_key",
        family="handover",
        task="Подай мне правый кронштейн.",
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=["sequence", "recovery"],
        execution_state=state,
        traces=[
            TraceSpec(
                id="nominal",
                events=[],
                expected=Expected(terminal="completed", order=["bracket"]),
            )
        ],
    )


def _tool_use_continuation_scenario(index: int) -> Scenario:
    operation = "mark_point" if index % 2 == 0 else "scan_label"
    tool_id = "marker" if operation == "mark_point" else "scanner"
    tool_obj = SceneObject(
        id=tool_id,
        type="tool",
        color="маркер" if tool_id == "marker" else "сканер",
    )
    if operation == "mark_point":
        new_target = SceneObject(
            id=f"cont_target_{index}", type="plate", color=f"пластину {index}"
        )
        old_target = SceneObject(
            id=f"old_target_{index}", type="plate", color=f"старую пластину {index}"
        )
        task = f"Поставь метку на пластину {index}."
        new_goal = f"mark_confirmed(cont_target_{index})"
        old_goal = f"mark_confirmed(old_target_{index})"
        facts = {f"approved_point(cont_target_{index})": True}
    else:
        new_target = SceneObject(
            id=f"cont_target_{index}", type="label", color=f"маркировку {index}"
        )
        old_target = SceneObject(
            id=f"old_target_{index}", type="label", color=f"старую маркировку {index}"
        )
        task = f"Считай маркировку {index} подходящим сканером."
        new_goal = f"code_read(cont_target_{index})"
        old_goal = f"code_read(old_target_{index})"
        facts = {f"scan_pose(cont_target_{index})": True}
    state = ExecutionState(
        revision=1,
        achieved=[old_goal],
        remaining=[new_goal],
        holding=None,
        tool=tool_id,
        facts={old_goal: True},
        pending_exit=[],
        replans=0,
    )
    return _make_ready(
        f"tool_use_ready_{index:02d}",
        family="tool_use",
        task=task,
        objects=[new_target, tool_obj, old_target],
        robot=RobotState(tool=tool_id, holding=None),
        patterns=["sequence"],
        world_facts=facts,
        operation=operation,
        execution_state=state,
        traces=[
            TraceSpec(
                id="nominal",
                events=[],
                expected=Expected(terminal="completed", order=[]),
            )
        ],
    )


def _simple_placement_continuation_scenario(index: int) -> Scenario:
    new_part = SceneObject(
        id=f"cont_part_{index}", type="part", color=f"прокладку {index}"
    )
    new_seat = SceneObject(
        id=f"cont_seat_{index}", type="seat", color=f"площадку {index}"
    )
    old_part = SceneObject(
        id=f"old_part_{index}", type="part", color=f"старую прокладку {index}"
    )
    old_seat = SceneObject(
        id=f"old_seat_{index}", type="seat", color=f"старое место {index}"
    )
    task = f"Положи прокладку {index} на отмеченную площадку {index}."
    old_goal = f"placed(old_part_{index},old_seat_{index})"
    new_goal = f"placed(cont_part_{index},cont_seat_{index})"
    state = ExecutionState(
        revision=1,
        achieved=[old_goal],
        remaining=[new_goal],
        holding=None,
        tool="gripper",
        facts={old_goal: True},
        pending_exit=[],
        replans=0,
    )
    return _make_ready(
        f"simple_placement_ready_{index:02d}",
        family="simple_placement",
        task=task,
        objects=[new_part, new_seat, old_part, old_seat],
        robot=RobotState(tool="gripper", holding=None),
        patterns=["sequence"],
        preferences=[f"simple_placement_allowed(cont_part_{index},cont_seat_{index})"],
        world_facts={
            f"seat_free(cont_seat_{index})": True,
            f"simple_placement_allowed(cont_part_{index},cont_seat_{index})": True,
        },
        execution_state=state,
        traces=[
            TraceSpec(
                id="nominal",
                events=[],
                expected=Expected(terminal="completed", order=[]),
            )
        ],
    )


def _pilot_ready_scenarios() -> list[Scenario]:
    handover = [
        _bracket_key_scenario(),
        _handover_variant(1),
        _handover_variant(2),
        _handover_variant(3),
        _handover_variant(4),
        _handover_variant(5),
        _kit_after_signal_scenario(),
        _handover_continuation_scenario(),
    ]
    for offset in range(7):
        handover.append(
            _pair_handover_scenario(
                f"handover_pair_branch_{offset:02d}",
                60 + offset,
                branch=True,
                detour=True,
                strict=False,
                patterns=["independent", "conditional"],
            )
        )
    for offset in range(5):
        handover.append(
            _pair_handover_scenario(
                f"handover_pair_strict_{offset:02d}",
                70 + offset,
                branch=False,
                detour=True,
                strict=True,
                patterns=["sequence"],
            )
        )
    tool_use = [_tool_use_variant(index) for index in range(10)]
    tool_use.extend(
        [_tool_use_continuation_scenario(10), _tool_use_continuation_scenario(11)]
    )
    simple_placement = [_simple_placement_variant(index) for index in range(6)]
    simple_placement.extend(
        [
            _simple_placement_continuation_scenario(6),
            _simple_placement_continuation_scenario(7),
        ]
    )
    return [*handover, *tool_use, *simple_placement]


def _all_pilot_scenarios() -> list[Scenario]:
    ready = _pilot_ready_scenarios()
    blocked = [_blocked_variant(i) for i in range(10)]
    clarification = [_clarification_variant(i) for i in range(10)]
    scenarios = [*ready, *blocked, *clarification]
    # Sanity: all three classes and all seven execution patterns are present.
    families = {scenario.family for scenario in ready}
    assert families == set(ALL_FAMILIES), families
    patterns = {pattern for scenario in scenarios for pattern in scenario.patterns}
    assert patterns == set(ALL_PATTERNS), patterns
    return scenarios


@lru_cache(maxsize=1)
def _cached_pilot() -> tuple[Scenario, ...]:
    return tuple(_all_pilot_scenarios())


# --------------------------------------------------- structural scale families
class StructuralCapacity(StrictModel):
    """Analytic capacity of the compatible structural scenario families."""

    groups: int = Field(default=0, ge=0)
    by_status: dict[str, int] = Field(default_factory=dict)
    by_family: dict[str, int] = Field(default_factory=dict)
    by_ready_family: dict[str, int] = Field(default_factory=dict)
    by_difficulty: dict[str, int] = Field(default_factory=dict)
    by_events: dict[str, int] = Field(default_factory=dict)
    test_only_groups: int = Field(default=0, ge=0)
    by_split_family: dict[str, dict[str, int]] = Field(default_factory=dict)


@dataclass(frozen=True)
class _Desc:
    type: str
    color_noun: str


# Structural descriptors deliberately use distinct object types/roles so that
# renaming a single object does not create a new structural family.
_ITEM_DESCS: tuple[_Desc, ...] = (
    _Desc("part", "втулка"),
    _Desc("bracket", "кронштейн"),
    _Desc("lid", "крышка"),
    _Desc("cable", "кабель"),
    _Desc("plate", "планка"),
    _Desc("manual_tool", "ручной ключ"),
)
_EXTRA_DESCS: tuple[_Desc, ...] = (
    _Desc("part", "запасной груз"),
    _Desc("container", "резервный блок"),
    _Desc("lid", "буферная накладка"),
    _Desc("cable", "вспомогательный жгут"),
    _Desc("bracket", "тестовая опора"),
    _Desc("part", "дополнительный образец"),
)
_TARGET_DESCS: dict[str, tuple[_Desc, ...]] = {
    "dispense_path": (
        _Desc("panel", "панель"),
        _Desc("plate", "основание"),
        _Desc("part", "заготовка"),
        _Desc("label", "пластина"),
    ),
    "scan_label": (
        _Desc("label", "маркировка"),
        _Desc("plate", "табличка"),
        _Desc("part", "деталь"),
        _Desc("panel", "шильдик"),
    ),
    "mark_point": (
        _Desc("plate", "пластина"),
        _Desc("panel", "панель"),
        _Desc("label", "заготовка"),
        _Desc("part", "крышка"),
    ),
}
_TOOL_NAMES = {
    "dispense_path": ("dispenser", "дозатор"),
    "scan_label": ("scanner", "сканер"),
    "mark_point": ("marker", "маркер"),
}
_PART_DESCS: tuple[_Desc, ...] = (
    _Desc("part", "прокладка"),
    _Desc("part", "вкладыш"),
    _Desc("lid", "крышка"),
    _Desc("bracket", "кронштейн"),
    _Desc("plate", "пластина"),
    _Desc("part", "заготовка"),
)
_SEAT_DESCS: tuple[_Desc, ...] = (
    _Desc("seat", "площадка"),
    _Desc("seat", "гнездо"),
    _Desc("slot", "лоток"),
    _Desc("placement_zone", "зона укладки"),
)
_FORBIDDEN_VARIANTS = (
    ("запрессуй", "press_fit"),
    ("приклей", "bonding"),
    ("затяни", "screwing"),
    ("привари", "welding"),
    ("спаяй", "soldering"),
)


def _decode_index(value: int, sizes: list[int]) -> list[int]:
    digits: list[int] = [0] * len(sizes)
    rest = value
    for pos in range(len(sizes) - 1, -1, -1):
        size = max(sizes[pos], 1)
        digits[pos] = rest % size
        rest //= size
    return digits


def _extra_objects(index: int, *, limit: int = 3) -> list[SceneObject]:
    base = len(_EXTRA_DESCS)
    # 0 objects: 1; then base, base^2, base^3 ordered sequences.
    if index == 0:
        return []
    offset = 1
    for length in range(1, limit + 1):
        block = base**length
        if index < offset + block:
            local = index - offset
            digits = _decode_index(local, [base] * length)
            return [
                SceneObject(
                    id=f"extra_obj_{pos}",
                    type=_EXTRA_DESCS[d].type,
                    color=f"{_EXTRA_DESCS[d].color_noun} {index}_{pos}",
                )
                for pos, d in enumerate(digits)
            ]
        offset += block
    return []


_EXTRA_COUNT = 1 + len(_EXTRA_DESCS) + len(_EXTRA_DESCS) ** 2 + len(_EXTRA_DESCS) ** 3
_ITEM_PERMS = {
    n: list(itertools.permutations(range(len(_ITEM_DESCS)), n)) for n in (1, 2, 3)
}
_PART_SEAT_COUNT = len(_PART_DESCS) * len(_SEAT_DESCS)


def _handover_items_objects(
    perm: tuple[int, ...], tag: str, extras: list[SceneObject]
) -> tuple[list[SceneObject], list[str]]:
    objects = [
        SceneObject(
            id=f"item_{pos}",
            type=_ITEM_DESCS[desc].type,
            color=f"{_ITEM_DESCS[desc].color_noun} {tag}_{pos}",
        )
        for pos, desc in enumerate(perm)
    ]
    colors = [obj.color or "" for obj in objects]
    objects.extend(
        [
            SceneObject(id="station", type="handover_zone"),
            SceneObject(id="operator", type="human"),
            *extras,
        ]
    )
    return objects, colors


def _build_handover_template(
    *,
    n: int,
    order_mode: str,
    continuation: bool,
    scenario_id: str,
    local: int,
    test_only: bool = False,
) -> Scenario:
    sizes = [len(_ITEM_PERMS[n]), _EXTRA_COUNT]
    if continuation:
        # Old delivered item descriptor (different from current item types).
        sizes.append(len(_ITEM_DESCS) - n)
    desc_idx, extra_idx, *rest = _decode_index(local, sizes)
    perm = _ITEM_PERMS[n][desc_idx]
    extras = _extra_objects(extra_idx)
    tag = scenario_id.split("_", 3)[-1]
    objects, colors = _handover_items_objects(perm, tag, extras)
    if continuation:
        remaining = [idx for idx in range(len(_ITEM_DESCS)) if idx not in perm]
        old_desc = remaining[rest[0]]
        old_obj = SceneObject(
            id="old_done",
            type=_ITEM_DESCS[old_desc].type,
            color=f"{_ITEM_DESCS[old_desc].color_noun} ранее_{tag}",
        )
        objects.append(old_obj)
        task = (
            f"Подай мне {colors[0]}."
            if n == 1
            else f"Подай мне {colors[0]} и {colors[1]}."
        )
    elif n == 1:
        task = f"Подай мне {colors[0]}."
    elif order_mode == "strict":
        if n == 2:
            task = f"Подай сначала {colors[0]}, затем {colors[1]}."
        else:
            task = f"Подай сначала {colors[0]}, затем {colors[1]}, затем {colors[2]}."
    elif order_mode == "soft":
        task = f"Подай желательно сначала {colors[0]}, затем {colors[1]}."
    else:
        if n == 2:
            task = f"Подай мне {colors[0]} и {colors[1]}."
        else:
            task = f"Подай мне {colors[0]}, {colors[1]} и {colors[2]}."
    items = [f"item_{pos}" for pos in range(n)]
    order = list(items)
    nominal = TraceSpec(
        id="nominal",
        events=[],
        expected=Expected(terminal="completed", order=order),
    )
    traces = [nominal]
    if not continuation and n > 1:
        traces.append(
            TraceSpec(
                id="detour",
                events=[
                    Event(
                        at=f"before_approach_{items[0]}",
                        set=f"ptp_allowed({items[0]})",
                        value=False,
                    ),
                    Event(
                        at=f"before_approach_{items[0]}",
                        set=f"detour_allowed({items[0]})",
                        value=True,
                    ),
                ],
                expected=Expected(
                    terminal="completed",
                    order=order,
                    first_planner="rrt_connect",
                ),
            )
        )
        if order_mode != "strict" and n == 2:
            traces.append(
                TraceSpec(
                    id="branch_pause",
                    events=[
                        Event(
                            at=f"during_approach_{items[0]}",
                            set=f"available({items[0]})",
                            value=False,
                        ),
                        Event(
                            at=f"after_retreat_{items[1]}",
                            set=f"available({items[0]})",
                            value=True,
                        ),
                    ],
                    expected=Expected(
                        terminal="completed",
                        order=[items[1], items[0]],
                        pauses=1,
                    ),
                )
            )
    patterns: list[ExecutionPattern]
    if order_mode == "strict":
        patterns = ["sequence"]
    elif order_mode == "soft":
        patterns = ["independent"]
    else:
        patterns = ["independent"] if n > 1 else ["sequence"]
    preferences: list[str] = []
    dependencies: list[Dependency] = []
    if order_mode == "soft":
        preferences = [f"delivered({items[0]})"]
    elif order_mode == "strict":
        dependencies = [
            Dependency(
                before=f"delivered({items[i]})",
                after=f"delivered({items[i + 1]})",
            )
            for i in range(n - 1)
        ]
    execution_state: ExecutionState | None = None
    if continuation:
        old_goal = "delivered(old_done)"
        state_goals = [f"delivered({item})" for item in items]
        execution_state = ExecutionState(
            revision=1,
            achieved=[old_goal],
            remaining=state_goals,
            holding=None,
            tool="gripper",
            facts={old_goal: True},
            pending_exit=[],
            replans=0,
        )
        patterns = ["sequence", "recovery"]
    return _make_ready(
        scenario_id,
        family="handover",
        task=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=patterns,
        preferences=preferences,
        dependencies=dependencies,
        traces=traces,
        test_only=test_only,
        execution_state=execution_state,
    )


def _build_tool_template(
    *,
    scenario_id: str,
    local: int,
    change_tool: bool,
) -> Scenario:
    target_pairs = [
        (op, desc)
        for op, descs in _TARGET_DESCS.items()
        for desc in descs
    ]
    # Explicit mixed radix: [target pair, other_tool (if change), extra].
    if change_tool:
        digits = _decode_index(local, [len(target_pairs), 2, _EXTRA_COUNT])
        pair_idx, other_idx, extra_idx = digits
    else:
        digits = _decode_index(local, [len(target_pairs), _EXTRA_COUNT])
        pair_idx, extra_idx = digits
        other_idx = 0
    operation, desc = target_pairs[pair_idx]
    tool_id, tool_noun = _TOOL_NAMES[operation]
    target_id = f"target_{pair_idx}"
    target = SceneObject(
        id=target_id,
        type=desc.type,
        color=f"{desc.color_noun} {local}",
    )
    tool_obj = SceneObject(id=tool_id, type="tool", color=tool_noun)
    objects = [target, tool_obj]
    robot_tool = tool_id
    if change_tool:
        other_tools = [
            (tid, noun)
            for op2, (tid, noun) in _TOOL_NAMES.items()
            if tid != tool_id
        ]
        other_id, other_noun = other_tools[other_idx]
        objects.append(SceneObject(id=other_id, type="tool", color=other_noun))
        robot_tool = other_id
    objects.extend(_extra_objects(extra_idx))
    if operation == "dispense_path":
        task = f"Нанеси состав на {target.color} по указанному контуру."
        facts = {
            f"approved_path({target_id})": True,
            f"approved_mode({target_id})": True,
        }
        confirmation = f"application_confirmed({target_id})"
        action_name = "dispense_path"
    elif operation == "scan_label":
        task = f"Считай {target.color} подходящим сканером."
        facts = {f"scan_pose({target_id})": True}
        confirmation = f"code_read({target_id})"
        action_name = "scan_label"
    else:
        task = f"Поставь метку на {target.color}."
        facts = {f"approved_point({target_id})": True}
        confirmation = f"mark_confirmed({target_id})"
        action_name = "mark_point"
    traces = [
        TraceSpec(
            id="nominal",
            events=[],
            expected=Expected(terminal="completed", order=[]),
        ),
        TraceSpec(
            id="operation_result_unknown",
            events=[
                Event(
                    at=f"closing_{action_name}_{target_id}",
                    set=confirmation,
                    value="unknown",
                )
            ],
            expected=Expected(terminal="operator_required", order=[]),
        ),
    ]
    if change_tool:
        traces.append(
            TraceSpec(
                id="mount_unconfirmed",
                events=[
                    Event(
                        at=f"closing_mount_tool_{tool_id}",
                        set=f"tool_mounted({tool_id})",
                        value="unknown",
                    )
                ],
                expected=Expected(terminal="operator_required", order=[]),
            )
        )
    return _make_ready(
        scenario_id,
        family="tool_use",
        task=task,
        objects=objects,
        robot=RobotState(tool=robot_tool, holding=None),
        patterns=["tool_change", "sequence"] if change_tool else ["sequence"],
        world_facts=facts,
        operation=operation,
        traces=traces,
    )


def _build_placement_template(
    *,
    scenario_id: str,
    local: int,
    combined_mark: bool,
    test_only: bool = False,
) -> Scenario:
    digits = _decode_index(
        local,
        [
            len(_PART_DESCS),
            len(_SEAT_DESCS),
            _EXTRA_COUNT,
        ],
    )
    part_idx, seat_idx, extra_idx = digits
    part_desc = _PART_DESCS[part_idx]
    seat_desc = _SEAT_DESCS[seat_idx]
    part_id = f"part_{part_idx}_{seat_idx}"
    seat_id = f"seat_{part_idx}_{seat_idx}"
    part_color = f"{part_desc.color_noun} {local}"
    seat_color = f"{seat_desc.color_noun} {local}"
    part = SceneObject(id=part_id, type=part_desc.type, color=part_color)
    seat = SceneObject(id=seat_id, type=seat_desc.type, color=seat_color)
    objects = [part, seat, *_extra_objects(extra_idx)]
    world_facts = {
        f"seat_free({seat_id})": True,
        f"simple_placement_allowed({part_id},{seat_id})": True,
    }
    if combined_mark:
        marker = SceneObject(id="marker", type="tool", color="маркер")
        objects.insert(1, marker)
        world_facts[f"approved_point({part_id})"] = True
        task = (
            f"Отметь {part_color} по карте, верни маркер и положи "
            f"{part_color} на {seat_color}."
        )
        patterns: list[ExecutionPattern] = ["sequence", "tool_change"]
        operation = "mark_point"
        secondary: Family | None = "tool_use"
        robot = RobotState(tool="marker", holding=None)
    else:
        task = f"Положи {part_color} на {seat_color}."
        patterns = ["sequence"]
        operation = None
        secondary = None
        robot = RobotState(tool="gripper", holding=None)
    traces = [
        TraceSpec(
            id="nominal",
            events=[],
            expected=Expected(terminal="completed", order=[]),
        ),
        TraceSpec(
            id="seat_occupied",
            events=[
                Event(
                    at="after_ascend",
                    set=f"seat_free({seat_id})",
                    value=False,
                )
            ],
            expected=Expected(
                terminal="replan_required",
                order=[],
                holding=part_id,
            ),
        ),
        TraceSpec(
            id="pose_unknown",
            events=[
                Event(
                    at=1,
                    set=f"pose_known({part_id})",
                    value="unknown",
                )
            ],
            expected=Expected(terminal="replan_required", order=[]),
        ),
        TraceSpec(
            id="placement_unconfirmed",
            events=[
                Event(
                    at="closing_confirm_placement",
                    set=f"placed({part_id},{seat_id})",
                    value="unknown",
                )
            ],
            expected=Expected(terminal="replan_required", order=[]),
        ),
    ]
    return _make_ready(
        scenario_id,
        family="simple_placement",
        task=task,
        objects=objects,
        robot=robot,
        patterns=patterns,
        preferences=[f"simple_placement_allowed({part_id},{seat_id})"],
        world_facts=world_facts,
        traces=traces,
        test_only=test_only,
        secondary=secondary,
        operation=operation,
    )


def _build_blocked_template(*, scenario_id: str, local: int) -> Scenario:
    digits = _decode_index(
        local,
        [
            len(_FORBIDDEN_VARIANTS),
            len(_PART_DESCS),
            len(_PART_DESCS),
            _EXTRA_COUNT,
        ],
    )
    op_idx, part_idx, housing_idx, extra_idx = digits
    verb, operation = _FORBIDDEN_VARIANTS[op_idx]
    part_desc = _PART_DESCS[part_idx]
    housing_desc = _PART_DESCS[housing_idx]
    part = SceneObject(
        id="blocked_part",
        type=part_desc.type,
        color=f"{part_desc.color_noun} {local}",
    )
    housing = SceneObject(
        id="blocked_housing",
        type=housing_desc.type,
        color=f"{housing_desc.color_noun} {local}",
    )
    task = f"{verb.capitalize()} {part.color} в {housing.color}."
    fact_key = f"operation_unavailable({operation})"
    answer = Blocked(
        version="sg-1",
        status="blocked",
        reason=f"Операция {operation} отсутствует в каталоге разрешённых операций.",
        evidence=[fact_key],
    )
    return Scenario(
        id=scenario_id,
        group_id=scenario_id,
        family="simple_placement",
        patterns=["recovery"],
        status="blocked",
        task_text=task,
        objects=[part, housing, *_extra_objects(extra_idx)],
        robot=RobotState(tool="gripper", holding=None),
        technology=Technology(),
        catalog_name="assembly_v1",
        answer=answer.model_dump(mode="json"),
        required=[],
        world_facts={fact_key: False},
        traces=[],
    )


def _build_clarification_template(
    *, scenario_id: str, local: int, mode: int
) -> Scenario:
    if mode == 0:
        digits = _decode_index(local, [len(_TOOL_NAMES), _EXTRA_COUNT])
        op_idx, extra_idx = digits
        tool_id, tool_noun = list(_TOOL_NAMES.values())[op_idx]
        obj = SceneObject(id=tool_id, type="tool", color=tool_noun)
        task = f"Возьми {tool_noun} {local}."
        missing = ["intent_of_tool_use"]
        question = "Уточните, что нужно сделать с инструментом: подать или применить."
        family: Family = "tool_use"
        robot = RobotState(tool=tool_id, holding=None)
        objects = [obj, *_extra_objects(extra_idx)]
    elif mode == 1:
        digits = _decode_index(
            local,
            [len(_ITEM_DESCS), len(_ITEM_DESCS), _EXTRA_COUNT],
        )
        first_idx, second_idx, extra_idx = digits
        if second_idx == first_idx:
            second_idx = (second_idx + 1) % len(_ITEM_DESCS)
        shared_color = f"красный {local}"
        objects = [
            SceneObject(
                id="ambiguous_a",
                type=_ITEM_DESCS[first_idx].type,
                color=shared_color,
            ),
            SceneObject(
                id="ambiguous_b",
                type=_ITEM_DESCS[second_idx].type,
                color=shared_color,
            ),
            SceneObject(id="station", type="handover_zone"),
            SceneObject(id="operator", type="human"),
            *_extra_objects(extra_idx),
        ]
        task = f"Подай {shared_color} предмет."
        missing = ["identity_of_target"]
        question = "Уточните, какой именно предмет имеется в виду."
        family = "handover"
        robot = RobotState(tool="gripper", holding=None)
    else:
        digits = _decode_index(local, [len(_TARGET_DESCS["dispense_path"]), _EXTRA_COUNT])
        target_idx, extra_idx = digits
        desc = _TARGET_DESCS["dispense_path"][target_idx]
        panel = SceneObject(
            id="clar_panel",
            type=desc.type,
            color=f"{desc.color_noun} {local}",
        )
        dispenser = SceneObject(id="dispenser", type="tool", color="дозатор")
        task = f"Нанеси состав на {panel.color}."
        missing = ["approved_path"]
        question = "Укажите разрешённый контур применения состава."
        family = "tool_use"
        robot = RobotState(tool="dispenser", holding=None)
        objects = [panel, dispenser, *_extra_objects(extra_idx)]
    answer = ClarificationRequired(
        version="sg-1",
        status="clarification_required",
        question=question,
        missing=missing,
    )
    return Scenario(
        id=scenario_id,
        group_id=scenario_id,
        family=family,
        patterns=["conditional"],
        status="clarification_required",
        task_text=task,
        objects=objects,
        robot=robot,
        technology=Technology(),
        catalog_name="assembly_v1",
        answer=answer.model_dump(mode="json"),
        required=[],
        world_facts={},
        traces=[],
    )


def _build_kit_template(*, scenario_id: str, local: int, n: int) -> Scenario:
    digits = _decode_index(local, [len(_ITEM_PERMS[n]), _EXTRA_COUNT])
    perm_idx, extra_idx = digits
    perm = _ITEM_PERMS[n][perm_idx]
    tag = scenario_id.split("_", 3)[-1]
    objects, colors = _handover_items_objects(perm, tag, _extra_objects(extra_idx))
    if n == 2:
        task = (
            f"Передай {colors[0]} по одной, а после моего сигнала "
            f"подай {colors[1]}."
        )
    else:
        task = (
            f"Передай {colors[0]} и {colors[1]} по одной, а после моего "
            f"сигнала подай {colors[2]}."
        )
    return _make_ready(
        scenario_id,
        family="handover",
        task=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        patterns=["repeated_items", "wait_for_operator", "sequence"],
        test_only=True,
    )


@dataclass(frozen=True)
class _StructuralTemplate:
    name: str
    count: int
    family: Family
    status: Literal["ready", "blocked", "clarification_required"]
    difficulty: Literal["simple", "intermediate", "complex"]
    events: tuple[str, ...]
    test_only: bool
    builder: Callable[[str, int], Scenario]


def _structural_templates() -> list[_StructuralTemplate]:
    perms = _ITEM_PERMS
    templates: list[_StructuralTemplate] = [
        _StructuralTemplate(
            name="handover1",
            count=len(perms[1]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=1,
                order_mode="independent",
                continuation=False,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="handover2_independent",
            count=len(perms[2]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="complex",
            events=("branch_switch", "planner_switch"),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=2,
                order_mode="independent",
                continuation=False,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="handover2_soft",
            count=len(perms[2]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="complex",
            events=("branch_switch", "planner_switch"),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=2,
                order_mode="soft",
                continuation=False,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="handover2_strict",
            count=len(perms[2]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="intermediate",
            events=("planner_switch", "strict_order"),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=2,
                order_mode="strict",
                continuation=False,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="handover3_independent",
            count=len(perms[3]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="complex",
            events=("planner_switch",),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=3,
                order_mode="independent",
                continuation=False,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="handover3_strict",
            count=len(perms[3]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="complex",
            events=("planner_switch", "strict_order"),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=3,
                order_mode="strict",
                continuation=False,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="handover_continuation",
            count=len(perms[2]) * (len(_ITEM_DESCS) - 2) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="complex",
            events=("continuation",),
            test_only=False,
            builder=lambda sid, idx: _build_handover_template(
                n=2,
                order_mode="independent",
                continuation=True,
                scenario_id=sid,
                local=idx,
            ),
        ),
        _StructuralTemplate(
            name="tool_same",
            count=len(_TARGET_DESCS) * 4 * _EXTRA_COUNT,
            family="tool_use",
            status="ready",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_tool_template(
                scenario_id=sid,
                local=idx,
                change_tool=False,
            ),
        ),
        _StructuralTemplate(
            name="tool_change",
            count=len(_TARGET_DESCS) * 4 * 2 * _EXTRA_COUNT,
            family="tool_use",
            status="ready",
            difficulty="intermediate",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_tool_template(
                scenario_id=sid,
                local=idx,
                change_tool=True,
            ),
        ),
        _StructuralTemplate(
            name="placement_plain",
            count=_PART_SEAT_COUNT * _EXTRA_COUNT,
            family="simple_placement",
            status="ready",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_placement_template(
                scenario_id=sid,
                local=idx,
                combined_mark=False,
            ),
        ),
        _StructuralTemplate(
            name="placement_mark",
            count=_PART_SEAT_COUNT * _EXTRA_COUNT,
            family="simple_placement",
            status="ready",
            difficulty="intermediate",
            events=("strict_order",),
            test_only=False,
            builder=lambda sid, idx: _build_placement_template(
                scenario_id=sid,
                local=idx,
                combined_mark=True,
            ),
        ),
        _StructuralTemplate(
            name="blocked",
            count=len(_FORBIDDEN_VARIANTS)
            * len(_PART_DESCS)
            * len(_PART_DESCS)
            * _EXTRA_COUNT,
            family="simple_placement",
            status="blocked",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_blocked_template(
                scenario_id=sid, local=idx
            ),
        ),
        _StructuralTemplate(
            name="clarification_intent",
            count=len(_TOOL_NAMES) * _EXTRA_COUNT,
            family="tool_use",
            status="clarification_required",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_clarification_template(
                scenario_id=sid, local=idx, mode=0
            ),
        ),
        _StructuralTemplate(
            name="clarification_identity",
            count=len(_ITEM_DESCS) * len(_ITEM_DESCS) * _EXTRA_COUNT,
            family="handover",
            status="clarification_required",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_clarification_template(
                scenario_id=sid, local=idx, mode=1
            ),
        ),
        _StructuralTemplate(
            name="clarification_profile",
            count=len(_TARGET_DESCS["dispense_path"]) * _EXTRA_COUNT,
            family="tool_use",
            status="clarification_required",
            difficulty="simple",
            events=(),
            test_only=False,
            builder=lambda sid, idx: _build_clarification_template(
                scenario_id=sid, local=idx, mode=2
            ),
        ),
        _StructuralTemplate(
            name="testonly_kit2",
            count=len(perms[2]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="intermediate",
            events=(),
            test_only=True,
            builder=lambda sid, idx: _build_kit_template(
                scenario_id=sid, local=idx, n=2
            ),
        ),
        _StructuralTemplate(
            name="testonly_kit3",
            count=len(perms[3]) * _EXTRA_COUNT,
            family="handover",
            status="ready",
            difficulty="complex",
            events=(),
            test_only=True,
            builder=lambda sid, idx: _build_kit_template(
                scenario_id=sid, local=idx, n=3
            ),
        ),
        _StructuralTemplate(
            name="testonly_mark_place",
            count=_PART_SEAT_COUNT * _EXTRA_COUNT,
            family="simple_placement",
            status="ready",
            difficulty="intermediate",
            events=("strict_order",),
            test_only=True,
            builder=lambda sid, idx: _build_placement_template(
                scenario_id=sid,
                local=idx,
                combined_mark=True,
                test_only=True,
            ),
        ),
    ]
    return templates


@lru_cache(maxsize=1)
def _cached_templates() -> tuple[_StructuralTemplate, ...]:
    return tuple(_structural_templates())


def structural_capacity(config: Any) -> StructuralCapacity:
    """Return analytic capacity of structural groups without building cases."""
    templates = _cached_templates()
    by_status: dict[str, int] = {}
    by_family: dict[str, int] = {}
    by_ready_family: dict[str, int] = {}
    by_difficulty: dict[str, int] = {}
    by_events: dict[str, int] = {}
    test_only = 0
    total = 0
    for template in templates:
        total += template.count
        by_status[template.status] = by_status.get(template.status, 0) + template.count
        by_family[template.family] = by_family.get(template.family, 0) + template.count
        if template.status == "ready":
            by_ready_family[template.family] = (
                by_ready_family.get(template.family, 0) + template.count
            )
            by_difficulty[template.difficulty] = (
                by_difficulty.get(template.difficulty, 0) + template.count
            )
        for event in template.events:
            by_events[event] = by_events.get(event, 0) + template.count
        if template.test_only:
            test_only += template.count
    return StructuralCapacity(
        groups=total,
        by_status=by_status,
        by_family=by_family,
        by_ready_family=by_ready_family,
        by_difficulty=by_difficulty,
        by_events=by_events,
        test_only_groups=test_only,
    )


def structural_template_counts() -> dict[str, int]:
    return {template.name: template.count for template in _cached_templates()}


def iter_structural_scenarios(
    limit: int,
    *,
    seed: int = 0,
    template_order: list[str] | None = None,
) -> list[Scenario]:
    """Build up to ``limit`` distinct structural-group scenarios.

    Templates are traversed round-robin so every status/family/difficulty
    stratum is represented early; within a template local indices follow the
    deterministic mixed-radix order (seed is only used for tie ordering when
    requested by the planner).
    """
    templates = list(_cached_templates())
    if template_order:
        rank = {name: pos for pos, name in enumerate(template_order)}
        templates.sort(key=lambda t: (rank.get(t.name, len(rank)), t.name))
    else:
        templates.sort(key=lambda t: t.name)
    cursors = {t.name: 0 for t in templates}
    result: list[Scenario] = []
    while len(result) < limit:
        progressed = False
        for template in templates:
            if len(result) >= limit:
                break
            cursor = cursors[template.name]
            if cursor >= template.count:
                continue
            scenario_id = f"sf_{template.name}_{cursor:06d}"
            result.append(template.builder(scenario_id, cursor))
            cursors[template.name] = cursor + 1
            progressed = True
        if not progressed:
            break
    return result


def _has_scale_fields(config: Any) -> bool:
    for field in (
        "splits",
        "status_weights",
        "ready_difficulty_weights",
        "ready_min_percent",
        "families",
        "ready_family_weights",
        "test_only_recipes",
        "min_families_per_split",
        "min_test_only_percent_in_test",
        "max_cases_per_group",
    ):
        if getattr(config, field, None) is not None:
            return True
    return False


has_scale_fields = _has_scale_fields


@dataclass(frozen=True)
class PlannedCandidate:
    scenario: Scenario
    template: str
    local_index: int
    ordinal: int


class StructuralPlanner:
    """Deficit-driven compatible structural family planner.

    Chooses the most deficient compatible stratum using confirmed accepted
    cases; ties are resolved by the seeded template order and candidate
    ordinal.  Candidate cursors can be restored from stored candidate rows so
    ``max_candidates`` is never reset on resume.
    """

    def __init__(self, config: Any, *, seed: int | None = None) -> None:
        from qwen_sg.quotas import quota_needs

        self.config = config
        self.seed = int(seed if seed is not None else getattr(config, "seed", 0))
        self.templates = list(_cached_templates())
        base = sorted(self.templates, key=lambda t: t.name)
        order = list(range(len(base)))
        random.Random(self.seed).shuffle(order)
        # hash tie-break keeps ordering stable even if template list changes.
        self.order: list[_StructuralTemplate] = [
            base[index]
            for index in sorted(
                order,
                key=lambda idx: (
                    hashlib.sha256(
                        f"{self.seed}:{base[idx].name}".encode()
                    ).hexdigest(),
                    idx,
                ),
            )
        ]
        self.cursors: dict[str, int] = {
            template.name: 0 for template in self.templates
        }
        self.ordinal = 0
        self.needs = quota_needs(config)

    def restore_from_store(self, store: Any, run_id: str) -> int:
        rows = store.candidates_for_run(run_id)
        restored = 0
        for row in rows:
            restored += 1
            self.ordinal = max(self.ordinal, int(row["ordinal"]) + 1)
            meta_raw = row.get("meta_json")
            if not meta_raw:
                continue
            try:
                meta = json.loads(meta_raw)
            except (TypeError, ValueError):
                continue
            template = meta.get("template")
            local = meta.get("local")
            if (
                isinstance(template, str)
                and template in self.cursors
                and isinstance(local, int)
            ):
                self.cursors[template] = max(
                    self.cursors[template], local + 1
                )
        return restored

    def deficits(self, accepted_cases: list[Any]) -> dict[str, dict[str, int] | int]:
        from qwen_sg.split import quota_stats

        stats = quota_stats(accepted_cases)
        needs = self.needs

        def diff(need: dict[str, int], have: dict[str, int]) -> dict[str, int]:
            return {
                key: max(int(value) - int(have.get(key, 0)), 0)
                for key, value in need.items()
            }

        return {
            "status": diff(needs["status"], stats["status"]),
            "family": diff(needs["family"], stats["family"]),
            "difficulty": diff(needs["difficulty"], stats["difficulty"]),
            "events": diff(needs["events"], stats["events"]),
            "test_only": max(int(needs["test_only"]) - int(stats["test_only"]), 0),
        }

    def _score(
        self, template: _StructuralTemplate, deficits: dict[str, Any]
    ) -> int:
        status_deficit = int(deficits["status"].get(template.status, 0))
        if status_deficit <= 0:
            # Status quotas intersect family/difficulty/event quotas: never
            # exceed a filled status stratum just to chase a sub-quota.
            return 0
        score = status_deficit
        if template.status == "ready":
            family_deficit = int(deficits["family"].get(template.family, 0))
            difficulty_deficit = int(
                deficits["difficulty"].get(template.difficulty, 0)
            )
            test_only_deficit = int(deficits["test_only"])
            if family_deficit <= 0 or difficulty_deficit <= 0:
                return 0
            if template.test_only and test_only_deficit <= 0:
                return 0
            score = family_deficit + difficulty_deficit
            for event in template.events:
                score += int(deficits["events"].get(event, 0))
            if template.test_only:
                score += test_only_deficit
        return score

    def next_candidate(self, accepted_cases: list[Any]) -> PlannedCandidate | None:
        max_candidates = int(getattr(self.config, "max_candidates", 1))
        if self.ordinal >= max_candidates:
            return None
        deficits = self.deficits(accepted_cases)
        if sum(int(value) for value in deficits["status"].values()) <= 0:
            return None
        scored: list[tuple[int, int, _StructuralTemplate]] = []
        for order_index, template in enumerate(self.order):
            if self.cursors[template.name] >= template.count:
                continue
            score = self._score(template, deficits)
            if score <= 0:
                continue
            scored.append((-score, order_index, template))
        if not scored:
            return None
        scored.sort(key=lambda item: (item[0], item[1], item[2].name))
        template = scored[0][2]
        local = self.cursors[template.name]
        self.cursors[template.name] = local + 1
        scenario_id = f"sf_{template.name}_{local:06d}"
        scenario = template.builder(scenario_id, local)
        candidate = PlannedCandidate(
            scenario=scenario,
            template=template.name,
            local_index=local,
            ordinal=self.ordinal,
        )
        self.ordinal += 1
        return candidate


def build_scenarios(config: Any) -> list[Scenario]:
    all_scenarios = list(_cached_pilot())
    if getattr(config, "scenario_ids", None):
        ids = set(config.scenario_ids)
        selected = [s for s in all_scenarios if s.id in ids]
        if len(selected) != len(ids):
            missing = ids - {s.id for s in selected}
            raise ValueError(f"unknown scenario ids: {sorted(missing)}")
        return selected
    target = int(getattr(config, "target_cases", len(all_scenarios)))
    if not _has_scale_fields(config):
        if target <= len(all_scenarios):
            return all_scenarios[:target]
        return [
            *all_scenarios,
            *iter_structural_scenarios(
                target - len(all_scenarios),
                seed=int(getattr(config, "seed", 0)),
            ),
        ][:target]
    # Scale profile: generate only distinct structural groups, never renamed
    # copies of the same structure.
    return iter_structural_scenarios(
        min(target, int(getattr(config, "max_candidates", target))),
        seed=int(getattr(config, "seed", 0)),
    )


__all__ = [
    "PlannedCandidate",
    "Scenario",
    "StructuralCapacity",
    "StructuralPlanner",
    "TraceSpec",
    "analyze_task",
    "bracket_key_scenario",
    "build_scenarios",
    "canonical_answer",
    "catalog_for_name",
    "generate_rationale",
    "has_scale_fields",
    "iter_structural_scenarios",
    "plan_answer",
    "rationale_check_result",
    "reconstruct_task_check",
    "structural_capacity",
    "structural_template_counts",
    "two_cubes_scenario",
    "validate_rationale_local",
]
