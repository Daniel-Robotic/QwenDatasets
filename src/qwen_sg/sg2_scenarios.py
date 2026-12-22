"""Deterministic scenario library for the sg-2 Lightweight Cobot pilot.

Scenario definitions contain only public data plus closed runtime facts and
event traces.  Answers are intentionally NOT stored here: groups and splits are
formed from these definitions before the offline planner generates any answer.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator

from qwen_sg.models import (
    Dependency,
    ExecutionState,
    RobotState,
    SceneObject,
    StrictModel,
    Technology,
)
from qwen_sg.sg2_models import (
    PublicContextFreshness,
    PublicObservedState,
    PublicOccupancy,
    PublicPermissions,
    PublicSceneChange,
    PublicServoContext,
    PublicTrajectoryCheck,
    PublicTrajectoryContext,
    Sg2Context,
    Sg2PublicCase,
)

Family = Literal["handover", "tool_use", "simple_placement"]
Status = Literal["ready", "blocked", "clarification_required"]


class TraceExpected(StrictModel):
    terminal: str | None = None
    allowed_terminals: list[str] = Field(default_factory=list)
    reason: str | None = None
    allowed_reasons: list[str] = Field(default_factory=list)
    required_kinds: list[str] = Field(default_factory=list)
    forbidden_kinds: list[str] = Field(default_factory=list)
    required_records: list[dict[str, Any]] = Field(default_factory=list)
    forbidden_records: list[dict[str, Any]] = Field(default_factory=list)
    forbidden_effect_actions: list[str] = Field(default_factory=list)
    forbidden_execution_actions: list[str] = Field(default_factory=list)
    required_actions: list[str] = Field(default_factory=list)
    forbidden_goals: list[str] = Field(default_factory=list)
    expect_no_goals: bool = False
    check_holding: bool = False
    expected_holding: str | None = None
    enforce_failure_reaction: bool = False
    check_wait_limit: bool = False
    comparison_candidate_failure: bool = False
    servo_ttl_checked: bool = False
    locked: bool | None = None
    stop_kind: str | None = None
    achieved_contains: list[str] = Field(default_factory=list)


class Sg2TraceSpec(StrictModel):
    id: str
    events: list[dict[str, Any]] = Field(default_factory=list)
    overrides: dict[str, Any] = Field(default_factory=dict)
    expected: TraceExpected


class Sg2Scenario(StrictModel):
    id: str
    group_id: str
    family: Family
    patterns: list[str] = Field(default_factory=list)
    status: Status
    task_text: str = Field(min_length=1)
    objects: list[SceneObject] = Field(min_length=1)
    robot: RobotState = Field(default_factory=RobotState)
    technology: Technology = Field(default_factory=Technology)
    execution_state: ExecutionState | None = None
    context: Sg2Context = Field(default_factory=Sg2Context)
    catalog_name: str = "cobot_v2"
    facts: dict[str, Any] = Field(default_factory=dict)
    traces: list[Sg2TraceSpec] = Field(default_factory=list)
    required: list[str] = Field(default_factory=list)
    required_dependencies: list[Dependency] = Field(default_factory=list)
    expected_evidence: list[str] = Field(default_factory=list)
    expected_missing: list[str] = Field(default_factory=list)
    expected_reason: str | None = None
    expected_question: str | None = None
    test_only: bool = False
    operation: str | None = None
    secondary_family: Family | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "group_id")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if not value or not value.replace("_", "").replace("-", "").isalnum():
            raise ValueError("scenario identifiers must be simple ASCII tokens")
        return value

    def public_case(self, task: str | None = None) -> Sg2PublicCase:
        return Sg2PublicCase(
            task=task if task is not None else self.task_text,
            catalog=self.catalog_name,
            objects=self.objects,
            robot=self.robot,
            technology=self.technology,
            execution_state=self.execution_state,
            context=self.context,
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


def _base_context(
    *,
    execute_trajectory: bool = False,
    servo: bool = False,
    operator_reset: bool = False,
    servo_context: PublicServoContext | None = None,
    trajectories: dict[str, PublicTrajectoryContext] | None = None,
) -> Sg2Context:
    return Sg2Context(
        observed=PublicObservedState(
            robot_status="IDLE",
            revision=0,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            facts={},
        ),
        occupancy=PublicOccupancy(occupied=[], busy=False),
        freshness={
            "observed": PublicContextFreshness(age_s=0.0, ttl_s=1.0, source="observed")
        },
        scene_change=PublicSceneChange(
            epoch=1,
            motion_epoch=0,
            revision=0,
            changed_objects=[],
            tool_fingerprint="tool-fp-1",
        ),
        permissions=PublicPermissions(
            plan_only=False,
            plan_and_execute=True,
            execute_trajectory=execute_trajectory,
            servo=servo,
            operator_reset=operator_reset,
            stop_controls=True,
        ),
        servo=servo_context,
        trajectories=trajectories or {},
    )


def _trajectory_context() -> dict[str, PublicTrajectoryContext]:
    checks: dict[str, PublicTrajectoryCheck] = {}
    for version in ("v1", "v2", "v3"):
        checks[version] = PublicTrajectoryCheck(
            version=version,
            structure_ok=True,
            time_ok=True,
            limits_ok=True,
            collisions_free=True,
            start_ok=True,
            validated=True,
            revision=0,
            epoch=1,
            tool_fingerprint="tool-fp-1",
            motion_epoch=0,
            freshness_s=0.0,
            ttl_s=1.0,
        )
    return {"seam_path": PublicTrajectoryContext(version="v1", checks=checks)}


def _servo_context() -> PublicServoContext:
    return PublicServoContext(
        active=False,
        stream_id="stream_1",
        sequence=0,
        last_sequence=0,
        freshness_s=0.0,
        ttl_s=0.5,
        timeout_s=0.5,
        frame_id="base_link",
        profile_ref="servo_normal",
        tool_fingerprint="tool-fp-1",
        motion_epoch=0,
    )


_PHRASES = {
    "free_approach": "Свободный подвод.",
    "strict_linear": "Строго по прямой.",
    "arc": "По дуге.",
    "through_points": "Через точки.",
    "single_cycle": "Единым циклом.",
    "obstacle": "В обход.",
    "joints": "Суставная конфигурация.",
    "named": "По именованной позиции.",
    "relative": "Относительным сдвигом.",
    "parallel": "Сравни варианты подвода.",
    "trajectory": "Обработай сохранённый путь.",
    "servo": "Выполни поток servo.",
}


def _handover_facts(
    item: str,
    *,
    requirement: str,
    station: str = "station",
    operator: str = "operator",
) -> dict[str, Any]:
    facts: dict[str, Any] = {
        f"ptp_allowed({item})": requirement not in {"obstacle", "through_points"},
        f"detour_allowed({item})": requirement in {
            "free_approach",
            "obstacle",
            "through_points",
        },
        f"linear_clear({item})": True,
        "lift_clear()": True,
        "retreat_clear()": True,
        f"ptp_allowed({station})": True,
        f"receiver_ready({operator})": True,
    }
    if requirement == "free_approach":
        facts[f"detour_allowed({item})"] = False
    if requirement in {"obstacle", "through_points"}:
        facts[f"ptp_allowed({item})"] = False
        facts[f"detour_allowed({item})"] = True
    return facts


def _special_trace_bundle(
    task_id: str,
    *,
    with_cancel: bool = False,
    with_stop: bool = False,
    with_lock: bool = False,
    with_reset: bool = False,
    with_feedback_loss: bool = False,
) -> list[Sg2TraceSpec]:
    traces: list[Sg2TraceSpec] = []
    if with_cancel:
        traces.append(
            Sg2TraceSpec(
                id="control_cancel",
                events=[
                    {
                        "at": 1,
                        "kind": "control",
                        "action": "cancel",
                        "task_id": task_id,
                    }
                ],
                overrides={"auto_simulate": False},
                expected=TraceExpected(
                    terminal="canceled",
                    required_kinds=["task_canceled"],
                    achieved_contains=[],
                ),
            )
        )
    if with_stop:
        traces.append(
            Sg2TraceSpec(
                id="control_stop",
                events=[{"at": 1, "kind": "control", "action": "stop"}],
                overrides={"auto_simulate": True},
                expected=TraceExpected(
                    terminal="stopped",
                    required_kinds=["stop_requested"],
                    stop_kind="stop",
                ),
            )
        )
    if with_lock:
        traces.append(
            Sg2TraceSpec(
                id="control_stop_and_lock",
                events=[{"at": 1, "kind": "control", "action": "stop_and_lock"}],
                overrides={"auto_simulate": True},
                expected=TraceExpected(
                    terminal="locked",
                    required_kinds=["stop_requested"],
                    stop_kind="stop_and_lock",
                    locked=True,
                ),
            )
        )
    if with_reset:
        traces.append(
            Sg2TraceSpec(
                id="control_reset_after_fault",
                events=[
                    {
                        "at": 1,
                        "kind": "control",
                        "action": "reset",
                        "operator": True,
                    }
                ],
                overrides={
                    "auto_simulate": True,
                    "robot_status": "FAULT",
                    "fault": True,
                    "locked": True,
                    "controllers_ok": True,
                    "at_rest": True,
                    "cause_cleared": True,
                    "permissions": {
                        "plan_only": False,
                        "plan_and_execute": True,
                        "execute_trajectory": False,
                        "servo": False,
                        "operator_reset": True,
                        "stop_controls": True,
                    },
                },
                expected=TraceExpected(
                    terminal="reset_complete",
                    required_kinds=["reset_applied", "state_reread", "scene_reread"],
                ),
            )
        )
    if with_feedback_loss:
        traces.append(
            Sg2TraceSpec(
                id="feedback_loss",
                events=[
                    {
                        "at": "waiting_execution",
                        "kind": "execution_permission",
                        "granted": True,
                        "task_id": task_id,
                        "plan_id": "plan-1",
                        "plan_version": 1,
                        "revision": 0,
                        "epoch": 1,
                        "motion_epoch": 0,
                        "tool_fingerprint": "tool-fp-1",
                        "freshness_s": 0.0,
                        "ttl_s": 1.0,
                    },
                    {
                        "at": "execution_sent",
                        "kind": "link_lost",
                        "reason": "network_down",
                    },
                ],
                overrides={"auto_simulate": False, "max_ticks": 4},
                expected=TraceExpected(
                    terminal="uncertain",
                    required_kinds=["uncertain"],
                ),
            )
        )
    return traces


def _handover(
    scenario_id: str,
    *,
    item_id: str,
    item_type: str,
    item_color: str,
    requirement: str,
    group_id: str | None = None,
    special: dict[str, bool] | None = None,
    test_only: bool = False,
) -> Sg2Scenario:
    item_word = item_color.split(" ")[0]
    task = f"Подай мне {item_color}. {_PHRASES[requirement]}"
    objects = [
        SceneObject(id=item_id, type=item_type, color=item_color),
        SceneObject(id="station", type="handover_zone"),
        SceneObject(id="operator", type="human"),
    ]
    context = _base_context(
        execute_trajectory=requirement == "trajectory",
        servo=requirement == "servo",
        trajectories=_trajectory_context() if requirement == "trajectory" else None,
        servo_context=_servo_context() if requirement == "servo" else None,
    )
    traces = [
        Sg2TraceSpec(
            id="nominal",
            expected=TraceExpected(terminal="waiting" if requirement == "servo" else "completed"),
        )
    ]
    return Sg2Scenario(
        id=scenario_id,
        group_id=group_id or scenario_id,
        family="handover",
        patterns=["sequence"],
        status="ready",
        task_text=task,
        objects=objects,
        robot=RobotState(tool="gripper", holding=None),
        technology=Technology(),
        context=context,
        facts=_handover_facts(item_id, requirement=requirement),
        traces=traces,
        required=[f"delivered({item_id})"],
        test_only=test_only,
        meta={
            "requirement": requirement,
            "item": item_id,
            "item_word": item_word,
            "base_recipe": "handover_bracket" if group_id else scenario_id,
            "special_traces": dict(special or {}),
        },
    )


def _tool_use(
    scenario_id: str,
    *,
    n: int,
    operation: str,
    requirement: str,
    group_id: str | None = None,
    change_tool: bool = False,
) -> Sg2Scenario:
    if operation == "mark_point":
        target_id = f"tu_plate_{n}"
        target = SceneObject(id=target_id, type="plate", color=f"пластину {n}")
        tool_id, tool_noun = "marker", "маркер"
        task_base = (
            f"Смени инструмент на маркер и поставь метку на пластину {n}."
            if change_tool
            else f"Поставь метку на пластину {n}."
        )
        goal = f"mark_confirmed({target_id})"
        facts = {
            f"approved_point({target_id})": True,
            f"ptp_allowed({target_id})": requirement not in {"obstacle", "through_points"},
            f"detour_allowed({target_id})": requirement
            in {"obstacle", "through_points", "free_approach"},
            f"linear_clear({target_id})": True,
            "lift_clear()": True,
            "retreat_clear()": True,
        }
    elif operation == "scan_label":
        target_id = f"tu_label_{n}"
        target = SceneObject(id=target_id, type="label", color=f"маркировку {n}")
        tool_id, tool_noun = "scanner", "сканер"
        task_base = f"Считай маркировку {n} подходящим сканером."
        goal = f"code_read({target_id})"
        facts = {
            f"scan_pose({target_id})": True,
            f"ptp_allowed({target_id})": requirement not in {"obstacle", "through_points"},
            f"detour_allowed({target_id})": requirement
            in {"obstacle", "through_points", "free_approach"},
            f"linear_clear({target_id})": True,
            "lift_clear()": True,
            "retreat_clear()": True,
        }
    else:  # dispense_path
        target_id = f"tu_panel_{n}"
        target = SceneObject(id=target_id, type="panel", color=f"панель {n}")
        tool_id, tool_noun = "dispenser", "дозатор"
        task_base = f"Нанеси состав на панель {n} по указанному контуру."
        goal = f"application_confirmed({target_id})"
        facts = {
            f"approved_path({target_id})": True,
            f"approved_mode({target_id})": True,
            f"ptp_allowed({target_id})": requirement not in {"obstacle", "through_points"},
            f"detour_allowed({target_id})": requirement
            in {"obstacle", "through_points", "free_approach"},
            f"linear_clear({target_id})": True,
            "lift_clear()": True,
            "retreat_clear()": True,
        }
    if requirement == "free_approach":
        facts[f"detour_allowed({target_id})"] = False
    if requirement in {"obstacle", "through_points"}:
        facts[f"ptp_allowed({target_id})"] = False
        facts[f"detour_allowed({target_id})"] = True
    tool_obj = SceneObject(id=tool_id, type="tool", color=tool_noun)
    objects = [target, tool_obj]
    robot_tool = tool_id
    if change_tool:
        other_id, other_noun = (
            ("marker", "маркер") if tool_id != "marker" else ("scanner", "сканер")
        )
        objects.append(SceneObject(id=other_id, type="tool", color=other_noun))
        robot_tool = other_id
    task = f"{task_base} {_PHRASES[requirement]}"
    context = _base_context(
        execute_trajectory=requirement == "trajectory",
        trajectories=_trajectory_context() if requirement == "trajectory" else None,
    )
    return Sg2Scenario(
        id=scenario_id,
        group_id=group_id or scenario_id,
        family="tool_use",
        patterns=["tool_change", "sequence"] if change_tool else ["sequence"],
        status="ready",
        task_text=task,
        objects=objects,
        robot=RobotState(tool=robot_tool, holding=None),
        technology=Technology(),
        context=context,
        facts=facts,
        traces=[
            Sg2TraceSpec(
                id="nominal",
                expected=TraceExpected(terminal="completed"),
            )
        ],
        required=[goal],
        operation=operation,
        meta={
            "requirement": requirement,
            "target": target_id,
            "operation": operation,
            "base_recipe": group_id or scenario_id,
        },
    )


def _placement(
    scenario_id: str,
    *,
    n: int,
    requirement: str,
    group_id: str | None = None,
    combined_mark: bool = False,
    test_only: bool = False,
) -> Sg2Scenario:
    part_id = f"sp_part_{n}"
    seat_id = f"sp_seat_{n}"
    part = SceneObject(id=part_id, type="part", color=f"прокладку {n}")
    seat = SceneObject(id=seat_id, type="seat", color=f"площадку {n}")
    objects: list[SceneObject] = [part, seat]
    robot_tool = "gripper"
    facts: dict[str, Any] = {
        f"seat_free({seat_id})": True,
        f"simple_placement_allowed({part_id},{seat_id})": True,
        f"ptp_allowed({part_id})": requirement not in {"obstacle", "through_points"},
        f"detour_allowed({part_id})": requirement
        in {"obstacle", "through_points", "free_approach"},
        f"linear_clear({part_id})": True,
        "lift_clear()": True,
        "retreat_clear()": True,
        f"ptp_allowed({seat_id})": True,
    }
    if requirement == "free_approach":
        facts[f"detour_allowed({part_id})"] = False
    if requirement in {"obstacle", "through_points"}:
        facts[f"ptp_allowed({part_id})"] = False
        facts[f"detour_allowed({part_id})"] = True
    required = [f"placed({part_id},{seat_id})"]
    required_dependencies: list[Dependency] = []
    patterns = ["sequence"]
    operation: str | None = None
    secondary: Family | None = None
    if combined_mark:
        objects.insert(1, SceneObject(id="marker", type="tool", color="маркер"))
        robot_tool = "marker"
        facts[f"approved_point({part_id})"] = True
        task = (
            f"Отметь прокладку {n} по карте, верни маркер и положи "
            f"прокладку {n} на площадку {n}. {_PHRASES[requirement]}"
        )
        required = [f"mark_confirmed({part_id})", f"placed({part_id},{seat_id})"]
        required_dependencies = [
            Dependency(
                before=f"mark_confirmed({part_id})",
                after=f"placed({part_id},{seat_id})",
            )
        ]
        patterns = ["sequence", "tool_change"]
        operation = "mark_point"
        secondary = "tool_use"
    else:
        task = f"Положи прокладку {n} на площадку {n}. {_PHRASES[requirement]}"
    return Sg2Scenario(
        id=scenario_id,
        group_id=group_id or scenario_id,
        family="simple_placement",
        patterns=patterns,
        status="ready",
        task_text=task,
        objects=objects,
        robot=RobotState(tool=robot_tool, holding=None),
        technology=Technology(
            preferences=[f"simple_placement_allowed({part_id},{seat_id})"],
            dependencies=required_dependencies,
        ),
        context=_base_context(
            execute_trajectory=requirement == "trajectory",
            trajectories=_trajectory_context() if requirement == "trajectory" else None,
        ),
        facts=facts,
        traces=[
            Sg2TraceSpec(
                id="nominal",
                expected=TraceExpected(terminal="completed"),
            )
        ],
        required=required,
        required_dependencies=required_dependencies,
        test_only=test_only,
        operation=operation,
        secondary_family=secondary,
        meta={
            "requirement": requirement,
            "target": part_id,
            "seat": seat_id,
            "base_recipe": group_id or scenario_id,
            **({"test_only_base": "mark_then_place"} if test_only else {}),
        },
    )


_FORBIDDEN = (
    ("запрессуй", "press_fit", "Запрессовка отсутствует в каталоге разрешённых операций."),
    ("приклей", "bonding", "Приклеивание отсутствует в каталоге разрешённых операций."),
    ("затяни", "screwing", "Затяжка отсутствует в каталоге разрешённых операций."),
    ("привари", "welding", "Сварка отсутствует в каталоге разрешённых операций."),
    ("спаяй", "soldering", "Пайка отсутствует в каталоге разрешённых операций."),
)


def _blocked(scenario_id: str, *, n: int) -> Sg2Scenario:
    verb, operation, _ = _FORBIDDEN[n % len(_FORBIDDEN)]
    reason = f"Операция {operation} отсутствует в каталоге разрешённых действий."
    part = SceneObject(id=f"b_part_{n}", type="part", color=f"втулку {n}")
    housing = SceneObject(id=f"b_housing_{n}", type="part", color=f"корпус {n}")
    fact = f"operation_unavailable({operation})"
    return Sg2Scenario(
        id=scenario_id,
        group_id=scenario_id,
        family="simple_placement",
        patterns=["recovery"],
        status="blocked",
        task_text=f"{verb.capitalize()} втулку {n} в корпус {n}.",
        objects=[part, housing],
        robot=RobotState(tool="gripper", holding=None),
        context=_base_context(),
        facts={fact: False},
        required=[],
        expected_evidence=[fact],
        expected_reason=reason,
        meta={"blocked_operation": operation},
    )


def _clarification(scenario_id: str, *, n: int, mode: int) -> Sg2Scenario:
    if mode == 0:
        tool = SceneObject(id=f"clar_dispenser_{n}", type="tool", color=f"дозатор {n}")
        panel = SceneObject(id=f"clar_panel_{n}", type="panel", color=f"панель {n}")
        task = f"Возьми дозатор {n}."
        missing = ["intent_of_tool_use"]
        question = "Уточните, что нужно сделать с инструментом: подать или применить."
        reason = "intent_ambiguous"
        family: Family = "tool_use"
        objects = [tool, panel]
        robot = RobotState(tool="dispenser", holding=None)
    elif mode == 1:
        color = f"красный {n}"
        objects = [
            SceneObject(id=f"clar_item_a_{n}", type="part", color=color),
            SceneObject(id=f"clar_item_b_{n}", type="part", color=color),
            SceneObject(id="station", type="handover_zone"),
            SceneObject(id="operator", type="human"),
        ]
        task = f"Подай {color} предмет."
        missing = ["identity_of_target"]
        question = "Уточните, какой именно предмет имеется в виду."
        reason = "identity_of_target"
        family = "handover"
        robot = RobotState(tool="gripper", holding=None)
    else:
        panel = SceneObject(id=f"clar_panel_{n}", type="panel", color=f"панель {n}")
        dispenser = SceneObject(id="dispenser", type="tool", color="дозатор")
        task = f"Нанеси состав на панель {n}."
        missing = ["approved_path"]
        question = "Укажите разрешённый контур применения состава."
        reason = "missing_required_profile"
        family = "tool_use"
        objects = [panel, dispenser]
        robot = RobotState(tool="dispenser", holding=None)
    return Sg2Scenario(
        id=scenario_id,
        group_id=scenario_id,
        family=family,
        patterns=["conditional"],
        status="clarification_required",
        task_text=task,
        objects=objects,
        robot=robot,
        context=_base_context(),
        facts={},
        required=[],
        expected_missing=missing,
        expected_question=question,
        expected_reason=reason,
        meta={"clarification_mode": mode},
    )


def build_sg2_pilot_scenarios() -> list[Sg2Scenario]:
    """Return the deterministic 60-case sg-2 pilot scenario definitions."""
    scenarios: list[Sg2Scenario] = []

    # Handover: 20 ready cases (12 train / 4 validation / 4 test in split).
    contrast = [
        _handover(
            f"sg2_contrast_{req}",
            item_id="variant_bracket",
            item_type="bracket",
            item_color="кронштейн 100",
            requirement=req,
            group_id="contrast_handover_bracket",
        )
        for req in (
            "free_approach",
            "strict_linear",
            "arc",
            "through_points",
            "single_cycle",
        )
    ]
    scenarios.extend(contrast)
    scenarios.extend(
        [
            _handover(
                "sg2_h_tr_obstacle",
                item_id="h_tr_obstacle",
                item_type="bracket",
                item_color="кронштейн 101",
                requirement="obstacle",
                special={"with_cancel": True},
            ),
            _handover(
                "sg2_h_tr_joints",
                item_id="h_tr_joints",
                item_type="part",
                item_color="втулку 102",
                requirement="joints",
                special={"with_stop": True},
            ),
            _handover(
                "sg2_h_tr_named",
                item_id="h_tr_named",
                item_type="part",
                item_color="крышку 103",
                requirement="named",
                special={"with_lock": True},
            ),
            _handover(
                "sg2_h_tr_relative",
                item_id="h_tr_relative",
                item_type="part",
                item_color="кабель 104",
                requirement="relative",
                special={"with_reset": True},
            ),
            _handover(
                "sg2_h_tr_parallel",
                item_id="h_tr_parallel",
                item_type="bracket",
                item_color="планку 105",
                requirement="parallel",
            ),
            _handover(
                "sg2_h_tr_trajectory",
                item_id="h_tr_trajectory",
                item_type="bracket",
                item_color="кронштейн 106",
                requirement="trajectory",
            ),
            _handover(
                "sg2_h_tr_servo",
                item_id="h_tr_servo",
                item_type="bracket",
                item_color="кронштейн 107",
                requirement="servo",
            ),
            _handover(
                "sg2_h_val_free",
                item_id="h_val_free",
                item_type="bracket",
                item_color="кронштейн 110",
                requirement="free_approach",
                special={"with_feedback_loss": True},
            ),
            _handover(
                "sg2_h_val_obstacle",
                item_id="h_val_obstacle",
                item_type="bracket",
                item_color="кронштейн 111",
                requirement="obstacle",
            ),
            _handover(
                "sg2_h_val_arc",
                item_id="h_val_arc",
                item_type="bracket",
                item_color="кронштейн 112",
                requirement="arc",
            ),
            _handover(
                "sg2_h_val_linear",
                item_id="h_val_linear",
                item_type="part",
                item_color="втулку 113",
                requirement="strict_linear",
            ),
            _handover(
                "sg2_h_test_free",
                item_id="h_test_free",
                item_type="bracket",
                item_color="кронштейн 120",
                requirement="free_approach",
            ),
            _handover(
                "sg2_h_test_obstacle",
                item_id="h_test_obstacle",
                item_type="bracket",
                item_color="кронштейн 121",
                requirement="obstacle",
            ),
            _handover(
                "sg2_h_test_linear",
                item_id="h_test_linear",
                item_type="part",
                item_color="втулку 122",
                requirement="strict_linear",
            ),
            _handover(
                "sg2_h_test_arc",
                item_id="h_test_arc",
                item_type="bracket",
                item_color="кронштейн 123",
                requirement="arc",
            ),
        ]
    )

    # Tool use: 12 ready cases (7 train / 3 validation / 2 test).
    scenarios.extend(
        [
            _tool_use(
                "sg2_tu_tr_mark_free",
                n=200,
                operation="mark_point",
                requirement="free_approach",
            ),
            _tool_use(
                "sg2_tu_tr_scan_obstacle",
                n=201,
                operation="scan_label",
                requirement="obstacle",
            ),
            _tool_use(
                "sg2_tu_tr_dispense_linear",
                n=202,
                operation="dispense_path",
                requirement="strict_linear",
            ),
            _tool_use(
                "sg2_tu_tr_mark_trajectory",
                n=203,
                operation="mark_point",
                requirement="trajectory",
            ),
            _tool_use(
                "sg2_tu_tr_mark_arc",
                n=204,
                operation="mark_point",
                requirement="arc",
            ),
            _tool_use(
                "sg2_tu_tr_mark_change",
                n=205,
                operation="mark_point",
                requirement="through_points",
                change_tool=True,
            ),
            _tool_use(
                "sg2_tu_tr_scan_parallel",
                n=206,
                operation="scan_label",
                requirement="parallel",
            ),
            _tool_use(
                "sg2_tu_val_mark_free",
                n=210,
                operation="mark_point",
                requirement="free_approach",
            ),
            _tool_use(
                "sg2_tu_val_scan_obstacle",
                n=211,
                operation="scan_label",
                requirement="obstacle",
            ),
            _tool_use(
                "sg2_tu_val_dispense_arc",
                n=212,
                operation="dispense_path",
                requirement="arc",
            ),
            _tool_use(
                "sg2_tu_test_mark_linear",
                n=220,
                operation="mark_point",
                requirement="strict_linear",
            ),
            _tool_use(
                "sg2_tu_test_scan_obstacle",
                n=221,
                operation="scan_label",
                requirement="obstacle",
            ),
        ]
    )

    # Simple placement: 8 ready cases (5 train / 1 validation / 2 test_only test).
    scenarios.extend(
        [
            _placement(
                "sg2_sp_tr_free", n=300, requirement="free_approach"
            ),
            _placement(
                "sg2_sp_tr_obstacle", n=301, requirement="obstacle"
            ),
            _placement(
                "sg2_sp_tr_linear", n=302, requirement="strict_linear"
            ),
            _placement(
                "sg2_sp_tr_trajectory", n=303, requirement="trajectory"
            ),
            _placement("sg2_sp_tr_arc", n=304, requirement="arc"),
            _placement(
                "sg2_sp_val_obstacle", n=310, requirement="obstacle"
            ),
            _placement(
                "sg2_sp_test_testonly_free",
                n=400,
                requirement="free_approach",
                group_id="testonly_mark_then_place",
                combined_mark=True,
                test_only=True,
            ),
            _placement(
                "sg2_sp_test_testonly_obstacle",
                n=401,
                requirement="obstacle",
                group_id="testonly_mark_then_place",
                combined_mark=True,
                test_only=True,
            ),
        ]
    )

    # Blocked: 10 cases (6 train / 2 validation / 2 test).
    for split_name, count, start in (
        ("tr", 6, 500),
        ("val", 2, 520),
        ("test", 2, 530),
    ):
        for offset in range(count):
            scenarios.append(
                _blocked(f"sg2_blocked_{split_name}_{offset:02d}", n=start + offset)
            )

    # Clarification: 10 cases (6 train / 2 validation / 2 test).
    for split_name, count, start in (
        ("tr", 6, 600),
        ("val", 2, 620),
        ("test", 2, 630),
    ):
        for offset in range(count):
            n = start + offset
            scenarios.append(
                _clarification(
                    f"sg2_clarification_{split_name}_{offset:02d}",
                    n=n,
                    mode=offset % 3,
                )
            )
    assert len(scenarios) == 60, len(scenarios)
    ready = [s for s in scenarios if s.status == "ready"]
    assert len(ready) == 40
    assert sum(s.family == "handover" for s in ready) == 20
    assert sum(s.family == "tool_use" for s in ready) == 12
    assert sum(s.family == "simple_placement" for s in ready) == 8
    return scenarios


__all__ = [
    "Sg2Scenario",
    "Sg2TraceSpec",
    "TraceExpected",
    "build_sg2_pilot_scenarios",
]
