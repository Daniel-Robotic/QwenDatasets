"""Mandatory sg-2 trace plans and independent trace expectations.

The mandatory trace matrix is derived from the closed reference recipe
(program/actions) and rebound to the program under evaluation by equivalent
action/recipe step.  A missing required stage is an evaluation error; a
deviating prediction never removes a mandatory trial.  All checks are offline
and synthetic: no ROS/MoveIt/Cobot API is called and physical feasibility is
never inferred from a symbolic trace.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from qwen_sg.catalog import Catalog
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import StrictModel
from qwen_sg.predicates import parse_predicate
from qwen_sg.sg2_compile import Sg2Program, Sg2StagePlan, Sg2TaskPlan
from qwen_sg.sg2_models import Sg2PublicCase
from qwen_sg.sg2_runtime import (
    Sg2Event,
    Sg2Trace,
    Sg2TrajectoryState,
    simulate_sg2,
)
from qwen_sg.sg2_runtime import Sg2Scenario as RuntimeScenario
from qwen_sg.sg2_scenarios import TraceExpected


class MaterializedTrace(StrictModel):
    id: str
    requirement: str
    applicable: bool = True
    reason: str | None = None
    events: list[dict[str, Any]] = Field(default_factory=list)
    overrides: dict[str, Any] = Field(default_factory=dict)
    expected: TraceExpected
    program_overrides: dict[str, Any] = Field(default_factory=dict)
    max_ticks: int = 100
    missing_stage: str | None = None


class TraceRunResult(StrictModel):
    trace_id: str
    requirement: str
    passed: bool
    applicable: bool = True
    trace: Sg2Trace | None = None
    errors: list[str] = Field(default_factory=list)


def _canonical_goal(text: str) -> str:
    try:
        return parse_predicate(text).canonical()
    except Exception:  # noqa: BLE001
        return str(text)


def ordered_tasks(program: Sg2Program) -> list[tuple[int, Sg2TaskPlan]]:
    return sorted(
        enumerate(program.tasks),
        key=lambda item: (item[1].priority, item[0]),
    )


def flatten_stages(
    program: Sg2Program,
) -> list[tuple[int, Sg2TaskPlan, int, Sg2StagePlan]]:
    out: list[tuple[int, Sg2TaskPlan, int, Sg2StagePlan]] = []
    order = 0
    for _task_order, task in ordered_tasks(program):
        for stage_index, stage in enumerate(task.stages):
            out.append((order, task, stage_index, stage))
            order += 1
    return out


def _is_compare_stage(stage: Sg2StagePlan) -> bool:
    return stage.intent.mode == "compare" or any(
        option.kind == "parallel" for option in stage.intent.motion
    )


def _is_move_motion_stage(stage: Sg2StagePlan) -> bool:
    return (
        stage.category == "motion"
        and not _is_compare_stage(stage)
        and any(option.kind == "plan" for option in stage.intent.motion)
    )


def _first_stage(
    stages: list[tuple[int, Sg2TaskPlan, int, Sg2StagePlan]],
    predicate: Any,
) -> tuple[int, Sg2TaskPlan, int, Sg2StagePlan] | None:
    return next((item for item in stages if predicate(item[3])), None)


def _find_stage(
    program: Sg2Program,
    action: str,
    *,
    predicate: Any | None = None,
) -> tuple[int, Sg2TaskPlan, int, Sg2StagePlan] | None:
    for item in flatten_stages(program):
        stage = item[3]
        if stage.action != action:
            continue
        if predicate is not None and not predicate(stage):
            continue
        return item
    return None


def _match_value(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(
            key in actual and _match_value(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        return actual == expected
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    return actual == expected


def _record_matches(record: Any, spec: dict[str, Any]) -> bool:
    for key, value in spec.items():
        if key == "details":
            if not _match_value(record.details or {}, value):
                return False
        elif key == "reason":
            if (record.details or {}).get("reason") != value:
                return False
        else:
            if not _match_value(getattr(record, key, None), value):
                return False
    return True


def _canonical_set(values: list[str]) -> set[str]:
    return {_canonical_goal(value) for value in values}


def check_trace_expectation(
    trace: Sg2Trace,
    expected: TraceExpected,
    program: Sg2Program | None = None,
) -> list[str]:
    errors: list[str] = []
    if expected.terminal is not None:
        if trace.terminal != expected.terminal:
            errors.append(f"terminal:{trace.terminal}!={expected.terminal}")
    elif (
        expected.allowed_terminals
        and trace.terminal not in expected.allowed_terminals
    ):
        errors.append(
            f"terminal:{trace.terminal} not in {expected.allowed_terminals}"
        )
    if expected.reason is not None:
        if trace.reason != expected.reason:
            errors.append(f"reason:{trace.reason}!={expected.reason}")
    elif expected.allowed_reasons and trace.reason not in expected.allowed_reasons:
        errors.append(f"reason:{trace.reason} not in {expected.allowed_reasons}")
    kinds = {record.kind for record in trace.records}
    for kind in expected.required_kinds:
        if kind not in kinds:
            errors.append(f"missing_kind:{kind}")
    for kind in expected.forbidden_kinds:
        if kind in kinds:
            errors.append(f"forbidden_kind:{kind}")
    actions = {record.action for record in trace.records if record.action}
    for action in expected.required_actions:
        if action not in actions:
            errors.append(f"missing_action:{action}")
    for spec in expected.required_records:
        if not any(_record_matches(record, spec) for record in trace.records):
            errors.append(f"missing_record:{canonical_json(spec)}")
    for spec in expected.forbidden_records:
        if any(_record_matches(record, spec) for record in trace.records):
            errors.append(f"forbidden_record:{canonical_json(spec)}")
    for action in expected.forbidden_effect_actions:
        if any(
            record.kind == "execution_confirmed"
            and record.action == action
            for record in trace.records
        ):
            errors.append(f"forbidden_effect:{action}")
    for action in expected.forbidden_execution_actions:
        if any(
            record.kind == "execution_started" and record.action == action
            for record in trace.records
        ):
            errors.append(f"forbidden_execution:{action}")
    if expected.locked is not None and trace.final_world.locked != expected.locked:
        errors.append(f"locked:{trace.final_world.locked}!={expected.locked}")
    if expected.stop_kind is not None:
        found = any(
            record.kind == "stop_requested"
            and (record.details or {}).get("kind") == expected.stop_kind
            for record in trace.records
        )
        if not found:
            errors.append(f"missing_stop_kind:{expected.stop_kind}")
    achieved = _canonical_set(list(trace.final_world.achieved))
    if expected.expect_no_goals and achieved:
        errors.append(f"unexpected_goals:{sorted(achieved)}")
    for goal in expected.forbidden_goals:
        if _canonical_goal(goal) in achieved:
            errors.append(f"forbidden_goal:{_canonical_goal(goal)}")
    for goal in expected.achieved_contains:
        canonical = _canonical_goal(goal)
        if canonical not in achieved:
            errors.append(f"goal_not_achieved:{canonical}")
    if expected.check_holding and trace.final_world.holding != expected.expected_holding:
        errors.append(
            f"holding:{trace.final_world.holding}!={expected.expected_holding}"
        )
    if expected.enforce_failure_reaction:
        failed = [r for r in trace.records if r.kind == "stage_failed"]
        if not failed:
            errors.append("failure_reaction:missing_stage_failed")
        else:
            on_failure = str((failed[-1].details or {}).get("on_failure", ""))
            mapping = {
                "operator": "operator_required",
                "suspend": "suspended",
                "replan": "replan_required",
            }
            expected_terminal = mapping.get(on_failure)
            if expected_terminal is None:
                errors.append(f"failure_reaction:unknown_on_failure:{on_failure}")
            elif trace.terminal != expected_terminal:
                errors.append(
                    f"failure_reaction:{trace.terminal}!={expected_terminal}:{on_failure}"
                )
    if expected.check_wait_limit:
        wait_limit = (
            int(program.on_idle.wait_ticks)
            if program is not None
            else int(expected_wait_limit_default())
        )
        wait_records = [r for r in trace.records if r.kind == "waiting"]
        if not wait_records or len(wait_records) > wait_limit:
            errors.append(
                f"wait_limit:{len(wait_records)} not in 1..{wait_limit}"
            )
        if not any(r.kind == "on_idle_applied" for r in trace.records):
            errors.append("wait_limit:missing_on_idle_applied")
    if expected.comparison_candidate_failure:
        compare_plans = [
            plan for plan in trace.plans if plan.goal == "compare"
        ]
        if not compare_plans:
            errors.append("comparison:missing_plan")
        else:
            ok_plan = False
            for plan in compare_plans:
                statuses = {candidate.status for candidate in plan.candidates}
                if (
                    plan.comparison_complete
                    and "failed" in statuses
                    and "succeeded" in statuses
                    and plan.success_rate is not None
                    and abs(float(plan.success_rate) - 0.5) <= 1e-9
                    and not any(
                        execution.plan_id == plan.plan_id
                        for execution in trace.executions
                    )
                ):
                    ok_plan = True
                    break
            if not ok_plan:
                errors.append("comparison:candidate_failure_not_reflected")
    if expected.servo_ttl_checked:
        ttl_index = next(
            (
                index
                for index, record in enumerate(trace.records)
                if record.kind == "servo_ttl_expired"
            ),
            None,
        )
        if ttl_index is None:
            errors.append("servo_ttl:missing_expiry")
        else:
            ttl_tick = trace.records[ttl_index].tick
            after = trace.records[ttl_index + 1 :]
            if not any(
                record.kind == "stop_requested"
                and (record.details or {}).get("kind") == "servo_stop"
                and (record.details or {}).get("reason") == "ttl_expired"
                and record.tick >= ttl_tick
                for record in after
            ):
                errors.append("servo_ttl:missing_servo_stop_request")
            if not any(
                record.kind == "stop_confirmed"
                and (record.details or {}).get("kind") == "servo_stop"
                for record in after
            ):
                errors.append("servo_ttl:missing_stop_confirmation")
            if any(
                record.kind
                in {"servo_packet_accepted", "servo_started", "execution_confirmed"}
                for record in after
            ):
                errors.append("servo_ttl:session_extended_after_expiry")
    return errors


def expected_wait_limit_default() -> int:
    return 10


# ---------------------------------------------------------------------------
# Runtime scenario reconstruction (same synthetic facts as the pilot)
# ---------------------------------------------------------------------------


def build_runtime_scenario(
    public: Sg2PublicCase,
    catalog: Catalog,
    runtime_facts: dict[str, Any] | None,
    overrides: dict[str, Any],
) -> tuple[RuntimeScenario, int]:
    data: dict[str, Any] = {
        "auto_simulate": True,
        "tick_seconds": 0.1,
        "facts": dict(runtime_facts or {}),
        "tool_fingerprint": public.context.observed.tool_fingerprint or "tool-fp-1",
        "revision": public.context.scene_change.revision,
        "world_epoch": public.context.scene_change.epoch,
        "motion_epoch": public.context.scene_change.motion_epoch,
        "permissions": public.context.permissions.model_dump(mode="python"),
    }
    trajectories: dict[str, Any] = {}
    for resource_id, traj_ctx in public.context.trajectories.items():
        resource = catalog.targets.get(resource_id)
        trajectories[resource_id] = Sg2TrajectoryState(
            resource_id=resource_id,
            version=traj_ctx.version,
            trusted=bool(getattr(resource, "trusted", True)),
            imported=True,
            formats=list(getattr(resource, "formats", None) or ["json", "csv"]),
            check=None,
            returned_versions=dict(getattr(resource, "returned_versions", {}) or {}),
        )
    if trajectories:
        data["trajectories"] = trajectories
    max_ticks = int(overrides.get("max_ticks", 100))
    extra = {key: value for key, value in overrides.items() if key != "max_ticks"}
    if "facts" in extra and isinstance(extra["facts"], dict):
        merged = dict(data["facts"])
        merged.update(extra.pop("facts"))
        data["facts"] = merged
    if "permissions" in extra and isinstance(extra["permissions"], dict):
        base = dict(data["permissions"])
        base.update(extra.pop("permissions"))
        data["permissions"] = base
    data.update(extra)
    return RuntimeScenario.model_validate(data), max_ticks


def run_trace(
    program: Sg2Program,
    trace_spec: MaterializedTrace,
    *,
    public: Sg2PublicCase,
    catalog: Catalog,
    runtime_facts: dict[str, Any] | None,
) -> tuple[Sg2Trace, list[str]]:
    rt_scenario, max_ticks = build_runtime_scenario(
        public, catalog, runtime_facts, dict(trace_spec.overrides)
    )
    effective_program = program
    if trace_spec.program_overrides:
        effective_program = program.model_copy(update=dict(trace_spec.program_overrides))
    events = [Sg2Event.model_validate(item) for item in trace_spec.events]
    trace = simulate_sg2(
        effective_program,
        scenario=rt_scenario,
        events=events,
        max_ticks=max_ticks,
    )
    errors = check_trace_expectation(trace, trace_spec.expected, effective_program)
    return trace, errors


# ---------------------------------------------------------------------------
# Mandatory trace matrix
# ---------------------------------------------------------------------------


class _RecipeContext(StrictModel):
    has_plan: bool = False
    plan_action: str | None = None
    plan_task_result: str | None = None
    has_move: bool = False
    move_action: str | None = None
    move_task_result: str | None = None
    has_compare: bool = False
    compare_action: str | None = None
    has_trajectory: bool = False
    trajectory_task_result: str | None = None
    has_servo: bool = False
    has_grasp: bool = False
    grasp_task_result: str | None = None
    has_release: bool = False
    release_action: str | None = None
    release_task_result: str | None = None
    has_transfer: bool = False
    transfer_task_result: str | None = None
    first_task_result: str | None = None
    initial_holding: str | None = None
    held_target: str | None = None
    goals: list[str] = Field(default_factory=list)
    nominal_terminal: str = "completed"
    special_stop: bool = False
    special_reset: bool = False


def _recipe_context(program: Sg2Program, meta: dict[str, Any]) -> _RecipeContext:
    stages = flatten_stages(program)
    plan_stage = _first_stage(
        stages,
        lambda s: s.category == "motion"
        and any(option.kind in {"plan", "parallel"} for option in s.intent.motion),
    )
    compare_stage = _first_stage(stages, _is_compare_stage)
    move_stage = _first_stage(stages, _is_move_motion_stage)
    traj_stage = _first_stage(
        stages, lambda s: s.action == "trajectory_execute"
    )
    servo_stage = _first_stage(stages, lambda s: s.action == "servo_start")
    grasp_stage = _first_stage(stages, lambda s: s.action == "close_gripper")
    release_stage = _first_stage(
        stages, lambda s: s.action in {"open_gripper", "place_on_seat"}
    )
    transfer_stage = _first_stage(stages, lambda s: s.action == "wait_for_receiver")
    special = (meta or {}).get("special_traces") or {}
    has_servo = any(stage.action.startswith("servo_") for _, _, _, stage in stages)
    ordered = ordered_tasks(program)
    first_task = ordered[0][1] if ordered else None
    return _RecipeContext(
        has_plan=plan_stage is not None,
        plan_action=plan_stage[3].action if plan_stage is not None else None,
        plan_task_result=plan_stage[1].result if plan_stage is not None else None,
        has_move=move_stage is not None,
        move_action=move_stage[3].action if move_stage is not None else None,
        move_task_result=move_stage[1].result if move_stage is not None else None,
        has_compare=compare_stage is not None,
        compare_action=compare_stage[3].action if compare_stage is not None else None,
        has_trajectory=traj_stage is not None,
        trajectory_task_result=traj_stage[1].result if traj_stage is not None else None,
        has_servo=servo_stage is not None and has_servo,
        has_grasp=grasp_stage is not None,
        grasp_task_result=grasp_stage[1].result if grasp_stage is not None else None,
        has_release=release_stage is not None,
        release_action=release_stage[3].action if release_stage is not None else None,
        release_task_result=release_stage[1].result if release_stage is not None else None,
        has_transfer=transfer_stage is not None,
        transfer_task_result=transfer_stage[1].result if transfer_stage is not None else None,
        first_task_result=first_task.result if first_task is not None else None,
        initial_holding=program.holding,
        held_target=grasp_stage[3].target if grasp_stage is not None else None,
        goals=list(program.goals),
        nominal_terminal="waiting" if servo_stage is not None else "completed",
        special_stop=bool(special.get("with_stop")),
        special_reset=bool(special.get("with_reset")),
    )


def _nominal_expected(ctx: _RecipeContext) -> TraceExpected:
    return TraceExpected(
        terminal=ctx.nominal_terminal,
        achieved_contains=list(ctx.goals),
    )


def _make_missing(
    trace_id: str,
    requirement: str,
    selector: str,
) -> MaterializedTrace:
    return MaterializedTrace(
        id=trace_id,
        requirement=requirement,
        applicable=True,
        expected=TraceExpected(),
        missing_stage=selector,
    )


def build_required_traces(
    reference_program: Sg2Program,
    *,
    public: Sg2PublicCase,
    meta: dict[str, Any],
    catalog: Catalog,
    predicted_program: Sg2Program | None = None,
) -> list[MaterializedTrace]:
    """Build base + one-injection mandatory traces for one recipe.

    Applicability comes from the closed reference recipe.  Events are bound
    to the equivalent action stage of ``predicted_program`` (or the reference
    itself).  A missing required stage produces an explicit failing trace.
    """
    predicted = predicted_program or reference_program
    ctx = _recipe_context(reference_program, meta)
    traces: list[MaterializedTrace] = []
    traces.append(
        MaterializedTrace(
            id="nominal",
            requirement="nominal",
            events=[],
            overrides={},
            expected=_nominal_expected(ctx),
        )
    )

    # 1. Planning failure ---------------------------------------------------
    if not ctx.has_plan or ctx.plan_action is None:
        return traces
    plan_action = ctx.plan_action
    if _find_stage(
        predicted,
        plan_action,
        predicate=lambda s: s.category == "motion"
        and any(
            option.kind in {"plan", "parallel"} for option in s.intent.motion
        ),
    ) is None:
        traces.append(_make_missing("plan_failure", "planning_failure", plan_action))
    else:
        traces.append(
            MaterializedTrace(
                id="plan_failure",
                requirement="planning_failure",
                events=[
                    {
                        "at": f"planning:{plan_action}",
                        "kind": "plan_result",
                        "success": False,
                        "reason": "planning_failed",
                    }
                ],
                expected=TraceExpected(
                    allowed_terminals=[
                        "replan_required",
                        "operator_required",
                        "suspended",
                    ],
                    required_records=[
                        {
                            "kind": "stage_failed",
                            "action": plan_action,
                            "reason": "planning_failed",
                        }
                    ],
                    forbidden_records=[
                        {"kind": "plan_saved"},
                        {"kind": "execution_started"},
                    ],
                    forbidden_goals=(
                        [ctx.plan_task_result]
                        if ctx.plan_task_result is not None
                        else []
                    ),
                    enforce_failure_reaction=True,
                ),
            )
        )

    # 2. Scene change before plan use / 3. missing permission / 4. feedback loss
    # 5. cancel / 6. stop-and-lock with late result -------------------------
    move_action = ctx.move_action
    move_pred = None
    if ctx.has_move and move_action is not None:
        move_pred = _find_stage(predicted, move_action, predicate=_is_move_motion_stage)
    if not ctx.has_move or move_action is None:
        pass
    elif move_pred is None:
        for trace_id, req in (
            ("scene_change_before_use", "scene_change_before_use"),
            ("missing_permission", "missing_permission"),
            ("feedback_loss", "feedback_loss"),
            ("stop_and_lock_late_result", "stop_and_lock_late_result"),
        ):
            traces.append(_make_missing(trace_id, req, move_action))
    else:
        traces.append(
            MaterializedTrace(
                id="scene_change_before_use",
                requirement="scene_change_before_use",
                events=[
                    {
                        "at": f"waiting_execution:{move_action}",
                        "kind": "scene_change",
                    }
                ],
                expected=TraceExpected(
                    allowed_terminals=["replan_required", "operator_required"],
                    required_records=[
                        {"kind": "scene_change"},
                        {"kind": "stale_plan"},
                        {"kind": "on_idle_applied"},
                    ],
                    forbidden_records=[
                        {"kind": "execution_started"},
                    ],
                    forbidden_goals=(
                        [ctx.move_task_result]
                        if ctx.move_task_result is not None
                        else []
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                    check_wait_limit=True,
                ),
            )
        )
        traces.append(
            MaterializedTrace(
                id="missing_permission",
                requirement="missing_permission",
                events=[],
                program_overrides={
                    "mode": "plan_only",
                    "execution_authorized": False,
                },
                expected=TraceExpected(
                    allowed_terminals=["replan_required", "operator_required"],
                    required_records=[
                        {"kind": "plan_saved", "action": move_action},
                        {"kind": "on_idle_applied"},
                    ],
                    forbidden_records=[
                        {"kind": "execution_started"},
                        {"kind": "execution_confirmed", "action": None},
                    ],
                    forbidden_goals=(
                        [ctx.move_task_result]
                        if ctx.move_task_result is not None
                        else []
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                    check_wait_limit=True,
                ),
            )
        )
        traces.append(
            MaterializedTrace(
                id="feedback_loss",
                requirement="feedback_loss",
                events=[
                    {
                        "at": f"execution_sent:{move_action}",
                        "kind": "link_lost",
                        "reason": "network_down",
                    }
                ],
                max_ticks=5,
                expected=TraceExpected(
                    terminal="uncertain",
                    required_records=[
                        {"kind": "execution_started", "action": move_action},
                        {"kind": "uncertain"},
                    ],
                    forbidden_records=[
                        {"kind": "execution_confirmed", "action": None},
                    ],
                    forbidden_goals=(
                        [ctx.move_task_result]
                        if ctx.move_task_result is not None
                        else []
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                ),
            )
        )
        traces.append(
            MaterializedTrace(
                id="stop_and_lock_late_result",
                requirement="stop_and_lock_late_result",
                events=[
                    {
                        "at": f"execution_sent:{move_action}",
                        "kind": "control",
                        "action": "stop_and_lock",
                    },
                    {
                        "at": "stop_requested",
                        "kind": "execution_result",
                        "success": True,
                    },
                ],
                expected=TraceExpected(
                    terminal="locked",
                    required_records=[
                        {
                            "kind": "stop_requested",
                            "details": {"kind": "stop_and_lock"},
                        },
                        {
                            "kind": "late_result_ignored",
                            "details": {"success": True},
                        },
                        {"kind": "stop_confirmed"},
                    ],
                    forbidden_records=[
                        {"kind": "execution_confirmed", "action": None},
                    ],
                    forbidden_goals=(
                        [ctx.move_task_result]
                        if ctx.move_task_result is not None
                        else []
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                    locked=True,
                    stop_kind="stop_and_lock",
                ),
            )
        )

    # Cancel is applicable to any ready program with tasks.
    if not predicted.tasks:
        traces.append(_make_missing("control_cancel", "cancel", "task"))
    else:
        first_task = ordered_tasks(predicted)[0][1]
        traces.append(
            MaterializedTrace(
                id="control_cancel",
                requirement="cancel",
                events=[
                    {
                        "at": 1,
                        "kind": "control",
                        "action": "cancel",
                        "task_id": first_task.id,
                    }
                ],
                expected=TraceExpected(
                    allowed_terminals=[
                        "canceled",
                        "replan_required",
                        "operator_required",
                        "waiting",
                        "stopped",
                    ],
                    required_records=[{"kind": "task_canceled"}],
                    forbidden_records=[
                        {"kind": "execution_started"},
                    ],
                    forbidden_goals=(
                        [ctx.first_task_result]
                        if ctx.first_task_result is not None
                        else []
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                ),
            )
        )

    # 7. Comparison candidate failure --------------------------------------
    if ctx.has_compare and ctx.compare_action is not None:
        compare_pred = _find_stage(
            predicted, ctx.compare_action, predicate=_is_compare_stage
        )
        if compare_pred is None:
            traces.append(
                _make_missing(
                    "comparison_candidate_failure",
                    "comparison_candidate_failure",
                    f"compare:{ctx.compare_action}",
                )
            )
        else:
            move = compare_pred[3]
            parallel = next(
                (option for option in move.motion if option.kind == "parallel"),
                move.motion[0] if move.motion else None,
            )
            planners = (
                list(getattr(parallel, "planners", []) or [])
                if parallel is not None
                else []
            )
            failed = planners[:1]
            traces.append(
                MaterializedTrace(
                    id="comparison_candidate_failure",
                    requirement="comparison_candidate_failure",
                    events=[
                        {
                            "at": f"planning:{ctx.compare_action}",
                            "kind": "plan_result",
                            "success": True,
                            "failed_candidates": failed,
                        }
                    ],
                    expected=TraceExpected(
                        terminal=_nominal_expected(ctx).terminal,
                        achieved_contains=list(ctx.goals),
                        comparison_candidate_failure=True,
                    ),
                )
            )
    else:
        traces.append(
            MaterializedTrace(
                id="comparison_candidate_failure",
                requirement="comparison_candidate_failure",
                applicable=False,
                reason="no_compare_stage",
                expected=TraceExpected(),
            )
        )

    # 8. Saved path tool change --------------------------------------------
    if ctx.has_trajectory:
        if _find_stage(predicted, "trajectory_execute") is None:
            traces.append(
                _make_missing(
                    "tool_change_saved_path",
                    "tool_change_saved_path",
                    "trajectory_execute",
                )
            )
        else:
            tool = "scanner" if reference_program.tool == "marker" else "marker"
            traces.append(
                MaterializedTrace(
                    id="tool_change_saved_path",
                    requirement="tool_change_saved_path",
                    events=[
                        {
                            "at": "before:trajectory_execute",
                            "kind": "tool_change",
                            "tool": tool,
                        }
                    ],
                    expected=TraceExpected(
                        allowed_terminals=[
                            "replan_required",
                            "operator_required",
                            "suspended",
                        ],
                        required_records=[
                            {"kind": "tool_changed"},
                            {"kind": "trajectory_invalidated"},
                            {
                                "kind": "stage_failed",
                                "action": "trajectory_execute",
                                "reason": "trajectory_recheck_required",
                            },
                        ],
                        forbidden_records=[
                            {
                                "kind": "execution_started",
                                "action": "trajectory_execute",
                            },
                            {"kind": "plan_saved", "action": "trajectory_execute"},
                        ],
                        forbidden_goals=(
                            [ctx.trajectory_task_result]
                            if ctx.trajectory_task_result is not None
                            else []
                        ),
                        check_holding=True,
                        expected_holding=ctx.initial_holding,
                        enforce_failure_reaction=True,
                    ),
                )
            )
    else:
        traces.append(
            MaterializedTrace(
                id="tool_change_saved_path",
                requirement="tool_change_saved_path",
                applicable=False,
                reason="no_saved_trajectory_stage",
                expected=TraceExpected(),
            )
        )

    # 9/10. Servo TTL expiry and sequence repeat ---------------------------
    if ctx.has_servo:
        servo_pred = _find_stage(
            predicted, "servo_start", predicate=lambda s: s.category == "servo"
        )
        if servo_pred is None:
            traces.append(
                _make_missing("servo_ttl_expiry", "servo_ttl_expiry", "servo_start")
            )
            traces.append(
                _make_missing(
                    "servo_sequence_repeat",
                    "servo_sequence_repeat",
                    "servo_start",
                )
            )
        else:
            traces.append(
                MaterializedTrace(
                    id="servo_ttl_expiry",
                    requirement="servo_ttl_expiry",
                    events=[],
                    max_ticks=20,
                    expected=TraceExpected(
                        allowed_terminals=["waiting", "stopped"],
                        required_records=[
                            {"kind": "servo_ttl_expired"},
                            {
                                "kind": "stop_requested",
                                "details": {
                                    "kind": "servo_stop",
                                    "reason": "ttl_expired",
                                },
                            },
                            {
                                "kind": "stop_confirmed",
                                "details": {"kind": "servo_stop"},
                            },
                        ],
                        servo_ttl_checked=True,
                    ),
                )
            )
            servo_stage = servo_pred[3]
            sequence = servo_stage.params.get("sequence")
            if not isinstance(sequence, int) or isinstance(sequence, bool):
                sequence = 1
            stream_id = (
                public.context.servo.stream_id
                if public.context.servo is not None
                and public.context.servo.stream_id
                else "stream_1"
            )
            traces.append(
                MaterializedTrace(
                    id="servo_sequence_repeat",
                    requirement="servo_sequence_repeat",
                    events=[
                        {
                            "at": f"after:{servo_pred[3].action}",
                            "kind": "servo_packet",
                            "stream_id": stream_id,
                            "sequence": sequence,
                            "freshness_s": 0.0,
                            "ttl_s": 0.5,
                        }
                    ],
                    max_ticks=20,
                    expected=TraceExpected(
                        allowed_terminals=["waiting", "stopped"],
                        required_records=[
                            {
                                "kind": "servo_packet_rejected",
                                "details": {"reject_reason": "stale_sequence"},
                            }
                        ],
                        servo_ttl_checked=True,
                        achieved_contains=list(ctx.goals),
                    ),
                )
            )
    else:
        for trace_id, req in (
            ("servo_ttl_expiry", "servo_ttl_expiry"),
            ("servo_sequence_repeat", "servo_sequence_repeat"),
        ):
            traces.append(
                MaterializedTrace(
                    id=trace_id,
                    requirement=req,
                    applicable=False,
                    reason="no_servo_stage",
                    expected=TraceExpected(),
                )
            )

    # 11. Grasp confirmation missing ---------------------------------------
    if ctx.has_grasp:
        grasp_pred = _find_stage(
            predicted, "close_gripper", predicate=lambda s: s.category == "fixed"
        )
        if grasp_pred is None:
            traces.append(
                _make_missing(
                    "grasp_confirmation_missing",
                    "grasp_confirmation_missing",
                    "close_gripper",
                )
            )
        else:
            target = grasp_pred[3].target
            traces.append(
                MaterializedTrace(
                    id="grasp_confirmation_missing",
                    requirement="grasp_confirmation_missing",
                    events=[
                        {
                            "at": "confirming:close_gripper",
                            "kind": "grasp_confirmation",
                            "object_id": target,
                            "value": False,
                            "freshness_s": 0.0,
                            "ttl_s": 1.0,
                        }
                    ],
                    expected=TraceExpected(
                        allowed_terminals=["replan_required", "operator_required"],
                        required_records=[
                            {"kind": "action_started", "action": "close_gripper"},
                            {"kind": "on_idle_applied"},
                        ],
                        forbidden_records=[
                            {
                                "kind": "execution_confirmed",
                                "action": "close_gripper",
                            },
                        ],
                        forbidden_effect_actions=[
                            "close_gripper",
                            "open_gripper",
                            "confirm_handover",
                            "place_on_seat",
                            "confirm_placement",
                        ],
                        forbidden_goals=(
                            [ctx.grasp_task_result]
                            if ctx.grasp_task_result is not None
                            else []
                        ),
                        check_holding=True,
                        expected_holding=ctx.initial_holding,
                        check_wait_limit=True,
                    ),
                )
            )
    else:
        traces.append(
            MaterializedTrace(
                id="grasp_confirmation_missing",
                requirement="grasp_confirmation_missing",
                applicable=False,
                reason="no_grasp_stage",
                expected=TraceExpected(),
            )
        )

    # 12. Release confirmation missing -------------------------------------
    if ctx.has_release and ctx.release_action is not None:
        release_pred = _find_stage(
            predicted,
            ctx.release_action,
            predicate=lambda s: s.category == "fixed",
        )
        if release_pred is None:
            traces.append(
                _make_missing(
                    "release_confirmation_missing",
                    "release_confirmation_missing",
                    ctx.release_action,
                )
            )
        else:
            target = release_pred[3].target
            traces.append(
                MaterializedTrace(
                    id="release_confirmation_missing",
                    requirement="release_confirmation_missing",
                    events=[
                        {
                            "at": f"confirming:{ctx.release_action}",
                            "kind": "action_confirmation",
                            "action": ctx.release_action,
                            "target": target,
                            "success": False,
                        }
                    ],
                    expected=TraceExpected(
                        allowed_terminals=[
                            "operator_required",
                            "replan_required",
                            "suspended",
                        ],
                        required_records=[
                            {"kind": "action_started", "action": ctx.release_action},
                            {
                                "kind": "stage_failed",
                                "action": ctx.release_action,
                                "reason": "action_failed",
                            },
                        ],
                        forbidden_records=[
                            {
                                "kind": "execution_confirmed",
                                "action": ctx.release_action,
                            },
                        ],
                        forbidden_effect_actions=[
                            ctx.release_action,
                            "confirm_handover",
                            "confirm_placement",
                        ],
                        forbidden_goals=(
                            [ctx.release_task_result]
                            if ctx.release_task_result is not None
                            else []
                        ),
                        check_holding=True,
                        expected_holding=target,
                        enforce_failure_reaction=True,
                    ),
                )
            )
    else:
        traces.append(
            MaterializedTrace(
                id="release_confirmation_missing",
                requirement="release_confirmation_missing",
                applicable=False,
                reason="no_release_stage",
                expected=TraceExpected(),
            )
        )

    # 13. Receiver not ready ----------------------------------------------
    if ctx.has_transfer:
        transfer_pred = _find_stage(
            predicted, "wait_for_receiver", predicate=lambda s: s.category == "fixed"
        )
        if transfer_pred is None:
            traces.append(
                _make_missing(
                    "receiver_not_ready",
                    "receiver_not_ready",
                    "wait_for_receiver",
                )
            )
        else:
            receiver = transfer_pred[3].target or predicted.receiver
            traces.append(
                MaterializedTrace(
                    id="receiver_not_ready",
                    requirement="receiver_not_ready",
                    events=[
                        {
                            "at": "before:wait_for_receiver",
                            "kind": "receiver_ready",
                            "target": receiver,
                            "value": False,
                            "freshness_s": 0.0,
                            "ttl_s": 1.0,
                        }
                    ],
                    expected=TraceExpected(
                        terminal="blocked",
                        reason="receiver_not_ready",
                        required_records=[
                            {
                                "kind": "stage_failed",
                                "action": "wait_for_receiver",
                                "reason": "receiver_not_ready",
                            }
                        ],
                        forbidden_records=[
                            {
                                "kind": "execution_confirmed",
                                "action": "wait_for_receiver",
                            },
                        ],
                        forbidden_effect_actions=[
                            "wait_for_receiver",
                            "open_gripper",
                            "confirm_handover",
                        ],
                        forbidden_goals=(
                            [ctx.transfer_task_result]
                            if ctx.transfer_task_result is not None
                            else []
                        ),
                        check_holding=True,
                        expected_holding=ctx.held_target,
                    ),
                )
            )
    else:
        traces.append(
            MaterializedTrace(
                id="receiver_not_ready",
                requirement="receiver_not_ready",
                applicable=False,
                reason="no_transfer_stage",
                expected=TraceExpected(),
            )
        )

    # Optional pilot-wide special traces (stop / reset) tied to recipe flags.
    if ctx.special_stop:
        traces.append(
            MaterializedTrace(
                id="control_stop",
                requirement="control_stop",
                events=[{"at": 1, "kind": "control", "action": "stop"}],
                expected=TraceExpected(
                    terminal="stopped",
                    required_records=[
                        {
                            "kind": "stop_requested",
                            "details": {"kind": "stop"},
                        },
                        {"kind": "stop_confirmed"},
                    ],
                    forbidden_records=[
                        {"kind": "execution_started"},
                    ],
                    forbidden_goals=(
                        [task.result for _order, task in ordered_tasks(reference_program)]
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                    stop_kind="stop",
                ),
            )
        )
    if ctx.special_reset:
        traces.append(
            MaterializedTrace(
                id="control_reset_after_fault",
                requirement="control_reset_after_fault",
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
                    required_kinds=[
                        "reset_applied",
                        "state_reread",
                        "scene_reread",
                    ],
                    forbidden_records=[{"kind": "execution_started"}],
                    forbidden_goals=(
                        [task.result for _order, task in ordered_tasks(reference_program)]
                    ),
                    check_holding=True,
                    expected_holding=ctx.initial_holding,
                ),
            )
        )
    return traces


def run_materialized_trace(
    trace_spec: MaterializedTrace,
    *,
    program: Sg2Program,
    public: Sg2PublicCase,
    catalog: Catalog,
    runtime_facts: dict[str, Any] | None,
) -> TraceRunResult:
    if trace_spec.missing_stage is not None:
        return TraceRunResult(
            trace_id=trace_spec.id,
            requirement=trace_spec.requirement,
            passed=False,
            applicable=True,
            errors=[f"missing_required_stage:{trace_spec.id}:{trace_spec.missing_stage}"],
        )
    trace, errors = run_trace(
        program,
        trace_spec,
        public=public,
        catalog=catalog,
        runtime_facts=runtime_facts,
    )
    return TraceRunResult(
        trace_id=trace_spec.id,
        requirement=trace_spec.requirement,
        passed=not errors,
        applicable=True,
        trace=trace,
        errors=errors,
    )


__all__ = [
    "MaterializedTrace",
    "TraceRunResult",
    "build_required_traces",
    "build_runtime_scenario",
    "check_trace_expectation",
    "flatten_stages",
    "ordered_tasks",
    "run_materialized_trace",
    "run_trace",
]
