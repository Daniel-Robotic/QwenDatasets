from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sg2_runtime_support import (
    compile_plan_and_execute,
    compile_plan_only,
    event,
    fresh_trajectory_check,
    handover_program,
    permissions,
    scenario,
    sequence_bindings,
    sequence_motion,
    trajectory_public,
    trajectory_state,
)
from sg2_support import (
    base_answer,
    base_public,
    parse_and_compile,
    plan_stage,
    pose_plan,
    standard_bindings,
)

from qwen_sg.sg2_runtime import (
    Sg2Runtime,
    Sg2Trace,
    simulate_sg2,
)

# ---------------------------------------------------------------------------
# Acceptance, plan phases, plan_only and compare
# ---------------------------------------------------------------------------


def test_acceptance_202_only_accepts_without_effects() -> None:
    program = compile_plan_only()
    runtime = Sg2Runtime(program, scenario())
    before = runtime.world.model_dump()
    acceptance = runtime.accept_task("task_1")
    assert acceptance.accepted_code == 202
    assert acceptance.task_id == "task_1"
    assert runtime.tasks["task_1"].accepted is True
    assert runtime.active_plan is None
    assert runtime.execution is None
    assert runtime.world.holding == before["holding"]
    assert runtime.world.tool == before["tool"]
    assert runtime.world.measured_pose == before["measured_pose"]
    assert runtime.world.achieved == before["achieved"]
    record = runtime.records[-1]
    assert record.kind == "task_accepted"
    assert record.accepted_code == 202
    assert record.details.get("effects_applied") is False
    assert runtime.plans == []


def test_plan_only_plan_does_not_change_pose_grasp_tool_or_goals() -> None:
    program = compile_plan_only(on_idle={"wait_ticks": 4, "then": "replan"})
    trace = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=True, stage_goals={"task_1:0": "plan"}),
        max_ticks=20,
    )
    assert trace.terminal == "planned"
    assert trace.final_world.measured_pose is None
    assert trace.final_world.holding is None
    assert trace.final_world.tool == program.tool
    assert trace.final_world.achieved == []
    plan = trace.plans[0]
    assert plan.goal == "plan"
    assert plan.valid is True
    assert plan.plan_id
    assert plan.version == 1
    assert plan.task_id == "task_1"
    assert plan.trace_id != plan.plan_id
    assert trace.final_world.revision == 0
    assert trace.physical_feasibility == "not_evaluated"


def test_plan_goal_failure_does_not_auto_fallback_and_on_failure_applies() -> None:
    options = [
        pose_plan(when=[]),
        pose_plan(pipeline="ompl", planner="RRTConnect", when=[]),
    ]
    program = compile_plan_only(steps=[plan_stage(motion=options, on_failure="replan")])
    trace = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=False,
            stage_goals={"task_1:0": "plan"},
        ),
        events=[event(at="planning", kind="plan_result", task_id="task_1", stage_index=0, success=False)],
        max_ticks=10,
    )
    assert trace.terminal == "replan_required"
    assert trace.reason == "planning_failed"
    assert trace.plans == []
    assert not any(r.kind == "plan_saved" for r in trace.records)
    planning = [r for r in trace.records if r.kind == "planning_started"]
    assert len(planning) == 1
    assert planning[0].details["planner"] == "PTP"
    assert not any(r.planner == "RRTConnect" for r in trace.records)


def test_move_without_permission_waits_then_on_idle_replan_or_operator() -> None:
    program = compile_plan_only(on_idle={"wait_ticks": 3, "then": "replan"})
    trace = simulate_sg2(program, scenario=scenario(auto_simulate=True), max_ticks=20)
    assert trace.terminal == "replan_required"
    assert trace.reason == "on_idle_replan"
    assert trace.plans and trace.plans[0].goal == "move"
    assert trace.executions == []
    assert not any(r.kind == "execution_started" for r in trace.records)
    waiting = [r for r in trace.records if r.kind == "waiting"]
    assert waiting and waiting[0].details["waiting_reason"] == "external_execution_permission"
    assert trace.final_world.achieved == []
    assert trace.final_world.measured_pose is None
    assert len(waiting) <= 3

    operator_program = compile_plan_only(on_idle={"wait_ticks": 2, "then": "operator"})
    operator_trace = simulate_sg2(
        operator_program, scenario=scenario(auto_simulate=True), max_ticks=20
    )
    assert operator_trace.terminal == "operator_required"
    assert operator_trace.reason == "on_idle_operator"


def test_move_permission_result_fresh_feedback_confirms_only_then() -> None:
    program = compile_plan_only(on_idle={"wait_ticks": 6, "then": "replan"})
    events = [
        event(
            at="waiting_execution",
            kind="execution_permission",
            granted=True,
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        # Feedback arrives first and must not complete the step by itself.
        event(
            at=2,
            kind="feedback",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
            consistent=True,
            measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
            commanded_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
        ),
        # Result arrives later; together with fresh feedback it confirms.
        event(
            at=3,
            kind="execution_result",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            success=True,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
    ]
    trace = simulate_sg2(
        program, scenario=scenario(auto_simulate=False), events=events, max_ticks=20
    )
    assert trace.terminal == "completed"
    assert trace.final_world.achieved == ["available(bracket)"]
    assert trace.final_world.measured_pose == [0.4, 0.0, 0.5, 0.0, 0.0, 0.0]
    exec_started = [r for r in trace.records if r.kind == "execution_started"]
    assert len(exec_started) == 1
    exec_started = exec_started[0]
    assert exec_started.task_id == "task_1"
    assert exec_started.plan_id == "plan-1"
    assert exec_started.plan_version == 1
    assert exec_started.trace_id
    assert exec_started.trace_id not in {"task_1", "plan-1"}
    assert exec_started.epoch == 1


def test_compare_parallel_final_report_not_executable() -> None:
    parallel = {
        "kind": "parallel",
        "goal_type": "pose",
        "goal_ref": "approach_bracket",
        "planners": ["pilz/PTP", "ompl/RRTConnect"],
        "profile": "compare",
        "when": [],
    }
    public = base_public(
        permissions={
            "plan_only": True,
            "plan_and_execute": True,
            "execute_trajectory": False,
            "servo": False,
            "operator_reset": False,
            "stop_controls": True,
        }
    )
    program = parse_and_compile(
        base_answer(steps=[plan_stage(motion=[parallel])]),
        public,
        bindings=standard_bindings(),
    )
    trace = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            comparison_failures=["ompl/RRTConnect"],
        ),
        max_ticks=20,
    )
    assert trace.terminal == "planned"
    assert trace.executions == []
    assert trace.final_world.achieved == []
    assert trace.final_world.measured_pose is None
    plan = trace.plans[0]
    assert plan.goal == "compare"
    assert plan.valid is True
    assert plan.comparison_complete is True
    assert plan.success_rate == pytest.approx(0.5)
    failed = next(c for c in plan.candidates if c.pair_id == "ompl/RRTConnect")
    succeeded = next(c for c in plan.candidates if c.pair_id == "pilz/PTP")
    assert failed.status == "failed"
    assert failed.length_m is None
    assert succeeded.status == "succeeded"
    assert succeeded.length_m is not None and succeeded.length_m > 0
    assert not any(r.kind == "execution_started" for r in trace.records)

    # Parallel is forbidden for execution, even with an override.
    parallel_move = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            stage_goals={"task_1:0": "move"},
        ),
        max_ticks=20,
    )
    assert parallel_move.terminal in {"suspended", "blocked"}
    assert parallel_move.reason in {
        "parallel_only_for_compare",
        "parallel_execution_forbidden",
    }
    assert parallel_move.plans == []
    assert parallel_move.executions == []
    assert parallel_move.final_world.measured_pose is None


# ---------------------------------------------------------------------------
# Seven goal types and branch selection
# ---------------------------------------------------------------------------


def _seven_goal_cases() -> list[tuple[dict, object, str]]:
    bindings = standard_bindings()
    seq_bindings = sequence_bindings()
    cases: list[tuple[dict, object, str]] = [
        (
            {
                "kind": "plan",
                "goal_type": "joints",
                "goal_ref": "pre_work",
                "group": "iiwa",
                "pipeline": "pilz",
                "planner": "PTP",
                "profile": "normal",
                "when": [],
            },
            bindings,
            "joints",
        ),
        (
            {
                "kind": "plan",
                "goal_type": "named",
                "goal_ref": "work",
                "pipeline": "pilz",
                "planner": "PTP",
                "profile": "normal",
                "when": [],
            },
            bindings,
            "named",
        ),
        (pose_plan(), bindings, "pose"),
        (
            {
                "kind": "plan",
                "goal_type": "relative",
                "goal_ref": "relative_offset",
                "frame_id": "tcp",
                "pipeline": "pilz",
                "planner": "PTP",
                "profile": "normal",
                "when": [],
            },
            bindings,
            "relative",
        ),
        (
            {
                "kind": "plan",
                "goal_type": "cartesian",
                "goal_ref": "contour_part",
                "pipeline": "ompl",
                "planner": "RRTConnect",
                "profile": "normal",
                "when": [],
            },
            bindings,
            "cartesian",
        ),
        (
            {
                "kind": "plan",
                "goal_type": "circular",
                "goal_ref": "arc_end",
                "pipeline": "pilz",
                "planner": "CIRC",
                "profile": "normal",
                "center_ref": "arc_center",
                "when": [],
            },
            bindings,
            "circular",
        ),
        (sequence_motion(), seq_bindings, "sequence"),
    ]
    return cases


@pytest.mark.parametrize("motion,bindings,goal_type", _seven_goal_cases())
def test_seven_goal_types_appear_in_trace(motion, bindings, goal_type: str) -> None:
    program = compile_plan_only(
        steps=[plan_stage(motion=[motion])],
        bindings=bindings,
    )
    trace = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=True, stage_goals={"task_1:0": "plan"}),
        max_ticks=10,
    )
    assert trace.terminal == "planned"
    assert len(trace.plans) == 1
    plan = trace.plans[0]
    assert plan.goal == "plan"
    assert plan.goal_type == goal_type
    assert plan.goal_ref == motion["goal_ref"]
    assert plan.goal in {"plan", "compare"}
    assert trace.final_world.measured_pose is None
    if goal_type == "sequence":
        assert [segment.motion for segment in plan.segments] == ["ptp", "lin", "circ"]
        assert all(segment.blend == 0.0 for segment in plan.segments)


def test_branch_selection_uses_only_true_conditions_unknown_does_not_resolve() -> None:
    options = [
        pose_plan(planner="PTP", when=["ptp_allowed(bracket)"]),
        pose_plan(pipeline="ompl", planner="RRTConnect", when=["detour_allowed(bracket)"]),
    ]
    program = compile_plan_only(steps=[plan_stage(motion=options)])

    def run(facts: dict[str, object]):
        return simulate_sg2(
            program,
            scenario=scenario(
                auto_simulate=True,
                stage_goals={"task_1:0": "plan"},
                facts=facts,
            ),
            max_ticks=10,
        )

    false_ptp = run({"ptp_allowed(bracket)": False, "detour_allowed(bracket)": True})
    assert false_ptp.terminal == "planned"
    assert false_ptp.plans[0].planner == "RRTConnect"

    unknown_ptp = run({"ptp_allowed(bracket)": "unknown", "detour_allowed(bracket)": True})
    assert unknown_ptp.plans[0].planner == "RRTConnect"

    unknown_only = run(
        {"ptp_allowed(bracket)": "unknown", "detour_allowed(bracket)": "unknown"}
    )
    assert unknown_only.terminal == "suspended"
    assert unknown_only.reason == "no_feasible_branch"
    assert unknown_only.plans == []
    assert not any(r.kind == "plan_saved" for r in unknown_only.records)


def test_branch_first_true_is_selected_and_planning_failure_no_fallback() -> None:
    options = [
        pose_plan(planner="PTP", when=["ptp_allowed(bracket)"]),
        pose_plan(pipeline="ompl", planner="RRTConnect", when=["detour_allowed(bracket)"]),
    ]
    program = compile_plan_only(
        steps=[plan_stage(motion=options, on_failure="operator")],
    )
    first_true = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            stage_goals={"task_1:0": "plan"},
            facts={"ptp_allowed(bracket)": True, "detour_allowed(bracket)": True},
        ),
        max_ticks=10,
    )
    assert first_true.plans[0].planner == "PTP"

    failure = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=False,
            stage_goals={"task_1:0": "plan"},
            facts={"ptp_allowed(bracket)": True, "detour_allowed(bracket)": True},
        ),
        events=[
            event(
                at="planning",
                kind="plan_result",
                task_id="task_1",
                stage_index=0,
                success=False,
            )
        ],
        max_ticks=10,
    )
    assert failure.terminal == "operator_required"
    assert failure.reason == "planning_failed"
    assert failure.plans == []
    started = [r for r in failure.records if r.kind == "planning_started"]
    assert len(started) == 1 and started[0].details["planner"] == "PTP"
    assert not any(r.planner == "RRTConnect" for r in failure.records)


# ---------------------------------------------------------------------------
# Single owner, servo, concurrency and TTL
# ---------------------------------------------------------------------------


def test_single_owner_two_tasks_and_two_plans_not_concurrent() -> None:
    tasks = [
        {
            "id": "task_1",
            "after": [],
            "priority": 1,
            "when": [],
            "result": "available(bracket)",
            "steps": [plan_stage(motion=[pose_plan()])],
        },
        {
            "id": "task_2",
            "after": [],
            "priority": 2,
            "when": [],
            "result": "ptp_allowed(bracket)",
            "steps": [plan_stage(motion=[pose_plan()])],
        },
    ]
    program = compile_plan_only(
        tasks=tasks,
        result="available(bracket)",
        on_idle={"wait_ticks": 6, "then": "replan"},
    )
    # Goals must include both task results only if both are mandatory; use
    # dependency-free tasks with only the first mandatory goal by keeping goal
    # task reachable through task_1 and noting task_2 has no goal requirement
    # in sg-1/sg-2 (goals only need a producing task).
    events = [
        event(
            at="planning",
            kind="plan_result",
            task_id="task_1",
            stage_index=0,
            success=True,
        ),
        event(
            at="waiting_execution",
            kind="execution_permission",
            granted=True,
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        event(
            at=2,
            kind="plan_request",
            task_id="task_2",
        ),
    ]
    trace = simulate_sg2(
        program, scenario=scenario(auto_simulate=False), events=events, max_ticks=8
    )
    conflicts = [r for r in trace.records if r.kind == "single_owner_conflict"]
    assert conflicts, "second execution plan must be refused while owner is active"
    assert conflicts[0].task_id == "task_2"
    assert len([r for r in trace.records if r.kind == "plan_saved"]) == 1
    assert len([r for r in trace.records if r.kind == "execution_started"]) <= 1


def test_servo_active_blocks_new_execution_plan_and_second_control() -> None:
    program = compile_plan_only()
    runtime = Sg2Runtime(
        program,
        scenario(permissions=permissions(servo=True), auto_simulate=False),
    )
    runtime.enqueue_events(
        [
            event(
                at=1,
                kind="servo_start",
                stream_id="stream_1",
                sequence=1,
                timeout_s=0.5,
                ttl_s=0.5,
                freshness_s=0.0,
            ),
        ]
    )
    runtime.tick_once()
    assert runtime.servo.active is True
    assert runtime.servo.stream_id == "stream_1"
    runtime.enqueue_events(
        [
            event(
                at=2,
                kind="plan_request",
                task_id="task_1",
            ),
            event(
                at=2,
                kind="servo_start",
                stream_id="stream_2",
                sequence=1,
                timeout_s=0.5,
                ttl_s=0.5,
                freshness_s=0.0,
            ),
        ]
    )
    runtime.tick_once()
    assert not runtime.plans
    assert runtime.servo.stream_id == "stream_1"
    assert any(r.kind == "conflict" for r in runtime.records)
    # Control stop still has priority and is not blocked by servo ownership.
    runtime.enqueue_events([event(at=3, kind="control", action="servo_stop")])
    runtime.tick_once()
    assert runtime.stop_request is not None
    assert runtime.stop_request.kind == "servo_stop"


def test_servo_sequence_duplicate_stream_ttl_and_reconcile() -> None:
    program = compile_plan_only()
    runtime = Sg2Runtime(
        program,
        scenario(
            permissions=permissions(servo=True),
            auto_simulate=False,
            tick_seconds=0.1,
        ),
    )
    runtime.enqueue_events(
        [
            event(at=1, kind="servo_start", stream_id="stream_1", sequence=1, timeout_s=0.5, ttl_s=0.5, freshness_s=0.0),
            event(at=2, kind="servo_packet", stream_id="stream_1", sequence=2, freshness_s=0.0, ttl_s=0.5),
            # Duplicate/old sequence and stale sequence must not extend the session.
            event(at=3, kind="servo_packet", stream_id="stream_1", sequence=2, freshness_s=0.0, ttl_s=0.5),
            event(at=3, kind="servo_packet", stream_id="other_stream", sequence=3, freshness_s=0.0, ttl_s=0.5),
            event(at=4, kind="servo_packet", stream_id="stream_1", sequence=3, freshness_s=0.1, ttl_s=0.5),
        ]
    )
    for _ in range(4):
        runtime.tick_once()
    assert runtime.servo.active is True
    assert runtime.servo.last_sequence == 3
    assert runtime.servo.last_update_tick == 4
    rejected = [r for r in runtime.records if r.kind == "servo_packet_rejected"]
    assert len(rejected) >= 2
    assert {r.details.get("reject_reason") for r in rejected} >= {
        "stale_sequence",
        "stream_mismatch",
    }
    # Invalid TTL/timeout must be rejected at start.
    bad = Sg2Runtime(program, scenario(permissions=permissions(servo=True), auto_simulate=False))
    bad.enqueue_events(
        [event(at=1, kind="servo_start", stream_id="s", sequence=1, timeout_s=2.5, ttl_s=0.5, freshness_s=0.0)]
    )
    bad.tick_once()
    assert bad.servo.active is False
    assert any(r.kind == "servo_start_rejected" for r in bad.records)

    # Missed packets expire TTL -> common stop + reconcile required.
    for _ in range(12):
        if runtime.terminal is not None or runtime.stop_request is not None:
            break
        runtime.tick_once()
    assert runtime.stop_request is not None
    assert runtime.stop_request.kind == "servo_stop"
    assert runtime.stop_request.reason == "ttl_expired"
    assert runtime.servo.stop_requested is True
    phases = {r.phase for r in runtime.records if r.kind == "stop_phase"}
    assert {"STOPPING", "braking", "settling"}.issubset(phases)
    # Packets cannot revive or extend an expired session.
    runtime.enqueue_events(
        [event(at=runtime.tick + 1, kind="servo_packet", stream_id="stream_1", sequence=4, freshness_s=0.0, ttl_s=0.5)]
    )
    runtime.tick_once()
    assert any(
        r.kind == "servo_packet_rejected" and r.details.get("reject_reason") == "stop_in_progress"
        for r in runtime.records
    )
    runtime.enqueue_events(
        [
            event(
                at=runtime.tick + 1,
                kind="stop_confirmation",
                request_id=runtime.stop_request.request_id,
                stop_confirmed=True,
                stop_phase="stopped",
                robot_status="IDLE",
                locked=False,
                freshness_s=0.0,
                ttl_s=1.0,
                revision=runtime.world.revision,
                epoch=runtime.world.world_epoch,
                motion_epoch=runtime.world.motion_epoch,
                tool_fingerprint=runtime.world.tool_fingerprint,
            )
        ]
    )
    runtime.tick_once()
    assert runtime.stop_request.confirmed is True
    assert runtime.servo.active is False
    assert runtime.servo.reconcile_required is True
    runtime.enqueue_events(
        [
            event(
                at=runtime.tick + 1,
                kind="reconcile",
                stream_id="stream_1",
                success=True,
                revision=runtime.world.revision,
                epoch=runtime.world.world_epoch,
                motion_epoch=runtime.world.motion_epoch,
                tool_fingerprint=runtime.world.tool_fingerprint,
                freshness_s=0.0,
                ttl_s=1.0,
            )
        ]
    )
    runtime.tick_once()
    assert runtime.servo.reconcile_required is False
    assert any(r.kind == "servo_reconciled" for r in runtime.records)
    assert runtime.terminal == "stopped"


def test_cancel_only_target_task_stop_has_priority_over_queue_and_wait() -> None:
    tasks = [
        {
            "id": "task_1",
            "after": [],
            "priority": 1,
            "when": [],
            "result": "available(bracket)",
            "steps": [plan_stage(motion=[pose_plan()])],
        },
        {
            "id": "task_2",
            "after": [],
            "priority": 2,
            "when": [],
            "result": "ptp_allowed(bracket)",
            "steps": [plan_stage(motion=[pose_plan()])],
        },
    ]
    program = compile_plan_only(
        tasks=tasks,
        result="available(bracket)",
        on_idle={"wait_ticks": 10, "then": "replan"},
    )
    # Cancel task_2 only; task_1 keeps planning/waiting.
    trace_cancel = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=True, stage_goals={"task_1:0": "plan", "task_2:0": "plan"}),
        events=[event(at=1, kind="control", action="cancel", task_id="task_2")],
        max_ticks=20,
    )
    assert trace_cancel.terminal == "planned"
    assert trace_cancel.tasks["task_2"].status == "canceled"
    assert trace_cancel.tasks["task_1"].status == "planned"
    assert any(r.kind == "task_accepted" and r.task_id == "task_2" for r in trace_cancel.records)

    # Unexpected cancel target is refused without affecting the active task.
    trace_bad_cancel = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=True, stage_goals={"task_1:0": "plan", "task_2:0": "plan"}),
        events=[event(at=1, kind="control", action="cancel", task_id="ghost")],
        max_ticks=20,
    )
    assert trace_bad_cancel.terminal == "planned"
    assert trace_bad_cancel.tasks["task_1"].status == "planned"

    # Global stop interrupts waiting move and cancels the queued task; no on_idle retry.
    events = [
        event(at=2, kind="control", action="stop"),
        event(
            at=4,
            kind="stop_confirmation",
            request_id="stop-1",
            stop_confirmed=True,
            stop_phase="stopped",
            robot_status="IDLE",
            locked=False,
            freshness_s=0.0,
            ttl_s=1.0,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
        ),
    ]
    trace_stop = simulate_sg2(
        program, scenario=scenario(auto_simulate=False), events=events, max_ticks=8
    )
    assert trace_stop.terminal == "stopped"
    assert trace_stop.tasks["task_1"].status in {"stopped", "interrupted"}
    assert trace_stop.tasks["task_2"].status == "canceled"
    assert trace_stop.final_world.achieved == []
    assert not any(r.kind == "execution_started" for r in trace_stop.records)


# ---------------------------------------------------------------------------
# Stops, late results, reset and epochs
# ---------------------------------------------------------------------------


def test_stop_and_lock_before_result_late_success_does_not_unlock_or_advance() -> None:
    program = compile_plan_and_execute()
    events = [
        event(
            at="waiting_execution",
            kind="execution_permission",
            granted=True,
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        event(at="execution_sent", kind="control", action="stop_and_lock"),
        # Late success of the old task arrives after stop-and-lock.
        event(
            at=2,
            kind="execution_result",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            success=True,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        event(
            at=2,
            kind="feedback",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
            consistent=True,
            measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
        ),
    ]
    runtime = Sg2Runtime(program, scenario(auto_simulate=False))
    runtime.enqueue_events(events)
    for _ in range(4):
        runtime.tick_once()
    assert runtime.stop_request is not None
    assert runtime.stop_request.kind == "stop_and_lock"
    assert runtime.stop_request.confirmed is False
    assert runtime.world.locked is False or runtime.stop_request.pending
    assert runtime.terminal is None
    phases = [r.phase for r in runtime.records if r.kind == "stop_phase"]
    assert phases == ["STOPPING", "braking", "settling"]
    assert any(r.kind == "late_result_ignored" for r in runtime.records)
    assert runtime.final_goal_achieved("available(bracket)") is False
    assert runtime.execution is not None and runtime.execution.state in {"stopped", "interrupted", "sent"}

    runtime.enqueue_events(
        [
            event(
                at=5,
                kind="stop_confirmation",
                request_id=runtime.stop_request.request_id,
                stop_confirmed=True,
                stop_phase="stopped",
                robot_status="LOCKED",
                locked=True,
                freshness_s=0.0,
                ttl_s=1.0,
                revision=runtime.world.revision,
                epoch=runtime.world.world_epoch,
                motion_epoch=runtime.world.motion_epoch,
                tool_fingerprint=runtime.world.tool_fingerprint,
            )
        ]
    )
    runtime.tick_once()
    assert runtime.stop_request.confirmed is True
    assert runtime.world.locked is True
    assert runtime.world.robot_status == "LOCKED"
    assert runtime.terminal == "locked"
    assert runtime.final_goal_achieved("available(bracket)") is False
    assert not any(r.kind == "execution_confirmed" for r in runtime.records)


def test_stop_confirmation_requires_request_phase_freshness_and_consistent_state() -> None:
    program = compile_plan_only()
    base = Sg2Runtime(program, scenario(auto_simulate=False))
    # Unrequested stop confirmation is ignored.
    base.enqueue_events(
        [
            event(
                at=1,
                kind="stop_confirmation",
                request_id="stop-1",
                stop_confirmed=True,
                stop_phase="stopped",
                robot_status="IDLE",
                locked=False,
                freshness_s=0.0,
                ttl_s=1.0,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
            )
        ]
    )
    base.tick_once()
    assert base.stop_request is None
    assert base.terminal is None
    assert any(r.kind == "stop_confirmation_rejected" for r in base.records)

    def run_with_confirmation(**overrides):
        rt = Sg2Runtime(program, scenario(auto_simulate=False))
        rt.enqueue_events([event(at=1, kind="control", action="stop")])
        rt.tick_once()
        request_id = rt.stop_request.request_id
        data = {
            "at": 2,
            "kind": "stop_confirmation",
            "request_id": request_id,
            "stop_confirmed": True,
            "stop_phase": "stopped",
            "robot_status": "IDLE",
            "locked": False,
            "freshness_s": 0.0,
            "ttl_s": 1.0,
            "revision": rt.world.revision,
            "epoch": rt.world.world_epoch,
            "motion_epoch": rt.world.motion_epoch,
            "tool_fingerprint": rt.world.tool_fingerprint,
        }
        data.update(overrides)
        rt.enqueue_events([event(**data)])
        rt.tick_once()
        return rt

    for overrides in (
        {"stop_phase": "braking"},
        {"stop_confirmed": False},
        {"freshness_s": 2.0, "ttl_s": 1.0},
        {"robot_status": "LOCKED", "locked": False},
        {"robot_status": "IDLE", "locked": True},
        {"revision": 99},
        {"request_id": "wrong"},
    ):
        rt = run_with_confirmation(**overrides)
        assert rt.stop_request.confirmed is False, overrides
        assert rt.terminal is None, overrides
        assert any(r.kind == "stop_confirmation_rejected" for r in rt.records), overrides

    ok = run_with_confirmation()
    assert ok.stop_request.confirmed is True
    assert ok.terminal == "stopped"
    assert ok.world.robot_status == "IDLE"
    assert ok.world.locked is False


def test_protective_stop_is_tracked_separately_and_requires_operator_reset() -> None:
    program = compile_plan_and_execute()
    runtime = Sg2Runtime(program, scenario(auto_simulate=False))
    runtime.enqueue_events(
        [
            event(
                at="waiting_execution",
                kind="execution_permission",
                granted=True,
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
            )
        ]
    )
    runtime.tick_once()
    assert runtime.execution is not None
    runtime.enqueue_events([event(at=2, kind="protective_stop", reason="guard_open")])
    runtime.tick_once()
    assert runtime.world.protective_stop is True
    assert runtime.terminal == "fault"
    assert runtime.reason == "protective_stop"
    assert any(r.kind == "protective_stop" for r in runtime.records)
    assert runtime.stop_request is None or runtime.stop_request.kind != "stop_and_lock"
    # Ordinary stop confirmation must not clear a protective stop.
    runtime.enqueue_events(
        [
            event(
                at=3,
                kind="stop_confirmation",
                request_id="any",
                stop_confirmed=True,
                stop_phase="stopped",
                robot_status="IDLE",
                locked=False,
                freshness_s=0.0,
                ttl_s=1.0,
                revision=runtime.world.revision,
                epoch=runtime.world.world_epoch,
                motion_epoch=runtime.world.motion_epoch,
                tool_fingerprint=runtime.world.tool_fingerprint,
            )
        ]
    )
    runtime.tick_once()
    assert runtime.world.protective_stop is True
    assert runtime.terminal == "fault"


def test_fault_lock_reset_only_operator_after_cause_clear_controllers_standstill() -> None:
    program = compile_plan_and_execute()
    # A motion task must wait because the system is in FAULT/LOCKED; reset is
    # rejected until every condition holds.
    for data in (
        {"operator": False, "cause_cleared": True, "controllers_ok": True, "at_rest": True},
        {"operator": True, "cause_cleared": False, "controllers_ok": True, "at_rest": True},
        {"operator": True, "cause_cleared": True, "controllers_ok": False, "at_rest": True},
        {"operator": True, "cause_cleared": True, "controllers_ok": True, "at_rest": False},
    ):
        rt = Sg2Runtime(
            program,
            scenario(
                auto_simulate=False,
                robot_status="FAULT",
                fault=True,
                locked=True,
                cause_cleared=False,
                controllers_ok=False,
                at_rest=False,
            ),
        )
        rt.enqueue_events([event(at=1, kind="control", action="reset", **data)])
        rt.tick_once()
        assert rt.world.locked is True
        assert rt.world.fault is True
        assert any(r.kind == "reset_rejected" for r in rt.records)

    # Busy reset is forbidden even with operator permission.
    busy = Sg2Runtime(
        compile_plan_and_execute(),
        scenario(auto_simulate=True, permissions=permissions(operator_reset=True)),
    )
    busy.tick_once()
    assert busy.execution is not None and busy.execution.state == "sent" or busy.terminal is not None
    # Run until a plan is saved but not confirmed by forcing explicit execution.
    busy2 = Sg2Runtime(
        compile_plan_and_execute(),
        scenario(
            auto_simulate=False,
            permissions=permissions(operator_reset=True),
        ),
    )
    busy2.enqueue_events(
        [
            event(
                at="waiting_execution",
                kind="execution_permission",
                granted=True,
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(at=2, kind="control", action="reset", operator=True),
        ]
    )
    busy2.tick_once()
    busy2.tick_once()
    assert busy2.execution is not None and busy2.execution.state in {"sent", "uncertain"}
    assert any(r.kind == "reset_rejected" for r in busy2.records)
    assert busy2.world.measured_pose is None

    # Valid operator reset: clears fault/lock, rereads state/scene, keeps world epoch,
    # invalidates old plan/execution and does not automatically continue motion.
    rt = Sg2Runtime(
        program,
        scenario(
            auto_simulate=False,
            robot_status="FAULT",
            fault=True,
            locked=True,
            cause_cleared=True,
            controllers_ok=True,
            at_rest=True,
            permissions=permissions(operator_reset=True),
        ),
    )
    rt.enqueue_events([event(at=1, kind="control", action="reset", operator=True)])
    rt.tick_once()
    assert rt.world.fault is False
    assert rt.world.locked is False
    assert rt.world.robot_status == "IDLE"
    assert rt.world.world_epoch == 1
    assert rt.world.motion_epoch == 1
    assert any(r.kind == "state_reread" for r in rt.records)
    assert any(r.kind == "scene_reread" for r in rt.records)
    assert rt.terminal == "reset_complete"
    assert rt.execution is None
    assert not any(r.kind == "execution_started" for r in rt.records)

    # Locked state without operator permission still blocks reset.
    rt2 = Sg2Runtime(
        program,
        scenario(
            auto_simulate=False,
            robot_status="LOCKED",
            locked=True,
            cause_cleared=True,
            controllers_ok=True,
            at_rest=True,
        ),
    )
    rt2.enqueue_events([event(at=1, kind="control", action="reset", operator=False)])
    rt2.tick_once()
    assert any(r.kind == "reset_rejected" for r in rt2.records)


def test_simulation_reset_changes_world_epoch_and_invalidates_bindings_motion_reset_does_not() -> (
    None
):
    program = compile_plan_only(
        steps=[
            {
                "action": "wait_for_receiver",
                "target": "operator",
                "motion": None,
                "params": {},
            }
        ],
        result="receiver_ready(operator)",
    )
    runtime = Sg2Runtime(program, scenario(auto_simulate=False))
    # Create a binding/attached object then apply simulation_reset.
    runtime.enqueue_events(
        [
            event(at=1, kind="attach", object_id="bracket", attached_to="gripper"),
        ]
    )
    runtime.tick_once()
    assert runtime.world.objects["bracket"].attached_to == "gripper"
    old_epoch = runtime.world.world_epoch
    runtime.enqueue_events([event(at=2, kind="control", action="simulation_reset")])
    runtime.tick_once()
    assert runtime.world.world_epoch == old_epoch + 1
    assert set(runtime.world.objects) == {"bracket", "station", "operator"}
    assert runtime.world.objects["bracket"].attached_to is None
    assert runtime.world.objects["bracket"].stale_binding is True
    assert runtime.world.objects["bracket"].binding_epoch == old_epoch
    assert runtime.terminal == "reset_complete"
    assert any(r.kind == "bindings_invalidated" for r in runtime.records)
    assert any(r.kind == "state_reread" for r in runtime.records)
    assert any(r.kind == "scene_reread" for r in runtime.records)
    assert runtime.execution is None

    # Ordinary motion reset does not change world epoch.
    motion = Sg2Runtime(program, scenario(auto_simulate=False))
    before_epoch = motion.world.world_epoch
    before_motion_epoch = motion.world.motion_epoch
    motion.enqueue_events([event(at=1, kind="control", action="reset", operator=False)])
    motion.tick_once()
    assert motion.world.world_epoch == before_epoch
    assert motion.world.motion_epoch == before_motion_epoch + 1
    assert motion.terminal == "reset_complete"


# ---------------------------------------------------------------------------
# Link loss, stale versions/IDs, feedback and actions
# ---------------------------------------------------------------------------


def test_link_loss_after_send_is_uncertain_no_retry_until_reconcile() -> None:
    program = compile_plan_and_execute(on_idle={"wait_ticks": 10, "then": "replan"})
    events = [
        event(
            at="waiting_execution",
            kind="execution_permission",
            granted=True,
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        event(at="execution_sent", kind="link_lost", reason="network_down"),
        event(at=2, kind="plan_request", task_id="task_1"),
        event(
            at=3,
            kind="execution_result",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            success=True,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        event(
            at=4,
            kind="reconcile",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            success=True,
            revision=99,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
            consistent=True,
            measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
            commanded_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
        ),
        event(
            at=5,
            kind="reconcile",
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            success=True,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
            consistent=True,
            measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
            commanded_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
        ),
    ]
    trace = simulate_sg2(program, scenario=scenario(auto_simulate=False), events=events, max_ticks=10)
    assert trace.terminal == "completed"
    assert trace.final_world.measured_pose == [0.4, 0.0, 0.5, 0.0, 0.0, 0.0]
    assert len([r for r in trace.records if r.kind == "execution_started"]) == 1
    assert any(r.kind == "uncertain" for r in trace.records)
    assert any(r.kind == "retry_forbidden" for r in trace.records)
    assert any(r.kind == "reconcile_rejected" for r in trace.records)
    assert any(r.kind == "reconciled" for r in trace.records)
    # Even a late execution_result while uncertain did not confirm by itself.
    assert not any(
        r.kind == "execution_confirmed" and r.tick < 5 for r in trace.records
    )


def test_link_loss_without_reconcile_stays_uncertain_at_limit() -> None:
    program = compile_plan_and_execute()
    trace = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[
            event(
                at="waiting_execution",
                kind="execution_permission",
                granted=True,
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(at="execution_sent", kind="link_lost"),
        ],
        max_ticks=4,
    )
    assert trace.terminal == "uncertain"
    assert trace.final_world.achieved == []
    assert len([r for r in trace.records if r.kind == "execution_started"]) == 1


def test_stale_result_revision_epoch_tool_and_old_ids_rejected() -> None:
    program = compile_plan_and_execute(on_idle={"wait_ticks": 12, "then": "replan"})
    base_events = [
        event(
            at="waiting_execution",
            kind="execution_permission",
            granted=True,
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        )
    ]
    stale_variants = [
        {"revision": 99},
        {"epoch": 9},
        {"tool_fingerprint": "old-tool"},
        {"motion_epoch": 7},
        {"task_id": "old_task"},
        {"plan_id": "plan-old"},
        {"plan_version": 2},
    ]
    for index, stale in enumerate(stale_variants, start=1):
        result_data = {
            "task_id": "task_1",
            "plan_id": "plan-1",
            "plan_version": 1,
            "success": True,
            "revision": 0,
            "epoch": 1,
            "motion_epoch": 0,
            "tool_fingerprint": "tool-fp-1",
            "freshness_s": 0.0,
            "ttl_s": 1.0,
        }
        result_data.update(stale)
        trace = simulate_sg2(
            program,
            scenario=scenario(auto_simulate=False),
            events=[
                *base_events,
                event(at=2, kind="execution_result", **result_data),
            ],
            max_ticks=4,
        )
        assert trace.terminal != "completed", stale
        assert trace.final_world.achieved == [], stale
        assert any(
            r.kind in {"stale_result_ignored", "stale_feedback_ignored"}
            for r in trace.records
        ), stale

    # Fresh result requires fresh consistent feedback; command pose is not measured.
    trace_feedback = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[
            *base_events,
            event(
                at=2,
                kind="execution_result",
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                success=True,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(at=2, kind="command_pose", pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0]),
            event(
                at=3,
                kind="feedback",
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=2.0,
                ttl_s=1.0,
                consistent=True,
                measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
            ),
            event(
                at=4,
                kind="feedback",
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
                source="command",
                consistent=True,
                measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
            ),
            event(
                at=5,
                kind="feedback",
                task_id="task_1",
                plan_id="plan-1",
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
                consistent=False,
                measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
                commanded_pose=[0.3, 0.0, 0.5, 0.0, 0.0, 0.0],
            ),
        ],
        max_ticks=6,
    )
    assert trace_feedback.terminal != "completed"
    assert trace_feedback.final_world.achieved == []
    assert trace_feedback.final_world.measured_pose is None
    assert trace_feedback.final_world.commanded_pose == [0.4, 0.0, 0.5, 0.0, 0.0, 0.0]
    ignored = [r for r in trace_feedback.records if r.kind == "stale_feedback_ignored"]
    assert len(ignored) >= 3


# ---------------------------------------------------------------------------
# Trajectories, tool/scene invalidation and recheck
# ---------------------------------------------------------------------------


def _trajectory_program():
    steps = [
        {
            "action": "trajectory_validate",
            "target": "seam_path",
            "motion": None,
            "params": {},
            "on_failure": "suspend",
        },
        {
            "action": "trajectory_execute",
            "target": "seam_path@v1",
            "motion": None,
            "params": {},
            "on_failure": "suspend",
        },
    ]
    return parse_and_compile(base_answer(steps=steps), trajectory_public())


def test_trajectory_execute_requires_fresh_check_and_separate_permission() -> None:
    program = _trajectory_program()
    # Valid check + permission executes with concrete trajectory/version ids.
    trace = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            permissions=permissions(execute_trajectory=True),
            trajectories={
                "seam_path": trajectory_state(
                    check=fresh_trajectory_check(version="v1")
                )
            },
        ),
        max_ticks=10,
    )
    assert trace.terminal == "completed"
    assert any(r.kind == "execution_started" and r.trajectory_id == "seam_path" for r in trace.records)
    assert any(r.trajectory_version == "v1" for r in trace.records)
    assert trace.final_world.measured_pose is not None

    # No separate execution permission: refused, no execution.
    no_perm = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            permissions=permissions(execute_trajectory=False),
            trajectories={
                "seam_path": trajectory_state(
                    check=fresh_trajectory_check(version="v1")
                )
            },
        ),
        max_ticks=10,
    )
    assert no_perm.terminal in {"suspended", "blocked"}
    assert no_perm.reason == "permission_required"
    assert not any(r.kind == "execution_started" for r in no_perm.records)

    # Stale binding fields make the check invalid.
    execute_only = parse_and_compile(
        base_answer(
            steps=[
                {
                    "action": "trajectory_execute",
                    "target": "seam_path@v1",
                    "motion": None,
                    "params": {},
                    "on_failure": "suspend",
                }
            ]
        ),
        trajectory_public(),
    )
    for field, bad_value in (
        ("revision", 99),
        ("epoch", 8),
        ("motion_epoch", 5),
        ("tool_fingerprint", "other-tool"),
        ("structure_ok", False),
        ("time_ok", False),
        ("limits_ok", False),
        ("collisions_free", False),
        ("start_ok", False),
        ("validated", False),
        ("freshness_s", 2.0),
    ):
        check = fresh_trajectory_check(version="v1", **{field: bad_value})
        bad = simulate_sg2(
            execute_only,
            scenario=scenario(
                auto_simulate=True,
                permissions=permissions(execute_trajectory=True),
                trajectories={"seam_path": trajectory_state(check=check)},
            ),
            max_ticks=10,
        )
        assert bad.terminal != "completed", (field, bad_value)
        assert not any(r.kind == "execution_started" for r in bad.records), (field, bad_value)
        assert bad.final_world.measured_pose is None, (field, bad_value)


def test_tool_or_scene_change_invalidates_trajectory_check_and_recheck_allows() -> None:
    program = _trajectory_program()
    for change_event in (
        event(at="stage_complete", kind="tool_change", tool="marker", tool_fingerprint="tool-fp-2"),
        event(at="stage_complete", kind="scene_change", target="bracket"),
    ):
        trace = simulate_sg2(
            program,
            scenario=scenario(
                auto_simulate=True,
                permissions=permissions(execute_trajectory=True),
                trajectories={
                    "seam_path": trajectory_state(
                        check=fresh_trajectory_check(version="v1")
                    )
                },
            ),
            events=[change_event],
            max_ticks=10,
        )
        assert trace.terminal != "completed", change_event.kind
        assert not any(r.kind == "execution_started" for r in trace.records), change_event.kind
        assert trace.final_world.measured_pose is None
        assert any(
            r.kind in {"trajectory_check_failed", "trajectory_invalidated"}
            for r in trace.records
        )

    # Revalidation after the tool change (fresh check supplied by event) allows
    # execution; the old check must not be reused.
    trace_recheck = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            permissions=permissions(execute_trajectory=True),
            trajectories={
                "seam_path": trajectory_state(
                    check=fresh_trajectory_check(version="v1")
                )
            },
        ),
        events=[
            event(at="stage_complete", kind="tool_change", tool="marker", tool_fingerprint="tool-fp-2"),
            event(
                at="stage_complete",
                kind="trajectory_check",
                trajectory_id="seam_path",
                trajectory_version="v1",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
        ],
        max_ticks=10,
    )
    assert trace_recheck.terminal == "completed"
    assert trace_recheck.final_world.tool_fingerprint == "tool-fp-2"
    assert any(r.kind == "execution_started" for r in trace_recheck.records)


def test_plan_invalidated_by_tool_change_requires_new_plan_and_permission() -> None:
    program = compile_plan_and_execute(on_idle={"wait_ticks": 6, "then": "replan"})
    events = [
        event(at="waiting_execution", kind="tool_change", tool="marker", tool_fingerprint="tool-fp-2"),
        event(
            at=2,
            kind="execution_permission",
            granted=True,
            task_id="task_1",
            plan_id="plan-1",
            plan_version=1,
            revision=0,
            epoch=1,
            motion_epoch=0,
            tool_fingerprint="tool-fp-1",
            freshness_s=0.0,
            ttl_s=1.0,
        ),
    ]
    trace = simulate_sg2(program, scenario=scenario(auto_simulate=False), events=events, max_ticks=8)
    assert trace.terminal != "completed"
    assert trace.plans[0].status == "stale"
    assert not any(r.kind == "execution_started" for r in trace.records)
    assert any(r.kind == "stale_plan" for r in trace.records)
    assert trace.final_world.measured_pose is None


def test_trajectory_trust_import_versions_and_stale_version() -> None:
    # Compiler rejects stale explicit version against public context; use program
    # built for v1 and scenario state at v2 to cost-check runtime version mismatch.
    program = parse_and_compile(
        base_answer(
            steps=[
                {
                    "action": "trajectory_validate",
                    "target": "seam_path",
                    "motion": None,
                    "params": {},
                    "on_failure": "suspend",
                },
                {
                    "action": "trajectory_execute",
                    "target": "seam_path@v1",
                    "motion": None,
                    "params": {},
                    "on_failure": "suspend",
                },
            ]
        ),
        trajectory_public(),
    )
    trace_bad_version = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=True,
            permissions=permissions(execute_trajectory=True),
            trajectories={
                "seam_path": trajectory_state(
                    version="v2",
                    check=fresh_trajectory_check(version="v2"),
                )
            },
        ),
        max_ticks=10,
    )
    assert trace_bad_version.terminal != "completed"
    assert not any(r.kind == "execution_started" for r in trace_bad_version.records)
    assert any(r.kind == "trajectory_version_mismatch" for r in trace_bad_version.records)

    # Runtime refuses untrusted import.
    untrusted_program = parse_and_compile(
        base_answer(
            steps=[
                {
                    "action": "trajectory_import",
                    "target": "seam_path",
                    "motion": None,
                    "params": {},
                    "on_failure": "suspend",
                }
            ]
        ),
        trajectory_public(),
    )
    untrusted = simulate_sg2(
        untrusted_program,
        scenario=scenario(
            auto_simulate=True,
            trajectories={
                "seam_path": trajectory_state(trusted=False, imported=False)
            },
        ),
        max_ticks=10,
    )
    assert untrusted.terminal == "blocked"
    assert untrusted.reason == "untrusted_trajectory"
    assert any(r.kind == "trajectory_import_rejected" for r in untrusted.records)


# ---------------------------------------------------------------------------
# Facts, scene/tool/sim events, attach and handover confirmation
# ---------------------------------------------------------------------------


def test_typed_facts_image_command_pose_and_attach_do_not_false_confirm() -> None:
    program = compile_plan_only()
    runtime = Sg2Runtime(program, scenario(auto_simulate=False))
    runtime.enqueue_events(
        [
            event(
                at=1,
                kind="fact",
                fact_name="readiness",
                category="readiness",
                value=True,
                source="controller",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(
                at=1,
                kind="fact",
                fact_name="controllers",
                category="controllers",
                value=True,
                source="controller",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(
                at=1,
                kind="fact",
                fact_name="gazebo_moveit_sync",
                category="scene",
                value=True,
                source="camera",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(at=1, kind="image_observation", source="camera", value=True),
            event(
                at=1,
                kind="fact",
                fact_name="force_confirmed",
                category="tool",
                value=True,
                source="attach",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(at=1, kind="attach", object_id="bracket", attached_to="gripper"),
            event(at=1, kind="command_pose", pose=[0.1, 0.2, 0.3, 0.0, 0.0, 0.0]),
        ]
    )
    runtime.tick_once()
    facts = runtime.world.facts
    assert facts["readiness()"].value is True
    assert facts["readiness()"].category == "readiness"
    assert facts["readiness()"].source == "controller"
    assert facts["readiness()"].freshness_s == 0.0
    assert runtime.world.facts.get("gazebo_moveit_sync") is None
    assert runtime.world.facts.get("gazebo_moveit_sync()") is None
    assert runtime.truth("gazebo_moveit_sync()") == "unknown"
    assert runtime.world.facts.get("force_confirmed") is None
    assert runtime.world.facts.get("force_confirmed()") is None
    assert runtime.world.objects["bracket"].attached_to == "gripper"
    assert runtime.world.holding is None
    assert runtime.world.measured_pose is None
    assert runtime.world.commanded_pose == [0.1, 0.2, 0.3, 0.0, 0.0, 0.0]
    assert any(r.kind == "image_cannot_confirm_sync" for r in runtime.records)
    assert any(r.kind == "attach_cannot_confirm_force" for r in runtime.records)
    # Commanded pose is not treated as measured.
    assert runtime.world.commanded_pose != runtime.world.measured_pose
    assert any(r.kind == "command_pose_recorded" for r in runtime.records)


def test_scene_object_named_position_camera_and_sim_controls_validate_and_invalidate() -> None:
    program = compile_plan_and_execute()
    runtime = Sg2Runtime(
        program,
        scenario(
            auto_simulate=False,
            facts={
                "rgbd_image": {"value": True, "category": "rgbd", "source": "camera", "freshness_s": 0.0, "ttl_s": 1.0},
                "named_position(work)": {"value": True, "category": "named_position", "source": "controller", "freshness_s": 0.0, "ttl_s": 1.0},
            },
        ),
    )
    runtime.enqueue_events(
        [
            event(at=1, kind="sim_control", action="step"),  # invalid while running
            event(at=1, kind="sim_control", action="speed", speed=0.0),  # invalid
            event(at=1, kind="sim_control", action="speed", speed=1.5),
            event(at=1, kind="sim_control", action="pause"),
            event(at=1, kind="sim_control", action="pause"),  # invalid double pause
            event(at=1, kind="sim_control", action="step"),  # valid while paused
            event(at=1, kind="sim_control", action="resume"),
            event(at=1, kind="camera_toggle", enabled=False),
            event(at=1, kind="named_position_change", target="work"),
            event(at=1, kind="scene_change", target="bracket"),
        ]
    )
    runtime.tick_once()
    assert runtime.world.sim_mode == "running"
    assert runtime.world.speed == 1.5
    assert any(r.kind == "sim_control_rejected" for r in runtime.records)
    # Camera off invalidates rgbd dependent data.
    assert runtime.world.facts["rgbd_image()"].available is False
    assert any(r.kind == "camera_disabled" for r in runtime.records)
    assert runtime.world.objects["bracket"].stale_binding is True
    assert any(r.kind == "bindings_invalidated" for r in runtime.records)
    assert runtime.world.revision >= 1

    # World pause prevents automatic execution progress and invalid sim actions
    # do not change the mode.
    paused = Sg2Runtime(
        compile_plan_and_execute(),
        scenario(auto_simulate=True),
    )
    paused.enqueue_events([event(at=1, kind="sim_control", action="pause")])
    paused.tick_once()
    assert paused.world.sim_mode == "paused"
    assert paused.execution is None
    paused.enqueue_events([event(at=2, kind="sim_control", action="step")])
    paused.tick_once()
    assert any(r.kind == "sim_step" for r in paused.records)
    assert paused.world.sim_mode == "paused"
    paused.enqueue_events([event(at=3, kind="sim_control", action="resume")])
    paused.tick_once()
    assert paused.world.sim_mode == "running"


def test_attach_without_receiver_readiness_wait_blocked_or_clarification() -> None:
    program = handover_program(on_idle={"wait_ticks": 3, "then": "replan"})
    attach = event(at="waiting", kind="attach", object_id="bracket", attached_to="gripper")

    # Temporary uncertainty: receiver_ready is unknown -> bounded wait -> on_idle.
    trace_wait = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[attach],
        max_ticks=10,
    )
    assert trace_wait.terminal == "replan_required"
    assert trace_wait.reason == "on_idle_replan"
    assert trace_wait.final_world.achieved == []
    assert trace_wait.final_world.holding is None
    assert any(r.kind == "waiting" for r in trace_wait.records)
    assert not any(r.kind == "execution_confirmed" for r in trace_wait.records)

    # Impossible (receiver unavailable/false) -> blocked, no effects.
    trace_blocked = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=False,
            facts={"receiver_ready(operator)": {"value": False, "available": False, "category": "readiness", "source": "controller"}},
        ),
        events=[attach],
        max_ticks=10,
    )
    assert trace_blocked.terminal == "blocked"
    assert trace_blocked.final_world.achieved == []
    assert live_effects(trace_blocked) is False

    # Ambiguous task/receiver -> clarification_required, no effects.
    trace_ambiguous = simulate_sg2(
        program,
        scenario=scenario(
            auto_simulate=False,
            facts={"receiver_ready(operator)": {"value": "ambiguous", "category": "readiness", "source": "operator"}},
        ),
        events=[attach],
        max_ticks=10,
    )
    assert trace_ambiguous.terminal == "clarification_required"
    assert trace_ambiguous.final_world.achieved == []
    assert live_effects(trace_ambiguous) is False


def live_effects(trace: Sg2Trace) -> bool:
    world = trace.final_world
    return bool(world.measured_pose or world.holding or world.achieved or world.delivered)


def test_grasp_attach_requires_confirmation_and_confirmed_flow_succeeds() -> None:
    # close_gripper then wait_for_receiver is a simple two-stage capture handover.
    steps = [
        {"action": "close_gripper", "target": "bracket", "motion": None, "params": {}},
        {"action": "wait_for_receiver", "target": "operator", "motion": None, "params": {}},
    ]
    program = compile_plan_only(
        steps=steps,
        result="receiver_ready(operator)",
        on_idle={"wait_ticks": 4, "then": "operator"},
    )
    # Attach event alone (without grasp confirmation) does not let close_gripper / next stage complete.
    trace_wait = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[event(at="waiting", kind="attach", object_id="bracket", attached_to="gripper")],
        max_ticks=12,
    )
    assert trace_wait.terminal != "completed"
    assert trace_wait.final_world.holding is None
    assert trace_wait.final_world.achieved == []
    assert "force_confirmed()" not in trace_wait.final_world.facts

    # Explicit fresh controller grasp + receiver confirmation completes both stages.
    events = [
        event(
            at="confirming",
            kind="grasp_confirmation",
            object_id="bracket",
            value=True,
            freshness_s=0.0,
            ttl_s=1.0,
        ),
        event(
            at="waiting",
            kind="receiver_ready",
            target="operator",
            value=True,
            freshness_s=0.0,
            ttl_s=1.0,
        ),
    ]
    trace_ok = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=events,
        max_ticks=12,
    )
    assert trace_ok.terminal == "completed"
    assert trace_ok.final_world.achieved == ["receiver_ready(operator)"]
    assert trace_ok.final_world.holding == "bracket"
    assert trace_ok.final_world.objects["bracket"].attached_to == "gripper"


# ---------------------------------------------------------------------------
# Resume and finite limits
# ---------------------------------------------------------------------------


def test_resume_from_snapshot_does_not_duplicate_acceptance_plan_or_command() -> None:
    program = compile_plan_and_execute(on_idle={"wait_ticks": 8, "then": "replan"})
    runtime = Sg2Runtime(program, scenario(auto_simulate=False))
    runtime.tick_once()
    assert runtime.active_plan is not None
    assert runtime.stage_phase == "waiting_execution"
    snap = runtime.snapshot()
    accepted_count = len([r for r in runtime.records if r.kind == "task_accepted"])
    plan_count = len(runtime.plans)
    plan_id = runtime.active_plan.plan_id
    assert snap.owner == "task_1"
    assert snap.active_task_id == "task_1"
    assert snap.active_plan_id == plan_id
    assert snap.waiting_point == "waiting_execution"
    assert snap.generation == runtime.trace_id
    assert snap.achieved == []
    assert snap.revision == runtime.world.revision
    assert snap.world_epoch == runtime.world.world_epoch
    assert snap.motion_epoch == runtime.world.motion_epoch
    assert snap.tool == runtime.world.tool
    assert snap.tool_fingerprint == runtime.world.tool_fingerprint

    trace = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[
            event(
                at=runtime.tick + 1,
                kind="execution_permission",
                granted=True,
                task_id="task_1",
                plan_id=plan_id,
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(
                at=runtime.tick + 2,
                kind="execution_result",
                task_id="task_1",
                plan_id=plan_id,
                plan_version=1,
                success=True,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
            ),
            event(
                at=runtime.tick + 2,
                kind="feedback",
                task_id="task_1",
                plan_id=plan_id,
                plan_version=1,
                revision=0,
                epoch=1,
                motion_epoch=0,
                tool_fingerprint="tool-fp-1",
                freshness_s=0.0,
                ttl_s=1.0,
                consistent=True,
                measured_pose=[0.4, 0.0, 0.5, 0.0, 0.0, 0.0],
            ),
        ],
        snapshot=snap,
        max_ticks=10,
    )
    assert trace.terminal == "completed"
    assert trace.final_world.achieved == ["available(bracket)"]
    assert len([r for r in trace.records if r.kind == "task_accepted"]) == accepted_count == 1
    assert len(trace.plans) == plan_count == 1
    assert trace.plans[0].plan_id == plan_id
    assert len([r for r in trace.records if r.kind == "plan_saved"]) == 1
    assert len([r for r in trace.records if r.kind == "execution_started"]) == 1


def test_resume_after_stop_keeps_reason_waiting_point_and_does_not_restart_motion() -> None:
    program = compile_plan_and_execute()
    runtime = Sg2Runtime(program, scenario(auto_simulate=False))
    runtime.enqueue_events([event(at=1, kind="control", action="stop_and_lock")])
    runtime.tick_once()
    assert runtime.stop_request is not None
    stop_requested_records = len([r for r in runtime.records if r.kind == "stop_requested"])
    snap = runtime.snapshot()
    assert snap.stop_reason is not None
    assert snap.waiting_point == "stopping"
    assert snap.stop_request is not None
    assert snap.stop_request.kind == "stop_and_lock"
    assert snap.owner is None or snap.owner == "task_1"
    assert snap.active_plan_id is None or isinstance(snap.active_plan_id, str)

    # Resume with no confirmation: remains waiting, does not re-request stop or start motion.
    trace_wait = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[],
        snapshot=snap,
        max_ticks=3,
    )
    assert trace_wait.terminal in {"stopping", "waiting"}
    assert len([r for r in trace_wait.records if r.kind == "stop_requested"]) == stop_requested_records
    assert not any(r.kind == "execution_started" for r in trace_wait.records)
    assert trace_wait.final_world.achieved == []

    # Resume with a valid confirmation completes the lock without executing old motion.
    trace_locked = simulate_sg2(
        program,
        scenario=scenario(auto_simulate=False),
        events=[
            event(
                at=runtime.tick + 1,
                kind="stop_confirmation",
                request_id=snap.stop_request.request_id,
                stop_confirmed=True,
                stop_phase="stopped",
                robot_status="LOCKED",
                locked=True,
                freshness_s=0.0,
                ttl_s=1.0,
                revision=snap.revision,
                epoch=snap.world_epoch,
                motion_epoch=snap.motion_epoch,
                tool_fingerprint=snap.tool_fingerprint,
            )
        ],
        snapshot=snap,
        max_ticks=5,
    )
    assert trace_locked.terminal == "locked"
    assert trace_locked.final_world.locked is True
    assert trace_locked.final_world.achieved == []
    assert not any(r.kind == "execution_started" for r in trace_locked.records)


def test_finite_limits_bounded_wait_and_max_ticks() -> None:
    program = compile_plan_only(on_idle={"wait_ticks": 5, "then": "operator"})
    # max_ticks before wait_ticks ends as bounded waiting without effects.
    short = simulate_sg2(program, scenario=scenario(auto_simulate=True), max_ticks=2)
    assert short.terminal in {"waiting", "replan_required", "operator_required"}
    assert short.ticks <= 2
    assert short.final_world.achieved == []
    assert not any(r.kind == "execution_started" for r in short.records)
    # Full run terminates finitely by on_idle and never retries forever.
    full = simulate_sg2(program, scenario=scenario(auto_simulate=True), max_ticks=50)
    assert full.terminal == "operator_required"
    assert full.ticks <= 6
    assert len([r for r in full.records if r.kind == "plan_saved"]) == 1
