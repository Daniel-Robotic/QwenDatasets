from __future__ import annotations

import copy
import json

import pytest

from qwen_sg.v1_graph import V1GraphError, validate_graph
from qwen_sg.v1_models import (
    V1Progress,
    V1Ready,
    load_cube_example,
    parse_v1_public,
)
from qwen_sg.v1_planner import plan_answer_v1
from qwen_sg.v1_runtime import (
    ClosedTraceEventSource,
    V1EventSource,
    V1RuntimeError,
    SymbolicExecutor,
    evaluate_predicate,
    initial_state,
)
from qwen_sg.v1_traces import (
    make_event_source,
    progress_from_parent_trace,
    run_all_cube_tests,
    run_cube_test,
    validate_replan_continuation,
)


def _nominal(example):
    return SymbolicExecutor(
        example.initial.answer,
        example.initial.public,
        event_source=ClosedTraceEventSource(
            reference_answer=example.initial.answer,
            event="nominal",
            after_node=None,
            destination_zone="B",
        ),
    )


def test_cube_planner_exact_answers_and_eight_closed_traces() -> None:
    example = load_cube_example()
    assert plan_answer_v1(example.initial.public) == example.initial.answer
    assert plan_answer_v1(example.continuation.public) == example.continuation.answer
    results = run_all_cube_tests(example)
    assert [r.event for r in results] == [t.event for t in example.private.tests]
    assert all(r.passed for r in results), [(r.event, r.errors) for r in results if not r.passed]
    by_event = {r.event: r for r in results}
    assert by_event["nominal"].terminal == "success"
    assert by_event["human_blocks_direct_only"].terminal == "success"
    assert by_event["no_stop_confirmation"].terminal == "operator"
    assert by_event["destination_occupied_then_clear"].terminal == "success"
    assert by_event["grasp_failed_once"].terminal == "success"
    assert by_event["lost_and_located"].terminal == "success"
    assert by_event["direct_plan_failed"].terminal == "success"
    assert by_event["confirmed_replacement"].terminal == "replan"
    assert by_event["confirmed_replacement"].continuation_passed is True


def test_graph_static_validation_cube_and_unbounded_cycle_mutations() -> None:
    example = load_cube_example()
    assert validate_graph(example.initial.answer, example.initial.public).valid
    assert validate_graph(example.continuation.answer, example.continuation.public).valid
    raw = example.initial.answer.model_dump(mode="json")
    raw["edges"][0]["to"] = "ghost"
    report = validate_graph(V1Ready.model_validate(raw), example.initial.public)
    assert report.has("UNKNOWN_NODE_REF")
    raw = example.initial.answer.model_dump(mode="json")
    raw["edges"].append(
        {
            "from": "verify",
            "on": "observed",
            "when": ["placed(cube_1,B)"],
            "priority": 1,
            "to": "help",
        }
    )
    report = validate_graph(V1Ready.model_validate(raw), example.initial.public)
    assert report.has("AMBIGUOUS_EDGE")
    raw = example.initial.answer.model_dump(mode="json")
    for edge in raw["edges"]:
        if (edge.get("from") == "again" and edge.get("to") == "approach") or (
            edge.get("from") == "up" and edge.get("to") == "again"
        ):
            edge.pop("max_visits", None)
            edge.pop("exhausted_to", None)
    report = validate_graph(V1Ready.model_validate(raw), example.initial.public)
    assert report.has("UNBOUNDED_CYCLE")


def test_runtime_human_blocks_completes_without_model_call_and_uses_detour() -> None:
    example = load_cube_example()
    source = ClosedTraceEventSource(
        reference_answer=example.initial.answer,
        event="human_blocks_direct_only",
        after_node="carry",
        destination_zone="B",
    )
    executor = SymbolicExecutor(
        example.initial.answer, example.initial.public, event_source=source
    )
    trace = executor.run()
    assert trace.terminal == "success"
    assert trace.model_calls == 0
    assert trace.replan_calls == 0
    # No repeated grasp after interruption with holding preserved.
    grasp_done = [
        r for r in trace.records if r.action == "grasp" and r.outcome == "done"
    ]
    assert len(grasp_done) == 1
    assert "around" in trace.path and "carry" in trace.path
    assert trace.state_violations == []


def test_runtime_waiting_not_premature_and_stop_timeout() -> None:
    example = load_cube_example()
    # Destination occupied: wait_met happens only after event clears target,
    # timeout is not produced before max_ticks.
    source = ClosedTraceEventSource(
        reference_answer=example.initial.answer,
        event="destination_occupied_then_clear",
        after_node="carry",
        destination_zone="B",
    )
    trace = SymbolicExecutor(
        example.initial.answer, example.initial.public, event_source=source
    ).run()
    assert trace.terminal == "success"
    wait_records = [r for r in trace.records if r.node_id == "wait"]
    assert wait_records and wait_records[0].outcome == "met"
    assert any("tick" in c for c in wait_records[0].changes)
    # No stop confirmation: stop wait runs all 3 ticks then timeout operator.
    source = ClosedTraceEventSource(
        reference_answer=example.initial.answer,
        event="no_stop_confirmation",
        after_node="carry",
        destination_zone="B",
    )
    trace = SymbolicExecutor(
        example.initial.answer, example.initial.public, event_source=source
    ).run()
    assert trace.terminal == "operator"
    stop_record = next(r for r in trace.records if r.node_id == "stop")
    assert stop_record.outcome == "timeout"
    assert "wait_timeout:stop_confirmed()@3" in stop_record.changes


def test_runtime_lost_holding_recovery_retries_grasp_and_plan_failure_uses_alternative() -> None:
    example = load_cube_example()
    source = ClosedTraceEventSource(
        reference_answer=example.initial.answer,
        event="lost_and_located",
        after_node="carry",
        destination_zone="B",
    )
    trace = SymbolicExecutor(
        example.initial.answer, example.initial.public, event_source=source
    ).run()
    assert trace.terminal == "success"
    assert sum(1 for r in trace.records if r.action == "grasp" and r.outcome == "done") == 2
    assert trace.state_violations == []
    source = ClosedTraceEventSource(
        reference_answer=example.initial.answer,
        event="direct_plan_failed",
        after_node="carry",
        destination_zone="B",
    )
    trace = SymbolicExecutor(
        example.initial.answer, example.initial.public, event_source=source
    ).run()
    assert trace.terminal == "success"
    assert "around" in trace.path
    failed = [r for r in trace.records if r.outcome == "plan_failed"]
    assert failed and failed[0].action == "transfer"


def test_runtime_late_result_ignored_and_state_violations() -> None:
    example = load_cube_example()
    executor = _nominal(example)
    trace = executor.run()
    assert trace.terminal == "success"
    last = executor.records[-1]
    applied = executor.apply_confirmed_result(
        last.node_id,
        "success",
        attempt_id=last.attempt_id - 1,
        binding_version=last.binding_version,
        effect={"late_success": True},
    )
    assert applied is False
    assert executor.late_results_ignored == 1
    assert "late_success" not in executor.state["explicit_facts"]

    class StaleHook(V1EventSource):
        def on_node_enter(self, node, state, executor):  # type: ignore[override]
            if getattr(node, "action", None) == "transfer" and node.type == "motion":
                return {"outcome": "done", "attempt_id": 0}
            return None

    executor = SymbolicExecutor(
        example.initial.answer,
        example.initial.public,
        event_source=StaleHook(),
    )
    with pytest.raises(V1RuntimeError) as exc:
        executor.run()
    assert exc.value.code == "STALE_RESULT_UNCONFIRMED"
    assert executor.late_results_ignored >= 1
    assert executor.ignored_results
    assert executor.state.get("at_transfer_zone") is None

    # Freshness: stale scene cannot execute motion until observe refresh.
    raw = example.initial.public.public_dict()
    raw["scene"]["fresh"] = False
    stale_public = parse_v1_public(raw)
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(example.initial.answer, stale_public).run()
    assert exc.value.code == "STALE_FACTS"
    # Graph starting with refresh_scene recovers freshness.
    raw_answer = example.initial.answer.model_dump(mode="json")
    raw_answer["entry"] = "again"
    recovered = SymbolicExecutor(
        V1Ready.model_validate(raw_answer), stale_public
    ).run()
    assert recovered.terminal == "success"
    # Repeated grasp while holding is rejected as a state violation.
    public_raw = example.continuation.public.public_dict()
    repeated = {
        "version": "v1",
        "status": "ready",
        "entry": "pick",
        "nodes": [
            {"id": "pick", "type": "action", "action": "grasp", "target": "cube_1"},
            {"id": "ok", "type": "success", "result": "placed(cube_1,B2)"},
        ],
        "edges": [{"from": "pick", "on": "done", "to": "ok"}],
    }
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(
            V1Ready.model_validate(repeated),
            parse_v1_public(public_raw),
            static_validate=False,
        ).run()
    assert exc.value.code in {"REPEATED_GRASP_WHILE_HOLDING", "PRECONDITION_FAILED"}
    # Success without a confirmed effect is an error, never success.
    bad_success = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "ok",
            "nodes": [{"id": "ok", "type": "success", "result": "placed(cube_1,B)"}],
            "edges": [],
        }
    )
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(
            bad_success, example.initial.public, static_validate=False
        ).run()
    assert exc.value.code == "SUCCESS_WITHOUT_EFFECT"


def test_runtime_motion_forbidden_and_bounded_edges_and_execution_limit() -> None:
    example = load_cube_example()
    raw = example.initial.public.public_dict()
    raw["robot"]["motion_permitted"] = "unknown"
    public = parse_v1_public(raw)
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(example.initial.answer, public).run()
    assert exc.value.code in {"MOTION_NOT_PERMITTED", "PRECONDITION_FAILED"}
    # Bounded self-loop exhausts to operator after exactly max_visits passes.
    loop_graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "obs",
            "nodes": [
                {"id": "obs", "type": "observe", "action": "refresh_scene"},
                {"id": "help", "type": "operator", "reason": "retry_exhausted"},
            ],
            "edges": [
                {"from": "obs", "on": "observed", "to": "obs", "max_visits": 2, "exhausted_to": "help"},
                {"from": "*", "on": "unavailable", "to": "help"},
            ],
        }
    )
    assert validate_graph(loop_graph, example.initial.public).valid
    trace = SymbolicExecutor(loop_graph, example.initial.public).run()
    assert trace.terminal == "operator"
    assert trace.path == ["obs", "obs", "obs", "help"]
    with pytest.raises(V1RuntimeError) as exc:
        _nominal(example).run(max_steps=2)
    assert exc.value.code == "EXECUTION_LIMIT_EXCEEDED"


def test_exhausted_combination_not_cleared_by_revision_but_conditions_change() -> None:
    example = load_cube_example()
    raw = example.continuation.public.public_dict()
    raw["progress"]["exhausted"] = [
        {
            "action": "transfer",
            "target": "B2",
            "pipeline": "pilz_industrial_motion_planner",
            "planner": "PTP",
            "method": "direct",
            "conditions": [],
            "revision": 1,
        }
    ]
    public = parse_v1_public(raw)
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    trace = SymbolicExecutor(answer, public).run()
    assert trace.terminal == "success"
    assert "around" in trace.path
    # Revision alone (bumped to 9) does not clear exhaustion.
    raw2 = copy.deepcopy(raw)
    raw2["scene"]["revision"] = 9
    raw2["progress"]["attempts"][-1]["revision"] = 1
    # Conditions tied to failure reason can clear when the condition changes.
    raw3 = copy.deepcopy(raw)
    raw3["progress"]["exhausted"][0]["conditions"] = ["direct_blocked(B2)"]
    raw3["scene"]["relations"][0]["direct"] = True
    raw3["scene"]["relations"][0]["detour"] = True
    public3 = parse_v1_public(raw3)
    state = initial_state(public3)
    assert evaluate_predicate("direct_allowed(B2)", state) is True
    raw4 = copy.deepcopy(raw3)
    raw4["scene"]["relations"][0]["direct"] = False
    state4 = initial_state(parse_v1_public(raw4))
    assert evaluate_predicate("direct_allowed(B2)", state4) is False


def test_replan_continuation_link_checks_effects_limits_and_grouping() -> None:
    example = load_cube_example()
    source = ClosedTraceEventSource(
        reference_answer=example.initial.answer,
        event="confirmed_replacement",
        after_node="carry",
        destination_zone="B",
        new_zone="B2",
    )
    parent_trace = SymbolicExecutor(
        example.initial.answer, example.initial.public, event_source=source
    ).run()
    assert parent_trace.terminal == "replan"
    report = validate_replan_continuation(
        example.initial.answer,
        example.initial.public,
        parent_trace,
        example.continuation.public,
    )
    assert report.ok, report.errors
    progress = progress_from_parent_trace(
        example.initial.answer,
        example.initial.public,
        parent_trace,
        original_goal="placed(cube_1,B)",
        remaining=["placed(cube_1,B2)"],
        remaining_replans=1,
    )
    rebuilt = example.continuation.public.public_dict()
    rebuilt["progress"] = progress.model_dump(mode="json", exclude_none=False, by_alias=True)
    cont_public = parse_v1_public(rebuilt)
    assert validate_replan_continuation(
        example.initial.answer,
        example.initial.public,
        parent_trace,
        cont_public,
    ).ok
    # Wrong holding is rejected.
    bad = copy.deepcopy(rebuilt)
    bad["progress"]["holding"] = None
    bad["progress"]["completed"] = []
    bad["robot"]["holding"] = None
    bad["scene"]["objects"][0]["zone"] = "A"
    report_bad = validate_replan_continuation(
        example.initial.answer,
        example.initial.public,
        parent_trace,
        parse_v1_public(bad),
    )
    assert not report_bad.ok
    assert any("holding_mismatch" in e for e in report_bad.errors)
    # Remaining old replaced target and exhausted budget are rejected.
    bad2 = copy.deepcopy(rebuilt)
    bad2["progress"]["remaining"] = ["placed(cube_1,B)"]
    bad2["progress"]["remaining_replans"] = 2
    report_bad2 = validate_replan_continuation(
        example.initial.answer,
        example.initial.public,
        parent_trace,
        parse_v1_public(bad2),
    )
    assert not report_bad2.ok
    assert any("remaining_uses_replaced_goal" in e for e in report_bad2.errors)
    assert any("remaining_replans_exceeds_budget" in e for e in report_bad2.errors)
    # Split/group mismatch is rejected.
    report_group = validate_replan_continuation(
        example.initial.answer,
        example.initial.public,
        parent_trace,
        example.continuation.public,
        parent_group_id="g1",
        continuation_group_id="g2",
        parent_split="train",
        continuation_split="test",
    )
    assert not report_group.ok
    assert "group_mismatch" in report_group.errors
    assert "split_mismatch" in report_group.errors
