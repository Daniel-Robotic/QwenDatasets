from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from qwen_sg.catalog import load_catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.engine import simulate, snapshot
from qwen_sg.models import ExecutionState, PublicCase, Ready
from qwen_sg.oracle import Expected, check
from qwen_sg.world import Event, World

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "openspec/changes/build-situational-dataset/examples/two-cubes.yaml"
CATALOG = ROOT / "src/qwen_sg/catalogs/handover_v1.yaml"


def _raw() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def _compile(raw: dict | None = None):
    raw = _raw() if raw is None else raw
    case = PublicCase.from_raw(raw)
    answer = Ready.model_validate(raw["answer"])
    catalog = load_catalog(CATALOG)
    return compile_program(answer, case, catalog)


def _world(case: PublicCase, overrides: dict | None = None) -> World:
    world = World.handover_v1(case)
    if overrides:
        world = world.with_facts(overrides)
    return world


def _run(raw: dict | None = None, overrides: dict | None = None, events: list | None = None):
    raw = _raw() if raw is None else raw
    case = PublicCase.from_raw(raw)
    program = _compile(raw)
    world = _world(case, overrides)
    evs = [e if isinstance(e, Event) else Event.model_validate(e) for e in (events or [])]
    trace = simulate(program, world, evs)
    return trace, snapshot(trace), world


@pytest.mark.parametrize("trace_spec", _raw()["private"]["traces"], ids=lambda t: t["id"])
def test_six_example_traces(trace_spec: dict) -> None:
    raw = _raw()
    case = PublicCase.from_raw(raw)
    program = _compile(raw)
    trace = simulate(
        program,
        _world(case),
        [Event.model_validate(e) for e in trace_spec["events"]],
    )
    verdict = check(trace, Expected.model_validate(trace_spec["expected"]))
    assert verdict.passed, verdict
    state = snapshot(trace)

    trace_id = trace_spec["id"]
    if trace_id == "nominal":
        assert trace.terminal == "completed"
        assert trace.order == ["red", "blue"]
        assert trace.first_planner == "ptp"
        assert state.remaining == []
        assert state.achieved == ["delivered(red)", "delivered(blue)"]
        assert state.holding is None
        assert state.pending_exit == []
    elif trace_id == "detour":
        assert trace.terminal == "completed"
        assert trace.first_planner == "rrt_connect"
        assert trace.order == ["red", "blue"]
        # PTP refusal happened before start; descent stays LIN after detour.
        first_planner_for_red = next(
            c for c in trace.commands if c.action == "move_above" and c.target == "red"
        ).planner
        assert first_planner_for_red == "rrt_connect"
        descend = next(
            c for c in trace.commands if c.action == "descend" and c.target == "red"
        )
        assert descend.planner == "lin"
    elif trace_id == "blocked_mid_approach":
        assert trace.terminal == "completed"
        assert trace.order == ["blue", "red"]
        assert trace.pauses == 1
        # Red was approached, stopped, released to blue, then resumed from a new approach.
        task_order = [r.task_id for r in trace.records if r.task_id]
        assert task_order[0] == "give_red"
        assert "give_blue" in task_order
        assert task_order[-1] == "give_red"
        close_targets = [c.target for c in trace.commands if c.action == "close_gripper"]
        assert close_targets.count("red") == 1
        assert close_targets.count("blue") == 1
        assert any("controlled_stop" in r.decision for r in trace.records)
    elif trace_id == "occupied":
        assert trace.terminal == "replan_required"
        assert trace.order == []
        assert state.holding == "red"
        assert state.facts["ptp_allowed(station)"] is False
        assert state.achieved == []
        assert state.remaining == ["delivered(red)", "delivered(blue)"]
        assert state.interrupted is not None
        assert state.interrupted.task_id == "give_red"
        # No blue grasp / no release of red / no confirm handover.
        assert not any(c.action == "close_gripper" and c.target == "blue" for c in trace.commands)
        assert not any(c.action in {"open_gripper", "confirm_handover"} for c in trace.commands)
    elif trace_id == "unknown_grasp":
        assert trace.terminal == "operator_required"
        assert trace.order == []
        assert state.holding == "unknown"
        assert state.interrupted is not None
        assert "observation" in (state.interrupted.reason or "").lower()
        close_commands = [c for c in trace.commands if c.action == "close_gripper"]
        assert len(close_commands) == 1
        assert not any(c.action == "ascend" for c in trace.commands)
        # Bounded observation timeout was actually spent (10 ticks).
        assert trace.ticks >= 10
    elif trace_id == "protection":
        assert trace.terminal == "operator_required"
        assert trace.order == []
        assert state.facts["protective_stop()"] is True
        assert state.interrupted is not None
        assert "protective" in (state.interrupted.reason or "").lower()
        assert any(r.source == "protective_stop" for r in trace.records)
    else:  # pragma: no cover
        raise AssertionError(trace_id)


def test_hard_order_only_blue_available_waits_and_exits() -> None:
    raw = _raw()
    raw["public"]["technology"]["dependencies"] = [
        {"before": "delivered(red)", "after": "delivered(blue)"}
    ]
    raw["answer"]["tasks"][1]["after"] = ["give_red"]
    raw["answer"]["on_idle"] = {"wait_ticks": 4, "then": "replan"}
    trace, state, _ = _run(raw, overrides={"available(red)": False})
    assert trace.terminal == "replan_required"
    assert trace.order == []
    assert trace.commands == []
    assert state.remaining == ["delivered(red)", "delivered(blue)"]
    assert state.holding is None
    assert trace.ticks <= 6
    assert not any(c.target == "blue" for c in trace.commands)

    raw_op = copy.deepcopy(raw)
    raw_op["answer"]["on_idle"] = {"wait_ticks": 3, "then": "operator"}
    trace_op, _, _ = _run(raw_op, overrides={"available(red)": False})
    assert trace_op.terminal == "operator_required"
    assert trace_op.commands == []


def test_unknown_fact_not_false_and_bounded_wait() -> None:
    raw = _raw()
    # Keep only the red task and one goal so unknown red availability is the only blocker.
    raw["answer"]["tasks"] = [raw["answer"]["tasks"][0]]
    raw["answer"]["goals"] = ["delivered(red)"]
    raw["answer"]["on_idle"] = {"wait_ticks": 3, "then": "operator"}
    trace, state, _ = _run(raw, overrides={"available(red)": "unknown"})
    assert trace.terminal == "operator_required"
    assert trace.order == []
    assert trace.commands == []
    assert state.achieved == []
    assert state.remaining == ["delivered(red)"]
    assert any("idle" in r.decision for r in trace.records)
    # Unknown is not stored as false; it stays explicitly unknown in the snapshot.
    assert state.facts["available(red)"] == "unknown"

    case = PublicCase.from_raw(_raw())
    world = World.handover_v1(case).with_facts({"detour_allowed(red)": "unknown"})
    assert world.truth("available(red)") is True
    assert world.truth("available(blue)") is True
    assert world.truth("detour_allowed(red)") == "unknown"
    assert world.truth("missing_fact()") == "unknown"
    assert world.truth("available(green)") == "unknown"


def test_protective_stop_simultaneous_with_success() -> None:
    event = {"at": "closing_red", "signal": "protective_stop"}
    trace, state, _ = _run(events=[event])
    assert trace.terminal == "operator_required"
    assert trace.order == []
    assert state.facts["protective_stop()"] is True
    assert state.holding == "unknown"
    assert not any(c.action == "ascend" for c in trace.commands)
    assert not any(c.action == "confirm_handover" for c in trace.commands)
    assert any(r.source == "protective_stop" for r in trace.records)


def test_stale_command_confirmation_is_ignored() -> None:
    event = {
        "at": "closing_red",
        "set": "grasp_confirmed(red)",
        "value": "unknown",
        "command_id": "cmd-from-old-revision",
        "revision": 999,
    }
    trace, state, _ = _run(events=[event])
    assert trace.terminal == "completed"
    assert trace.order == ["red", "blue"]
    assert state.achieved == ["delivered(red)", "delivered(blue)"]
    assert state.holding is None
    # The stale response must not have prevented the real profile confirmation.
    assert any(c.action == "ascend" for c in trace.commands)


def test_late_valid_observation_confirmation_resolves_unknown_ownership() -> None:
    events = [
        {
            "at": "closing_red",
            "set": "grasp_confirmed(red)",
            "value": "unknown",
        },
        {
            "at": "observation_red",
            "set": "grasp_confirmed(red)",
            "value": True,
        },
    ]
    trace, state, _ = _run(events=events)
    assert trace.terminal == "completed"
    assert trace.order == ["red", "blue"]
    assert state.holding is None
    assert state.achieved == ["delivered(red)", "delivered(blue)"]
    close_targets = [c.target for c in trace.commands if c.action == "close_gripper"]
    assert close_targets == ["red", "blue"]


def test_replan_limit_two_turns_into_operator_required() -> None:
    trace, state, _ = _run(
        events=[
            {
                "at": "after_ascend_red",
                "set": "ptp_allowed(station)",
                "value": False,
            }
        ]
    )
    assert trace.terminal == "replan_required"
    assert state.replans == 1

    # Simulate a second continuation still unable to replan: the next replan
    # request would be the third one in the episode and is refused explicitly.
    state2 = state.model_copy(update={"replans": 2})
    raw = _raw()
    case2 = PublicCase.from_raw(raw).model_copy(update={"execution_state": state2})
    program2 = compile_program(
        Ready.model_validate(raw["answer"]), case2, load_catalog(CATALOG)
    )
    world2 = World(profile="handover_v1", facts=dict(state2.facts))
    trace2 = simulate(program2, world2, [])
    assert trace2.terminal == "operator_required"
    assert trace2.reason == "replan_limit"
    assert trace2.order == []
    assert snapshot(trace2).holding == "red"


def test_grasp_confirmation_timeout_no_reclose_no_lift() -> None:
    event = {
        "at": "closing_red",
        "set": "grasp_confirmed(red)",
        "value": "unknown",
    }
    trace, state, _ = _run(events=[event])
    assert trace.terminal == "operator_required"
    assert trace.order == []
    assert state.holding == "unknown"
    assert state.interrupted is not None
    assert state.interrupted.task_id == "give_red"
    assert "observation" in state.interrupted.reason.lower()
    assert len([c for c in trace.commands if c.action == "close_gripper"]) == 1
    assert not any(c.action == "ascend" for c in trace.commands)
    assert trace.ticks >= 10


def test_retreat_failure_preserves_delivery_and_continuation_finishes_exit() -> None:
    events = [
        {
            "at": "before_retreat_blue",
            "set": "retreat_clear()",
            "value": False,
        }
    ]
    trace, state, _ = _run(events=events)
    assert trace.terminal == "replan_required"
    assert trace.order == ["red", "blue"]
    assert state.achieved == ["delivered(red)", "delivered(blue)"]
    assert "retreat" in state.pending_exit
    assert "retreated(station)" in state.remaining
    assert state.holding is None
    assert state.facts["delivered(red)"] is True
    assert state.facts["delivered(blue)"] is True
    assert state.interrupted is not None
    assert state.interrupted.task_id == "give_blue"
    assert state.interrupted.stage_index == 8

    raw = _raw()
    continuation = copy.deepcopy(raw["answer"])
    continuation["goals"] = ["retreated(station)"]
    continuation["procedures"] = {
        "exit": {
            "parameters": [],
            "steps": [
                {
                    "action": "retreat",
                    "motion": [{"planner": "lin", "when": ["retreat_clear()"]}],
                }
            ],
        }
    }
    continuation["tasks"] = [
        {
            "id": "finish_retreat",
            "after": [],
            "priority": 1,
            "when": [],
            "call": "exit",
            "args": {},
            "result": "retreated(station)",
        }
    ]
    case2 = PublicCase.from_raw(raw).model_copy(update={"execution_state": state})
    catalog = load_catalog(CATALOG)
    program2 = compile_program(Ready.model_validate(continuation), case2, catalog)
    assert program2.revision == state.revision + 1
    world2 = World(
        profile="handover_v1",
        facts={**state.facts, "retreat_clear()": True},
    )
    trace2 = simulate(program2, world2, [])
    assert trace2.terminal == "completed"
    assert trace2.order == []
    assert [c.action for c in trace2.commands] == ["retreat"]
    state2 = snapshot(trace2)
    assert state2.pending_exit == []
    assert state2.remaining == []
    assert "delivered(red)" in state2.achieved
    assert "delivered(blue)" in state2.achieved
    assert "retreated(station)" in state2.achieved


def test_occupied_resume_skips_repeated_grasp_and_input_when_empty() -> None:
    trace, state, _ = _run(
        events=[
            {
                "at": "after_ascend_red",
                "set": "ptp_allowed(station)",
                "value": False,
            }
        ]
    )
    assert trace.terminal == "replan_required"
    assert state.holding == "red"
    assert state.interrupted is not None
    assert state.interrupted.task_id == "give_red"
    assert state.interrupted.stage_index == 4  # move_to

    raw = _raw()
    case2 = PublicCase.from_raw(raw).model_copy(update={"execution_state": state})
    catalog = load_catalog(CATALOG)
    program2 = compile_program(Ready.model_validate(raw["answer"]), case2, catalog)
    world2 = World(
        profile="handover_v1",
        facts={**state.facts, "ptp_allowed(station)": True},
    )
    trace2 = simulate(program2, world2, [])
    assert trace2.terminal == "completed"
    assert trace2.order == ["red", "blue"]
    # Resumed active red task starts with transfer, not another grasp.
    assert trace2.commands[0].action == "move_to"
    assert trace2.commands[0].target == "station"
    red_close = [c for c in trace2.commands if c.action == "close_gripper" and c.target == "red"]
    assert red_close == []
    blue_close = [c for c in trace2.commands if c.action == "close_gripper" and c.target == "blue"]
    assert len(blue_close) == 1
    state2 = snapshot(trace2)
    assert state2.holding is None
    assert state2.achieved == ["delivered(red)", "delivered(blue)"]
    assert state2.remaining == []


def _state_holding_red_blue_delivered() -> ExecutionState:
    return ExecutionState(
        revision=1,
        achieved=["delivered(blue)"],
        remaining=["delivered(red)"],
        holding="red",
        tool="gripper",
        interrupted=None,
        facts={
            "available(red)": True,
            "available(blue)": True,
            "ptp_allowed(red)": True,
            "ptp_allowed(blue)": True,
            "detour_allowed(red)": False,
            "detour_allowed(blue)": False,
            "linear_clear(red)": True,
            "linear_clear(blue)": True,
            "ptp_allowed(station)": True,
            "gripper_empty()": False,
            "lift_clear()": True,
            "retreat_clear()": True,
            "grasp_confirmed(red)": True,
            "delivered(blue)": True,
        },
        pending_exit=[],
    )


def test_continuation_rejects_repeat_grasp_and_repeat_delivery() -> None:
    raw = _raw()
    catalog = load_catalog(CATALOG)
    state = _state_holding_red_blue_delivered()
    case2 = PublicCase.from_raw(raw).model_copy(update={"execution_state": state})

    # Same full procedure would start by grasping held red again.
    answer = copy.deepcopy(raw["answer"])
    answer["goals"] = ["delivered(red)"]
    answer["tasks"] = [answer["tasks"][0]]
    answer["tasks"][0]["when"] = []
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(answer), case2, catalog)
    assert err.value.code in {"REGRASP_WITH_HELD", "HELD_OBJECT_RETAKE"}

    # Attempting to confirm delivery of an already delivered item is rejected.
    repeat_delivery = copy.deepcopy(answer)
    repeat_delivery["procedures"]["give"]["steps"] = [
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
        {"action": "open_gripper", "target": "blue", "on_failure": "operator"},
        {"action": "confirm_handover", "target": "blue", "on_failure": "operator"},
        {
            "action": "retreat",
            "motion": [{"planner": "lin", "when": ["retreat_clear()"]}],
        },
    ]
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(repeat_delivery), case2, catalog)
    assert err2.value.code in {"REPEAT_HANDOVER", "REGRASP_WITH_HELD"}

    # A proper continuation begins with transfer of the held object and succeeds.
    good = copy.deepcopy(answer)
    good["tasks"][0]["id"] = "deliver_held_red"
    good["tasks"][0]["when"] = ["grasp_confirmed(red)"]
    good["tasks"][0]["result"] = "delivered(red)"
    good["procedures"]["give"]["steps"] = repeat_delivery["procedures"]["give"]["steps"][:4] + [
        {
            "action": "retreat",
            "motion": [{"planner": "lin", "when": ["retreat_clear()"]}],
        }
    ]
    good["procedures"]["give"]["steps"][2]["target"] = "red"
    good["procedures"]["give"]["steps"][3]["target"] = "red"
    program = compile_program(Ready.model_validate(good), case2, catalog)
    world = World(profile="handover_v1", facts=dict(state.facts))
    trace = simulate(program, world, [])
    assert trace.terminal == "completed"
    assert trace.order == ["red"]
    assert not any(c.action == "close_gripper" for c in trace.commands)
    assert not any(
        c.action in {"open_gripper", "confirm_handover"} and c.target == "blue"
        for c in trace.commands
    )
    final = snapshot(trace)
    assert final.holding is None
    assert final.achieved == ["delivered(blue)", "delivered(red)"]
    assert final.remaining == []


def test_no_commands_after_protective_stop_continuation() -> None:
    raw = _raw()
    trace, state, _ = _run(
        events=[{"at": "during_approach_red", "signal": "protective_stop"}]
    )
    assert trace.terminal == "operator_required"
    assert state.facts["protective_stop()"] is True

    case2 = PublicCase.from_raw(raw).model_copy(update={"execution_state": state})
    catalog = load_catalog(CATALOG)
    program2 = compile_program(Ready.model_validate(raw["answer"]), case2, catalog)
    world2 = World(profile="handover_v1", facts=dict(state.facts))
    trace2 = simulate(program2, world2, [])
    assert trace2.terminal == "operator_required"
    assert trace2.commands == []
    assert trace2.order == []
    state2 = snapshot(trace2)
    assert state2.facts["protective_stop()"] is True
    assert "protective" in (state2.interrupted.reason or "").lower()


def test_receiver_permission_required_and_unknown_timeout() -> None:
    # Permission revoked after wait_for_receiver but before open_gripper.
    trace, state, _ = _run(
        events=[
            {
                "at": "before_open_gripper_red",
                "set": "receiver_ready(operator)",
                "value": False,
            }
        ]
    )
    assert trace.terminal == "operator_required"
    assert trace.order == []
    assert state.holding == "red"
    assert not any(c.action == "confirm_handover" for c in trace.commands)

    # Receiver readiness never confirmed -> wait_for_receiver bounded timeout.
    trace2, state2, _ = _run(
        events=[
            {
                "at": "during_wait_for_receiver_operator",
                "set": "receiver_ready(operator)",
                "value": "unknown",
            }
        ]
    )
    assert trace2.terminal == "operator_required"
    assert trace2.order == []
    assert not any(c.action == "open_gripper" for c in trace2.commands)
    assert state2.holding == "red"
    assert trace2.ticks >= 10


def test_task_attempt_limit_and_idle_exit_and_tick_limit() -> None:
    # Task fails at planner selection with suspend -> retried; 4th launch denied.
    trace, _state, _ = _run(
        overrides={"ptp_allowed(red)": False, "detour_allowed(red)": False}
    )
    assert trace.terminal == "operator_required"
    assert "attempt" in (trace.reason or "").lower()
    assert trace.order == []
    # Initial attempt + 2 retries allowed; no action was ever started.
    assert trace.commands == []
    assert trace.pauses == 3

    # Idle limit produces explicit exit, not fake completion.
    raw = _raw()
    raw["answer"]["on_idle"] = {"wait_ticks": 3, "then": "replan"}
    trace2, _, _ = _run(
        raw,
        overrides={"available(red)": False, "available(blue)": False},
    )
    assert trace2.terminal == "replan_required"
    assert trace2.commands == []
    assert trace2.ticks <= 5

    # Global 1000-tick limit caps an otherwise endless idle wait.
    raw3 = _raw()
    raw3["answer"]["on_idle"] = {"wait_ticks": 5000, "then": "replan"}
    trace3, _, _ = _run(
        raw3,
        overrides={"available(red)": False, "available(blue)": False},
    )
    assert trace3.terminal == "operator_required"
    assert "tick" in (trace3.reason or "").lower()
    assert trace3.ticks <= 1000
