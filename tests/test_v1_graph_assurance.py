from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qwen_sg.cli import app
from qwen_sg.config import load_config
from qwen_sg.llm.base import ProviderResult, ProviderRunnable, StageRequest, canonical_json
from qwen_sg.offline import offline_response_text
from qwen_sg.store import Store
from qwen_sg.v1_assurance import (
    ASSURANCE_VERSION,
    KNOWN_BRANCH_EVENTS,
    branch_applicability,
    expected_goal_facts,
    final_goal_errors,
    required_branch_events,
    required_continuation_events,
    run_closed_traces,
)
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_graph_svg import render_graph_svg
from qwen_sg.v1_models import (
    V1Progress,
    V1Ready,
    load_cube_example,
    parse_v1_answer,
    parse_v1_public,
    validate_v1_data,
)
from qwen_sg.v1_pipeline import _task_fields, generate_v1
from qwen_sg.v1_planner import (
    analyze_v1_public,
    generate_rationale_v1,
    generate_task_v1,
    plan_answer_v1,
    validate_rationale_v1_local,
)
from qwen_sg.v1_prompts import (
    parse_program_output,
    render_program,
    render_rationale_check,
    render_task,
    render_task_check,
    serialize_v1_pair,
    validate_v1_pair_consistency,
)
from qwen_sg.v1_review import (
    ReviewError,
    _revalidate_case,
    build_review_report,
    safe_component,
)
from qwen_sg.v1_smoke import V1_SMOKE_CASE_IDS
from qwen_sg.v1_runtime import (
    V1EventSource,
    V1RuntimeError,
    SymbolicExecutor,
    _command_preconditions_ok,
    _installed_capabilities,
    _installed_tool_ids,
    evaluate_predicate,
    initial_state,
)
from qwen_sg.v1_scenarios import (
    V1ClosedEvent,
    V1Scenario,
    build_v1_pilot_scenarios,
)
from qwen_sg.v1_traces import make_event_source

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Independent synthetic continuation fixtures (not tied to node ids of polza)
# ---------------------------------------------------------------------------


def _cube_public_raw() -> dict:
    return {
        "mode": "replan",
        "instruction": "Перенеси красный кубик в зону B2.",
        "scene": {
            "revision": 2,
            "fresh": True,
            "objects": [
                {"id": "cube_1", "type": "cube", "color": "red", "zone": "held", "graspable": True}
            ],
            "zones": [{"id": "B2", "occupied": False}],
            "relations": [
                {
                    "from": "current",
                    "to": "B2",
                    "direct": False,
                    "detour": True,
                    "shared": True,
                    "clearance": "normal",
                }
            ],
        },
        "robot": {
            "state": "stopped",
            "holding": "cube_1",
            "active_tool": "patron",
            "motion_permitted": True,
        },
        "tools": [
            {
                "id": "patron",
                "available": True,
                "installed": True,
                "capabilities": ["grasp", "hold", "release"],
            }
        ],
        "requirements": {
            "linear": ["descend", "lift", "lower"],
            "preference": "fast_feasible_detour",
        },
        "catalog": {
            "vocabulary": "pick-place-1",
            "pairs": [
                "pilz_industrial_motion_planner/PTP",
                "pilz_industrial_motion_planner/LIN",
                "ompl/RRTConnect",
            ],
            "actions": [
                "approach", "descend", "grasp", "lift", "transfer", "lower",
                "release", "verify", "refresh_scene",
            ],
            "goals": {
                "cube_1.above": ["pose", "cube_1", "approach"],
                "cube_1.grasp": ["pose", "cube_1", "descend"],
                "cube_1.up": ["pose", "cube_1", "lift"],
                "B2.above": ["pose", "B2", "transfer"],
                "B2.place": ["pose", "B2", "lower"],
            },
        },
        "progress": {
            "original_goal": "placed(cube_1,B)",
            "completed": ["holding(cube_1)", "transfer_ready(cube_1)"],
            "holding": "cube_1",
            "interrupted_node": "carry",
            "stop_confirmed": True,
            "reason": "goal_replaced",
            "changes": [
                {
                    "type": "confirmed_replacement",
                    "from": "B",
                    "to": "B2",
                    "source": "operator",
                }
            ],
            "remaining": ["placed(cube_1,B2)"],
            "remaining_replans": 1,
            "attempts": [
                {
                    "action": "transfer",
                    "target": "B",
                    "goal_ref": "B.above",
                    "revision": 1,
                    "tool": "patron",
                    "outcome": "interrupted",
                    "reason": "goal_replaced",
                    "pipeline": "pilz_industrial_motion_planner",
                    "planner": "PTP",
                }
            ],
            "exhausted": [],
        },
    }


def _cube_answer_raw() -> dict:
    return {
        "version": "v1",
        "status": "ready",
        "entry": "around",
        "nodes": [
            {
                "id": "around", "type": "motion", "action": "transfer", "target": "B2",
                "goal_type": "pose", "goal_ref": "B2.above",
                "pipeline": "ompl", "planner": "RRTConnect",
            },
            {
                "id": "direct", "type": "motion", "action": "transfer", "target": "B2",
                "goal_type": "pose", "goal_ref": "B2.above",
                "pipeline": "pilz_industrial_motion_planner", "planner": "PTP",
            },
            {
                "id": "lower", "type": "motion", "action": "lower", "target": "B2",
                "goal_type": "pose", "goal_ref": "B2.place",
                "pipeline": "pilz_industrial_motion_planner", "planner": "LIN",
            },
            {"id": "release", "type": "action", "action": "release", "target": "cube_1"},
            {"id": "verify", "type": "observe", "action": "verify"},
            {"id": "stop", "type": "wait", "condition": "stop_confirmed()", "max_ticks": 3},
            {"id": "again", "type": "observe", "action": "refresh_scene"},
            {"id": "wait", "type": "wait", "condition": "zone_clear(B2)", "max_ticks": 4},
            {"id": "route", "type": "wait", "condition": "route_restored(B2)", "max_ticks": 4},
            {"id": "new", "type": "replan", "reason": "goal_replaced"},
            {"id": "help", "type": "operator", "reason": "state_unconfirmed"},
            {"id": "ok", "type": "success", "result": "placed(cube_1,B2)"},
        ],
        "edges": [
            {"from": "around", "on": "done", "to": "lower"},
            {"from": "direct", "on": "done", "to": "lower"},
            {"from": "lower", "on": "done", "to": "release"},
            {"from": "release", "on": "done", "to": "verify"},
            {"from": "release", "on": "failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "verify", "on": "observed", "when": ["placed(cube_1,B2)"], "priority": 1, "to": "ok"},
            {"from": "verify", "on": "observed", "priority": 100, "to": "help"},
            {"from": "*", "on": "unavailable", "to": "help"},
            {"from": "*", "on": "interrupted", "to": "stop", "max_visits": 3, "exhausted_to": "help"},
            {"from": "*", "on": "plan_failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "*", "on": "timeout", "to": "help"},
            {"from": "stop", "on": "met", "to": "again"},
            {"from": "stop", "on": "timeout", "to": "help"},
            {"from": "again", "on": "observed", "when": ["goal_replaced(B2)"], "priority": 1, "to": "new"},
            {"from": "again", "on": "observed", "when": ["placed(cube_1,B2)"], "priority": 2, "to": "ok"},
            {"from": "again", "on": "observed", "when": ["zone_occupied(B2)"], "priority": 3, "to": "wait"},
            {"from": "again", "on": "observed", "when": ["route_waitable(B2)"], "priority": 4, "to": "route"},
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", "holding(cube_1)", "at_placement(cube_1)", "zone_clear(B2)"],
                "priority": 5, "to": "release", "max_visits": 1, "exhausted_to": "help",
            },
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", "transfer_ready(cube_1)", "direct_allowed(B2)"],
                "priority": 6, "to": "direct",
            },
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", "transfer_ready(cube_1)", "detour_allowed(B2)"],
                "priority": 7, "to": "around",
            },
            {"from": "again", "on": "observed", "priority": 100, "to": "help"},
            {"from": "wait", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "wait", "on": "timeout", "to": "help"},
            {"from": "route", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "route", "on": "timeout", "to": "help"},
        ],
    }


def _marker_public_raw() -> dict:
    return {
        "mode": "replan",
        "instruction": "Отметь точку на детали маркером.",
        "scene": {
            "revision": 2,
            "fresh": True,
            "objects": [
                {"id": "part_1", "type": "part", "color": "red", "zone": "A", "graspable": True}
            ],
            "zones": [{"id": "A", "occupied": True}, {"id": "B", "occupied": False}],
            "relations": [
                {
                    "from": "A", "to": "B", "direct": True, "detour": True,
                    "shared": True, "clearance": "normal",
                }
            ],
        },
        "robot": {
            "state": "stopped",
            "holding": None,
            "active_tool": None,
            "motion_permitted": True,
        },
        "tools": [
            {
                "id": "patron",
                "available": True,
                "installed": False,
                "capabilities": ["grasp", "hold", "release"],
                "change_method": "manual_swap",
                "change_permission": True,
            },
            {
                "id": "marker_0_alt",
                "available": True,
                "installed": False,
                "capabilities": ["mark"],
                "change_method": "manual_swap",
                "change_permission": True,
            },
        ],
        "requirements": {"linear": [], "preference": "fast"},
        "catalog": {
            "vocabulary": "v1-families-1",
            "pairs": [
                "pilz_industrial_motion_planner/PTP",
                "pilz_industrial_motion_planner/LIN",
                "ompl/RRTConnect",
            ],
            "actions": ["change_tool", "mark_point", "confirm_tool_use", "refresh_scene"],
            "goals": {},
            "mark_points": [
                {
                    "id": "part_1.point", "detail": "part_1",
                    "point": "point_1", "frame": "part_1",
                }
            ],
        },
        "progress": {
            "original_goal": "mark_confirmed(marker_0)",
            "completed": [],
            "holding": None,
            "interrupted_node": "apply",
            "stop_confirmed": False,
            "reason": "goal_replaced",
            "changes": [
                {
                    "type": "confirmed_replacement",
                    "from": "marker_0",
                    "to": "marker_0_alt",
                    "source": "operator",
                }
            ],
            "remaining": ["mark_confirmed(marker_0_alt)"],
            "remaining_replans": 1,
            "attempts": [
                {
                    "action": "mark_point", "target": "marker_0", "goal_ref": None,
                    "revision": 1, "tool": "marker_0", "outcome": "failed",
                    "reason": "goal_replaced",
                }
            ],
            "exhausted": [],
        },
    }


def _marker_answer_raw() -> dict:
    return {
        "version": "v1",
        "status": "ready",
        "entry": "install",
        "nodes": [
            {"id": "install", "type": "action", "action": "change_tool", "target": "marker_0_alt"},
            {"id": "apply", "type": "action", "action": "mark_point", "target": "marker_0_alt"},
            {"id": "confirm", "type": "observe", "action": "confirm_tool_use"},
            {"id": "recover", "type": "observe", "action": "refresh_scene"},
            {"id": "replan_goal", "type": "replan", "reason": "goal_replaced"},
            {"id": "operator_help", "type": "operator", "reason": "unconfirmed"},
            {"id": "success", "type": "success", "result": "mark_confirmed(marker_0_alt)"},
        ],
        "edges": [
            {"from": "install", "on": "done", "to": "apply"},
            {"from": "install", "on": "failed", "to": "recover", "max_visits": 1, "exhausted_to": "operator_help"},
            {"from": "apply", "on": "done", "to": "confirm"},
            {"from": "apply", "on": "failed", "to": "recover", "max_visits": 1, "exhausted_to": "operator_help"},
            {"from": "confirm", "on": "observed", "when": ["mark_confirmed(marker_0_alt)"], "priority": 1, "to": "success"},
            {"from": "confirm", "on": "observed", "priority": 100, "to": "operator_help"},
            {"from": "*", "on": "unavailable", "to": "operator_help"},
            {"from": "recover", "on": "observed", "when": ["goal_replaced(marker_0_alt)"], "priority": 1, "to": "replan_goal"},
            {"from": "recover", "on": "observed", "when": ["mark_confirmed(marker_0_alt)"], "priority": 2, "to": "success"},
            {"from": "recover", "on": "observed", "when": ["installed_tool(marker_0_alt)"], "priority": 3, "to": "apply", "max_visits": 1, "exhausted_to": "operator_help"},
            {"from": "recover", "on": "observed", "when": ["tool_available(marker_0_alt)", "tool_change_permitted(marker_0_alt)"], "priority": 4, "to": "install", "max_visits": 1, "exhausted_to": "operator_help"},
            {"from": "recover", "on": "observed", "priority": 100, "to": "operator_help"},
        ],
    }


def _cube_fixture():
    public = parse_v1_public(_cube_public_raw())
    answer = V1Ready.model_validate(_cube_answer_raw())
    assert validate_graph(answer, public).valid
    return public, answer


def _marker_fixture():
    public = parse_v1_public(_marker_public_raw())
    answer = V1Ready.model_validate(_marker_answer_raw())
    assert validate_graph(answer, public).valid
    return public, answer


class _VerifyUnavailable(V1EventSource):
    def __init__(self, action: str = "verify") -> None:
        self.action = action

    def on_observe(self, node, state, executor):  # type: ignore[override]
        if node.action == self.action:
            return {"outcome": "unavailable", "event": "observation_unavailable"}
        return None


class _ReleaseThenZone(V1EventSource):
    def __init__(self, next_occupancy) -> None:
        self.next_occupancy = next_occupancy
        self.failed = False
        self.refreshes = 0

    def on_node_enter(self, node, state, executor):  # type: ignore[override]
        action = getattr(node, "action", None)
        if action == "release" and not self.failed:
            self.failed = True
            return {"outcome": "failed", "event": "release_failed"}
        return None

    def on_observe(self, node, state, executor):  # type: ignore[override]
        if node.action == "refresh_scene" and self.failed:
            self.refreshes += 1
            state["zones"]["B2"]["occupied"] = self.next_occupancy
        return None


class _StaleTransfer(V1EventSource):
    def __init__(self, *, mode: str, revision: int = 2) -> None:
        self.mode = mode
        self.revision = revision
        self.calls = 0

    def on_node_enter(self, node, state, executor):  # type: ignore[override]
        if getattr(node, "action", None) != "transfer":
            return None
        self.calls += 1
        if self.mode == "attempt_then_done":
            if self.calls == 1:
                return {"outcome": "plan_failed", "attempt_id": 0, "event": "stale"}
            return {"outcome": "done", "event": "actual"}
        if self.mode == "attempt_only":
            return {"outcome": "plan_failed", "attempt_id": 0, "event": "stale"}
        if self.mode == "attempt_then_none":
            if self.calls == 1:
                return {"outcome": "plan_failed", "attempt_id": 0, "event": "stale"}
            return None
        if self.mode == "binding_then_done":
            if self.calls == 1:
                return {
                    "outcome": "done",
                    "attempt_id": 1,
                    "binding_version": 1,
                    "event": "stale_binding",
                }
            return {"outcome": "done", "event": "actual"}
        return None


class _EarlyTimeoutWait(V1EventSource):
    def __init__(self, *, confirm_at: int | None) -> None:
        self.confirm_at = confirm_at

    def on_tick(self, node, tick, state, executor):  # type: ignore[override]
        if tick == 1:
            return {"outcome": "timeout", "event": "early_timeout"}
        if self.confirm_at is not None and tick >= self.confirm_at:
            return {"confirmed": True, "event": "wait_confirmed"}
        return None


# ---------------------------------------------------------------------------
# 1.1/1.2 Independent continuations and critical regressions
# ---------------------------------------------------------------------------


def test_independent_continuations_nominal_paths_and_operator_fallback() -> None:
    public, answer = _cube_fixture()
    trace = SymbolicExecutor(answer, public).run()
    assert trace.terminal == "success"
    assert trace.path == ["around", "lower", "release", "verify", "ok"]
    assert trace.state_violations == []
    assert trace.final_state["objects"]["cube_1"]["zone"] == "B2"
    assert trace.final_state["robot"]["holding"] is None

    unavailable = SymbolicExecutor(
        answer, public, event_source=_VerifyUnavailable("verify")
    ).run()
    assert unavailable.terminal == "operator"
    assert unavailable.final_state["objects"]["cube_1"]["zone"] == "B2"
    assert "verify" in unavailable.path
    assert unavailable.final_state["pending_verify"]

    marker_public, marker_answer = _marker_fixture()
    marker_trace = SymbolicExecutor(marker_answer, marker_public).run()
    assert marker_trace.terminal == "success"
    assert marker_trace.path == ["install", "apply", "confirm", "success"]
    assert marker_trace.final_state["explicit_facts"]["mark_confirmed(marker_0_alt)"] is True
    confirmed = marker_trace.final_state["confirmed_marks"]["marker_0_alt"]
    assert confirmed["detail"] == "part_1"
    assert confirmed["point"] == "point_1"
    assert confirmed["frame"] == "part_1"

    marker_unavailable = SymbolicExecutor(
        marker_answer,
        marker_public,
        event_source=_VerifyUnavailable("confirm_tool_use"),
    ).run()
    assert marker_unavailable.terminal == "operator"
    assert marker_unavailable.final_state["objects"]["part_1"]["zone"] == "A"
    assert "mark_confirmed(marker_0_alt)" not in marker_unavailable.final_state["explicit_facts"]
    assert marker_unavailable.final_state["pending_observation"]["status"] == "pending"


def test_unknown_zone_after_failed_release_blocks_repeat_and_handles_free_or_occupied() -> None:
    public, answer = _cube_fixture()
    source = _ReleaseThenZone("unknown")
    executor = SymbolicExecutor(answer, public, event_source=source)
    trace = executor.run()
    assert trace.terminal == "operator"
    assert source.failed and source.refreshes == 1
    assert trace.path.count("release") == 1
    release_records = [r for r in trace.records if r.action == "release"]
    assert len(release_records) == 1 and release_records[0].outcome == "failed"
    assert "released:cube_1" not in " ".join(release_records[0].changes)
    assert release_records[0].state_after["objects"]["cube_1"]["zone"] == "held"
    assert trace.final_state["objects"]["cube_1"]["zone"] == "held"
    assert trace.final_state["robot"]["holding"] == "cube_1"

    # Same scene after refresh confirmed free: retry is allowed once and succeeds.
    free_source = _ReleaseThenZone(False)
    free_trace = SymbolicExecutor(answer, public, event_source=free_source).run()
    assert free_trace.terminal == "success"
    assert free_trace.path.count("release") == 2
    assert free_trace.final_state["objects"]["cube_1"]["zone"] == "B2"
    assert free_trace.final_state["robot"]["holding"] is None

    # Occupied target: no release; bounded wait routes to operator.
    occupied_source = _ReleaseThenZone(True)
    occupied_trace = SymbolicExecutor(answer, public, event_source=occupied_source).run()
    assert occupied_trace.terminal == "operator"
    assert occupied_trace.path.count("release") == 1
    assert occupied_trace.final_state["robot"]["holding"] == "cube_1"


def test_already_placed_result_not_released_again_and_lower_release_preconditions() -> None:
    public, answer = _cube_fixture()
    # Forbidden direct step to lower/release while target occupancy is unknown.
    unknown_raw = _cube_public_raw()
    unknown_raw["scene"]["zones"][0]["occupied"] = "unknown"
    unknown_public = parse_v1_public(unknown_raw)
    answer_raw = answer.model_dump(mode="json")
    nodes = {node["id"]: node for node in answer_raw["nodes"]}
    direct_lower = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "lower",
            "nodes": [nodes["lower"], nodes["ok"]],
            "edges": [{"from": "lower", "on": "done", "to": "ok"}],
        }
    )
    executor = SymbolicExecutor(direct_lower, unknown_public, static_validate=False)
    executor.state["at_transfer_zone"] = "B2"
    with pytest.raises(V1RuntimeError) as exc:
        executor.run()
    assert exc.value.code == "PLACEMENT_ZONE_NOT_CLEAR"
    assert "PLACEMENT_ZONE_NOT_CLEAR:B2" in executor.state_violations

    release_only = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "release",
            "nodes": [nodes["release"], nodes["ok"]],
            "edges": [{"from": "release", "on": "done", "to": "ok"}],
        }
    )
    executor = SymbolicExecutor(release_only, unknown_public, static_validate=False)
    executor.state["at_placement"] = ["cube_1"]
    executor.state["placement_zone"] = {"cube_1": "B2"}
    with pytest.raises(V1RuntimeError) as exc:
        executor.run()
    assert exc.value.code == "RELEASE_ZONE_NOT_CLEAR"
    assert "RELEASE_ZONE_NOT_CLEAR:B2" in executor.state_violations

    # After a confirmed placement the graph must not repeat release.
    repeat = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "around",
            "nodes": list(answer.model_dump(mode="json")["nodes"]),
            "edges": [
                {"from": "around", "on": "done", "to": "lower"},
                {"from": "lower", "on": "done", "to": "release"},
                {"from": "release", "on": "done", "to": "verify"},
                {"from": "verify", "on": "observed", "when": ["placed(cube_1,B2)"], "priority": 1, "to": "release", "max_visits": 1, "exhausted_to": "ok"},
                {"from": "release", "on": "failed", "to": "help"},
            ],
        }
    )
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(repeat, public, static_validate=False).run()
    assert exc.value.code in {
        "RELEASE_WITHOUT_HOLDING",
        "REPEATED_COMPLETED_ACTION",
        "SUCCESS_GOAL_MISMATCH",
    }


def test_foreign_attempt_and_stale_binding_are_ignored_never_substituted_done() -> None:
    public, answer = _cube_fixture()
    source = _StaleTransfer(mode="attempt_then_done")
    executor = SymbolicExecutor(answer, public, event_source=source)
    trace = executor.run()
    assert trace.terminal == "success"
    assert executor.late_results_ignored == 1
    assert any("attempt_id=0" in reason for reason in executor.ignored_results)
    assert "stale_result_ignored" in trace.events
    transfer_records = [r for r in trace.records if r.action == "transfer"]
    assert len(transfer_records) == 1 and transfer_records[0].outcome == "done"
    assert not any(r.outcome == "plan_failed" for r in trace.records)

    for mode in ("attempt_only", "attempt_then_none"):
        executor = SymbolicExecutor(
            answer, public, event_source=_StaleTransfer(mode=mode)
        )
        with pytest.raises(V1RuntimeError) as exc:
            executor.run()
        assert exc.value.code == "STALE_RESULT_UNCONFIRMED"
        assert executor.late_results_ignored >= 1
        assert executor.ignored_results
        assert executor.state.get("at_transfer_zone") is None
        assert executor.state["objects"]["cube_1"]["zone"] == "held"
        assert all(r.outcome != "done" for r in executor.records if r.action == "transfer")

    binding_source = _StaleTransfer(mode="binding_then_done", revision=2)
    executor = SymbolicExecutor(answer, public, event_source=binding_source)
    trace = executor.run()
    assert trace.terminal == "success"
    assert executor.late_results_ignored == 1
    assert any("binding_version=1" in reason for reason in executor.ignored_results)

    # Late handler also rejects stale attempt/binding and accepts only current.
    executor = SymbolicExecutor(answer, public)
    executor.run()
    last = executor.records[-1]
    old_attempt = executor.apply_confirmed_result(
        last.node_id,
        "success",
        attempt_id=last.attempt_id - 1,
        binding_version=last.binding_version,
        effect={"late_attempt": True},
    )
    old_binding = executor.apply_confirmed_result(
        last.node_id,
        "success",
        attempt_id=last.attempt_id,
        binding_version=last.binding_version - 1,
        effect={"late_binding": True},
    )
    assert old_attempt is False and old_binding is False
    assert "late_attempt" not in executor.state["explicit_facts"]
    assert "late_binding" not in executor.state["explicit_facts"]
    assert executor.late_results_ignored == 2


def test_wait_timeout_not_emitted_before_max_ticks_and_requires_confirmation() -> None:
    raw = _cube_public_raw()
    raw["scene"]["objects"][0]["zone"] = "B2"
    raw["robot"]["holding"] = None
    raw["scene"]["zones"][0]["occupied"] = False
    raw.pop("progress", None)
    raw["mode"] = "initial"
    raw["instruction"] = "Кубик уже находится в зоне B2."
    public = parse_v1_public(raw)
    graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "wait",
            "nodes": [
                {"id": "wait", "type": "wait", "condition": "zone_clear(B2)", "max_ticks": 3},
                {"id": "ok", "type": "success", "result": "placed(cube_1,B2)"},
                {"id": "help", "type": "operator", "reason": "wait_timeout"},
            ],
            "edges": [
                {"from": "wait", "on": "met", "to": "ok"},
                {"from": "wait", "on": "timeout", "to": "help"},
            ],
        }
    )
    trace = SymbolicExecutor(
        graph, public, event_source=_EarlyTimeoutWait(confirm_at=2)
    ).run()
    assert trace.terminal == "success"
    wait_record = next(r for r in trace.records if r.node_id == "wait")
    assert wait_record.outcome == "met"
    assert any("early_timeout_ignored" in item for item in wait_record.changes)
    assert any("wait_met" in item and "@tick2" in item for item in wait_record.changes)

    # No explicit confirmation: predicate truth alone does not satisfy met.
    timeout_trace = SymbolicExecutor(
        graph, public, event_source=_EarlyTimeoutWait(confirm_at=None)
    ).run()
    assert timeout_trace.terminal == "operator"
    timeout_record = next(r for r in timeout_trace.records if r.node_id == "wait")
    assert timeout_record.outcome == "timeout"
    assert "wait_timeout:zone_clear(B2)@3" in timeout_record.changes
    assert timeout_trace.node_visits == 2


def test_interruption_forbids_motion_until_stop_confirmed_and_fresh_scene() -> None:
    public, _ = _cube_fixture()
    graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "around",
            "nodes": [
                {
                    "id": "around", "type": "motion", "action": "transfer", "target": "B2",
                    "goal_type": "pose", "goal_ref": "B2.above",
                    "pipeline": "ompl", "planner": "RRTConnect",
                },
                {
                    "id": "lower", "type": "motion", "action": "lower", "target": "B2",
                    "goal_type": "pose", "goal_ref": "B2.place",
                    "pipeline": "pilz_industrial_motion_planner", "planner": "LIN",
                },
                {"id": "help", "type": "operator", "reason": "forbidden_motion"},
            ],
            "edges": [
                {"from": "around", "on": "interrupted", "to": "lower"},
                {"from": "lower", "on": "done", "to": "help"},
            ],
        }
    )

    class _InterruptSource(V1EventSource):
        def on_node_enter(self, node, state, executor):  # type: ignore[override]
            if node.action == "transfer":
                return {"outcome": "interrupted", "event": "human_interrupt"}
            return None

    executor = SymbolicExecutor(
        graph, public, event_source=_InterruptSource(), static_validate=False
    )
    with pytest.raises(V1RuntimeError) as exc:
        executor.run()
    assert exc.value.code == "STALE_FACTS"
    assert "STALE_FACTS" in executor.state_violations
    assert "MOTION_NOT_PERMITTED" in executor.state_violations
    assert executor.state.get("at_placement") == []
    assert executor.state.get("robot", {}).get("holding") == "cube_1"


# ---------------------------------------------------------------------------
# 2.3/2.4 Manual swap, observation, mark binding, handover recipient
# ---------------------------------------------------------------------------


def test_manual_swap_permission_installation_single_mount_capabilities_and_tcp() -> None:
    raw = _marker_public_raw()
    # Contradictory mount state and no explicit permission: permission cannot
    # be derived from the non-empty manual_swap string.
    raw_bad = copy.deepcopy(raw)
    raw_bad["robot"]["active_tool"] = None
    raw_bad["tools"][0]["installed"] = True
    raw_bad["tools"][1].pop("change_permission")
    public_bad = parse_v1_public(raw_bad)
    state_bad = initial_state(public_bad)
    assert evaluate_predicate("tool_change_permitted(marker_0_alt)", state_bad) is False
    assert _installed_tool_ids(state_bad) == []
    planned_bad = plan_answer_v1(public_bad)
    assert planned_bad.status == "blocked"

    public, _ = _marker_fixture()
    install_graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "install",
            "nodes": [
                {"id": "install", "type": "action", "action": "change_tool", "target": "marker_0_alt"},
                {"id": "help", "type": "operator", "reason": "installed"},
            ],
            "edges": [
                {"from": "install", "on": "done", "to": "help"},
                {"from": "install", "on": "failed", "to": "help"},
            ],
        }
    )
    executor = SymbolicExecutor(install_graph, public)
    executor.state["tool_bindings"] = {"old_tcp": 1}
    trace = executor.run()
    assert trace.terminal == "operator"
    assert _installed_tool_ids(executor.state) == ["marker_0_alt"]
    assert _installed_capabilities(executor.state) == {"mark"}
    assert _command_preconditions_ok(executor.state, "grasp") is False
    assert evaluate_predicate("installed_tool(grasp)", executor.state) is False
    assert executor.state["tool_bindings"] == {}
    assert evaluate_predicate("tcp_binding()", executor.state) is False
    assert executor.state["tools"]["patron"]["installed"] is False

    # Failed installation does not grant capabilities.
    class _FailedInstall(V1EventSource):
        def on_node_enter(self, node, state, executor):  # type: ignore[override]
            if node.action == "change_tool":
                return {"outcome": "failed", "event": "install_failed"}
            return None

    failed_exec = SymbolicExecutor(
        install_graph, public, event_source=_FailedInstall()
    )
    failed_exec.run()
    assert _installed_tool_ids(failed_exec.state) == []
    assert _installed_capabilities(failed_exec.state) == set()
    assert _command_preconditions_ok(failed_exec.state, "mark_point") is False

    # Explicit shared mount keeps both tools installed.
    shared_raw = _marker_public_raw()
    shared_raw["robot"]["active_tool"] = "patron"
    shared_raw["tools"][0].update({"installed": True, "shared_mount": True})
    shared_raw["tools"][1]["shared_mount"] = True
    shared_public = parse_v1_public(shared_raw)
    shared = SymbolicExecutor(install_graph, shared_public)
    shared.run()
    assert _installed_tool_ids(shared.state) == ["marker_0_alt", "patron"]
    assert {"grasp", "hold", "release", "mark"} <= _installed_capabilities(shared.state)


def test_mark_result_requires_independent_observation_binding_and_no_repeat() -> None:
    public, answer = _marker_fixture()
    raw = answer.model_dump(mode="json")
    raw["nodes"] = [n for n in raw["nodes"] if n["id"] != "confirm"]
    raw["edges"] = [
        edge for edge in raw["edges"]
        if edge.get("from") != "confirm" and edge.get("to") != "confirm"
    ]
    raw["edges"].append({"from": "apply", "on": "done", "to": "success"})
    bypass = V1Ready.model_validate(raw)
    report = validate_graph(bypass, public)
    assert not report.valid
    assert report.codes == [
        "SUCCESS_WITHOUT_EFFECT",
        "SUCCESS_WITHOUT_INDEPENDENT_OBSERVATION",
    ]
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(
            bypass, public, static_validate=False
        ).run()
    assert exc.value.code == "SUCCESS_WITHOUT_EFFECT"

    # Recovery edge relying on old mark confirmation is rejected statically.
    old_raw = answer.model_dump(mode="json")
    old_raw["nodes"][3]["id"] = "recover"
    old_raw["edges"].append(
        {
            "from": "recover", "on": "observed",
            "when": ["mark_confirmed(marker_0)"], "priority": 0,
            "to": "success",
        }
    )
    old_raw["edges"] = [
        edge for edge in old_raw["edges"]
        if not (edge.get("from") == "confirm" and edge.get("on") == "observed" and edge.get("when") == ["mark_confirmed(marker_0_alt)"])
    ]
    old_graph = V1Ready.model_validate(old_raw)
    old_report = validate_graph(old_graph, public)
    assert old_report.codes == [
        "UNKNOWN_TOOL",
        "SUCCESS_WITHOUT_EFFECT",
        "SUCCESS_WITHOUT_INDEPENDENT_OBSERVATION",
    ]

    # Confirmed mark is not repeated.
    repeat_raw = answer.model_dump(mode="json")
    repeat_raw["nodes"].append(
        {"id": "mark_again", "type": "action", "action": "mark_point", "target": "marker_0_alt"}
    )
    repeat_raw["edges"].append(
        {"from": "confirm", "on": "observed", "when": ["mark_confirmed(marker_0_alt)"], "priority": 0, "to": "mark_again"}
    )
    repeat_raw["edges"].append({"from": "mark_again", "on": "done", "to": "success"})
    repeat_graph = V1Ready.model_validate(repeat_raw)
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(repeat_graph, public, static_validate=False).run()
    assert "REPEATED_COMPLETED_ACTION" in str(exc.value)

    # Ambiguous mark point requires clarification instead of choosing silently.
    amb_raw = _marker_public_raw()
    amb_raw["catalog"]["mark_points"].append(
        {"id": "part_1.point2", "detail": "part_1", "point": "point_2", "frame": "part_1"}
    )
    amb_public = parse_v1_public(amb_raw)
    planned = plan_answer_v1(amb_public)
    assert planned.status == "clarification_required"
    assert "точк" in planned.question.casefold()


def test_handover_specific_receiver_readiness_repeat_cancel_revocation_and_operator_exit() -> None:
    scenarios = {item.id: item for item in build_v1_pilot_scenarios()}
    scenario = scenarios["v1-handover-b0-continuation"]
    public = scenario.public
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    target_zone = next(z.id for z in public.scene.zones if z.id.endswith("X"))
    assert target_zone == "H1X"

    class _WrongReceiverSource(V1EventSource):
        def on_node_enter(self, node, state, executor):  # type: ignore[override]
            if getattr(node, "action", None) == "wait_for_receiver":
                state.setdefault("explicit_facts", {})["receiver_ready(H2)"] = True
                return {"outcome": "failed", "event": "receiver_failed"}
            return None

    trace = SymbolicExecutor(
        answer, public, event_source=_WrongReceiverSource()
    ).run()
    assert trace.terminal == "operator"
    assert "release_to_human" not in [
        record.action for record in trace.records
    ]
    assert trace.final_state["explicit_facts"].get(f"receiver_requested({target_zone})") is True
    assert trace.final_state["explicit_facts"].get(f"receiver_ready({target_zone})") is None
    assert not any(
        key.startswith("handed_over(") and value is True
        for key, value in trace.final_state["explicit_facts"].items()
    )

    # Release is forbidden when only another recipient is ready.
    release_graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "request",
            "nodes": [
                {"id": "request", "type": "action", "action": "request_handover", "target": target_zone},
                {"id": "receiver", "type": "action", "action": "wait_for_receiver", "target": target_zone},
                {"id": "give", "type": "action", "action": "release_to_human", "target": "cube_1"},
                {"id": "help", "type": "operator", "reason": "not_ready"},
            ],
            "edges": [
                {"from": "request", "on": "done", "to": "receiver"},
                {"from": "request", "on": "failed", "to": "help"},
                {"from": "receiver", "on": "done", "to": "give"},
                {"from": "receiver", "on": "failed", "to": "give"},
                {"from": "give", "on": "done", "to": "help"},
                {"from": "give", "on": "failed", "to": "help"},
            ],
        }
    )
    executor = SymbolicExecutor(
        release_graph, public, event_source=_WrongReceiverSource(), static_validate=False
    )
    executor.state["at_handover_zone"] = target_zone
    with pytest.raises(V1RuntimeError) as exc:
        executor.run()
    assert exc.value.code == "STALE_FACTS"
    assert "RECEIVER_NOT_READY:H1X" in str(exc.value)

    # Repeated request without explicit cancellation is blocked by precondition.
    repeat_graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "request",
            "nodes": [
                {"id": "request", "type": "action", "action": "request_handover", "target": target_zone},
                {"id": "request2", "type": "action", "action": "request_handover", "target": target_zone},
                {"id": "help", "type": "operator", "reason": "stopped"},
            ],
            "edges": [
                {"from": "request", "on": "done", "to": "request2"},
                {"from": "request", "on": "failed", "to": "help"},
                {"from": "request2", "on": "done", "to": "help"},
                {"from": "request2", "on": "failed", "to": "help"},
            ],
        }
    )
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(repeat_graph, public, static_validate=False).run()
    assert "REQUEST_ALREADY_PENDING" in str(exc.value)

    # Explicit cancellation clears the request effect and allows a new request.
    cancel_graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": "request",
            "nodes": [
                {"id": "request", "type": "action", "action": "request_handover", "target": target_zone},
                {"id": "cancel", "type": "action", "action": "cancel_handover_request", "target": target_zone},
                {"id": "request2", "type": "action", "action": "request_handover", "target": target_zone},
                {"id": "help", "type": "operator", "reason": "stopped"},
            ],
            "edges": [
                {"from": "request", "on": "done", "to": "cancel"},
                {"from": "request", "on": "failed", "to": "help"},
                {"from": "cancel", "on": "done", "to": "request2"},
                {"from": "cancel", "on": "failed", "to": "help"},
                {"from": "request2", "on": "done", "to": "help"},
                {"from": "request2", "on": "failed", "to": "help"},
            ],
        }
    )
    cancel_exec = SymbolicExecutor(cancel_graph, public, static_validate=False)
    cancel_trace = cancel_exec.run()
    assert cancel_trace.terminal == "operator"
    assert cancel_exec.state["explicit_facts"].get(f"receiver_requested({target_zone})") is True
    assert cancel_exec.state["explicit_facts"].get(f"receiver_request_cleared({target_zone})") is False

    # Readiness revocation before release makes the graph fail instead of releasing.
    class _RevokeReady(V1EventSource):
        def on_node_enter(self, node, state, executor):  # type: ignore[override]
            if getattr(node, "action", None) == "handover" and node.type == "motion":
                state["explicit_facts"][f"receiver_ready({target_zone})"] = False
                return None
            return None

    revoked_exec = SymbolicExecutor(
        answer, public, event_source=_RevokeReady()
    )
    with pytest.raises(V1RuntimeError) as exc:
        revoked_exec.run()
    assert exc.value.code in {"RECEIVER_NOT_READY", "PRECONDITION_FAILED"}
    assert any("RECEIVER_NOT_READY" in item for item in revoked_exec.state_violations)


def test_composite_s1x_unknown_occupancy_blocks_motion_lowering_release_and_compares_free() -> None:
    scenarios = {item.id: item for item in build_v1_pilot_scenarios()}
    scenario = scenarios["v1-composite-b0-continuation"]
    assert scenario.public.progress is not None
    assert "S1X" in " ".join(scenario.public.progress.remaining)
    base_raw = scenario.public.public_dict()
    unknown_raw = copy.deepcopy(base_raw)
    for zone in unknown_raw["scene"]["zones"]:
        if zone["id"] == "S1X":
            zone["occupied"] = "unknown"
    unknown_public = parse_v1_public(unknown_raw)
    answer = plan_answer_v1(unknown_public)
    assert isinstance(answer, V1Ready)
    trace = SymbolicExecutor(answer, unknown_public).run()
    assert trace.terminal == "operator"
    assert not any(
        record.action in {"transfer", "lower", "release"}
        and record.outcome == "done"
        for record in trace.records
    )
    assert trace.final_state["objects"]["part_1"]["zone"] == "held"

    free_raw = copy.deepcopy(base_raw)
    for zone in free_raw["scene"]["zones"]:
        if zone["id"] == "S1X":
            zone["occupied"] = False
    free_public = parse_v1_public(free_raw)
    free_answer = plan_answer_v1(free_public)
    assert isinstance(free_answer, V1Ready)
    free_trace = SymbolicExecutor(free_answer, free_public).run()
    assert free_trace.terminal == "success"
    assert free_trace.final_state["objects"]["part_1"]["zone"] == "S1X"
    assert free_trace.final_state["robot"]["holding"] is None

    # A graph that picks a forbidden motion step is stopped by the executor and
    # records a graph violation, not a valid recovery.
    planner_raw = free_answer.model_dump(mode="json")
    nodes = {node["id"]: node for node in planner_raw["nodes"]}
    transfer_id = next(
        node["id"] for node in planner_raw["nodes"]
        if node.get("type") == "motion" and node.get("action") == "transfer"
    )
    forbidden_graph = V1Ready.model_validate(
        {
            "version": "v1",
            "status": "ready",
            "entry": transfer_id,
            "nodes": [nodes[transfer_id]],
            "edges": [],
        }
    )
    executor = SymbolicExecutor(
        forbidden_graph, unknown_public, static_validate=False
    )
    with pytest.raises(V1RuntimeError) as exc:
        executor.run()
    assert exc.value.code in {
        "TRANSFER_ROUTE_UNAVAILABLE",
        "DETOUR_CORRIDOR_UNAVAILABLE",
        "DIRECT_CORRIDOR_UNAVAILABLE",
    }
    assert executor.state_violations
    assert executor.state.get("at_transfer_zone") is None

    # Directly entering lower or release with unknown target zone is rejected.
    lower_node = next(
        node for node in planner_raw["nodes"]
        if node.get("action") == "lower"
    )
    lower_graph = V1Ready.model_validate(
        {"version": "v1", "status": "ready", "entry": "lower", "nodes": [lower_node], "edges": []}
    )
    lower_exec = SymbolicExecutor(lower_graph, unknown_public, static_validate=False)
    lower_exec.state["at_transfer_zone"] = "S1X"
    with pytest.raises(V1RuntimeError) as exc:
        lower_exec.run()
    assert "PLACEMENT_ZONE_NOT_CLEAR" in str(exc.value)

    release_node = next(
        node for node in planner_raw["nodes"]
        if node.get("action") == "release"
    )
    release_graph = V1Ready.model_validate(
        {"version": "v1", "status": "ready", "entry": release_node["id"], "nodes": [release_node], "edges": []}
    )
    release_exec = SymbolicExecutor(release_graph, unknown_public, static_validate=False)
    release_exec.state["placement_zone"] = {"part_1": "S1X"}
    release_exec.state["at_placement"] = ["part_1"]
    with pytest.raises(V1RuntimeError) as exc:
        release_exec.run()
    assert "RELEASE_ZONE_NOT_CLEAR" in str(exc.value)


# ---------------------------------------------------------------------------
# 3.1-3.4 Task inputs, acceptance branches, rationale, linked pairs
# ---------------------------------------------------------------------------


def test_task_inputs_public_goal_constraints_actions_and_four_families() -> None:
    scenarios = {item.id: item for item in build_v1_pilot_scenarios()}
    transfer = scenarios["v1-transfer-b0-parent"]
    handover = scenarios["v1-handover-b0-parent"]
    tool = scenarios["v1-tool-b0-parent"]
    composite = scenarios["v1-composite-b0-parent"]

    # A human mentioned as an obstacle is not a handover.
    transfer_raw = transfer.public.public_dict()
    transfer_raw["instruction"] = (
        "Перенеси красный кубик в зону B, не задевая человека."
    )
    transfer_public = parse_v1_public(transfer_raw)
    assert analyze_v1_public(transfer_public)["family"] in {"pick_place", "transfer"}
    assert plan_answer_v1(transfer_public).status == "ready"
    # Handover does not require missing lower and stays ready.
    assert "lower" not in handover.public.catalog.actions
    assert handover.public.requirements.linear == ["descend", "lift"]
    handover_answer = plan_answer_v1(handover.public)
    assert isinstance(handover_answer, V1Ready)
    # Mark and composite preserve all dependencies.
    tool_answer = plan_answer_v1(tool.public)
    assert isinstance(tool_answer, V1Ready)
    assert any(getattr(node, "action", None) == "mark_point" for node in tool_answer.nodes)
    comp_answer = plan_answer_v1(composite.public)
    assert isinstance(comp_answer, V1Ready)
    actions = {getattr(node, "action", None) for node in comp_answer.nodes}
    assert {"change_tool", "mark_point", "confirm_tool_use", "transfer", "lower", "release"} <= actions

    # Real serialized task/task_check messages include goal, constraints and
    # allowed actions, without hidden/reference/expected fields.
    for scenario in (transfer, handover, tool, composite):
        fields = _task_fields(scenario.public, scenario)
        task_messages = render_task(fields)
        check_messages = render_task_check(
            fields,
            scenario.public.instruction,
            catalog=scenario.public.catalog.model_dump(mode="json"),
        )
        for messages in (task_messages, check_messages):
            user = json.loads(messages[1].content)
            assert user["catalog"]["actions"] == scenario.public.catalog.actions
            assert user["catalog"]["goals"] == scenario.public.catalog.goals
            assert user["goal"]["family"] == scenario.family
            assert user["requirements"]["linear"] == scenario.public.requirements.linear
            assert user["requirements"].get("preference") == scenario.public.requirements.preference
            text = " ".join(message.content for message in messages)
            for forbidden in (
                "expected_terminal", "hidden_checks", "closed_events",
                "group_id", "reference_answer", "scenario_id",
            ):
                assert forbidden not in text
        generated = generate_task_v1(fields)
        instruction_text = generated["instruction"].casefold()
        if scenario.family == "handover":
            assert "передай" in instruction_text
        if scenario.family == "composite":
            assert "отметь" in instruction_text and "положи" in instruction_text
        if scenario.family == "tool_use":
            assert "отметь" in instruction_text and "перенеси" not in instruction_text
        if scenario.family == "transfer":
            assert "перенеси" in instruction_text and "передай" not in instruction_text


def test_pre_send_contradictory_input_rejected_without_provider_calls(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    config = load_config(config_path)
    scenarios = build_v1_pilot_scenarios(config.seed)
    target_id = "v1-handover-b0-parent"
    for index, scenario in enumerate(scenarios):
        if scenario.id != target_id:
            continue
        public_raw = scenario.public.public_dict()
        public_raw["requirements"]["linear"] = ["descend", "lift", "lower"]
        scenarios[index] = scenario.model_copy(
            update={"public": parse_v1_public(public_raw)}
        )

    calls: list[str] = []

    class Driver(ProviderRunnable):
        async def ainvoke(self, request: StageRequest, config=None, **kwargs):
            calls.append(request.stage)
            return ProviderResult(
                text=offline_response_text(request),
                provider="offline",
                model="fixture",
                profile="offline",
            )

    # Only run the pre-check path: reject bad case before any role; other cases
    # use the deterministic offline fixture.
    from qwen_sg.dispatch import DispatchHooks

    seen_calls: list[tuple[str, str]] = []

    def hook(case_id: str, stage: str, attempt: int) -> None:
        seen_calls.append((case_id, stage))

    summary = generate_v1(
        config,
        "contradiction-precheck",
        scenarios=scenarios,
        provider_factory=lambda p: Driver(),
        hooks=DispatchHooks(before_send=hook),
    )
    assert not any(case_id == target_id for case_id, _stage in seen_calls)
    assert summary.status == "completed"
    store = Store(config.database_path)
    try:
        row = store.get_case("contradiction-precheck", target_id)
        assert row is not None and row["status"] == "rejected"
        assert row["reason"] == "task_catalog_contradiction"
        diag = store.v1_diagnostics_for_case("contradiction-precheck", target_id)
        assert diag and diag[0]["code"] == "task_catalog_contradiction"
        assert "requirements" in diag[0]["path"] and "linear" in diag[0]["path"]
        assert "catalog.actions" in diag[0]["message"]
    finally:
        store.close()
    assert summary.rejected >= 1


def test_acceptance_branch_coverage_renaming_missed_event_and_goal_substitution() -> None:
    scenario = next(
        item for item in build_v1_pilot_scenarios()
        if item.id == "v1-transfer-b0-continuation"
    )
    answer = plan_answer_v1(scenario.public)
    assert isinstance(answer, V1Ready)
    traces, failures, hidden = run_closed_traces(scenario, answer, scenario.public)
    assert failures == []
    required = required_continuation_events(scenario)
    assert required
    coverage = hidden["assurance"]["branch_coverage"]
    assert coverage["required"] == len(required)
    assert coverage["passed_required"] == len(required)
    assert coverage["untested"] == []
    assert coverage["inapplicable"]

    # Renamed nodes with identical semantics pass all branches.
    raw = answer.model_dump(mode="json")
    mapping = {node["id"]: f"n_{index}" for index, node in enumerate(raw["nodes"])}
    for node in raw["nodes"]:
        node["id"] = mapping[node["id"]]
    for edge in raw["edges"]:
        if edge["from"] != "*":
            edge["from"] = mapping[edge["from"]]
        edge["to"] = mapping[edge["to"]]
        if "exhausted_to" in edge:
            edge["exhausted_to"] = mapping[edge["exhausted_to"]]
    raw["entry"] = mapping[raw["entry"]]
    renamed = V1Ready.model_validate(raw)
    renamed_traces, renamed_failures, renamed_hidden = run_closed_traces(
        scenario, renamed, scenario.public
    )
    assert renamed_failures == []
    assert renamed_hidden["assurance"]["branch_coverage"]["passed_required"] == len(required)

    # All known branch names are recorded; excluded continuation branches are
    # explicitly marked inapplicable with a reason instead of disappearing.
    assert set(coverage["branches"]) == set(KNOWN_BRANCH_EVENTS)
    composite = next(
        item for item in build_v1_pilot_scenarios()
        if item.id == "v1-composite-b0-continuation"
    )
    composite_answer = plan_answer_v1(composite.public)
    assert isinstance(composite_answer, V1Ready)
    _, composite_failures, composite_hidden = run_closed_traces(
        composite, composite_answer, composite.public
    )
    assert composite_failures == []
    composite_branches = composite_hidden["assurance"]["branch_coverage"]["branches"]
    assert set(composite_branches) == set(KNOWN_BRANCH_EVENTS)
    assert composite_branches["tool_change_unconfirmed"]["status"] == "inapplicable"
    assert (
        composite_branches["tool_change_unconfirmed"]["reason"]
        == "tool_change_completed_in_parent_for_replan"
    )

    # Only nominal trace: applicable failure branches remain unverified.
    nominal_only = scenario.model_copy(
        update={"closed_events": [event for event in scenario.closed_events if event.event == "nominal"]}
    )
    _, missing_failures, missing_hidden = run_closed_traces(
        nominal_only, answer, scenario.public
    )
    assert any(item.startswith("branch_unverified:") for item in missing_failures)
    assert missing_hidden["assurance"]["branch_coverage"]["untested"]
    assert required_branch_events(nominal_only)

    # Same rule for initial mode: nominal-only must not pass acceptance.
    initial = next(
        item for item in build_v1_pilot_scenarios()
        if item.id == "v1-transfer-b0-parent"
    )
    initial_answer = plan_answer_v1(initial.public)
    assert isinstance(initial_answer, V1Ready)
    initial_nominal = initial.model_copy(
        update={"closed_events": [event for event in initial.closed_events if event.event == "nominal"]}
    )
    _, initial_missing, initial_hidden = run_closed_traces(
        initial_nominal, initial_answer, initial.public
    )
    initial_required = required_branch_events(initial_nominal)
    assert initial_required
    assert "human_blocks_direct_only" in initial_required
    assert any(
        item.startswith("branch_unverified:human_blocks_direct_only")
        for item in initial_missing
    )
    assert initial_hidden["assurance"]["branch_coverage"]["untested"]
    assert set(initial_hidden["assurance"]["branch_coverage"]["branches"]) == set(
        KNOWN_BRANCH_EVENTS
    )

    # Event that never triggers is a failure with the event identifier.
    missed_event = V1ClosedEvent(
        id="missed_branch",
        event="observation_unavailable",
        anchor_action="release_to_human",
        expected_terminal="operator",
    )
    with_missed = scenario.model_copy(
        update={"closed_events": [*scenario.closed_events, missed_event]}
    )
    missed_traces, missed_failures, _ = run_closed_traces(
        with_missed, answer, scenario.public
    )
    assert any("missed_branch" in item and "event_not_triggered" in item for item in missed_failures)
    missed_record = next(item for item in missed_traces if item["trace_id"] == "missed_branch")
    payload = json.loads(missed_record["payload_json"])
    assert payload["assurance"]["fired"] is False
    assert payload["assurance"]["selected_edges"]

    # Goal substitution: wrong success result is rejected statically and at runtime.
    bad_raw = answer.model_dump(mode="json")
    success_node = next(node for node in bad_raw["nodes"] if node["type"] == "success")
    success_node["result"] = "placed(cube_1,B)"
    bad_graph = V1Ready.model_validate(bad_raw)
    report = validate_graph(bad_graph, scenario.public)
    assert report.has("SUCCESS_GOAL_MISMATCH")
    with pytest.raises(V1RuntimeError) as exc:
        SymbolicExecutor(bad_graph, scenario.public, static_validate=False).run()
    assert exc.value.code in {"SUCCESS_WITHOUT_EFFECT", "SUCCESS_GOAL_MISMATCH"}
    final_errors = final_goal_errors(
        scenario.public,
        {
            "fresh": True,
            "robot": {"holding": None},
            "objects": {"cube_1": {"zone": "B"}},
            "zones": {"B2": {"occupied": False}},
            "explicit_facts": {},
            "pending_verify": [],
            "transfer_ready": [],
            "confirmed_marks": {},
            "trajectories": {},
        },
    )
    assert any("final_goal_not_satisfied" in item for item in final_errors)


def test_rationale_grounding_contradictions_guarantees_and_variant_pair_equality() -> None:
    example = load_cube_example()
    public = example.initial.public
    answer = example.initial.answer
    good = generate_rationale_v1(answer, public=public)
    assert validate_rationale_v1_local(good, answer, public) == []
    assert validate_rationale_v1_local(
        "Граф гарантированно быстрее всех и всегда работает.", answer, public
    )
    assert validate_rationale_v1_local(
        "Будущее событие произойдёт по скрытой трассе.", answer, public
    )
    cube_public, cube_answer = _cube_fixture()
    assert any(
        item["code"] == "contradicts_route_fact"
        for item in validate_rationale_v1_local(
            "Прямой проход к B2 разрешён, успех подтверждается placed(cube_1,B2).",
            cube_answer,
            cube_public,
        )
    )
    assert validate_rationale_v1_local(good, answer, public) == []
    assert any(
        item["code"] == "missing_planner_rationale"
        for item in validate_rationale_v1_local(
            "Успех подтверждается placed(cube_1,B).", answer, public
        )
    )
    # Unsupported route claims in a graph without motion.
    marker_public, marker_answer = _marker_fixture()
    old_style = (
        "Обход через B не устраняет причину сбоя; установка change_tool ведёт к "
        "apply, успех подтверждается mark_confirmed(marker_0_alt)."
    )
    issues = validate_rationale_v1_local(old_style, marker_answer, marker_public)
    assert any(item["code"] == "route_claim_without_motion" for item in issues)
    marker_good = generate_rationale_v1(marker_answer, public=marker_public)
    assert validate_rationale_v1_local(marker_good, marker_answer, marker_public) == []

    # Replan rationale must mention current target and saved effects.
    cube_public, cube_answer = _cube_fixture()
    missing_goal = "Граф предусматривает укладку и при отказе ведёт к оператору."
    assert any(
        item["code"] in {"missing_current_goal", "missing_success_condition"}
        for item in validate_rationale_v1_local(missing_goal, cube_answer, cube_public)
    )
    contradictory = "Кубик не удерживается, нужно захватить его и перенести в B2."
    assert any(
        item["code"] in {"contradicts_saved_effects", "contradicts_route_fact"}
        for item in validate_rationale_v1_local(contradictory, cube_answer, cube_public)
    )

    # direct and reasoning wrappers must contain exactly the same graph.
    pair = serialize_v1_pair(answer, good)
    assert validate_v1_pair_consistency(pair.direct, pair.reasoning)["graph_equal"] is True
    wrapper = json.loads(pair.reasoning)
    wrapper["answer"] = copy.deepcopy(wrapper["answer"])
    wrapper["answer"]["entry"] = "help"
    mismatch = validate_v1_pair_consistency(
        pair.direct, canonical_json(wrapper)
    )
    assert mismatch["graph_equal"] is False
    assert mismatch["error"] == "direct_reasoning_graph_mismatch"


def test_prepared_continuation_counted_separately_from_complete_pair(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw["budget"]["max_attempts_per_stage"] = 1
    raw["budget"]["max_program_repairs"] = 0
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    config = load_config(config_path)
    target = "v1-transfer-b0-parent"
    target_scenario = next(
        item for item in build_v1_pilot_scenarios(config.seed)
        if item.id == target
    )
    # Statically valid but fails every closed event trace (operator-only graph).
    invalid = {
        "version": "v1",
        "status": "ready",
        "entry": "help",
        "nodes": [{"id": "help", "type": "operator", "reason": "forced"}],
        "edges": [],
    }

    class RejectParentDriver(ProviderRunnable):
        def __init__(self) -> None:
            self.current: str | None = None

        async def ainvoke(self, request: StageRequest, config=None, **kwargs):
            if request.stage == "program" and self.current == target:
                return ProviderResult(
                    text=canonical_json(invalid),
                    provider="offline",
                    model="fake",
                    profile="offline",
                )
            return ProviderResult(
                text=offline_response_text(request),
                provider="offline",
                model="fixture",
                profile="offline",
            )

    driver = RejectParentDriver()

    def hook(case_id: str, stage: str, attempt: int) -> None:
        driver.current = case_id

    scenarios = build_v1_pilot_scenarios(config.seed)
    for idx, item in enumerate(scenarios):
        if item.id == target:
            scenarios[idx] = item.model_copy(update={"open_events": []})
    summary = generate_v1(
        config,
        "prepared-cont",
        scenarios=scenarios,
        provider_factory=lambda profile: driver,
        hooks=__import__("qwen_sg.dispatch", fromlist=["DispatchHooks"]).DispatchHooks(before_send=hook),
    )
    assert summary.status == "completed"
    assert summary.accepted == 59 and summary.rejected == 1
    # Local review report is generated automatically after run completion.
    assert (tmp_path / "prepared-cont" / "review.md").is_file()
    assert (tmp_path / "prepared-cont" / "cases" / "v1-transfer-b0-continuation" / "review.md").is_file()
    store = Store(config.database_path)
    try:
        parent = store.get_case("prepared-cont", "v1-transfer-b0-parent")
        child = store.get_case("prepared-cont", "v1-transfer-b0-continuation")
        assert parent is not None and parent["status"] == "rejected"
        assert child is not None and child["status"] == "accepted"
        # All trace failures are kept in the visible reason and detailed data,
        # never truncated to the first three.
        expected_event_ids = {event.id for event in target_scenario.closed_events}
        reason = parent["reason"] or ""
        assert reason.startswith("trace_failed:")
        for event_id in expected_event_ids:
            assert f"{event_id}:event=" in reason
        assert len(expected_event_ids) > 3
        assert "confirmed_replacement" in reason
        diagnostics = [
            item for item in store.v1_diagnostics_for_case("prepared-cont", target)
            if item.get("artifact") == "closed_traces"
        ]
        assert len(diagnostics) == len(expected_event_ids)
        assert any("confirmed_replacement" in item["message"] for item in diagnostics)
        versions = store.v1_program_versions_for_case("prepared-cont", target)
        trace_version = next(v for v in versions if v["status"] == "trace_failed")
        failures = trace_version["verification"]["closed_trace_failures"]
        assert len(failures) == len(expected_event_ids)
        assert any("confirmed_replacement" in item for item in failures)
        meta = json.loads(child["meta_json"])
        assert meta["pair_status"] == "prepared_continuation"
        assert meta["full_pair"] is False
        report = store.load_v1_report("prepared-cont")
        assert report is not None
        assert report.prepared_continuations == 1
        assert report.complete_pairs == 19
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4. Review, SVG geometry, redaction, ownership and isolated fixtures
# ---------------------------------------------------------------------------


def _make_review_fixture_db(
    tmp_path: Path,
    *,
    run_id: str = "fixture-review-1",
    include_historical: bool = True,
    secrets: bool = False,
    extra_initial_nominal: bool = False,
) -> Path:
    """Build a self-contained synthetic SQLite DB (no dependency on runs/)."""
    db = tmp_path / f"{run_id}.sqlite3"
    store = Store(db)
    scenarios = {item.id: item for item in build_v1_pilot_scenarios(42)}
    config = {
        "contract_version": "v1",
        "run_mode": "smoke",
        "seed": 42,
        "prompt_version": "v1-prompts-2",
        "preference_rules_version": "v1-preferences-1",
        "vocabulary": "v1-families-1",
        "profile_version": "iiwa_arm_31-1.0",
        "providers": {
            "polza_ai": {
                "driver": "openai_compatible",
                "model": "fixture-model",
                "auth": "api_key_env",
                "api_key_env": "POLZA_API_KEY",
                "billing": "metered",
            }
        },
        "routes": {
            stage: ["polza_ai"]
            for stage in (
                "task", "task_check", "program", "program_check",
                "rationale", "rationale_check",
            )
        },
    }
    if not include_historical:
        config.pop("prompt_version", None)
    try:
        store.create_or_verify_run(
            run_id,
            fingerprint="fixture-fingerprint",
            config_json=json.dumps(config, ensure_ascii=False, sort_keys=True),
            seed=42,
            catalog_hash="fixture-catalog",
            template_hash="old-run-hash" if include_historical else "",
            contract_version="v1",
            profile_version="iiwa_arm_31-1.0",
            profile_hash="old-profile-hash" if include_historical else "",
        )
        store.update_run_status(
            run_id,
            "failed",
            error_class="smoke_failed",
            error_message="smoke failed: zero_accepted:handover, zero_accepted:composite",
        )

        transfer = scenarios["v1-transfer-b0-continuation"]
        raw = plan_answer_v1(transfer.public).model_dump(mode="json")
        # Keep exactly 27 edge records and the historical entry route
        # around -> lower -> release -> verify -> ok (4 used edges).
        raw["entry"] = "around"
        raw["edges"].pop(1)
        for node in raw["nodes"]:
            if node["id"] == "open":
                node["id"] = "release"
            if node["type"] == "replan":
                node["reason"] = "goal_replaced"
            if secrets and node["type"] == "replan":
                node["reason"] = "token=sk-secret-123"
        for edge in raw["edges"]:
            for key in ("from", "to", "exhausted_to"):
                if edge.get(key) == "open":
                    edge[key] = "release"
        transfer_answer = V1Ready.model_validate(raw)
        transfer_trace = SymbolicExecutor(transfer_answer, transfer.public).run()
        assert transfer_trace.terminal == "success"
        assert len(transfer_answer.edges) == 27
        transfer_rationale = generate_rationale_v1(
            transfer_answer, public=transfer.public
        )
        if secrets:
            transfer_rationale += " token=sk-secret-123 Bearer sk-bearer-xyz"

        tool = scenarios["v1-tool-b0-continuation"]
        tool_raw = plan_answer_v1(tool.public).model_dump(mode="json")
        for node in tool_raw["nodes"]:
            if node["id"] == "mount":
                node["id"] = "install"
            if node["id"] == "ok":
                node["id"] = "success"
            if node["type"] == "replan" and secrets:
                node["reason"] = "token=sk-secret-123"
        if tool_raw["entry"] == "mount":
            tool_raw["entry"] = "install"
        for edge in tool_raw["edges"]:
            for key in ("from", "to", "exhausted_to"):
                if edge.get(key) == "mount":
                    edge[key] = "install"
                if edge.get(key) == "ok":
                    edge[key] = "success"
        tool_answer = V1Ready.model_validate(tool_raw)
        tool_trace = SymbolicExecutor(tool_answer, tool.public).run()
        assert tool_trace.terminal == "success"
        assert len(tool_answer.edges) == 12
        tool_rationale = (
            "Обход через B не устраняет причину сбоя; установка change_tool ведёт к apply, "
            "успех подтверждается mark_confirmed(marker_0_alt)."
        )
        if secrets:
            tool_rationale += " token=sk-secret-123 Bearer sk-bearer-xyz"

        def add_case(
            case_id: str,
            scenario: Any,
            *,
            status: str,
            family: str,
            answer: Any = None,
            rationale: str | None = None,
            reason: str | None = None,
            answer_status: str | None = None,
            traces: list[dict[str, Any]] | None = None,
            meta_extra: dict[str, Any] | None = None,
            parent_id: str | None = None,
            group_id: str | None = None,
        ) -> None:
            public_dict = scenario.public.public_dict()
            if secrets:
                public_dict["instruction"] += " token=sk-secret-123 Bearer sk-bearer-xyz"
            meta: dict[str, Any] = {
                "closed_events": [
                    event.model_dump(mode="json") for event in scenario.closed_events
                ],
            }
            if include_historical and answer is not None:
                meta["prompt_version"] = "v1-prompts-2"
                meta["prompt_set_hash"] = "old-case-hash"
            if meta_extra:
                meta.update(meta_extra)
            store.finalize_v1_case(
                run_id,
                case_id,
                group_id=group_id or scenario.group_id,
                episode_id=scenario.episode_id,
                family=family,
                status=status,
                reason=reason,
                public_json=json.dumps(public_dict, ensure_ascii=False, sort_keys=True),
                answer_status=answer_status,
                answer_json=canonical_json(answer.model_dump(mode="json")) if answer is not None else None,
                program_json=canonical_json(answer.model_dump(mode="json")) if answer is not None else None,
                rationale=rationale,
                traces=traces or [],
                checks=[
                    {
                        "check_id": "graph_static",
                        "passed": True,
                        "payload_json": canonical_json({
                            "valid": True,
                            "issues": [],
                            "version": "v1-graph-validation-1",
                        }),
                    }
                ] if answer is not None else [],
                patterns=list(scenario.patterns),
                test_only=False,
                operation=scenario.operation,
                secondary_family=None,
                meta=meta,
                profile_version="iiwa_arm_31-1.0",
                profile_hash="old-profile-hash" if include_historical else None,
                parent_case_id=parent_id,
                source_trace_id=scenario.source_trace_id,
                split="validation",
                mode=scenario.public.mode,
                vocabulary=scenario.public.catalog.vocabulary,
                rules_version="v1-preferences-1" if include_historical else None,
                preference={
                    "rules_version": "v1-preferences-1",
                    "prompt_set_hash": "old-case-hash" if include_historical else "unknown",
                    "vocabulary": scenario.public.catalog.vocabulary,
                },
                hidden_checks=None,
            )

        def trace_entry(
            trace_id: str,
            trace: Any,
            *,
            error: str | None = None,
        ) -> dict[str, Any]:
            payload: dict[str, Any] = {
                "closed_event": "nominal",
                "expected_terminal": "success",
                "trace": trace.model_dump(mode="json"),
            }
            if error:
                payload["error"] = error
            return {
                "trace_id": trace_id,
                "passed": True,
                "terminal": "success",
                "payload_json": canonical_json(payload),
            }

        transfer_id = "v1-transfer-b0-continuation"
        tool_id = "v1-tool-b0-continuation"
        if secrets:
            transfer_id = 'case-<&>"-token=sk-secret-123'
        add_case(
            transfer_id,
            transfer,
            status="accepted",
            family="transfer",
            answer=transfer_answer,
            rationale=transfer_rationale,
            answer_status="ready",
            traces=[
                trace_entry(
                    "nominal",
                    transfer_trace,
                    error=(
                        "trace token=sk-secret-123 Bearer sk-bearer-xyz"
                        if secrets
                        else None
                    ),
                ),
                trace_entry("z_extra", transfer_trace),
            ],
            parent_id="v1-transfer-b0-parent",
        )
        add_case(
            tool_id,
            tool,
            status="accepted",
            family="tool_use",
            answer=tool_answer,
            rationale=tool_rationale,
            answer_status="ready",
            traces=[trace_entry("nominal", tool_trace)],
            parent_id="v1-tool-b0-parent",
        )
        rejected_specs = {
            "v1-transfer-b0-parent": ("transfer", "task_catalog_mismatch", None),
            "v1-handover-b0-parent": ("handover", "answer_status_mismatch", "blocked"),
            "v1-handover-b0-continuation": ("handover", "program_check_rejected", "ready"),
            "v1-tool-b0-parent": ("tool_use", "task_check_rejected", None),
            "v1-composite-b0-parent": ("composite", "task_catalog_mismatch", None),
            "v1-composite-b0-continuation": ("composite", "program_check_rejected", "ready"),
        }
        for case_id, (family, reason, answer_status) in rejected_specs.items():
            scenario = scenarios[case_id]
            add_case(
                case_id,
                scenario,
                status="rejected",
                family=family,
                reason=reason,
                answer_status=answer_status,
                parent_id=(
                    "v1-transfer-b0-parent" if case_id == "v1-transfer-b0-continuation"
                    else "v1-tool-b0-parent" if case_id == "v1-tool-b0-continuation"
                    else "v1-handover-b0-parent" if case_id == "v1-handover-b0-continuation"
                    else "v1-composite-b0-parent" if case_id == "v1-composite-b0-continuation"
                    else None
                ),
            )
        store.save_v1_diagnostics(
            run_id,
            "v1-transfer-b0-parent",
            "task_check",
            1,
            [
                {
                    "case_id": "v1-transfer-b0-parent",
                    "family": "transfer",
                    "stage": "task_check",
                    "attempt": 1,
                    "artifact": "task_check",
                    "code": "task_catalog_mismatch",
                    "path": ["instruction"],
                    "message": (
                        "token=sk-secret-123 Bearer sk-bearer-xyz"
                        if secrets
                        else "requested effect contradicts catalog"
                    ),
                }
            ],
        )
        if extra_initial_nominal:
            cube = load_cube_example()
            add_case(
                "fixture-initial-nominal-only",
                scenarios["v1-transfer-b0-parent"],
                status="accepted",
                family="transfer",
                answer=cube.initial.answer,
                rationale=generate_rationale_v1(
                    cube.initial.answer, public=cube.initial.public
                ),
                answer_status="ready",
                meta_extra={
                    "closed_events": [
                        {
                            "id": "nominal",
                            "event": "nominal",
                            "anchor_action": "transfer",
                            "anchor_target": "B",
                            "expected_terminal": "success",
                        }
                    ]
                },
                parent_id=None,
            )
    finally:
        store.close()
    return db


def test_review_synthetic_fixture_metadata_old_revalidation_and_idempotency(tmp_path: Path) -> None:
    run_id = "fixture-review-1"
    db = _make_review_fixture_db(tmp_path, run_id=run_id)
    runs_root = tmp_path / "runs"
    preview_dir = runs_root / run_id / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    sentinel = preview_dir / "sentinel.json"
    sentinel.write_text('{"keep": true}\n', encoding="utf-8")
    preview_before = {p.relative_to(preview_dir): p.read_bytes() for p in preview_dir.rglob("*") if p.is_file()}
    db_before = hashlib.sha256(db.read_bytes()).hexdigest()
    report = build_review_report(run_id, db, runs_root=runs_root)
    assert report["ok"] is True
    assert report["processed_cases"] == 8
    assert (report["accepted"], report["rejected"]) == (2, 6)
    assert report["complete_pairs"] == 0 and report["prepared_continuations"] == 2
    assert report["source"]["kind"] == "api"
    assert report["unfinished_cases"] == []
    # Historical metadata is taken from stored config/meta, never from current code.
    assert report["prompt_version"] == "v1-prompts-2"
    assert report["prompt_set_hash"] == "old-run-hash"
    assert report["revalidation_rules"]["prompt_version"] == "v1-prompts-7"
    assert report["revalidation_rules"]["prompt_version"] != report["prompt_version"]
    assert report["revalidation_rules"]["prompt_set_hash"] != report["prompt_set_hash"]
    overview = Path(report["review_path"]).read_text(encoding="utf-8")
    assert "v1-prompts-2" in overview
    assert "old-run-hash" in overview
    assert "v1-prompts-7" in overview
    assert "Локальная повторная проверка" in overview
    for case in report["cases"]:
        assert f"cases/{case['case_id']}/review.md" in overview

    run_dir = runs_root / run_id
    transfer_dir = run_dir / "cases/v1-transfer-b0-continuation"
    transfer_text = (transfer_dir / "review.md").read_text(encoding="utf-8")
    assert "around → lower → release → verify → ok" in transfer_text
    assert "release" in transfer_text and "не использован" in transfer_text
    transfer_validation = json.loads((transfer_dir / "validation.json").read_text())
    historical = transfer_validation["versions"]["historical"]
    assert historical["prompt_version"] == "v1-prompts-2"
    assert historical["prompt_set_hash"] == "old-case-hash"
    assert transfer_validation["versions"]["revalidation_rules"]["prompt_version"] == "v1-prompts-7"
    assert transfer_validation["versions"]["revalidation_rules"]["assurance_version"] == ASSURANCE_VERSION
    assert transfer_validation["coverage"]["original"]["visited_edges"] == 4
    assert transfer_validation["coverage"]["original"]["total_edges"] == 27
    # Revalidation metadata is separate and historical unknown fields are explicit.
    parent_validation = json.loads(
        (run_dir / "cases/v1-transfer-b0-parent/validation.json").read_text()
    )
    assert parent_validation["versions"]["historical"]["prompt_version"] == "v1-prompts-2"
    assert parent_validation["versions"]["historical"]["prompt_set_hash"] == "old-run-hash"

    transfer_svg = (transfer_dir / "graph.svg").read_text(encoding="utf-8")
    assert 'data-route="true"' in transfer_svg
    assert "МАРШРУТ:" in transfer_svg
    assert "<script" not in transfer_svg.lower()
    assert "xlink:href" not in transfer_svg.lower()
    assert 'href="http' not in transfer_svg.lower()
    ET.fromstring(transfer_svg)

    tool_dir = run_dir / "cases/v1-tool-b0-continuation"
    tool_text = (tool_dir / "review.md").read_text(encoding="utf-8")
    assert "install → apply → confirm → success" in tool_text
    tool_validation = json.loads((tool_dir / "validation.json").read_text())
    assert tool_validation["coverage"]["original"]["visited_edges"] == 3
    assert tool_validation["coverage"]["original"]["total_edges"] == 12
    assert tool_validation["versions"]["historical"]["prompt_version"] == "v1-prompts-2"
    tool_svg = (tool_dir / "graph.svg").read_text(encoding="utf-8")
    assert 'data-route="true"' in tool_svg
    ET.fromstring(tool_svg)

    # Rejected before graph: no fictitious answer/trace/graph.
    parent_dir = run_dir / "cases/v1-transfer-b0-parent"
    assert (parent_dir / "review.md").is_file()
    assert (parent_dir / "input.json").is_file()
    assert not (parent_dir / "answer.json").exists()
    assert not (parent_dir / "graph.svg").exists()
    assert not (parent_dir / "rationale.txt").exists()
    parent_validation_data = json.loads((parent_dir / "validation.json").read_text())
    assert parent_validation_data["status_original"] == "rejected"
    assert parent_validation_data["reason_original"] == "task_catalog_mismatch"
    assert "answer" in parent_validation_data["missing_data"]
    assert "public_input" not in parent_validation_data["missing_data"]
    parent_text = (parent_dir / "review.md").read_text(encoding="utf-8")
    assert "task_catalog_mismatch" in parent_text
    assert "отсутствует" in parent_text

    # Revalidation is separate from original verdict; all details are visible.
    assert report["revalidation"]["originally_accepted"] == 2
    assert report["revalidation"]["accepted_still_ok"] == 1
    flagged = report["revalidation"]["accepted_now_flagged"]
    assert len(flagged) == 1 and flagged[0][0] == "v1-tool-b0-continuation"
    assert "route_claim_without_motion" in flagged[0][1]
    # No truncation of failures: all failures are stored in structured details.
    assert "trace_failures" in tool_validation["revalidation"]
    assert "rationale_issues" in tool_validation["revalidation"]

    # Source DB and preview bytes are untouched; repeated build is byte-identical.
    assert hashlib.sha256(db.read_bytes()).hexdigest() == db_before
    preview_after = {p.relative_to(preview_dir): p.read_bytes() for p in preview_dir.rglob("*") if p.is_file()}
    assert preview_after == preview_before
    generated_before = {
        p.relative_to(run_dir): p.read_bytes()
        for p in run_dir.rglob("*")
        if p.is_file() and "preview" not in p.relative_to(run_dir).parts
    }
    build_review_report(run_id, db, runs_root=runs_root)
    generated_after = {
        p.relative_to(run_dir): p.read_bytes()
        for p in run_dir.rglob("*")
        if p.is_file() and "preview" not in p.relative_to(run_dir).parts
    }
    assert generated_before == generated_after


def test_review_revalidation_failures_not_truncated(tmp_path: Path) -> None:
    run_id = "fixture-truncation"
    db = _make_review_fixture_db(tmp_path, run_id=run_id)
    # Replace the accepted transfer answer by a statically valid operator-only
    # graph so many closed-event traces fail, including confirmed_replacement.
    operator_answer = canonical_json(
        {
            "version": "v1",
            "status": "ready",
            "entry": "help",
            "nodes": [{"id": "help", "type": "operator", "reason": "forced"}],
            "edges": [],
        }
    )
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "UPDATE cases SET answer_json=?, program_json=? WHERE run_id=? AND case_id=?",
            (operator_answer, operator_answer, run_id, "v1-transfer-b0-continuation"),
        )
        con.commit()
    finally:
        con.close()
    runs_root = tmp_path / "runs"
    report = build_review_report(run_id, db, runs_root=runs_root)
    case = next(
        item for item in report["cases"]
        if item["case_id"] == "v1-transfer-b0-continuation"
    )
    failure_data = case["revalidation_failures"]
    assert len(failure_data["trace_failures"]) > 3
    assert any(
        "confirmed_replacement" in item for item in failure_data["trace_failures"]
    )
    assert "confirmed_replacement" in (case["revalidation_reason"] or "")
    flagged = dict(report["revalidation"]["accepted_now_flagged"])
    assert "confirmed_replacement" in flagged["v1-transfer-b0-continuation"]
    validation = json.loads(
        (
            runs_root / run_id / "cases/v1-transfer-b0-continuation/validation.json"
        ).read_text()
    )
    assert len(validation["revalidation"]["trace_failures"]) == len(
        failure_data["trace_failures"]
    )
    assert any(
        "confirmed_replacement" in item
        for item in validation["revalidation"]["trace_failures"]
    )
    case_text = (
        runs_root / run_id / "cases/v1-transfer-b0-continuation/review.md"
    ).read_text()
    assert "confirmed_replacement" in case_text


def test_review_unknown_historical_metadata_and_missing_evidence(tmp_path: Path) -> None:
    run_id = "fixture-unknown-meta"
    db = _make_review_fixture_db(
        tmp_path / "meta", run_id=run_id, include_historical=False
    )
    report = build_review_report(
        run_id, db, runs_root=tmp_path / "meta" / "runs"
    )
    validation = json.loads(
        (
            tmp_path / "meta" / "runs" / run_id
            / "cases/v1-transfer-b0-continuation/validation.json"
        ).read_text()
    )
    hist = validation["versions"]["historical"]
    assert hist["prompt_version"] == "unknown"
    assert hist["prompt_set_hash"] == "unknown"
    assert "prompt_version" in hist["unknown_fields"]
    assert "prompt_set_hash" in hist["unknown_fields"]
    assert validation["versions"]["revalidation_rules"]["prompt_version"] == "v1-prompts-7"
    overview = Path(report["review_path"]).read_text(encoding="utf-8")
    assert "промпты `unknown`" in overview
    assert "не сохранено" in overview

    # Missing public input: no acceptance claim, explicit missing evidence.
    db2 = _make_review_fixture_db(tmp_path / "missing-public", run_id="fixture-missing-public")
    con = sqlite3.connect(str(db2))
    try:
        con.execute(
            "UPDATE cases SET public_json='' WHERE run_id=? AND case_id=?",
            ("fixture-missing-public", "v1-transfer-b0-continuation"),
        )
        con.commit()
    finally:
        con.close()
    build_review_report(
        "fixture-missing-public", db2, runs_root=tmp_path / "missing-public" / "runs"
    )
    val_public = json.loads(
        (
            tmp_path / "missing-public/runs/fixture-missing-public/cases"
            "/v1-transfer-b0-continuation/validation.json"
        ).read_text()
    )
    reval = val_public["revalidation"]
    assert reval["accepted_under_new_rules"] is False
    assert reval["acceptance_status"] == "insufficient_evidence"
    assert "public_input" in reval["missing_data"]

    # Missing rationale: no acceptance claim.
    db3 = _make_review_fixture_db(tmp_path / "missing-rationale", run_id="fixture-missing-rationale")
    con = sqlite3.connect(str(db3))
    try:
        con.execute(
            "UPDATE cases SET rationale=NULL WHERE run_id=? AND case_id=?",
            ("fixture-missing-rationale", "v1-transfer-b0-continuation"),
        )
        con.commit()
    finally:
        con.close()
    build_review_report(
        "fixture-missing-rationale", db3, runs_root=tmp_path / "missing-rationale" / "runs"
    )
    val_rationale = json.loads(
        (
            tmp_path / "missing-rationale/runs/fixture-missing-rationale/cases"
            "/v1-transfer-b0-continuation/validation.json"
        ).read_text()
    )
    reval_r = val_rationale["revalidation"]
    assert reval_r["accepted_under_new_rules"] is False
    assert "rationale" in reval_r["missing_data"]

    # Missing scenario is explicitly rejected as insufficient evidence too.
    cube = load_cube_example()
    direct = _revalidate_case(
        {},
        cube.initial.public,
        cube.initial.answer,
        generate_rationale_v1(cube.initial.answer, public=cube.initial.public),
        None,
    )
    assert direct["accepted_under_new_rules"] is False
    assert "scenario" in direct["missing_data"]

    # Initial case with only nominal event: required branches are untested and
    # acceptance is forbidden due to missing required traces.
    db4 = _make_review_fixture_db(
        tmp_path / "initial-nominal",
        run_id="fixture-initial-nominal",
        extra_initial_nominal=True,
    )
    build_review_report(
        "fixture-initial-nominal", db4, runs_root=tmp_path / "initial-nominal" / "runs"
    )
    val_initial = json.loads(
        (
            tmp_path / "initial-nominal/runs/fixture-initial-nominal/cases"
            "/fixture-initial-nominal-only/validation.json"
        ).read_text()
    )
    reval_i = val_initial["revalidation"]
    assert reval_i["accepted_under_new_rules"] is False
    assert reval_i["acceptance_status"] in {"rejected", "insufficient_evidence"}
    assert reval_i["branch_coverage"]["required"] > 0
    assert reval_i["branch_coverage"]["untested"]
    assert any("branch_unverified" in item for item in reval_i["trace_failures"])
    assert "required_traces_not_passed" in reval_i["missing_data"]


def test_review_cli_redacts_all_artifacts_including_svg_without_key(tmp_path: Path) -> None:
    run_id = "fixture-secret"
    db = _make_review_fixture_db(
        tmp_path, run_id=run_id, secrets=True
    )
    runner = CliRunner()
    runs_root = tmp_path / "reports"
    result = runner.invoke(
        app,
        [
            "review", "--run-id", run_id, "--database", str(db),
            "--runs-dir", str(runs_root),
        ],
        env={"POLZA_API_KEY": ""},
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    all_paths = [p for p in runs_root.rglob("*") if p.is_file()]
    all_text = ""
    for path in all_paths:
        assert "sk-secret-123" not in str(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "sk-secret-123" not in text, path
        assert "sk-bearer-xyz" not in text, path
        all_text += text
    assert "sk-secret-123" not in result.output
    assert "sk-bearer-xyz" not in result.output
    assert "sk-secret-123" not in all_text
    # SVG remains valid XML after redaction and is among the checked artifacts.
    svgs = list(runs_root.rglob("*.svg"))
    assert svgs
    for svg_path in svgs:
        ET.fromstring(svg_path.read_text(encoding="utf-8"))
    # Path traversal-like case id is sanitized inside cases/.
    assert "cases" in {p.name for p in (runs_root / run_id).iterdir()}
    assert not (runs_root.parent / "escape").exists()
    assert safe_component("../escape") == "_escape"


def test_review_ownership_foreign_files_stale_owned_and_symlink_security(tmp_path: Path) -> None:
    run_id = "fixture-owner"
    db = _make_review_fixture_db(tmp_path / "db", run_id=run_id)
    runs_root = tmp_path / "runs"
    report = build_review_report(run_id, db, runs_root=runs_root)
    assert report["ok"] is True
    run_dir = runs_root / run_id
    case_dir = run_dir / "cases/v1-transfer-b0-continuation"
    manifest = json.loads((case_dir / ".qwen_sg_review_owned.json").read_text())
    assert manifest["generator"] == "qwen_sg.v1_review"
    assert "traces/nominal.json" in manifest["files"]
    assert "traces/z_extra.json" in manifest["files"]

    # Foreign files in traces/ and case dir must never be deleted or overwritten.
    foreign_trace = case_dir / "traces/foreign.json"
    foreign_trace.write_text('{"foreign": true}\n', encoding="utf-8")
    foreign_note = case_dir / "notes.txt"
    foreign_note.write_text("foreign note", encoding="utf-8")
    # Remove one stored trace from the temporary DB: only the stale generator-
    # owned trace must disappear, foreign files stay untouched.
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "DELETE FROM traces WHERE run_id=? AND case_id=? AND trace_id='z_extra'",
            (run_id, "v1-transfer-b0-continuation"),
        )
        con.commit()
    finally:
        con.close()
    build_review_report(run_id, db, runs_root=runs_root)
    assert not (case_dir / "traces/z_extra.json").exists()
    assert (case_dir / "traces/nominal.json").is_file()
    assert foreign_trace.read_text(encoding="utf-8") == '{"foreign": true}\n'
    assert foreign_note.read_text(encoding="utf-8") == "foreign note"
    # Manifest lists only generator-owned files.
    updated_manifest = json.loads((case_dir / ".qwen_sg_review_owned.json").read_text())
    assert "traces/foreign.json" not in updated_manifest["files"]
    assert "notes.txt" not in updated_manifest["files"]

    # Replacing an owned report file by a symlink is rejected and the target
    # outside the report directory remains unchanged.
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-original", encoding="utf-8")
    input_path = case_dir / "input.json"
    input_path.unlink()
    input_path.symlink_to(outside)
    with pytest.raises(ReviewError) as exc:
        build_review_report(run_id, db, runs_root=runs_root)
    assert exc.value.code == "unsafe_symlink"
    assert outside.read_text(encoding="utf-8") == "outside-original"

    # Fresh report with foreign file and no ownership manifest refuses overwrite.
    root2 = tmp_path / "runs2"
    foreign_case_dir = root2 / run_id / "cases/v1-transfer-b0-continuation"
    foreign_case_dir.mkdir(parents=True)
    (foreign_case_dir / "traces").mkdir()
    (foreign_case_dir / "traces/nominal.json").write_text("FOREIGN", encoding="utf-8")
    with pytest.raises(ReviewError) as exc2:
        build_review_report(run_id, db, runs_root=root2)
    assert exc2.value.code == "unowned_report_file"
    assert (foreign_case_dir / "traces/nominal.json").read_text(encoding="utf-8") == "FOREIGN"
    assert not (foreign_case_dir / "review.md").exists()

    # Symlinked traces directory is rejected before writing outside the root.
    root3 = tmp_path / "runs3"
    linked_case = root3 / run_id / "cases/v1-transfer-b0-continuation"
    linked_case.mkdir(parents=True)
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (linked_case / "traces").symlink_to(outside_dir)
    with pytest.raises(ReviewError) as exc3:
        build_review_report(run_id, db, runs_root=root3)
    assert exc3.value.code == "unsafe_symlink"
    assert list(outside_dir.iterdir()) == []

    # Symlinked run review.md is rejected without following it.
    root4 = tmp_path / "runs4"
    linked_run = root4 / run_id
    linked_run.mkdir(parents=True)
    outside_review = tmp_path / "outside-review.md"
    outside_review.write_text("outside-review", encoding="utf-8")
    (linked_run / "review.md").symlink_to(outside_review)
    with pytest.raises(ReviewError) as exc4:
        build_review_report(run_id, db, runs_root=root4)
    assert exc4.value.code == "unsafe_symlink"
    assert outside_review.read_text(encoding="utf-8") == "outside-review"


def test_graph_svg_geometry_full_labels_distinct_edges_two_examples() -> None:
    from qwen_sg.v1_graph_svg import _edge_description

    examples = [_cube_fixture(), _marker_fixture()]
    for public, base_answer in examples:
        trace = SymbolicExecutor(base_answer, public).run()
        svg = render_graph_svg(base_answer, trace, case_id='case<&>"')
        root = ET.fromstring(svg)
        assert "case&lt;&amp;&gt;&quot;" in svg
        assert "<script" not in svg.lower()
        assert "http://" not in svg.replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in svg
        assert "url(http" not in svg
        assert 'data-route="true"' in svg
        assert "МАРШРУТ:" in svg
        assert "Старт:" in svg
        route_path = " → ".join(trace.path)
        assert route_path in svg
        assert "max_visits" in svg and "исчерпание" in svg
        assert "from=*" in svg

        ns = {"s": "http://www.w3.org/2000/svg"}
        # Geometry: badges are outside all node rectangles and distinct.
        node_boxes: list[tuple[float, float, float, float]] = []
        for group in root.findall(".//s:g[@class]", ns):
            classes = group.attrib.get("class", "").split()
            if "node" in classes:
                rect = group.find("s:rect", ns)
                assert rect is not None
                node_boxes.append(
                    (
                        float(group.attrib["data-x"]),
                        float(group.attrib["data-y"]),
                        float(group.attrib["data-width"]),
                        float(group.attrib["data-height"]),
                    )
                )
        assert node_boxes
        badge_positions: list[tuple[float, float]] = []
        for group in root.findall(".//s:g[@class]", ns):
            classes = group.attrib.get("class", "").split()
            if "edge-label" in classes:
                bx = float(group.attrib["data-badge-x"])
                by = float(group.attrib["data-badge-y"])
                for rx, ry, rw, rh in node_boxes:
                    assert not (rx <= bx <= rx + rw and ry <= by <= ry + rh), (
                        "edge badge overlaps node box",
                        bx, by, (rx, ry, rw, rh),
                    )
                badge_positions.append((bx, by))
        assert len(badge_positions) == len(
            [edge for edge in base_answer.edges if edge.from_ != "*"]
        )
        assert len(set(badge_positions)) == len(badge_positions)
        # Every non-wildcard edge has a distinct path; legend includes full text.
        paths = [
            element.attrib["d"]
            for element in root.findall(".//s:path", ns)
            if "edge" in element.attrib.get("class", "").split()
        ]
        assert len(paths) == len(set(paths))
        legend_texts = {
            int(element.attrib["data-edge-index"]): element.text or ""
            for element in root.findall(".//s:text[@class='edge-legend']", ns)
        }
        for idx, edge in enumerate(base_answer.edges):
            expected = _edge_description(idx, edge, is_route=idx in {
                int(record.chosen_edge["index"])
                for record in trace.records
                if isinstance(record.chosen_edge, dict)
            })
            assert legend_texts[idx] == expected
            assert len(legend_texts[idx]) > 0

    # Long full subtitle/reason is wrapped but never truncated, and coinciding
    # edges get distinct curved paths and badges.
    raw_public = _cube_public_raw()
    raw_answer = _cube_answer_raw()
    long_reason = (
        "длинное-полное-объяснение-без-сокращения " * 4
    ).strip()
    for node in raw_answer["nodes"]:
        if node["id"] == "help":
            node["reason"] = long_reason
    # Duplicate the same source/target pair to test coinciding edges.
    raw_answer["edges"].append(
        {"from": "around", "on": "interrupted", "to": "lower", "priority": 99}
    )
    public = parse_v1_public(raw_public)
    answer = V1Ready.model_validate(raw_answer)
    svg = render_graph_svg(answer, None, case_id="long")
    root = ET.fromstring(svg)
    ns = {"s": "http://www.w3.org/2000/svg"}
    # All text lines inside the help node group reconstruct the full reason.
    help_group = next(
        g for g in root.findall(".//s:g[@class]", ns)
        if g.attrib.get("data-node-id") == "help"
    )
    help_lines = [t.text or "" for t in help_group.findall("s:text", ns)]
    joined = " ".join(help_lines)
    assert "объяснение" in joined and "сокращения" in joined
    assert long_reason in joined
    paths = [
        element.attrib["d"]
        for element in root.findall(".//s:path", ns)
        if "edge" in element.attrib.get("class", "").split()
    ]
    assert len(paths) == len(set(paths))
    # Two edges from around to lower have distinct paths despite same endpoints.
    round_trip_paths = [
        element.attrib["d"]
        for element in root.findall(".//s:path", ns)
        if element.attrib.get("data-from") == "around"
        and element.attrib.get("data-to") == "lower"
    ]
    assert len(round_trip_paths) == 2
    assert round_trip_paths[0] != round_trip_paths[1]
