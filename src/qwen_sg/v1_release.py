"""v1 release acceptance: exact 31-pair profile, operation matrix, goal
negative tests, negative validator tests, algorithm coverage in train/test and
full-release blocking conditions from ``release.md``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import Field

from qwen_sg.config import Config
from qwen_sg.models import StrictModel
from qwen_sg.v1_catalog import (
    FULL_VOCABULARY,
    Vocabulary,
    classify_capabilities,
    get_vocabulary,
)
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_models import (
    V1Ready,
    load_cube_example,
    parse_v1_answer,
    parse_v1_public,
    validate_v1_data,
)
from qwen_sg.v1_planner import _generic_graph, plan_answer_v1
from qwen_sg.v1_registry import (
    EXPECTED_V1_PAIR_SET,
    GOAL_TYPES,
    PAIR_RECORDS,
    PAIR_REGISTRY,
    PREFERENCE_RULES_VERSION,
    V1_PAIR_IDS,
    V1_PAIR_SET,
    V1_REGISTRY_VERSION,
    compare_v1_pair_set,
    pair_supports_goal_type,
    validate_motion_contract,
)
from qwen_sg.v1_runtime import (
    V1EventSource,
    V1RuntimeError,
    SymbolicExecutor,
    evaluate_predicate,
    initial_state,
)
from qwen_sg.v1_scenarios import (
    build_v1_pilot_scenarios,
    build_special_operation_scenarios,
)
from qwen_sg.v1_traces import make_event_source


class NegativeTestReport(StrictModel):
    version: str = "v1-negative-tests-1"
    passed: bool = True
    total: int = 0
    failed: list[str] = Field(default_factory=list)
    results: list[dict[str, Any]] = Field(default_factory=list)


class OperationMatrixEntry(StrictModel):
    operation: str
    kind: str
    family: str
    autonomous_execution_allowed: bool
    success_trace: bool
    failure_check: bool
    negative_autonomous_rejected: bool = False
    passed: bool = False
    details: list[str] = Field(default_factory=list)


class OperationMatrixReport(StrictModel):
    version: str = "v1-operation-matrix-1"
    passed: bool = True
    total_operations: int = 0
    passed_operations: int = 0
    failed_operations: list[str] = Field(default_factory=list)
    entries: list[OperationMatrixEntry] = Field(default_factory=list)
    low_level_excluded: bool = True


class GoalNegativeReport(StrictModel):
    version: str = "v1-goal-negative-1"
    passed: bool = True
    total: int = 0
    failed: list[str] = Field(default_factory=list)


class FullReleaseReport(StrictModel):
    version: Literal["v1-release-1"] = "v1-release-1"
    contract_version: Literal["v1"] = "v1"
    allowed: bool = False
    full_release_allowed: bool = False
    reasons: list[str] = Field(default_factory=list)
    deficits: dict[str, int] = Field(default_factory=dict)
    registry_version: str = V1_REGISTRY_VERSION
    profile_version: str = "iiwa_arm_31-1.0"
    profile_hash: str = ""
    preference_rules_version: str = PREFERENCE_RULES_VERSION
    vocabulary: str | None = None
    pair_set: dict[str, Any] = Field(default_factory=dict)
    registry_missing: list[str] = Field(default_factory=list)
    registry_unexpected: list[str] = Field(default_factory=list)
    pair_goal_matrix: dict[str, Any] = Field(default_factory=dict)
    negative_validator_tests: NegativeTestReport = Field(default_factory=NegativeTestReport)
    goal_negative_tests: GoalNegativeReport = Field(default_factory=GoalNegativeReport)
    operation_matrix: OperationMatrixReport = Field(default_factory=OperationMatrixReport)
    selected_pairs_train: list[str] = Field(default_factory=list)
    selected_pairs_test: list[str] = Field(default_factory=list)
    selected_pairs_missing_train: list[str] = Field(default_factory=list)
    selected_pairs_missing_test: list[str] = Field(default_factory=list)
    selected_pairs_unexpected_train: list[str] = Field(default_factory=list)
    selected_pairs_unexpected_test: list[str] = Field(default_factory=list)
    goal_types_missing: dict[str, list[str]] = Field(default_factory=dict)
    coverage_absent: bool = False
    fixtures_present: bool = False
    tokenizer_verified: bool = False
    training_ready: Literal["verified", "unverified"] = "unverified"
    acceptance_gate: dict[str, Any] | None = None
    acceptance_fraction: str | None = None
    acceptance_threshold_met: bool | None = None
    acceptance_reasons: list[str] = Field(default_factory=list)
    acceptance_warnings: list[str] = Field(default_factory=list)
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


# ---------------------------------------------------------------------------
# Negative validator tests
# ---------------------------------------------------------------------------


_RELEASE_CACHE: dict[tuple[str, str], Any] = {}


def run_negative_validator_tests(
    vocabulary: Vocabulary | None = None,
) -> NegativeTestReport:
    vocab = vocabulary or FULL_VOCABULARY
    cached = _RELEASE_CACHE.get(("negative", vocab.name))
    if isinstance(cached, NegativeTestReport):
        return cached.model_copy(deep=True)
    example = load_cube_example()
    raw_answer = example.initial.answer.model_dump(mode="json")
    public_raw = example.initial.public.public_dict()
    results: list[dict[str, Any]] = []

    def record(name: str, rejected: bool, code: str | None, expected: str) -> None:
        results.append(
            {
                "name": name,
                "rejected": rejected,
                "code": code,
                "expected": expected,
                "passed": bool(rejected and code and expected in code),
            }
        )

    def parse_failure(name: str, raw_text: str, expected: str) -> None:
        try:
            parse_v1_answer(raw_text)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", type(exc).__name__)
            record(name, True, str(code), expected)
        else:
            record(name, False, None, expected)

    def graph_failure(name: str, answer_raw: dict[str, Any], public_obj: Any, expected: str) -> None:
        try:
            answer = validate_v1_data(answer_raw)
            if isinstance(answer, V1Ready):
                report = validate_graph(answer, public_obj)
                codes = report.codes
                found = next((c for c in codes if expected in c), codes[0] if codes else None)
                record(name, not report.valid and bool(found), found, expected)
            else:
                record(name, False, None, expected)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", type(exc).__name__)
            record(name, True, str(code), expected)

    good_text = json.dumps(raw_answer, ensure_ascii=False, separators=(",", ":"))
    parse_failure(
        "duplicate_key",
        good_text.replace('"version":"v1"', '"version":"v1","version":"v1"', 1),
        "DUPLICATE_KEY",
    )
    bad = copy.deepcopy(raw_answer)
    bad["unknown_attribute"] = 1
    parse_failure(
        "unknown_attribute", json.dumps(bad, ensure_ascii=False), "SCHEMA_ERROR"
    )
    bad = copy.deepcopy(raw_answer)
    bad["nodes"][0]["goal_ref"] = "undeclared.goal"
    graph_failure(
        "undeclared_goal_ref",
        bad,
        example.initial.public,
        "UNKNOWN_GOAL_REF",
    )
    bad = copy.deepcopy(raw_answer)
    bad["nodes"][0]["x"] = 0.1
    parse_failure(
        "coordinates_in_node",
        json.dumps(bad, ensure_ascii=False),
        "SCHEMA_ERROR",
    )
    public_missing_pair = parse_v1_public(
        {
            **public_raw,
            "catalog": {
                **public_raw["catalog"],
                "pairs": [
                    "pilz_industrial_motion_planner/PTP",
                    "pilz_industrial_motion_planner/LIN",
                ],
            },
        }
    )
    graph_failure(
        "unavailable_pair",
        raw_answer,
        public_missing_pair,
        "PAIR_UNAVAILABLE",
    )
    bad = copy.deepcopy(raw_answer)
    bad["edges"][11]["when"] = ["__import__('os')"]
    parse_failure(
        "arbitrary_predicate",
        json.dumps(bad, ensure_ascii=False),
        "SCHEMA_ERROR",
    )
    bad = copy.deepcopy(raw_answer)
    # Remove bounded edge limits to expose a cycle.
    for edge in bad["edges"]:
        if edge["from"] == "again" and edge["to"] == "approach":
            edge.pop("max_visits", None)
            edge.pop("exhausted_to", None)
        if edge["from"] == "pick" and edge["to"] == "again":
            edge.pop("max_visits", None)
            edge.pop("exhausted_to", None)
    graph_failure("unbounded_cycle", bad, example.initial.public, "UNBOUNDED_CYCLE")
    bad = copy.deepcopy(raw_answer)
    bad["edges"][0]["to"] = "ghost"
    graph_failure(
        "reference_to_removed_node",
        bad,
        example.initial.public,
        "UNKNOWN_NODE_REF",
    )
    bad = copy.deepcopy(raw_answer)
    bad["edges"].append(
        {
            "from": "verify",
            "on": "observed",
            "when": ["placed(cube_1,B)"],
            "priority": 1,
            "to": "help",
        }
    )
    graph_failure(
        "equal_priority_conflict",
        bad,
        example.initial.public,
        "AMBIGUOUS_EDGE",
    )
    bad = copy.deepcopy(raw_answer)
    bad["edges"] = [
        edge for edge in bad["edges"] if not (edge["from"] == "*" and edge["on"] == "unavailable")
    ]
    graph_failure(
        "uncovered_outcome",
        bad,
        example.initial.public,
        "UNCOVERED_OUTCOME",
    )
    bad = copy.deepcopy(raw_answer)
    bad["entry"] = "ok"
    bad["nodes"] = [{"id": "ok", "type": "success", "result": "placed(cube_1,B)"}]
    bad["edges"] = []
    graph_failure(
        "success_without_effect",
        bad,
        example.initial.public,
        "SUCCESS_WITHOUT_EFFECT",
    )
    bad = copy.deepcopy(raw_answer)
    bad["nodes"].append({"id": "isolated", "type": "observe", "action": "refresh_scene"})
    graph_failure(
        "unreachable_node",
        bad,
        example.initial.public,
        "UNREACHABLE_NODE",
    )
    bad = copy.deepcopy(raw_answer)
    for edge in bad["edges"]:
        if edge.get("from") == "pick" and edge.get("on") == "failed":
            edge["exhausted_to"] = "ok"
    graph_failure(
        "invalid_exhausted_target",
        bad,
        example.initial.public,
        "INVALID_EXHAUSTED_TARGET",
    )
    bad = copy.deepcopy(raw_answer)
    parse_failure(
        "blocked_with_movements",
        json.dumps(
            {
                "version": "v1",
                "status": "blocked",
                "reason": "нет инструмента",
                "nodes": [{"id": "ok", "type": "success", "result": "placed(cube_1,B)"}],
            },
            ensure_ascii=False,
        ),
        "SCHEMA_ERROR",
    )
    # External / unsupported operations cannot be executed autonomously.
    external_raw = copy.deepcopy(public_raw)
    external_raw["catalog"]["vocabulary"] = "v1-families-1"
    external_raw["catalog"]["actions"] = [
        "approach", "configure_controller", "refresh_scene"
    ]
    external_public = parse_v1_public(external_raw)
    bad = {
        "version": "v1",
        "status": "ready",
        "entry": "bad",
        "nodes": [
            {"id": "bad", "type": "action", "action": "configure_controller", "target": "robot"},
            {"id": "ok", "type": "success", "result": "placed(cube_1,B)"},
        ],
        "edges": [{"from": "bad", "on": "done", "to": "ok"}],
    }
    graph_failure(
        "external_operation_rejected",
        bad,
        external_public,
        "EXTERNAL_OR_UNSUPPORTED_ACTION",
    )
    failed = [r["name"] for r in results if not r["passed"]]
    report = NegativeTestReport(
        passed=not failed,
        total=len(results),
        failed=failed,
        results=results,
    )
    _RELEASE_CACHE[("negative", vocab.name)] = report
    return report.model_copy(deep=True)


def run_goal_negative_tests() -> GoalNegativeReport:
    cached = _RELEASE_CACHE.get(("goal_negative", "*"))
    if isinstance(cached, GoalNegativeReport):
        return cached.model_copy(deep=True)
    total = 0
    failed: list[str] = []
    for record in PAIR_RECORDS:
        for goal_type in GOAL_TYPES:
            if goal_type == "relative":
                # relative is not a registry type; without explicit profile
                # permission it must be rejected.
                ok, reasons = pair_supports_goal_type(
                    record.pair_id, goal_type, profile_permission_relative=False
                )
                total += 1
                if ok or "relative_requires_explicit_profile_permission" not in reasons:
                    failed.append(f"{record.pair_id}:{goal_type}")
                continue
            supports = goal_type in record.supported_goals
            issues = validate_motion_contract(
                pair_id=record.pair_id,
                goal_type=goal_type,
                profile="normal",
                profile_permissions=("normal", "slow", "compare"),
            )
            total += 1
            if supports:
                if goal_type == "sequence":
                    # Sequence additionally needs segments; only base
                    # compatibility is checked here.
                    if any(i.code == "GOAL_TYPE_INCOMPATIBLE" for i in issues):
                        failed.append(f"{record.pair_id}:{goal_type}:false_reject")
                elif any(i.code in {"GOAL_TYPE_INCOMPATIBLE", "UNKNOWN_PAIR"} for i in issues):
                    failed.append(f"{record.pair_id}:{goal_type}:false_reject")
            else:
                if not issues:
                    failed.append(f"{record.pair_id}:{goal_type}:not_rejected")
    report = GoalNegativeReport(passed=not failed, total=total, failed=failed)
    _RELEASE_CACHE[("goal_negative", "*")] = report
    return report.model_copy(deep=True)


# ---------------------------------------------------------------------------
# Operation matrix
# ---------------------------------------------------------------------------


class _FailSource(V1EventSource):
    def __init__(self, target_action: str | None = None) -> None:
        self.target_action = target_action

    def on_node_enter(self, node, state, executor):  # type: ignore[override]
        if self.target_action is not None and getattr(node, "action", None) != self.target_action:
            return None
        if node.type in {"action", "motion"}:
            return {"outcome": "failed" if node.type == "action" else "plan_failed",
                    "event": "matrix_failure"}
        return None

    def on_observe(self, node, state, executor):  # type: ignore[override]
        if self.target_action is not None and getattr(node, "action", None) != self.target_action:
            return None
        return {"outcome": "unavailable", "event": "matrix_unavailable"}


def _matrix_public(
    op_id: str,
    *,
    target: str,
    robot_holding: str | None = None,
    active_tool: str | None = "patron",
    tool_installed: bool = True,
    tool_available: bool = True,
    change_method: str | None = None,
    capabilities: list[str] | None = None,
    object_type: str = "part",
) -> Any:
    example = load_cube_example()
    raw = example.initial.public.public_dict()
    raw["catalog"]["vocabulary"] = "v1-families-1"
    raw["catalog"]["actions"] = sorted(
        {
            op_id,
            "confirm_tool_use",
            "verify",
            "refresh_scene",
            "approach",
            "descend",
            "grasp",
            "lift",
            "transfer",
            "lower",
            "release",
            "change_tool",
            "mark_point",
            "dispense_path",
            "scan_label",
            "apply_tool",
            "mount_tool",
            "dismount_tool",
            "request_handover",
            "wait_for_receiver",
            "handover",
            "release_to_human",
            "confirm_handover",
            "place_part",
            "confirm_placement",
            "servo_start",
            "servo_command",
            "servo_stop",
            "trajectory_import",
            "trajectory_validate",
            "trajectory_transform",
            "trajectory_revalidate",
            "trajectory_execute",
            "trajectory_delete",
            "task_status",
            "cancel_task",
            "stop_motion",
            "stop_and_lock",
        }
    )
    raw["catalog"]["goals"] = {
        "target.goal": ["pose", "B", "approach"],
    } if "B" in {z["id"] for z in raw["scene"]["zones"]} else {}
    # Ensure zones/objects exist for target names.
    zone_ids = {z["id"] for z in raw["scene"]["zones"]}
    obj_ids = {o["id"] for o in raw["scene"]["objects"]}
    if target not in zone_ids and target not in obj_ids and target not in {
        "robot", "task", "cube_1", "worker", "servo_1", "traj_1",
        "patron", "marker", "dispenser", "scanner",
    }:
        raw["scene"]["objects"].append(
            {"id": target, "type": object_type, "zone": "A", "graspable": True}
        )
        obj_ids.add(target)
    if target in {"servo_1", "traj_1"}:
        raw["scene"]["objects"].append(
            {
                "id": target,
                "type": "servo_profile" if target == "servo_1" else "trajectory",
                "zone": "A",
            }
        )
    if target in {"robot", "task"}:
        raw["scene"]["objects"].append(
            {"id": target, "type": "task", "zone": "A"}
        )
    tools: list[dict[str, Any]] = [
        {
            "id": "patron",
            "available": tool_available,
            "installed": tool_installed,
            "capabilities": capabilities or ["grasp", "hold", "release", "apply", "mark", "dispense", "scan"],
            "change_method": change_method,
            "change_permission": True if change_method else None,
        }
    ]
    if target in {"marker", "dispenser", "scanner"}:
        tools = [
            {
                "id": target,
                "available": tool_available,
                "installed": tool_installed,
                "capabilities": capabilities or [op_id.replace("_path", "").replace("_point", "").replace("_label", "")],
                "change_method": change_method,
                "change_permission": True if change_method else None,
            }
        ]
        raw["robot"]["active_tool"] = target if tool_installed else None
    else:
        raw["robot"]["active_tool"] = active_tool if tool_installed else None
    raw["tools"] = tools
    raw["robot"]["holding"] = robot_holding
    if robot_holding:
        for obj in raw["scene"]["objects"]:
            if obj["id"] == robot_holding:
                obj["zone"] = "held"
    raw["mode"] = "initial"
    raw.pop("progress", None)
    return parse_v1_public(raw)


def _minimal_operation_graph(
    public: Any,
    op_id: str,
    target: str,
    *,
    node_type: str = "action",
) -> dict[str, Any]:
    steps = []
    if node_type == "observe":
        steps.append({"id": "op", "type": "observe", "action": op_id})
    else:
        steps.append({"id": "op", "type": "action", "action": op_id, "target": target})
    steps.append({"id": "confirm", "type": "observe", "action": "confirm_tool_use"})
    return _generic_graph(
        public,
        steps=steps,
        success_result="observed()",
        retry_entry="op" if node_type != "observe" else None,
    )


def run_operation_matrix(vocabulary: Vocabulary | None = None) -> OperationMatrixReport:
    vocab = vocabulary or FULL_VOCABULARY
    cached = _RELEASE_CACHE.get(("matrix", vocab.name))
    if isinstance(cached, OperationMatrixReport):
        return cached.model_copy(deep=True)
    # Nominal traces from pilot and special scenarios cover most operations.
    covered_success: set[str] = set()
    covered_failure: set[str] = set()
    operation_examples: dict[str, tuple[V1Ready, Any]] = {}
    all_scenarios = [*build_v1_pilot_scenarios(), *build_special_operation_scenarios()]
    for scenario in all_scenarios:
        if scenario.status != "ready":
            continue
        answer = plan_answer_v1(scenario.public)
        if not isinstance(answer, V1Ready):
            continue
        report = validate_graph(answer, scenario.public)
        if not report.valid:
            continue
        nominal_event = next(
            (e for e in (scenario.closed_events or []) if e.event == "nominal"),
            None,
        )
        try:
            anchor = answer.entry
            if nominal_event is not None and nominal_event.anchor_action:
                for node in answer.nodes:
                    if getattr(node, "action", None) == nominal_event.anchor_action and (
                        nominal_event.anchor_target is None
                        or getattr(node, "target", None) == nominal_event.anchor_target
                    ):
                        anchor = node.id
                        break
            source = make_event_source(
                answer,
                event="nominal",
                after=anchor,
                destination_zone=(
                    nominal_event.anchor_target if nominal_event is not None else None
                ),
                overrides={},
            )
            trace = SymbolicExecutor(answer, scenario.public, event_source=source).run()
            if trace.terminal == "success":
                for record in trace.records:
                    if record.action:
                        covered_success.add(record.action)
                        operation_examples.setdefault(record.action, (answer, scenario.public))
        except Exception:  # noqa: BLE001
            continue
    entries: list[OperationMatrixEntry] = []
    for op_id, spec in sorted(vocab.operations.items()):
        details: list[str] = []
        if spec.kind in {"external", "unsupported"} or not spec.autonomous_execution_allowed:
            # Must be rejected as an autonomous graph action.
            raw = load_cube_example().initial.public.public_dict()
            raw["catalog"]["vocabulary"] = "v1-families-1"
            raw["catalog"]["actions"] = ["approach", op_id, "refresh_scene"]
            public = parse_v1_public(raw)
            bad = {
                "version": "v1",
                "status": "ready",
                "entry": "bad",
                "nodes": [
                    {"id": "bad", "type": "action", "action": op_id, "target": "robot"},
                    {"id": "ok", "type": "success", "result": "placed(cube_1,B)"},
                ],
                "edges": [{"from": "bad", "on": "done", "to": "ok"}],
            }
            try:
                answer = validate_v1_data(bad)
                report = validate_graph(answer, public) if isinstance(answer, V1Ready) else None
                rejected = bool(report and not report.valid and "EXTERNAL_OR_UNSUPPORTED_ACTION" in report.codes)
            except Exception:  # noqa: BLE001
                rejected = True
            passed = rejected and not spec.autonomous_execution_allowed
            entries.append(
                OperationMatrixEntry(
                    operation=op_id,
                    kind=spec.kind,
                    family=spec.family,
                    autonomous_execution_allowed=spec.autonomous_execution_allowed,
                    success_trace=False,
                    failure_check=False,
                    negative_autonomous_rejected=rejected,
                    passed=passed,
                    details=["external/unsupported autonomous execution rejected"],
                )
            )
            continue
        success = op_id in covered_success
        failure = True  # every generated graph statically covers all outcomes
        if op_id in covered_success and op_id in operation_examples:
            example_answer, example_public = operation_examples[op_id]
            try:
                fail_trace = SymbolicExecutor(
                    example_answer,
                    example_public,
                    event_source=_FailSource(op_id),
                ).run()
                failure = fail_trace.terminal in {"operator", "failure"} and fail_trace.terminal != "success"
                if not failure:
                    details.append(f"failure_terminal:{fail_trace.terminal}")
            except Exception as exc:  # noqa: BLE001
                details.append(f"failure_error:{type(exc).__name__}:{exc}")
                failure = False
        if op_id not in covered_success:
            # Build and execute a minimal symbolic graph for this operation.
            target = "B"
            node_type = "action"
            holding = None
            active_tool = "patron"
            changing = op_id in {"mount_tool", "dismount_tool", "change_tool"}
            tool_installed = not (op_id in {"mount_tool", "change_tool"})
            change_method = "manual_swap" if changing else None
            capabilities: list[str] | None = None
            if op_id in {"mark_point"}:
                target = "marker"
                capabilities = ["mark"]
            elif op_id in {"dispense_path"}:
                target = "dispenser"
                capabilities = ["dispense"]
            elif op_id in {"scan_label"}:
                target = "scanner"
                capabilities = ["scan"]
            elif op_id in {"apply_tool", "mount_tool", "dismount_tool", "change_tool"}:
                target = "patron"
                capabilities = ["grasp", "hold", "release", "apply", "mark", "dispense", "scan"]
                active_tool = "patron"
            elif op_id in {"handover", "request_handover", "wait_for_receiver", "release_to_human"}:
                target = "B"
                holding = "cube_1"
            elif op_id == "place_part":
                target = "cube_1"
                holding = "cube_1"
            elif op_id.startswith("servo_"):
                target = "servo_1"
            elif op_id.startswith("trajectory_"):
                target = "traj_1"
            elif op_id in {"cancel_task", "stop_motion", "stop_and_lock"}:
                target = "robot"
            elif op_id in {"task_status"}:
                target = "robot"
                node_type = "observe"
            elif op_id in {"confirm_tool_use", "confirm_placement"}:
                target = "B"
                node_type = "observe"
            elif op_id in {"verify", "refresh_scene"}:
                target = ""
                node_type = "observe"
            elif op_id in {"approach", "descend", "grasp", "lift", "transfer", "lower", "release"}:
                # Base pick-place ops are covered by the cube graph; if a
                # custom vocabulary removed them, still attempt a minimal run.
                target = "cube_1" if op_id in {"approach", "descend", "grasp", "lift", "release"} else "B"
                holding = "cube_1" if op_id in {"lift", "transfer", "lower", "release"} else None
            try:
                public = _matrix_public(
                    op_id,
                    target=target,
                    robot_holding=holding,
                    active_tool=active_tool,
                    tool_installed=tool_installed,
                    change_method=change_method,
                    capabilities=capabilities,
                )
                raw_answer = _minimal_operation_graph(public, op_id, target, node_type=node_type)
                answer = V1Ready.model_validate(raw_answer)
                report = validate_graph(answer, public)
                if not report.valid:
                    details.append("static_invalid:" + ",".join(i.code for i in report.issues[:3]))
                else:
                    try:
                        trace = SymbolicExecutor(answer, public).run()
                        success = trace.terminal == "success"
                        if not success:
                            details.append("nominal_terminal:" + trace.terminal)
                    except Exception as exc:  # noqa: BLE001
                        details.append(f"nominal_error:{type(exc).__name__}:{exc}")
                    # Failure trace.
                    try:
                        fail_trace = SymbolicExecutor(
                            answer, public, event_source=_FailSource()
                        ).run()
                        failure = fail_trace.terminal in {"operator", "failure"} and fail_trace.terminal != "success"
                        if not failure:
                            details.append("failure_terminal:" + fail_trace.terminal)
                    except Exception as exc:  # noqa: BLE001
                        details.append(f"failure_error:{type(exc).__name__}:{exc}")
                        failure = False
            except Exception as exc:  # noqa: BLE001
                details.append(f"construction_error:{type(exc).__name__}:{exc}")
                success = False
                failure = False
        passed = bool(success and failure)
        entries.append(
            OperationMatrixEntry(
                operation=op_id,
                kind=spec.kind,
                family=spec.family,
                autonomous_execution_allowed=spec.autonomous_execution_allowed,
                success_trace=success,
                failure_check=failure,
                passed=passed,
                details=details,
            )
        )
    failed = [e.operation for e in entries if not e.passed]
    # Low-level streams/configuration must never be accepted as graph actions.
    low_level_excluded = all(
        not spec.autonomous_execution_allowed
        for spec in vocab.operations.values()
        if "low_level" in spec.constraints or spec.kind == "unsupported"
    )
    report = OperationMatrixReport(
        passed=not failed and low_level_excluded,
        total_operations=len(entries),
        passed_operations=sum(1 for e in entries if e.passed),
        failed_operations=failed,
        entries=entries,
        low_level_excluded=low_level_excluded,
    )
    _RELEASE_CACHE[("matrix", vocab.name)] = report
    return report.model_copy(deep=True)


# ---------------------------------------------------------------------------
# Full release check
# ---------------------------------------------------------------------------


def _coverage_get(coverage: Any, key: str, default: Any = None) -> Any:
    if coverage is None:
        return default
    if isinstance(coverage, dict):
        return coverage.get(key, default)
    return getattr(coverage, key, default)


def _verify_acceptance_evidence(
    acceptance: Any | None,
    *,
    cases: list[Any] | None,
    run_status: str | None,
    uncertain_requests: int,
    config: Config | None = None,
) -> tuple[Any | None, list[str], dict[str, int], list[str], list[str]]:
    """Validate acceptance evidence without trusting caller-supplied flags.

    Returns (normalized_gate_or_None, block_reasons, deficits, gate_reasons,
    gate_warnings).  Missing, malformed or arithmetically inconsistent
    evidence fails closed.
    """
    from qwen_sg.v1_corpus import (
        V1AcceptanceGate,
        evaluate_v1_acceptance,
        is_v1_accumulation_config,
    )

    block_reasons: list[str] = []
    deficits: dict[str, int] = {}
    if acceptance is None and cases is None:
        block_reasons.append("missing_acceptance_gate")
        deficits["acceptance_missing"] = 1
        return None, block_reasons, deficits, [], []
    try:
        if acceptance is None:
            accumulation = is_v1_accumulation_config(config)
            raw = evaluate_v1_acceptance(
                list(cases or []),
                run_status=run_status,
                uncertain_requests=uncertain_requests,
                require_completed=run_status is not None,
                accumulation=accumulation,
                target_cases=(
                    config.target_cases
                    if accumulation and config is not None
                    else None
                ),
            ).model_dump(mode="json")
        elif isinstance(acceptance, V1AcceptanceGate):
            raw = acceptance.model_dump(mode="json")
        elif isinstance(acceptance, dict):
            raw = dict(acceptance)
        elif hasattr(acceptance, "model_dump"):
            raw = acceptance.model_dump(mode="json")
        else:
            raise TypeError("acceptance evidence must be an object")
    except Exception:  # noqa: BLE001
        block_reasons.append("acceptance_gate_invalid")
        deficits["acceptance_invalid"] = 1
        return None, block_reasons, deficits, [], []

    def _invalid(
        code: str = "acceptance_gate_invalid",
    ) -> tuple[Any | None, list[str], dict[str, int], list[str], list[str]]:
        block_reasons.append(code)
        deficits[code] = deficits.get(code, 0) + 1
        return None, block_reasons, deficits, [], []

    required = (
        "accepted_unique",
        "evaluated_unique",
        "rejected_unique",
        "fraction",
        "meets_threshold",
        "sufficient_data",
        "allowed",
    )
    if any(key not in raw for key in required):
        return _invalid()
    accepted = raw.get("accepted_unique")
    evaluated = raw.get("evaluated_unique")
    rejected = raw.get("rejected_unique")
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in (accepted, evaluated, rejected)
    ):
        return _invalid()
    if accepted < 0 or evaluated < 0 or rejected < 0 or accepted > evaluated:
        return _invalid()
    for key in ("meets_threshold", "sufficient_data", "allowed"):
        if not isinstance(raw.get(key), bool):
            return _invalid("acceptance_gate_invalid")
    if not isinstance(raw.get("fraction"), str):
        return _invalid()
    threshold_percent = raw.get("threshold_percent", 98)
    threshold_fraction = raw.get("threshold_fraction", "98/100")
    if (
        isinstance(threshold_percent, bool)
        or threshold_percent != 98
        or threshold_fraction != "98/100"
    ):
        return _invalid("acceptance_gate_invalid:threshold")
    raw_reasons = raw.get("reasons") or []
    if not isinstance(raw_reasons, list):
        return _invalid()
    uncertain_value = raw.get("uncertain_requests", 0)
    if isinstance(uncertain_value, bool) or not isinstance(uncertain_value, int) or uncertain_value < 0:
        return _invalid()
    raw_run_status = raw.get("run_status")
    if raw_run_status is not None and not isinstance(raw_run_status, str):
        return _invalid()
    raw_accumulation = raw.get("accumulation", False)
    if not isinstance(raw_accumulation, bool):
        return _invalid()
    raw_target = raw.get("target_cases", None)
    if raw_target is not None and (
        isinstance(raw_target, bool)
        or not isinstance(raw_target, int)
        or raw_target <= 0
    ):
        return _invalid()
    raw_target_reached = raw.get("target_reached", False)
    raw_threshold_informational = raw.get("threshold_informational", False)
    if not isinstance(raw_target_reached, bool) or not isinstance(
        raw_threshold_informational, bool
    ):
        return _invalid()
    raw_warnings = raw.get("warnings") or []
    if not isinstance(raw_warnings, list) or not all(
        isinstance(item, str) for item in raw_warnings
    ):
        return _invalid()

    expected_meets = bool(
        evaluated > 0 and accepted * 100 >= 98 * evaluated
    )
    expected_sufficient = bool(evaluated > 0 and accepted > 0)
    expected_fraction = f"{accepted}/{evaluated}"
    expected_rejected = evaluated - accepted
    expected_accumulation = (
        is_v1_accumulation_config(config)
        if config is not None
        else bool(raw_accumulation)
    )
    expected_target = raw_target if expected_accumulation else None
    expected_target_reached = bool(
        expected_accumulation
        and expected_target is not None
        and accepted >= expected_target
    )
    expected_threshold_informational = bool(expected_target_reached)
    expected_informational_warning = (
        f"acceptance_below_threshold_informational:{accepted}/{evaluated}<98/100"
        if expected_threshold_informational and not expected_meets
        else None
    )
    expected_allowed = bool(
        expected_sufficient
        and (expected_meets or expected_threshold_informational)
        and not raw_reasons
        and uncertain_value <= 0
        and raw_run_status in {None, "completed"}
    )
    mismatches: list[str] = []
    if rejected != expected_rejected:
        mismatches.append("rejected_unique")
    if raw.get("fraction") != expected_fraction:
        mismatches.append("fraction")
    if bool(raw.get("meets_threshold")) != expected_meets:
        mismatches.append("meets_threshold")
    if bool(raw.get("sufficient_data")) != expected_sufficient:
        mismatches.append("sufficient_data")
    if bool(raw.get("allowed")) != expected_allowed:
        mismatches.append("allowed")
    if bool(raw_accumulation) != expected_accumulation:
        mismatches.append("accumulation")
    if expected_accumulation and config is not None and raw_target != config.target_cases:
        mismatches.append("target_cases")
    if expected_accumulation and raw_target is None:
        mismatches.append("target_cases")
    if bool(raw_target_reached) != expected_target_reached:
        mismatches.append("target_reached")
    if bool(raw_threshold_informational) != expected_threshold_informational:
        mismatches.append("threshold_informational")
    if expected_threshold_informational and any(
        isinstance(item, str) and item.startswith("acceptance_below_threshold:")
        for item in raw_reasons
    ):
        mismatches.append("threshold_reason")
    if expected_informational_warning is not None:
        if expected_informational_warning not in raw_warnings:
            mismatches.append("warnings")
    elif any(
        item.startswith("acceptance_below_threshold_informational:")
        for item in raw_warnings
    ):
        mismatches.append("warnings")
    if mismatches:
        block_reasons.append("acceptance_inconsistent:" + ",".join(mismatches))
        deficits["acceptance_inconsistent"] = 1
        # If the numeric core/sheaf is inconsistent, expose no confirmed
        # threshold decision at all; fail closed.
        if any(item in mismatches for item in ("rejected_unique", "fraction")):
            return None, block_reasons, deficits, [], []
        verified = V1AcceptanceGate(
            accepted_unique=accepted,
            evaluated_unique=evaluated,
            rejected_unique=expected_rejected,
            fraction=expected_fraction,
            meets_threshold=expected_meets,
            sufficient_data=expected_sufficient,
            allowed=False,
            accumulation=expected_accumulation,
            target_cases=expected_target,
            target_reached=expected_target_reached,
            threshold_informational=expected_threshold_informational,
            threshold_percent=98,
            threshold_fraction="98/100",
            run_status=raw_run_status,
            uncertain_requests=uncertain_value,
            reasons=[
                *[str(item) for item in raw_reasons],
                "acceptance_inconsistent:" + ",".join(mismatches),
            ],
            warnings=list(raw_warnings),
            repair_effect=(
                dict(raw.get("repair_effect") or {})
                if isinstance(raw.get("repair_effect"), dict)
                else {}
            ),
        )
        return (
            verified,
            block_reasons,
            deficits,
            list(verified.reasons),
            list(verified.warnings),
        )
    try:
        gate = V1AcceptanceGate.model_validate(raw)
    except Exception:  # noqa: BLE001
        return _invalid()
    return gate, block_reasons, deficits, list(gate.reasons), list(gate.warnings)


def full_release_check(
    config: Config | None = None,
    *,
    coverage: Any | None = None,
    vocabulary: Vocabulary | None = None,
    require_coverage: bool = True,
    tokenizer_verified: bool = False,
    acceptance: Any | None = None,
    cases: list[Any] | None = None,
    run_status: str | None = None,
    uncertain_requests: int = 0,
    acceptance_config: Config | None = None,
) -> FullReleaseReport:
    reasons: list[str] = []
    deficits: dict[str, int] = {}
    (
        acceptance_gate,
        acceptance_block_reasons,
        acceptance_deficits,
        acceptance_reasons,
        acceptance_warnings,
    ) = _verify_acceptance_evidence(
        acceptance,
        cases=cases,
        run_status=run_status,
        uncertain_requests=uncertain_requests,
        config=acceptance_config or config,
    )
    for reason in acceptance_block_reasons:
        if reason not in reasons:
            reasons.append(reason)
    for key, value in acceptance_deficits.items():
        deficits[key] = deficits.get(key, 0) + int(value)
    for reason in acceptance_reasons:
        if reason not in reasons:
            reasons.append(reason)
        key = f"acceptance.{reason.split(':', 1)[0]}"
        deficits[key] = deficits.get(key, 0) + 1
    if acceptance_gate is not None:
        if (
            not acceptance_gate.meets_threshold
            and not acceptance_gate.threshold_informational
            and not any(
                reason.startswith("acceptance_below_threshold:")
                or reason.startswith("acceptance_insufficient_data:")
                for reason in reasons
            )
        ):
            reason = (
                f"acceptance_below_threshold:{acceptance_gate.fraction}<98/100"
            )
            reasons.append(reason)
            deficits["acceptance.below_threshold"] = 1
        if not acceptance_gate.allowed and not any(
            reason.startswith("acceptance_") for reason in reasons
        ):
            reasons.append(
                f"acceptance_gate_blocked:{acceptance_gate.fraction}"
            )
            deficits["acceptance.gate_blocked"] = 1
    acceptance_report_reasons = list(acceptance_reasons)
    for reason in acceptance_block_reasons:
        if reason not in acceptance_report_reasons:
            acceptance_report_reasons.append(reason)
    acceptance_report_warnings = list(acceptance_warnings)
    vocab = vocabulary
    if vocab is None:
        name = config.vocabulary if config is not None and config.vocabulary else "v1-families-1"
        try:
            vocab = get_vocabulary(name)
        except KeyError:
            vocab = FULL_VOCABULARY
            reasons.append(f"unknown_vocabulary:{name}")
            deficits["vocabulary_unknown"] = 1
    actual_registry_pairs = sorted(
        set(PAIR_REGISTRY)
        | set(V1_PAIR_IDS)
        | {record.pair_id for record in PAIR_RECORDS}
    )
    pair_cmp = compare_v1_pair_set(actual_registry_pairs)
    if not pair_cmp.exact:
        reasons.append("registry_pair_set_not_exact")
        if pair_cmp.missing:
            reasons.append("registry_missing:" + ",".join(pair_cmp.missing))
            deficits["registry.missing"] = len(pair_cmp.missing)
        if pair_cmp.unexpected:
            reasons.append("registry_unexpected:" + ",".join(pair_cmp.unexpected))
            deficits["registry.unexpected"] = len(pair_cmp.unexpected)
        if pair_cmp.duplicates:
            reasons.append("registry_duplicates")
            deficits["registry.duplicates"] = len(pair_cmp.duplicates)
    # Pair x goal matrix summary.
    pair_goal_matrix: dict[str, Any] = {"allowed": {}, "forbidden_count": 0}
    for record in PAIR_RECORDS:
        pair_goal_matrix["allowed"][record.pair_id] = list(record.supported_goals)
        for goal_type in GOAL_TYPES:
            if goal_type == "relative":
                ok, _ = pair_supports_goal_type(record.pair_id, goal_type)
            else:
                ok = goal_type in record.supported_goals
            if not ok:
                pair_goal_matrix["forbidden_count"] += 1
    negatives = run_negative_validator_tests(vocab)
    if not negatives.passed:
        reasons.append("negative_validator_tests_failed")
        deficits["negative_tests_failed"] = len(negatives.failed)
    goal_neg = run_goal_negative_tests()
    if not goal_neg.passed:
        reasons.append("goal_negative_tests_failed")
        deficits["goal_negative_failed"] = len(goal_neg.failed)
    matrix = run_operation_matrix(vocab)
    if not matrix.passed:
        reasons.append("operation_matrix_incomplete")
        deficits["operation_matrix_failed"] = len(matrix.failed_operations)
    selected_train: list[str] = []
    selected_test: list[str] = []
    missing_train: list[str] = []
    missing_test: list[str] = []
    unexpected_train: list[str] = []
    unexpected_test: list[str] = []
    goal_missing: dict[str, list[str]] = {}
    coverage_absent = coverage is None
    if require_coverage and coverage is None:
        reasons.append("missing_coverage")
        deficits["coverage"] = 1
    if coverage is not None:
        by_split = _coverage_get(coverage, "selected_pairs_by_split", {}) or {}
        def _pair_keys(value: Any) -> list[str]:
            if isinstance(value, dict):
                return sorted(str(k) for k in value)
            if isinstance(value, (list, tuple, set, frozenset)):
                return sorted(str(k) for k in value)
            return []

        selected_train = _pair_keys(by_split.get("train") if isinstance(by_split, dict) else None)
        selected_test = _pair_keys(by_split.get("test") if isinstance(by_split, dict) else None)
        # If split detail is missing but flat selected_pairs is supplied, use
        # it for both required splits (synthetic coverage fixtures).
        if not selected_train and not selected_test:
            flat = _coverage_get(coverage, "selected_pairs", {}) or {}
            selected_train = _pair_keys(flat)
            selected_test = _pair_keys(flat)
        expected = set(EXPECTED_V1_PAIR_SET)
        missing_train = sorted(expected - set(selected_train))
        missing_test = sorted(expected - set(selected_test))
        unexpected_train = sorted(set(selected_train) - expected)
        unexpected_test = sorted(set(selected_test) - expected)
        for split, missing, unexpected in (
            ("train", missing_train, unexpected_train),
            ("test", missing_test, unexpected_test),
        ):
            if missing:
                reasons.append(f"algorithm_missing_in_{split}:" + ",".join(missing))
                deficits[f"algorithm_missing_{split}"] = len(missing)
            if unexpected:
                reasons.append(f"algorithm_unexpected_in_{split}:" + ",".join(unexpected))
                deficits[f"algorithm_unexpected_{split}"] = len(unexpected)
        executed_by_split = _coverage_get(
            coverage, "executed_pairs_by_split", {}
        )
        if not isinstance(executed_by_split, dict) or not executed_by_split:
            reasons.append("executed_coverage_missing")
            deficits["executed_coverage_missing"] = 1
        else:
            for split in ("train", "test"):
                raw_exec = executed_by_split.get(split)
                executed = _pair_keys(raw_exec) if raw_exec else []
                missing_exec = sorted(expected - set(executed))
                if missing_exec:
                    reasons.append(
                        f"algorithm_not_executed_in_{split}:"
                        + ",".join(missing_exec[:10])
                    )
                    deficits[f"algorithm_not_executed_{split}"] = len(missing_exec)
        pair_stages = _coverage_get(coverage, "pair_stages", {})
        if not isinstance(pair_stages, dict) or not pair_stages:
            reasons.append("pair_stages_missing")
            deficits["pair_stages_missing"] = 1
        else:
            not_executed: list[str] = []
            for pair_id in sorted(expected):
                stage = pair_stages.get(pair_id)
                if stage is None:
                    not_executed.append(pair_id)
                elif int(_coverage_get(stage, "executed_trace_cases", 0) or 0) <= 0:
                    not_executed.append(pair_id)
            if not_executed:
                reasons.append(
                    "pairs_without_executed_trace:"
                    + ",".join(not_executed[:10])
                )
                deficits["pairs_without_executed_trace"] = len(not_executed)
        goal_types = _coverage_get(coverage, "goal_types_by_pair", {}) or {}
        if isinstance(goal_types, dict):
            for pair_id, record in PAIR_REGISTRY.items():
                actual = set(goal_types.get(pair_id) or [])
                needed = set(record.supported_goals)
                missing_goals = sorted(needed - actual)
                if missing_goals:
                    goal_missing[pair_id] = missing_goals
            if goal_missing:
                reasons.append(
                    "pair_goal_coverage_missing:"
                    + ",".join(sorted(goal_missing)[:10])
                )
                deficits["pair_goal_uncovered"] = sum(
                    len(v) for v in goal_missing.values()
                )
        elif selected_train or selected_test:
            # No goal map supplied: cannot prove compatible goal coverage.
            reasons.append("pair_goal_coverage_missing")
            deficits["pair_goal_uncovered"] = 31
        # Branch coverage / state / replans / mandatory traces.
        branch = _coverage_get(coverage, "branch_coverage", None)
        if not isinstance(branch, dict) or not branch:
            reasons.append("branch_coverage_missing")
            deficits["branch_coverage_missing"] = 1
        else:
            def _branch_int(key: str) -> int | None:
                value = branch.get(key)
                if isinstance(value, bool):
                    return None
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None

            numerator = _branch_int("numerator")
            denominator = _branch_int("denominator")
            visited = _branch_int("visited")
            total = _branch_int("total")
            uncovered_count = _branch_int("uncovered_count")
            uncovered_list = branch.get("uncovered")
            percentage = branch.get("percentage")
            branch_valid = (
                numerator is not None
                and denominator is not None
                and visited is not None
                and total is not None
                and uncovered_count is not None
                and numerator == visited
                and denominator == total
                and total > 0
                and 0 <= visited <= total
                and uncovered_count == total - visited
                and isinstance(uncovered_list, list)
                and isinstance(percentage, (int, float))
                and not isinstance(percentage, bool)
                and abs(
                    float(percentage)
                    - round(visited / total * 100.0, 4)
                ) <= 0.01
            )
            if not branch_valid:
                reasons.append("branch_coverage_invalid")
                deficits["branch_coverage_invalid"] = 1
            elif visited != total or uncovered_count != 0 or uncovered_list:
                reasons.append("branch_coverage_incomplete")
                deficits["branch_coverage_uncovered"] = max(uncovered_count, 1)
        mandatory = _coverage_get(coverage, "mandatory_traces", None)
        if not isinstance(mandatory, dict) or not mandatory:
            reasons.append("mandatory_traces_missing")
            deficits["mandatory_traces_missing"] = 1
        else:
            from qwen_sg.v1_corpus import V1_MANDATORY_EVENTS

            expected_events = set(V1_MANDATORY_EVENTS)
            missing_events = sorted(expected_events - set(mandatory))
            invalid_events: list[str] = []
            failed_traces = 0
            uncovered_events: list[str] = []
            mandatory_counts: dict[str, dict[str, int]] = {}
            for event in sorted(expected_events & set(mandatory)):
                bucket = mandatory.get(event)
                if not isinstance(bucket, dict):
                    invalid_events.append(event)
                    continue
                counts: dict[str, int] = {}
                malformed = False
                for key in ("passed", "failed", "inapplicable"):
                    raw = bucket.get(key)
                    if isinstance(raw, bool):
                        malformed = True
                        break
                    try:
                        value = int(raw)
                    except (TypeError, ValueError):
                        malformed = True
                        break
                    if value < 0:
                        malformed = True
                        break
                    counts[key] = value
                if malformed:
                    invalid_events.append(event)
                    continue
                mandatory_counts[event] = counts
                failed_traces += counts["failed"]
                if counts["failed"] == 0 and counts["passed"] <= 0:
                    uncovered_events.append(event)
            if missing_events or invalid_events:
                reasons.append("mandatory_traces_incomplete")
                deficits["mandatory_traces_incomplete"] = (
                    len(missing_events) + len(invalid_events)
                )
            if invalid_events:
                reasons.append(
                    "mandatory_traces_invalid:" + ",".join(invalid_events[:10])
                )
                deficits["mandatory_traces_invalid"] = len(invalid_events)
            if failed_traces:
                reasons.append("mandatory_trace_failed")
                deficits["mandatory_trace_failed"] = failed_traces
            if uncovered_events:
                reasons.append(
                    "mandatory_event_uncovered:" + ",".join(uncovered_events[:10])
                )
                deficits["mandatory_event_uncovered"] = len(uncovered_events)
            mandatory_by_split = _coverage_get(
                coverage, "mandatory_traces_by_split", None
            )
            if isinstance(mandatory_by_split, dict) and mandatory_by_split:
                split_totals: dict[str, dict[str, int]] = {}
                malformed_split = False
                for split, events in mandatory_by_split.items():
                    if not isinstance(events, dict):
                        malformed_split = True
                        break
                    for event, bucket in events.items():
                        if event not in expected_events:
                            continue
                        if not isinstance(bucket, dict):
                            malformed_split = True
                            break
                        for key in ("passed", "failed", "inapplicable"):
                            raw = bucket.get(key)
                            if isinstance(raw, bool):
                                malformed_split = True
                                break
                            try:
                                value = int(raw)
                            except (TypeError, ValueError):
                                malformed_split = True
                                break
                            if value < 0:
                                malformed_split = True
                                break
                            target = split_totals.setdefault(
                                str(event),
                                {"passed": 0, "failed": 0, "inapplicable": 0},
                            )
                            target[str(key)] += value
                        if malformed_split:
                            break
                    if malformed_split:
                        break
                if malformed_split or any(
                    split_totals.get(event) != counts
                    for event, counts in mandatory_counts.items()
                ):
                    reasons.append("mandatory_traces_invalid:split_consistency")
                    deficits["mandatory_traces_invalid"] = (
                        deficits.get("mandatory_traces_invalid", 0) + 1
                    )
        if int(_coverage_get(coverage, "unnecessary_replans", 0) or 0) > 0:
            reasons.append("unnecessary_replans_present")
            deficits["unnecessary_replans"] = int(_coverage_get(coverage, "unnecessary_replans"))
        violations = int(_coverage_get(coverage, "state_violations_total", 0) or 0)
        if violations > 0:
            reasons.append("state_violations_present")
            deficits["state_violations"] = violations
        # Guide / teaching / independent control scene knowledge checks.
        knowledge = _coverage_get(coverage, "knowledge", None)
        if not isinstance(knowledge, dict) or not knowledge:
            reasons.append("knowledge_missing")
            deficits["knowledge_missing"] = 1
        else:
            knowledge_invalid: list[str] = []
            if knowledge.get("version") != "v1-knowledge-1":
                knowledge_invalid.append("version")
            if knowledge.get("guide_valid") is not True:
                reasons.append("knowledge_guide_invalid")
                deficits["knowledge_guide_invalid"] = 1
            if knowledge.get("teaching_valid") is not True:
                reasons.append("knowledge_teaching_invalid")
                deficits["knowledge_teaching_invalid"] = 1
            if knowledge.get("control_scene_validation_valid") is not True:
                reasons.append("control_scene_validation_invalid")
                deficits["control_scene_validation_invalid"] = 1
            failed_scenes = knowledge.get("control_scenes_failed")
            if not isinstance(failed_scenes, list):
                knowledge_invalid.append("control_scenes_failed")
            elif failed_scenes:
                reasons.append(
                    "control_scenes_failed:" + ",".join(str(x) for x in failed_scenes[:10])
                )
                deficits["control_scenes_failed"] = len(failed_scenes)
            try:
                control_total = int(knowledge.get("control_scenes_total"))
                control_passed = int(knowledge.get("control_scenes_passed"))
            except (TypeError, ValueError):
                control_total = 0
                control_passed = 0
                knowledge_invalid.append("control_scenes_counts")
            if control_total < 1:
                reasons.append("control_scenes_absent")
                deficits["control_scenes_absent"] = 1
            elif control_passed < control_total:
                reasons.append("control_scenes_incomplete")
                deficits["control_scenes_incomplete"] = control_total - control_passed
            results = knowledge.get("control_scene_results")
            if (
                not isinstance(results, list)
                or len(results) != control_total
                or any(
                    not isinstance(item, dict) or item.get("passed") is not True
                    for item in results
                )
            ):
                knowledge_invalid.append("control_scene_results")
            leak_map = {
                "group_split_leaks": knowledge.get("group_split_leaks"),
                "base_scene_split_leaks": knowledge.get("base_scene_split_leaks"),
                "corpus_base_scene_split_leaks": knowledge.get(
                    "corpus_base_scene_split_leaks"
                ),
            }
            if any(
                key not in knowledge or not isinstance(value, dict)
                for key, value in leak_map.items()
            ):
                knowledge_invalid.append("split_leak_maps")
            if any(leak_map.values()):
                reasons.append("control_scene_split_leak")
                deficits["control_scene_split_leak"] = sum(
                    len(value) for value in leak_map.values() if isinstance(value, dict)
                )
            if knowledge.get("changed_conditions_passed") is not True:
                reasons.append("changed_conditions_failed")
                deficits["changed_conditions_failed"] = 1
            if not (
                isinstance(knowledge.get("changed_condition_groups"), list)
                and knowledge.get("changed_condition_groups")
                and isinstance(knowledge.get("changed_condition_scenes"), list)
                and knowledge.get("changed_condition_scenes")
            ):
                knowledge_invalid.append("changed_conditions")
            missing_positive = knowledge.get("teaching_missing_positive_pairs")
            missing_negative = knowledge.get(
                "teaching_missing_counterexample_pairs"
            )
            if not isinstance(missing_positive, list) or not isinstance(
                missing_negative, list
            ):
                knowledge_invalid.append("teaching_missing_fields")
            elif missing_positive or missing_negative:
                reasons.append("teaching_examples_missing")
                deficits["teaching_examples_missing"] = len(missing_positive) + len(
                    missing_negative
                )
            try:
                positive_count = int(knowledge.get("teaching_positive_count"))
                negative_count = int(
                    knowledge.get("teaching_counterexample_count")
                )
            except (TypeError, ValueError):
                positive_count = 0
                negative_count = 0
            if positive_count < len(EXPECTED_V1_PAIR_SET) or negative_count < len(
                EXPECTED_V1_PAIR_SET
            ):
                knowledge_invalid.append("teaching_counts")
            covered = knowledge.get("teaching_pairs_covered")
            if not isinstance(covered, list) or not (
                EXPECTED_V1_PAIR_SET <= {str(item) for item in covered}
            ):
                knowledge_invalid.append("teaching_pairs_covered")
            if knowledge.get("pair_list_order_invariant") is not True:
                knowledge_invalid.append("pair_list_order_invariant")
            if knowledge.get("coverage_pair_stages_evaluated") is None:
                knowledge_invalid.append("coverage_pair_stages")
            else:
                try:
                    evaluated_pairs = int(
                        knowledge.get("coverage_pair_stages_evaluated")
                    )
                except (TypeError, ValueError):
                    evaluated_pairs = 0
                if evaluated_pairs < len(EXPECTED_V1_PAIR_SET):
                    knowledge_invalid.append("coverage_pair_stages")
            without_choice = knowledge.get("coverage_pairs_without_executed_choice")
            if not isinstance(without_choice, list):
                knowledge_invalid.append("coverage_pairs_without_executed_choice")
            elif without_choice:
                reasons.append("pairs_without_executed_choice")
                deficits["pairs_without_executed_choice"] = len(without_choice)
            if knowledge_invalid:
                reasons.append("knowledge_invalid")
                reasons.append(
                    "knowledge_invalid_detail:"
                    + ",".join(sorted(set(knowledge_invalid)))
                )
                deficits["knowledge_invalid"] = len(set(knowledge_invalid))
        # Pair per-goal metrics must not contain unconfirmed explanations or
        # constraint violations when supplied.
        by_pair_goal = _coverage_get(coverage, "by_pair_goal", None)
        if isinstance(by_pair_goal, dict) and by_pair_goal:
            violations = 0
            unconfirmed = 0
            for goals in by_pair_goal.values():
                if not isinstance(goals, dict):
                    continue
                for metric in goals.values():
                    if not isinstance(metric, dict):
                        continue
                    violations += int(metric.get("constraint_violations", 0) or 0)
                    unconfirmed += int(metric.get("unconfirmed_explanations", 0) or 0)
            if violations:
                reasons.append("planner_constraint_violations_present")
                deficits["planner_constraint_violations"] = violations
            if unconfirmed:
                reasons.append("unconfirmed_explanations_present")
                deficits["unconfirmed_explanations"] = unconfirmed
        # Family coverage when the field is present and non-empty.
        paired = _coverage_get(coverage, "paired_families_by_split", None)
        if isinstance(paired, dict) and paired:
            for split in ("train", "test"):
                for family in ("transfer", "handover", "tool_use", "composite"):
                    if int((paired.get(split) or {}).get(family, 0) or 0) <= 0:
                        reasons.append(f"family_replan_uncovered:{split}:{family}")
                        deficits[f"family_replan_uncovered.{split}.{family}"] = 1
    fixtures_present = False
    if config is not None:
        active = {
            name
            for names in config.routes.values()
            for name in names
        }
        if any(
            config.providers[name].driver == "offline"
            for name in active
            if name in config.providers
        ):
            fixtures_present = True
            reasons.append("fixtures_present")
            deficits["fixtures"] = 1
        if config.coverage not in {"full"} and config.target_cases > 60:
            reasons.append("coverage_profile_not_full")
            deficits["coverage_profile"] = 1
        if config.target_cases <= 60:
            # Pilot profiles cannot claim full release.  A full-release
            # profile may still target 60 in synthetic tests if coverage is
            # full; only explicit coverage: pilot/partial is blocked.
            if config.coverage in {"pilot", "partial"}:
                reasons.append("pilot_or_partial_profile")
                deficits["profile_not_full"] = 1
    tokenizer_ok = bool(tokenizer_verified)
    tokenizer_reason_added = False
    if config is not None and config.export.tokenizer_path:
        path = Path(config.export.tokenizer_path)
        if not path.exists() or not tokenizer_ok:
            tokenizer_ok = False
            tokenizer_reason_added = True
            # Keep the status unverified; full corpus readiness explicitly
            # requires target tokenizer verification when configured.
            reasons.append("tokenizer_unverified")
            deficits["tokenizer_unverified"] = 1
    allowed = not reasons and not deficits
    return FullReleaseReport(
        allowed=allowed,
        full_release_allowed=allowed,
        reasons=reasons,
        deficits=deficits,
        registry_version=V1_REGISTRY_VERSION,
        profile_version=(
            config.profile_version if config is not None and config.profile_version else "iiwa_arm_31-1.0"
        ),
        profile_hash=(
            ""
            if config is None
            else __import__("qwen_sg.v1_corpus", fromlist=["v1_profile_hash"]).v1_profile_hash()
        ),
        vocabulary=vocab.name,
        pair_set=pair_cmp.model_dump(mode="json"),
        registry_missing=list(pair_cmp.missing),
        registry_unexpected=list(pair_cmp.unexpected),
        pair_goal_matrix=pair_goal_matrix,
        negative_validator_tests=negatives,
        goal_negative_tests=goal_neg,
        operation_matrix=matrix,
        selected_pairs_train=selected_train,
        selected_pairs_test=selected_test,
        selected_pairs_missing_train=missing_train,
        selected_pairs_missing_test=missing_test,
        selected_pairs_unexpected_train=unexpected_train,
        selected_pairs_unexpected_test=unexpected_test,
        goal_types_missing=goal_missing,
        coverage_absent=coverage_absent,
        fixtures_present=fixtures_present,
        tokenizer_verified=tokenizer_ok,
        training_ready="verified" if tokenizer_ok else "unverified",
        acceptance_gate=(
            acceptance_gate.model_dump(mode="json")
            if acceptance_gate is not None
            else None
        ),
        acceptance_fraction=(
            acceptance_gate.fraction if acceptance_gate is not None else None
        ),
        acceptance_threshold_met=(
            acceptance_gate.meets_threshold if acceptance_gate is not None else None
        ),
        acceptance_reasons=acceptance_report_reasons,
        acceptance_warnings=acceptance_report_warnings,
    )


__all__ = [
    "FullReleaseReport",
    "GoalNegativeReport",
    "NegativeTestReport",
    "OperationMatrixEntry",
    "OperationMatrixReport",
    "full_release_check",
    "run_goal_negative_tests",
    "run_negative_validator_tests",
    "run_operation_matrix",
]
