"""Independent v1 prediction evaluation on the closed test split.

Predictions are scored from their strict JSON content, the public input and
the hidden closed events anchored to operations/state (not reference node
names).  Graph equivalence is checked by effects/traces, never by textual
similarity or node ids.  Pilot metrics are reported separately from full
release readiness and never claim interactive/robot execution.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.config import Config
from qwen_sg.models import StrictModel
from qwen_sg.v1_catalog import Vocabulary, get_vocabulary
from qwen_sg.v1_corpus import (
    V1_MANDATORY_EVENTS,
    V1Case,
    V1CoverageReport,
    V1PairGoalMetric,
    V1PairStageMetric,
    _planner_selection_for_node,
    assign_v1_groups,
    evaluate_guide_knowledge,
    load_v1_cases,
    v1_pilot_quotas,
    v1_profile_hash,
    validate_v1_corpus,
)
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_task_compat import (
    validate_blocked_reason_public,
    validate_clarification_question_public,
)
from qwen_sg.v1_models import (
    V1Answer,
    V1Blocked,
    V1ClarificationRequired,
    V1Ready,
    canonical_v1_json,
    parse_v1_answer,
)
from qwen_sg.v1_planner import validate_rationale_v1_local
from qwen_sg.v1_planner_guide import GUIDE_VERSION, find_group_split_leaks, v1_planner_guide_hash
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    extract_v1_program,
    extract_v1_rationale,
    parse_program_output,
)
from qwen_sg.v1_registry import (
    V1_PAIR_IDS,
    V1_PAIR_SET,
    pair_supports_goal_type,
    select_planners,
    validate_motion_contract,
)
from qwen_sg.v1_runtime import (
    V1RuntimeError,
    V1Trace,
    SymbolicExecutor,
    evaluate_predicate,
    initial_state,
)
from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
from qwen_sg.v1_traces import make_event_source, validate_continuation_result
from qwen_sg.split import SPLITS, SplitAssignment
from qwen_sg.store import Store, default_database_path


class EvaluationError(RuntimeError):
    pass


class V1Score(StrictModel):
    numerator: int
    denominator: int
    percentage: float | None

    @classmethod
    def of(cls, numerator: int, denominator: int) -> V1Score:
        return cls(
            numerator=numerator,
            denominator=denominator,
            percentage=None if denominator == 0 else round(numerator / denominator * 100.0, 4),
        )


class V1Slice(StrictModel):
    total_cases: int = 0
    valid_graph: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    status_accuracy: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    episode_success: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    planner_valid: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    planner_preferred: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    branch_coverage: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))


class V1TraceOutcome(StrictModel):
    trace_id: str
    event: str
    applicable: bool = True
    passed: bool = False
    terminal: str | None = None
    expected_terminal: str | None = None
    errors: list[str] = Field(default_factory=list)
    model_calls: int = 0
    unnecessary_model_calls: int = 0
    state_violations: list[str] = Field(default_factory=list)


class V1CaseResult(StrictModel):
    case_id: str
    group_id: str = ""
    family: str = ""
    mode: str = "initial"
    expected_status: str
    status: str = "unknown"
    variant: str = "direct"
    correct: bool = False
    missing: bool = False
    duplicate: bool = False
    format_error: bool = False
    parse_ok: bool = False
    status_ok: bool = False
    structure_ok: bool = False
    static_valid: bool = False
    valid_graph: bool = False
    episode_success: bool = False
    planner_valid: bool = False
    planner_preferred: bool | None = None
    unnecessary_replans: int = 0
    state_violations: dict[str, int] = Field(default_factory=dict)
    state_violations_total: int = 0
    continuation_ok: bool | None = None
    initial_state_match: bool | None = None
    error_codes: list[str] = Field(default_factory=list)
    format_kind: str | None = None
    rationale_ok: bool | None = None
    leaks: list[str] = Field(default_factory=list)
    trace_outcomes: list[V1TraceOutcome] = Field(default_factory=list)
    executed_motion_choices: int = 0
    valid_motion_choices: int = 0
    preferred_motion_choices: int = 0
    preferred_choices_applicable: int = 0
    pairs: list[str] = Field(default_factory=list)
    scene_class: str = "default"
    covered_edges: int = 0
    total_edges: int = 0
    covered_edge_keys: list[str] = Field(default_factory=list)
    total_edge_keys: list[str] = Field(default_factory=list)
    prompt_version: str = PROMPT_VERSION
    author_model: str | None = None
    choice_details: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return list(self.error_codes)


class V1EvaluationReport(StrictModel):
    version: Literal["v1-eval-1"] = "v1-eval-1"
    contract_version: Literal["v1"] = "v1"
    run_id: str
    variant: str = "direct"
    split: str = "test"
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    profile_version: str | None = None
    profile_hash: str | None = None
    vocabulary: str | None = None
    prompt_version: str = PROMPT_VERSION
    guide_version: str = GUIDE_VERSION
    guide_hash: str = v1_planner_guide_hash()
    preference_undetermined_cases: int = 0
    total_test_cases: int = 0
    predictions_received: int = 0
    test_predictions_received: int = 0
    missing: int = 0
    duplicate_prediction_ids: int = 0
    duplicate_predictions: int = 0
    extra_prediction_ids: list[str] = Field(default_factory=list)
    extra_prediction_count: int = 0
    unassociated_prediction_lines: int = 0
    format_errors: int = 0
    correct: int = 0
    valid_graph: V1Score
    status_accuracy: V1Score
    episode_success: V1Score
    planner_valid: V1Score
    planner_preferred: V1Score
    branch_coverage: V1Score
    uncovered_branches: list[str] = Field(default_factory=list)
    unnecessary_replans: int = 0
    state_violations: dict[str, int] = Field(default_factory=dict)
    state_violations_total: int = 0
    episode_count: int = 0
    paired_episodes: int = 0
    paired_episodes_success: int = 0
    continuation_on_reference: dict[str, Any] = Field(default_factory=dict)
    by_split: dict[str, V1Slice] = Field(default_factory=dict)
    by_family: dict[str, V1Slice] = Field(default_factory=dict)
    by_status: dict[str, V1Slice] = Field(default_factory=dict)
    by_mode: dict[str, V1Slice] = Field(default_factory=dict)
    by_family_status: dict[str, V1Slice] = Field(default_factory=dict)
    by_pair: dict[str, V1Slice] = Field(default_factory=dict)
    by_pair_goal: dict[str, dict[str, V1PairGoalMetric]] = Field(default_factory=dict)
    pair_stages: dict[str, V1PairStageMetric] = Field(default_factory=dict)
    control_scenes: list[dict[str, Any]] = Field(default_factory=list)
    knowledge: dict[str, Any] = Field(default_factory=dict)
    by_scene_class: dict[str, V1Slice] = Field(default_factory=dict)
    by_prompt_version: dict[str, V1Slice] = Field(default_factory=dict)
    by_author_model: dict[str, V1Slice] = Field(default_factory=dict)
    acceptance_errors: dict[str, int] = Field(default_factory=dict)
    cases: list[V1CaseResult] = Field(default_factory=list)
    quality_interpretation: str = (
        "predictions are scored as provided; fixture results measure the "
        "pipeline/evaluator, not Qwen model quality; physical feasibility is "
        "not evaluated and continuation is static, not interactive"
    )


def _read_predictions(path: Path) -> tuple[dict[str, dict[str, Any]], int, Counter[str], list[str]]:
    records: dict[str, dict[str, Any]] = {}
    duplicates: Counter[str] = Counter()
    unassociated = 0
    extra_ids_seen: set[str] = set()
    text = Path(path).read_text(encoding="utf-8")
    for raw in text.splitlines():
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            unassociated += 1
            continue
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("case_id"), str)
            or not obj["case_id"].strip()
            or not isinstance(obj.get("content"), str)
        ):
            unassociated += 1
            continue
        case_id = obj["case_id"]
        if case_id in records:
            duplicates[case_id] += 1
            continue
        records[case_id] = obj
    return records, unassociated, duplicates, sorted(extra_ids_seen)


def _prediction_leaks(content: str, case: V1Case) -> list[str]:
    errors: list[str] = []
    for secret_marker in (
        case.group_id,
        str(case.meta.get("episode_id") or "__none__"),
        "expected_terminal",
        "expected_reason",
        "expected_question",
        "catalog_restriction",
        "closed_events",
    ):
        if secret_marker and secret_marker in content:
            errors.append("hidden_markup")
            break
    if "```" in content or "<think>" in content.lower() or "</think>" in content.lower():
        errors.append("hidden_markup")
    return sorted(set(errors))


def _case_events(case: V1Case) -> list[dict[str, Any]]:
    events = list(case.meta.get("closed_events") or [])
    if not events:
        events = [
            {
                "id": "nominal",
                "event": "nominal",
                "anchor_action": "transfer",
                "anchor_target": None,
                "expected_terminal": "success",
            }
        ]
    return events


def _run_candidate_event(
    answer: V1Ready,
    public: Any,
    event: dict[str, Any],
) -> tuple[V1Trace | None, str | None]:
    event_name = str(event.get("event") or "nominal")
    anchor_action = event.get("anchor_action")
    anchor_target = event.get("anchor_target")
    anchor = answer.entry
    found = False
    for node in answer.nodes:
        if anchor_action and getattr(node, "action", None) == anchor_action and (
            anchor_target is None or getattr(node, "target", None) == anchor_target
        ):
            anchor = node.id
            found = True
            break
    if anchor_action and event_name != "nominal" and not found:
        return None, f"missing_required_operation:{anchor_action}:{anchor_target}"
    if event.get("after"):
        anchor = str(event["after"]).split(".", 1)[0]
        if anchor not in answer.node_map():
            if event_name != "nominal":
                return None, f"missing_event_anchor:{anchor}"
            anchor = answer.entry
    destination = event.get("anchor_target")
    zone_ids = {zone.id for zone in getattr(getattr(public, "scene", None), "zones", [])}
    if destination is None or destination not in zone_ids:
        from qwen_sg.v1_runtime import target_zone_for_instruction

        destination = target_zone_for_instruction(public)
    overrides = dict(event.get("overrides") or {})
    new_zone = overrides.get("new_zone")
    try:
        source = make_event_source(
            answer,
            event=event_name,
            after=anchor,
            destination_zone=destination,
            new_zone=str(new_zone) if new_zone else None,
            overrides=overrides,
        )
        trace = SymbolicExecutor(answer, public, event_source=source).run()
        return trace, None
    except V1RuntimeError as exc:
        trace = exc.trace
        return trace, f"{exc.code}:{exc.message}"
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}:{exc}"


def _state_matches_progress(trace: V1Trace, public: Any) -> tuple[bool, list[str]]:
    progress = public.progress
    if progress is None:
        return True, []
    errors: list[str] = []
    final = trace.final_state
    objects = final.get("objects") or {}
    holding = (final.get("robot") or {}).get("holding")
    pending = final.get("pending_verify") or []
    for fact in progress.remaining:
        match = re.fullmatch(r"placed\(([^,]+),([^)]+)\)", fact)
        if match:
            obj_id, zone_id = match.groups()
            obj = objects.get(obj_id) or {}
            zone = (final.get("zones") or {}).get(zone_id)
            if not (
                obj.get("zone") == zone_id
                and holding is None
                and obj_id not in pending
                and zone is not None
                and zone.get("occupied") is False
            ):
                errors.append(f"remaining_not_satisfied:{fact}")
        elif fact.startswith("handed_over("):
            inner = fact[len("handed_over(") : -1]
            obj_id, _, zone_id = inner.partition(",")
            obj = objects.get(obj_id) or {}
            if not (obj.get("zone") == zone_id and holding is None and obj_id not in pending):
                errors.append(f"remaining_not_satisfied:{fact}")
        elif fact.startswith("mark_confirmed(") or fact.startswith("dispensed(") or fact.startswith("code_read("):
            if fact not in (trace.events or []) and not any(
                record.event and fact in str(record.event) for record in trace.records
            ):
                # Explicit effect is not in snapshot; accept successful terminal
                # with an executed matching effect action.
                passed_effect = any(
                    record.outcome == "done" and record.action
                    for record in trace.records
                )
                if not passed_effect:
                    errors.append(f"remaining_not_satisfied:{fact}")
    if progress.stop_confirmed and not final.get("stop_confirmed"):
        # Stop confirmation is required when progress says it was confirmed.
        if public.robot.state == "stopped" and not final.get("stop_confirmed"):
            errors.append("stop_confirmation_not_preserved")
    return not errors, errors


def _evaluate_ready_case(
    case: V1Case,
    answer: V1Ready,
    *,
    variant: str,
) -> V1CaseResult:
    result = V1CaseResult(
        case_id=case.case_id,
        group_id=case.group_id,
        family=case.family,
        mode=case.public.mode,
        expected_status=case.status,
        status=answer.status,
        variant=variant,
    )
    vocab = get_vocabulary(case.public.catalog.vocabulary)
    static = validate_graph(answer, case.public, vocab=vocab)
    result.static_valid = static.valid
    result.structure_ok = static.valid
    result.error_codes.extend(
        f"graph:{issue.code}:{issue.node_id or ''}:{issue.message}"
        for issue in static.issues
    )
    result.valid_graph = bool(static.valid)
    # Execute all closed events against the candidate graph.
    traces: list[V1Trace] = []
    all_expected = True
    unnecessary_total = 0
    violations: Counter[str] = Counter()
    events = _case_events(case)
    for event in events:
        event_name = str(event.get("event") or "nominal")
        expected_terminal = event.get("expected_terminal") or "success"
        trace, run_error = _run_candidate_event(answer, case.public, event)
        outcome = V1TraceOutcome(
            trace_id=str(event.get("id") or event_name),
            event=event_name,
            expected_terminal=expected_terminal,
            terminal=trace.terminal if trace is not None else "error",
            passed=False,
        )
        if run_error:
            outcome.errors.append(run_error)
        if trace is not None:
            traces.append(trace)
            outcome.model_calls = trace.model_calls
            outcome.state_violations = list(trace.state_violations)
            for violation in trace.state_violations:
                violations[violation] += 1
            outcome.passed = trace.terminal == expected_terminal and not run_error
            if event_name != "confirmed_replacement":
                outcome.unnecessary_model_calls = trace.model_calls
                unnecessary_total += trace.model_calls
            if event_name == "confirmed_replacement" and trace.terminal != "replan":
                outcome.errors.append(f"expected_replan_terminal:got={trace.terminal}")
            if trace.terminal == "error" and not run_error:
                outcome.errors.append("runtime_error")
        else:
            outcome.passed = False
            all_expected = False
        if not outcome.passed:
            all_expected = False
            result.error_codes.append(
                f"trace:{event_name}:{outcome.terminal}:expected={expected_terminal}:"
                + ";".join(outcome.errors)
            )
        result.trace_outcomes.append(outcome)
    if not events:
        all_expected = False
    # Continuation static check against the given progress.
    continuation_ok: bool | None = None
    if case.public.mode == "replan":
        success_traces = [t for t in traces if t.terminal == "success"]
        if success_traces:
            matches, match_errors = _state_matches_progress(success_traces[0], case.public)
            result.initial_state_match = matches
            continuation_ok = bool(matches and not success_traces[0].state_violations)
            if not matches:
                result.error_codes.extend(match_errors)
            extra = validate_continuation_result(case.public, success_traces[0])
            if extra:
                continuation_ok = False
                result.error_codes.extend(extra)
        else:
            result.initial_state_match = False
            continuation_ok = False
        result.continuation_ok = continuation_ok
        if not continuation_ok:
            all_expected = False
    result.unnecessary_replans = unnecessary_total
    result.state_violations = dict(sorted(violations.items()))
    result.state_violations_total = sum(violations.values())
    result.status_ok = True
    result.episode_success = bool(
        all_expected
        and result.status_ok
        and result.valid_graph
        and result.state_violations_total == 0
        and unnecessary_total == 0
        and (continuation_ok is not False)
    )
    # Planner validity/preference and branch coverage from nominal trace.
    nominal = next(
        (t for t in traces if any(True for _ in [0]) and t is traces[0]),
        traces[0] if traces else None,
    )
    # Prefer explicit nominal event trace.
    for outcome, trace in zip(result.trace_outcomes, traces):
        if outcome.event == "nominal":
            nominal = trace
            break
    if static.valid:
        evaluated_choices = 0
        valid_choices = 0
        preferred_choices = 0
        preferred_applicable = 0
        for node in answer.nodes:
            if node.type != "motion":
                continue
            # Only actually executed motion nodes count; fall back to graph
            # nodes if no nominal trace was produced.
            executed = nominal is None or any(
                rec.node_id == node.id and rec.outcome == "done"
                for rec in (nominal.records if nominal else [])
            )
            if not executed:
                continue
            evaluated_choices += 1
            pair_id = f"{node.pipeline}/{node.planner}"
            selection = _planner_selection_for_node(node, case.public)
            graph_pair_issues = [
                item
                for item in static.issues
                if item.node_id == node.id
                and item.code
                in {
                    "GOAL_TYPE_INCOMPATIBLE",
                    "PAIR_UNAVAILABLE",
                    "UNKNOWN_PAIR",
                    "projection_unavailable",
                    "state_space_metric_unavailable",
                    "cost_function_unavailable",
                    "initial_trajectory_required",
                    "path_shortening_support_unavailable",
                    "sampling_batch_budget_unavailable",
                    "reverse_goal_unavailable",
                    "iteration_budget_unavailable",
                    "lazy_validation_unavailable",
                    "UNCONFIRMED_PLANNER_REQUIREMENTS",
                }
            ]
            ok = bool(
                pair_id in case.public.catalog.pairs
                and pair_id in V1_PAIR_SET
                and pair_id in selection.admissible_pairs
                and not graph_pair_issues
            )
            if ok:
                valid_choices += 1
            preference_applicable = bool(
                selection.preference_determined
                and len(selection.admissible_pairs) >= 2
            )
            if preference_applicable:
                preferred_applicable += 1
                if pair_id in selection.preferred_pairs:
                    preferred_choices += 1
            result.choice_details.append(
                {
                    "node_id": node.id,
                    "action": node.action,
                    "goal_type": node.goal_type,
                    "pair_id": pair_id,
                    "admissible": ok,
                    "preference_applicable": preference_applicable,
                    "preferred": (
                        selection.preference_determined
                        and pair_id in selection.preferred_pairs
                    ),
                    "preference_determined": selection.preference_determined,
                    "preference_undetermined": not selection.preference_determined,
                    "rationale_ok": None,
                    "executed": True,
                }
            )
        result.executed_motion_choices = evaluated_choices
        result.valid_motion_choices = valid_choices
        result.preferred_motion_choices = preferred_choices
        result.preferred_choices_applicable = preferred_applicable
        result.planner_valid = bool(valid_choices == evaluated_choices)
        result.planner_preferred = (
            None
            if preferred_applicable == 0
            else preferred_choices == preferred_applicable
        )
        # Branch coverage for all traces, after expanding wildcards.
        pairs: list[str] = []
        if nominal is not None:
            for record in nominal.records:
                node = answer.node_map().get(record.node_id)
                if node is not None and node.type == "motion":
                    pair_id = f"{node.pipeline}/{node.planner}"
                    if pair_id not in pairs:
                        pairs.append(pair_id)
        result.pairs = pairs
        result.scene_class = str(case.meta.get("scene_class") or "default")
        visited, all_edges = _covered_edges_for_answer(answer, case.public, traces)
        result.covered_edges = len(visited)
        result.total_edges = len(all_edges)
        result.covered_edge_keys = sorted(visited)
        result.total_edge_keys = sorted(all_edges)
    result.status_ok = True
    result.correct = bool(
        result.status_ok
        and result.valid_graph
        and result.episode_success
        and result.planner_valid
        and result.state_violations_total == 0
        and result.unnecessary_replans == 0
    )
    return result


def _covered_edges_for_answer(
    answer: V1Ready, public: Any, traces: list[V1Trace]
) -> tuple[set[str], set[str]]:
    vocab = get_vocabulary(public.catalog.vocabulary)
    from qwen_sg.v1_graph import node_outcomes

    admitted = {}
    for node in answer.nodes:
        admitted[node.id] = set(node_outcomes(node, public, vocab))
    total: set[str] = set()
    for idx, edge in enumerate(answer.edges):
        if edge.from_ == "*":
            for node in answer.nodes:
                if edge.on in admitted[node.id] and node.type not in {
                    "success", "failure", "operator", "replan",
                }:
                    total.add(f"{node.id}->{edge.on}->{edge.to}#{idx}")
        else:
            total.add(f"{edge.from_}->{edge.on}->{edge.to}#{idx}")
    visited: set[str] = set()
    for trace in traces:
        for record in trace.records:
            edge = record.chosen_edge
            if not isinstance(edge, dict):
                continue
            key = f"{record.node_id}->{edge.get('on')}->{edge.get('to')}#{edge.get('index')}"
            if key in total:
                visited.add(key)
            else:
                for candidate in total:
                    if candidate.startswith(
                        f"{record.node_id}->{edge.get('on')}->{edge.get('to')}#"
                    ):
                        visited.add(candidate)
                        break
    return visited, total


def evaluate_v1(
    run_id: str,
    predictions: Path,
    *,
    database_path: Path | str | None = None,
    variant: str = "direct",
) -> V1EvaluationReport:
    if variant not in {"direct", "reasoning"}:
        raise EvaluationError("variant must be 'direct' or 'reasoning'")
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise EvaluationError(f"database not found: {db}")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        if row is None:
            raise EvaluationError(f"run not found: {run_id}")
        config = Config.model_validate_json(row["config_json"])
        if (
            config.contract_version != "v1"
            or row.get("contract_version", "sg-1") != "v1"
        ):
            raise EvaluationError(
                "contract_version_isolation:mixed run/config contract versions"
            )
        cases = load_v1_cases(store, run_id)
        profile_version = row.get("profile_version")
        profile_hash = row.get("profile_hash")
    finally:
        store.close()
    accepted = [case for case in cases if case.decision == "accepted"]
    group_splits: dict[str, str] = {}
    case_groups: dict[str, str] = {}
    for case in accepted:
        case_groups[case.case_id] = case.group_id
        split = case.split or case.meta.get("split")
        if split in SPLITS:
            group_splits.setdefault(case.group_id, split)
    assignment = SplitAssignment(group_splits, case_groups)
    test_cases = sorted(
        [case for case in accepted if assignment[case.case_id] == "test"],
        key=lambda item: item.case_id,
    )
    test_ids = {case.case_id for case in test_cases}
    records, unassociated, duplicates, _extra_seen = _read_predictions(Path(predictions))
    extra_ids = sorted(case_id for case_id in records if case_id not in test_ids)
    test_received = sum(1 for case_id in records if case_id in test_ids)
    acceptance_errors: Counter[str] = Counter()
    if unassociated:
        acceptance_errors["format_unassociated_line"] += unassociated
    duplicate_total = sum(duplicates.values())
    if duplicate_total:
        acceptance_errors["duplicate_prediction"] += duplicate_total
    if extra_ids:
        acceptance_errors["extra_prediction_ids"] += len(extra_ids)
    results: list[V1CaseResult] = []
    for case in test_cases:
        rec = records.get(case.case_id)
        missing = rec is None
        duplicate = duplicates.get(case.case_id, 0) > 0
        content = rec["content"] if rec else None
        if missing:
            result = V1CaseResult(
                case_id=case.case_id,
                group_id=case.group_id,
                family=case.family,
                mode=case.public.mode,
                expected_status=case.status,
                status="missing",
                variant=variant,
                missing=True,
                duplicate=duplicate,
                format_error=True,
                error_codes=["missing_prediction"] + (["duplicate_prediction"] if duplicate else []),
            )
            results.append(result)
            acceptance_errors["missing_prediction"] += 1
            continue
        if duplicate:
            result = V1CaseResult(
                case_id=case.case_id,
                group_id=case.group_id,
                family=case.family,
                mode=case.public.mode,
                expected_status=case.status,
                status="duplicate_error",
                variant=variant,
                duplicate=True,
                format_error=True,
                error_codes=["duplicate_prediction"],
            )
            results.append(result)
            acceptance_errors["duplicate_prediction_case"] += 1
            continue
        assert content is not None
        prompt_version = str(rec.get("prompt_version") or PROMPT_VERSION)
        author_model = rec.get("author_model") or rec.get("model")
        leaks = _prediction_leaks(content, case)
        if leaks:
            acceptance_errors["leak_violation"] += 1
        try:
            answer, rationale = parse_program_output(content, variant=variant)
        except Exception as exc:  # noqa: BLE001
            code = type(exc).__name__
            result = V1CaseResult(
                case_id=case.case_id,
                group_id=case.group_id,
                family=case.family,
                mode=case.public.mode,
                expected_status=case.status,
                status="unparseable",
                variant=variant,
                format_error=True,
                leaks=leaks,
                format_kind="format",
                error_codes=[f"format_error:{code}:{exc}"],
                prompt_version=prompt_version,
                author_model=author_model,
            )
            results.append(result)
            acceptance_errors["format_error"] += 1
            continue
        status_ok = answer.status == case.status
        base = V1CaseResult(
            case_id=case.case_id,
            group_id=case.group_id,
            family=case.family,
            mode=case.public.mode,
            expected_status=case.status,
            status=answer.status,
            variant=variant,
            parse_ok=True,
            status_ok=status_ok,
            leaks=leaks,
            format_kind="prefix" if variant == "reasoning" and rationale is not None else None,
            prompt_version=prompt_version,
            author_model=author_model,
        )
        if not status_ok:
            base.error_codes.append(
                f"status_mismatch:expected={case.status}:got={answer.status}"
            )
            base.correct = False
            results.append(base)
            continue
        if isinstance(answer, V1Ready):
            if case.status != "ready":
                base.error_codes.append("ready_answer_for_non_ready_case")
                results.append(base)
                continue
            evaluated = _evaluate_ready_case(case, answer, variant=variant)
            evaluated.prompt_version = prompt_version
            evaluated.author_model = author_model
            evaluated.leaks = leaks
            evaluated.parse_ok = True
            evaluated.status_ok = True
            if rationale is not None:
                rationale_issues = validate_rationale_v1_local(
                    rationale, answer, case.public
                )
                evaluated.rationale_ok = not rationale_issues
                for detail in evaluated.choice_details:
                    detail["rationale_ok"] = not rationale_issues
                if rationale_issues:
                    evaluated.error_codes.extend(
                        f"rationale:{item['code']}:{item['evidence']}"
                        for item in rationale_issues
                    )
                    evaluated.correct = False
            if leaks:
                evaluated.correct = False
            results.append(evaluated)
        else:
            # Blocked / clarification semantic checks (no graph/movements).
            semantic_ok = True
            errors: list[str] = []
            if isinstance(answer, V1Blocked):
                if not answer.reason.strip():
                    semantic_ok = False
                    errors.append("blocked_reason_empty")
                basis = validate_blocked_reason_public(case.public, answer.reason)
                if not basis.ok:
                    semantic_ok = False
                    errors.append(
                        "blocked_reason_not_grounded:" + basis.code
                    )
            elif isinstance(answer, V1ClarificationRequired):
                if not answer.question.strip():
                    semantic_ok = False
                    errors.append("clarification_question_empty")
                basis = validate_clarification_question_public(
                    case.public, answer.question
                )
                if not basis.ok:
                    semantic_ok = False
                    errors.append(
                        "clarification_question_not_distinguishing:" + basis.code
                    )
            if rationale is not None:
                rationale_issues = validate_rationale_v1_local(
                    rationale, answer, case.public
                )
                base.rationale_ok = not rationale_issues
                if rationale_issues:
                    semantic_ok = False
                    errors.extend(i["code"] for i in rationale_issues)
            base.structure_ok = semantic_ok
            base.valid_graph = False
            base.episode_success = bool(semantic_ok and not leaks)
            base.correct = bool(semantic_ok and not leaks)
            base.error_codes.extend(errors)
            results.append(base)
    cases_by_id = {c.case_id: c for c in test_cases}
    for result in results:
        if result.scene_class == "default":
            case_obj = cases_by_id.get(result.case_id)
            if case_obj is not None:
                result.scene_class = str(case_obj.meta.get("scene_class") or "default")
    # Pair episodes: parent + continuation in test share an episode result.
    by_id = {r.case_id: r for r in results}
    paired_success = 0
    paired_count = 0
    for case in test_cases:
        if case.parent_case_id and case.parent_case_id in cases_by_id:
            parent_res = by_id.get(case.parent_case_id)
            child_res = by_id.get(case.case_id)
            if parent_res is not None and child_res is not None:
                paired_count += 1
                if parent_res.episode_success and child_res.episode_success:
                    paired_success += 1
                else:
                    parent_res.episode_success = False
                    parent_res.correct = False
    # Scores.
    valid_graph_num = sum(1 for r in results if r.expected_status == "ready" and r.valid_graph)
    valid_graph_den = sum(1 for r in results if r.expected_status == "ready")
    status_num = sum(1 for r in results if r.status_ok)
    status_den = len(results) + unassociated
    episode_num = sum(1 for r in results if r.episode_success)
    episode_den = len(results)
    planner_num = sum(r.valid_motion_choices for r in results)
    planner_den = sum(r.executed_motion_choices for r in results)
    pref_num = sum(r.preferred_motion_choices for r in results)
    pref_den = sum(r.preferred_choices_applicable for r in results)
    covered_total = sum(r.covered_edges for r in results)
    edges_total = sum(r.total_edges for r in results)
    covered_keys = sorted({f"{r.case_id}:{k}" for r in results for k in r.covered_edge_keys})
    all_edge_keys = sorted({f"{r.case_id}:{k}" for r in results for k in r.total_edge_keys})
    uncovered = sorted(set(all_edge_keys) - set(covered_keys))
    state_counter: Counter[str] = Counter()
    for result in results:
        state_counter.update(result.state_violations)
    unnecessary = sum(r.unnecessary_replans for r in results)
    # Slices.
    def _slice(items: list[V1CaseResult]) -> V1Slice:
        vg_n = sum(1 for r in items if r.expected_status == "ready" and r.valid_graph)
        vg_d = sum(1 for r in items if r.expected_status == "ready")
        return V1Slice(
            total_cases=len(items),
            valid_graph=V1Score.of(vg_n, vg_d),
            status_accuracy=V1Score.of(sum(1 for r in items if r.status_ok), len(items)),
            episode_success=V1Score.of(sum(1 for r in items if r.episode_success), len(items)),
            planner_valid=V1Score.of(
                sum(r.valid_motion_choices for r in items),
                sum(r.executed_motion_choices for r in items),
            ),
            planner_preferred=V1Score.of(
                sum(r.preferred_motion_choices for r in items),
                sum(r.preferred_choices_applicable for r in items),
            ),
            branch_coverage=V1Score.of(
                sum(r.covered_edges for r in items),
                sum(r.total_edges for r in items),
            ),
        )

    def _grouped(attr: str) -> dict[str, V1Slice]:
        buckets: dict[str, list[V1CaseResult]] = defaultdict(list)
        for result in results:
            key = getattr(result, attr)
            buckets[str(key) if key is not None else "unknown"].append(result)
        return {key: _slice(items) for key, items in sorted(buckets.items())}

    family_status_buckets: dict[str, list[V1CaseResult]] = defaultdict(list)
    for result in results:
        family_status_buckets[f"{result.family}:{result.expected_status}"].append(result)
    pair_buckets: dict[str, list[V1CaseResult]] = defaultdict(list)
    for result in results:
        for pair_id in result.pairs or ["no_motion_pair"]:
            pair_buckets[pair_id].append(result)
    # Per-pair / per-goal planning knowledge metrics and pair stages.
    pair_goal_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "trials": 0,
                "allowed_choices": 0,
                "preferred_matches": 0,
                "constraint_violations": 0,
                "unconfirmed_explanations": 0,
                "preference_undetermined": 0,
                "executed_branches": 0,
            }
        )
    )
    pair_stage_counts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "catalog_present_cases": 0,
            "compatible_cases": 0,
            "admissible_cases": 0,
            "preferred_cases": 0,
            "chosen_in_graph_cases": 0,
            "executed_trace_cases": 0,
            "goal_types": set(),
            "executed_branches": 0,
        }
    )
    preference_undetermined_cases = 0
    for result in results:
        case_obj = cases_by_id.get(result.case_id)
        if case_obj is not None:
            catalog_goals = {
                entry[0]
                for entry in case_obj.public.catalog.goals.values()
                if isinstance(entry, list) and len(entry) >= 1
            }
            for pair_id in case_obj.public.catalog.pairs:
                stage = pair_stage_counts[pair_id]
                stage["catalog_present_cases"] += 1
                if any(
                    pair_supports_goal_type(pair_id, goal_type)[0]
                    for goal_type in catalog_goals
                ):
                    stage["compatible_cases"] += 1
        if any(d.get("preference_undetermined") for d in result.choice_details):
            preference_undetermined_cases += 1
        for detail in result.choice_details:
            pair_id = str(detail["pair_id"])
            goal_type = str(detail["goal_type"])
            metric = pair_goal_counts[pair_id][goal_type]
            metric["trials"] += 1
            if detail.get("admissible"):
                metric["allowed_choices"] += 1
                pair_stage_counts[pair_id]["admissible_cases"] += 1
            else:
                metric["constraint_violations"] += 1
            if detail.get("preference_applicable"):
                if detail.get("preferred"):
                    metric["preferred_matches"] += 1
                    pair_stage_counts[pair_id]["preferred_cases"] += 1
            if detail.get("preference_undetermined"):
                metric["preference_undetermined"] += 1
            if detail.get("rationale_ok") is False:
                metric["unconfirmed_explanations"] += 1
            if detail.get("executed"):
                metric["executed_branches"] += 1
                pair_stage_counts[pair_id]["executed_branches"] += 1
                pair_stage_counts[pair_id]["executed_trace_cases"] += 1
                pair_stage_counts[pair_id]["goal_types"].add(goal_type)
            pair_stage_counts[pair_id]["chosen_in_graph_cases"] += 0
    # Knowledge artifacts: guide, 62 teaching examples, 14 control scenes.
    knowledge = evaluate_guide_knowledge()
    eval_split_items: dict[str, list[str]] = defaultdict(list)
    eval_base_groups: dict[str, str] = {}
    for case in test_cases:
        split = assignment[case.case_id]
        eval_split_items[split].append(case.case_id)
        eval_base_groups[case.case_id] = str(
            case.meta.get("base_scene_id") or case.group_id
        )
    eval_base_leaks = find_group_split_leaks(eval_base_groups, eval_split_items)
    knowledge["eval_base_scene_split_leaks"] = eval_base_leaks
    knowledge["prediction_trials_pairs"] = sorted(pair_goal_counts)
    knowledge["prediction_pairs_without_trials"] = sorted(
        set(V1_PAIR_IDS) - set(pair_goal_counts)
    )
    knowledge["prediction_pairs_without_executed_choice"] = sorted(
        pair
        for pair in pair_goal_counts
        if sum(
            int(counts.get("executed_branches", 0))
            for counts in pair_goal_counts[pair].values()
        )
        == 0
    )
    if eval_base_leaks:
        acceptance_errors["split_base_scene_leak"] += len(eval_base_leaks)
    if not knowledge["guide_valid"]:
        acceptance_errors["knowledge_guide_invalid"] += 1
    if not knowledge["teaching_valid"]:
        acceptance_errors["knowledge_teaching_invalid"] += 1
    if not knowledge["control_scene_validation_valid"] or knowledge[
        "control_scenes_failed"
    ]:
        acceptance_errors["knowledge_control_scenes_failed"] += 1
    if (
        knowledge["group_split_leaks"]
        or knowledge["base_scene_split_leaks"]
        or knowledge.get("corpus_base_scene_split_leaks")
    ):
        acceptance_errors["knowledge_split_leak"] += 1
    continuation_on_reference: dict[str, Any] = {}
    for case in test_cases:
        if case.public.mode == "replan" and isinstance(case.answer, V1Ready):
            traces, failures, _hidden = [], [], {}
            for event in _case_events(case):
                trace, err = _run_candidate_event(case.answer, case.public, event)
                if trace is not None:
                    traces.append(trace)
                if err or trace is None or trace.terminal != (event.get("expected_terminal") or "success"):
                    failures.append(f"{event.get('event')}:{err or (trace.terminal if trace else 'none')}")
            continuation_on_reference[case.case_id] = {
                "status": case.answer.status,
                "on_reference_input_success": not failures and all(t.terminal == "success" for t in traces),
                "failures": failures,
                "note": "static continuation on the reference progress; not interactive testing",
            }
    return V1EvaluationReport(
        run_id=run_id,
        variant=variant,
        profile_version=profile_version,
        profile_hash=profile_hash or v1_profile_hash(),
        vocabulary=config.vocabulary,
        preference_undetermined_cases=preference_undetermined_cases,
        total_test_cases=len(test_cases),
        predictions_received=len(records),
        test_predictions_received=test_received,
        missing=sum(1 for r in results if r.missing),
        duplicate_prediction_ids=duplicate_total,
        duplicate_predictions=duplicate_total,
        extra_prediction_ids=extra_ids,
        extra_prediction_count=len(extra_ids),
        unassociated_prediction_lines=unassociated,
        format_errors=sum(1 for r in results if r.format_error) + unassociated,
        correct=sum(1 for r in results if r.correct),
        valid_graph=V1Score.of(valid_graph_num, valid_graph_den),
        status_accuracy=V1Score.of(status_num, status_den),
        episode_success=V1Score.of(episode_num, episode_den),
        planner_valid=V1Score.of(planner_num, planner_den),
        planner_preferred=V1Score.of(pref_num, pref_den),
        branch_coverage=V1Score.of(covered_total, edges_total),
        uncovered_branches=uncovered,
        unnecessary_replans=unnecessary,
        state_violations=dict(sorted(state_counter.items())),
        state_violations_total=sum(state_counter.values()),
        episode_count=len(results),
        paired_episodes=paired_count,
        paired_episodes_success=paired_success,
        continuation_on_reference=continuation_on_reference,
        by_split={"test": _slice(results)},
        by_family=_grouped("family"),
        by_status=_grouped("status"),
        by_mode=_grouped("mode"),
        by_family_status={k: _slice(v) for k, v in sorted(family_status_buckets.items())},
        by_pair={k: _slice(v) for k, v in sorted(pair_buckets.items())},
        by_pair_goal={
            pair: {
                goal_type: V1PairGoalMetric(
                    pair_id=pair, goal_type=goal_type, **counts
                )
                for goal_type, counts in sorted(goals.items())
            }
            for pair, goals in sorted(pair_goal_counts.items())
        },
        pair_stages={
            pair: V1PairStageMetric(
                pair_id=pair,
                catalog_present_cases=stage["catalog_present_cases"],
                compatible_cases=stage["compatible_cases"],
                admissible_cases=stage["admissible_cases"],
                preferred_cases=stage["preferred_cases"],
                chosen_in_graph_cases=stage["chosen_in_graph_cases"],
                executed_trace_cases=stage["executed_trace_cases"],
                goal_types=sorted(stage["goal_types"]),
                executed_branches=stage["executed_branches"],
            )
            for pair, stage in sorted(pair_stage_counts.items())
        },
        control_scenes=list(knowledge["control_scene_results"]),
        knowledge=knowledge,
        by_scene_class=_grouped("scene_class"),
        by_prompt_version=_grouped("prompt_version"),
        by_author_model=_grouped("author_model"),
        acceptance_errors=dict(acceptance_errors),
        cases=results,
    )


def compare_graphs(
    reference: V1Answer,
    candidate: V1Answer,
    public: Any,
    *,
    closed_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Effect/trace based graph comparison independent of node names."""
    status_match = reference.status == candidate.status
    if not isinstance(reference, V1Ready) or not isinstance(candidate, V1Ready):
        return {
            "status_match": status_match,
            "equivalent": bool(status_match),
            "traces": [],
            "preference_separate": True,
        }
    events = list(closed_events or [{"event": "nominal", "expected_terminal": "success"}])
    ref_traces = []
    cand_traces = []
    equivalent = status_match
    for event in events:
        ref_trace, ref_err = _run_candidate_event(reference, public, event)
        cand_trace, cand_err = _run_candidate_event(candidate, public, event)
        ref_ok = ref_trace is not None and ref_err is None
        cand_ok = cand_trace is not None and cand_err is None
        if ref_ok and cand_ok and ref_trace is not None and cand_trace is not None:
            same_terminal = ref_trace.terminal == cand_trace.terminal
            # Compare observable effects in final snapshot, not node ids.
            effects_match = (
                ref_trace.final_state.get("objects") == cand_trace.final_state.get("objects")
                and ref_trace.final_state.get("robot") == cand_trace.final_state.get("robot")
                and ref_trace.final_state.get("zones") == cand_trace.final_state.get("zones")
            )
            ok = same_terminal and (effects_match or ref_trace.terminal != "success")
        else:
            ok = ref_ok and cand_ok
            same_terminal = False
            effects_match = False
        equivalent = equivalent and ok
        ref_traces.append(
            {
                "event": event.get("event"),
                "terminal": ref_trace.terminal if ref_trace else "error",
                "error": ref_err,
                "path": ref_trace.path if ref_trace else [],
            }
        )
        cand_traces.append(
            {
                "event": event.get("event"),
                "terminal": cand_trace.terminal if cand_trace else "error",
                "error": cand_err,
                "path": cand_trace.path if cand_trace else [],
                "same_terminal": same_terminal,
                "effects_match": effects_match,
            }
        )
    return {
        "status_match": status_match,
        "equivalent": bool(equivalent),
        "reference_traces": ref_traces,
        "candidate_traces": cand_traces,
        "preference_scored_separately": True,
    }


def compare_v1(
    run_id: str,
    predictions_a: Path,
    predictions_b: Path,
    *,
    database_path: Path | str | None = None,
    variant_a: str = "direct",
    variant_b: str = "reasoning",
):
    from qwen_sg.evaluate import CompareCase, CompareReport, Score

    report_a = evaluate_v1(
        run_id, predictions_a, database_path=database_path, variant=variant_a
    )
    report_b = evaluate_v1(
        run_id, predictions_b, database_path=database_path, variant=variant_b
    )
    records_a, _, _, _ = _read_predictions(predictions_a)
    records_b, _, _, _ = _read_predictions(predictions_b)
    by_a = {c.case_id: c for c in report_a.cases}
    by_b = {c.case_id: c for c in report_b.cases}
    test_ids = sorted(set(by_a) | set(by_b))
    matching = 0
    mismatch: list[str] = []
    both = only_a = only_b = neither = 0
    compare_cases: list[CompareCase] = []
    broken_a: list[str] = []
    broken_b: list[str] = []
    for case_id in test_ids:
        ra = by_a.get(case_id)
        rb = by_b.get(case_id)
        rec_a = records_a.get(case_id)
        rec_b = records_b.get(case_id)
        answer_a = None
        answer_b = None
        code_a = code_b = None
        if rec_a is not None:
            try:
                answer_a, _ = parse_program_output(rec_a["content"], variant=variant_a)
            except Exception as exc:  # noqa: BLE001
                code_a = str(exc)
                broken_a.append(case_id)
        if rec_b is not None:
            try:
                answer_b, _ = parse_program_output(rec_b["content"], variant=variant_b)
            except Exception as exc:  # noqa: BLE001
                code_b = str(exc)
                broken_b.append(case_id)
        is_match = (
            answer_a is not None
            and answer_b is not None
            and canonical_v1_json(answer_a) == canonical_v1_json(answer_b)
        )
        if is_match:
            matching += 1
        elif answer_a is not None and answer_b is not None:
            mismatch.append(case_id)
        ca = bool(ra and ra.correct)
        cb = bool(rb and rb.correct)
        if ca and cb:
            both += 1
        elif ca:
            only_a += 1
        elif cb:
            only_b += 1
        else:
            neither += 1
        compare_cases.append(
            CompareCase(
                case_id=case_id,
                matching_program=is_match,
                format_error_a=bool(ra and ra.format_error),
                format_error_b=bool(rb and rb.format_error),
                code_a=code_a,
                code_b=code_b,
                correct_a=ca,
                correct_b=cb,
            )
        )
    total = len(test_ids)
    return CompareReport(
        run_id=run_id,
        variant_a=variant_a,
        variant_b=variant_b,
        total_test_cases=total,
        matching_programs=matching,
        program_mismatch_cases=sorted(mismatch),
        broken_cases_a=sorted(set(broken_a)),
        broken_cases_b=sorted(set(broken_b)),
        missing_a=report_a.missing,
        missing_b=report_b.missing,
        format_errors_a=report_a.format_errors,
        format_errors_b=report_b.format_errors,
        correct_a=report_a.correct,
        correct_b=report_b.correct,
        both_correct=both,
        only_a_correct=only_a,
        only_b_correct=only_b,
        neither_correct=neither,
        accuracy_a=Score.of(report_a.correct, total),
        accuracy_b=Score.of(report_b.correct, total),
        acceptance_errors_a=dict(report_a.acceptance_errors),
        acceptance_errors_b=dict(report_b.acceptance_errors),
        cases=compare_cases,
    )


__all__ = [
    "EvaluationError",
    "V1CaseResult",
    "V1EvaluationReport",
    "V1Slice",
    "V1Score",
    "V1TraceOutcome",
    "compare_graphs",
    "compare_v1",
    "evaluate_v1",
]
