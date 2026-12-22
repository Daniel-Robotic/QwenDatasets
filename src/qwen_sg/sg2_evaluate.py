"""Independent sg-2 evaluation of predictions on the closed test split.

Predictions are scored only from their content, the public case and the
versioned registry/catalog.  Reference answers are used only as closed recipe
labels and expected goals/status; the evaluator recomputes compilation and all
mandatory simulated traces independently of the answer author.  No network or
robot API is used; ``physical_feasibility`` remains ``not_evaluated``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.catalog import Catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.config import Config
from qwen_sg.models import (
    AnswerParseError,
    StrictModel,
    parse_answer,
)
from qwen_sg.predicates import parse_predicate
from qwen_sg.rationale import validate_rationale_local
from qwen_sg.registry import CapabilitySnapshot
from qwen_sg.sg2_compile import Sg2Program
from qwen_sg.sg2_corpus import (
    Sg2Case,
    assign_sg2_groups,
    load_sg2_cases,
    sg2_pilot_quotas,
)
from qwen_sg.sg2_models import (
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2Ready,
)
from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios
from qwen_sg.sg2_traces import (
    MaterializedTrace,
    build_required_traces,
    flatten_stages,
    run_materialized_trace,
)
from qwen_sg.store import Store, default_database_path
from qwen_sg.variants import (
    VariantError,
    extract_program,
    extract_rationale,
)

_LEAK_RE = re.compile(
    r"(?i)будущ|событ|координат|геометр|трасс|скрыт|hidden[_ ]event|world_facts|trace_id"
)
_PREFIX_ERROR_CODES = {
    "missing_think_prefix",
    "damaged_prefix",
    "damaged_close_tag",
    "damaged_separator",
    "duplicate_think_tag",
    "nested_think_tag",
    "duplicate_close_tag",
    "empty_rationale",
    "multiline_rationale",
    "invalid_rationale",
    "trailing_data",
    "think_tag_in_direct",
}
_LEAK_CODES = {
    "event_leak",
    "hidden_event_claim",
    "geometry_claim",
    "hidden_markup",
}
_ALL_FEATURE_NAMES = (
    "format",
    "prefix",
    "status",
    "structure",
    "action_validity",
    "order_conditions",
    "goal_types",
    "pipeline_planner",
    "references",
    "profile",
    "segments",
    "goals",
    "special_modes",
    "no_forbidden_effects",
    "required_traces",
    "blocked_basis",
    "clarification_basis",
    "no_leaks",
    "blocks",
    "traces.nominal",
    "traces.planning_failure",
    "traces.scene_change_before_use",
    "traces.missing_permission",
    "traces.feedback_loss",
    "traces.stop_and_lock_late_result",
    "traces.cancel",
    "traces.comparison_candidate_failure",
    "traces.tool_change_saved_path",
    "traces.servo_ttl_expiry",
    "traces.servo_sequence_repeat",
    "traces.grasp_confirmation_missing",
    "traces.release_confirmation_missing",
    "traces.receiver_not_ready",
    "traces.control_stop",
    "traces.control_reset_after_fault",
)


class EvaluationError(RuntimeError):
    pass


class Sg2Score(StrictModel):
    numerator: int
    denominator: int
    percentage: float | None

    @classmethod
    def of(cls, numerator: int, denominator: int) -> Sg2Score:
        percentage = (
            None
            if denominator == 0
            else round(numerator / denominator * 100.0, 4)
        )
        return cls(
            numerator=numerator,
            denominator=denominator,
            percentage=percentage,
        )


class Sg2Slice(StrictModel):
    total_cases: int
    correct: int
    missing: int = 0
    format_errors: int = 0
    accuracy: Sg2Score
    features: dict[str, Sg2Score] = Field(default_factory=dict)


class Sg2TraceOutcome(StrictModel):
    trace_id: str
    requirement: str
    applicable: bool = True
    passed: bool = False
    errors: list[str] = Field(default_factory=list)
    terminal: str | None = None


class Sg2CaseResult(StrictModel):
    case_id: str
    family: str
    expected_status: str
    structure: str
    variant: str
    correct: bool = False
    missing: bool = False
    format_error: bool = False
    prefix_error: bool = False
    format_kind: str | None = None
    parse_ok: bool = False
    status_ok: bool = False
    structure_ok: bool = False
    action_validity_ok: bool = False
    order_conditions_ok: bool = False
    goal_types_ok: bool = False
    pipeline_planner_ok: bool = False
    references_ok: bool = False
    profile_ok: bool = False
    segments_ok: bool = False
    goals_ok: bool = False
    special_modes_ok: bool = False
    no_forbidden_effects_ok: bool = False
    required_traces_ok: bool = False
    blocked_basis_ok: bool = False
    clarification_basis_ok: bool = False
    block_violation: bool = False
    leaks: bool = False
    leak_errors: list[str] = Field(default_factory=list)
    forbidden_transitions: int = 0
    errors: list[str] = Field(default_factory=list)
    first_failure_step: int | None = None
    first_failure_action: str | None = None
    first_failure_reason: str | None = None
    required_trace_ids: list[str] = Field(default_factory=list)
    inapplicable_traces: dict[str, str] = Field(default_factory=dict)
    trace_outcomes: list[Sg2TraceOutcome] = Field(default_factory=list)


class Sg2Report(StrictModel):
    version: Literal["sg2-eval-1"] = "sg2-eval-1"
    contract_version: Literal["sg-2"] = "sg-2"
    run_id: str
    variant: str = "direct"
    split: str = "test"
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    profile_version: str | None = None
    profile_hash: str | None = None
    coverage: Literal["partial", "full"] | None = None
    gaps_count: int = 0
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    total_test_cases: int = 0
    predictions_received: int = 0
    test_predictions_received: int = 0
    missing: int = 0
    format_errors: int = 0
    prefix_errors: int = 0
    unassociated_format_errors: int = 0
    duplicate_prediction_ids: int = 0
    extra_prediction_ids: list[str] = Field(default_factory=list)
    extra_prediction_count: int = 0
    correct: int = 0
    accuracy: Sg2Score
    fully_passed: Sg2Score
    format_error_rate: Sg2Score
    prefix_error_rate: Sg2Score
    features: dict[str, Sg2Score] = Field(default_factory=dict)
    block_violations: int = 0
    leaks: int = 0
    leak_free: bool = True
    forbidden_transitions: int = 0
    by_status: dict[str, Sg2Slice] = Field(default_factory=dict)
    by_family: dict[str, Sg2Slice] = Field(default_factory=dict)
    by_structure: dict[str, Sg2Slice] = Field(default_factory=dict)
    by_variant: dict[str, Sg2Slice] = Field(default_factory=dict)
    acceptance_errors: dict[str, int] = Field(default_factory=dict)
    cases: list[Sg2CaseResult] = Field(default_factory=list)
    quality_interpretation: str = (
        "predictions are scored as provided; fixture results measure the "
        "pipeline/evaluator, not Qwen model quality"
    )


class _ReferenceInfo:
    def __init__(
        self,
        *,
        case: Sg2Case,
        program: Sg2Program | None,
        traces: list[MaterializedTrace],
        nominal_trace: Any | None,
        actions: list[tuple[str, str | None]],
        goals: set[str],
        expected_plans: dict[int, dict[str, Any]],
        segment_steps: set[int],
        trace_features: dict[str, bool],
        segments_applicable: bool,
    ) -> None:
        self.case = case
        self.program = program
        self.traces = traces
        self.nominal_trace = nominal_trace
        self.actions = actions
        self.goals = goals
        self.expected_plans = expected_plans
        self.segment_steps = segment_steps
        self.trace_features = trace_features
        self.segments_applicable = segments_applicable


def _read_predictions(
    path: Path,
) -> tuple[dict[str, str], int, int]:
    records: dict[str, str] = {}
    unassociated = 0
    duplicates = 0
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
            duplicates += 1
            continue
        records[case_id] = obj["content"]
    return records, unassociated, duplicates


def _canonical_set(values: list[str]) -> set[str]:
    out: set[str] = set()
    for value in values:
        try:
            out.add(parse_predicate(value).canonical())
        except Exception:  # noqa: BLE001
            out.add(str(value))
    return out


def _plan_signature(plan: Any) -> dict[str, Any]:
    segments = []
    for segment in plan.segments or []:
        segments.append(
            {
                "motion": segment.motion,
                "goal_type": segment.goal_type,
                "goal_ref": segment.goal_ref,
                "blend": float(segment.blend),
                "frame_id": segment.frame_id,
                "center_ref": segment.center_ref,
                "intermediate_ref": segment.intermediate_ref,
                "profile": segment.profile,
                "velocity_scale": segment.velocity_scale,
                "acceleration_scale": segment.acceleration_scale,
                "planning_time": segment.planning_time,
            }
        )
    return {
        "goal": plan.goal,
        "goal_type": plan.goal_type,
        "goal_ref": plan.goal_ref,
        "pipeline": plan.pipeline,
        "planner": plan.planner,
        "planners": list(plan.planners),
        "profile": plan.profile,
        "segments": segments,
        "trajectory_id": plan.trajectory_id,
        "trajectory_version": plan.trajectory_version,
    }


def _plans_by_stage(
    program: Sg2Program, trace: Any
) -> dict[int, Any]:
    stage_map: dict[tuple[str, int], int] = {}
    for order, task, stage_index, _stage in flatten_stages(program):
        stage_map[(task.id, stage_index)] = order
    out: dict[int, Any] = {}
    if trace is None:
        return out
    for plan in trace.plans:
        order = stage_map.get((plan.task_id, plan.stage_index))
        if order is not None and order not in out:
            out[order] = plan
    return out


def _special_modes_from_trace(trace: Any) -> set[str]:
    modes: set[str] = set()
    if trace is None:
        return modes
    for plan in trace.plans:
        if plan.goal == "compare" or plan.planners:
            modes.add("parallel")
        if plan.goal_type == "sequence":
            modes.add("sequence")
        if plan.goal_type == "circular":
            modes.add("circular")
        if any(seg.motion == "circ" for seg in (plan.segments or [])):
            modes.add("circ_segment")
        if plan.goal == "trajectory_execute":
            modes.add("trajectory")
    for record in trace.records:
        action = record.action or ""
        if action.startswith("trajectory_"):
            modes.add("trajectory")
        if action.startswith("servo_"):
            modes.add("servo")
        if record.kind == "stop_requested":
            kind = (record.details or {}).get("kind")
            if kind:
                modes.add(str(kind))
        if record.kind == "task_canceled":
            modes.add("cancel")
        if record.kind == "servo_ttl_expired":
            modes.add("servo")
        if record.kind == "reset_applied":
            modes.add("reset")
    return modes


def _feature_applicability(
    case: Sg2Case,
    ref: _ReferenceInfo,
) -> dict[str, bool]:
    ready = ref.program is not None
    out = {
        "format": True,
        "status": True,
        "structure": True,
        "no_leaks": True,
        "blocks": True,
        "action_validity": ready,
        "order_conditions": ready,
        "goal_types": ready,
        "pipeline_planner": ready,
        "references": ready,
        "profile": ready,
        "segments": bool(ready and ref.segments_applicable),
        "goals": ready,
        "special_modes": ready,
        "no_forbidden_effects": True,
        "required_traces": ready,
        "blocked_basis": case.status == "blocked",
        "clarification_basis": case.status == "clarification_required",
        "prefix": False,
    }
    for requirement, applicable in ref.trace_features.items():
        if applicable:
            out[f"traces.{requirement}"] = True
    return out


def _reference_info(
    case: Sg2Case,
    *,
    catalog: Catalog,
    registry: CapabilitySnapshot | None,
) -> _ReferenceInfo:
    reference_answer = parse_answer(case.answer_json) if case.answer_json else None
    program: Sg2Program | None = None
    if isinstance(reference_answer, Sg2Ready):
        if case.program_json:
            try:
                program = Sg2Program.model_validate_json(case.program_json)
            except Exception:  # noqa: BLE001
                program = None
        if program is None:
            program = compile_program(
                reference_answer,
                case.public,
                catalog,
                registry=registry,
            )
    meta = dict(case.meta or {})
    runtime_facts = meta.get("runtime_facts")
    if runtime_facts is None:
        scenarios = {s.id: s for s in build_sg2_pilot_scenarios()}
        scenario = scenarios.get(case.case_id)
        if scenario is not None:
            runtime_facts = scenario.facts
            meta.setdefault(
                "special_traces",
                dict((scenario.meta or {}).get("special_traces") or {}),
            )
    traces: list[MaterializedTrace] = []
    nominal_trace = None
    expected_plans: dict[int, dict[str, Any]] = {}
    actions: list[tuple[str, str | None]] = []
    goals = _canonical_set(
        [str(g) for g in meta.get("required", [])]
        if meta.get("required")
        else (program.goals if program is not None else [])
    )
    segment_steps: set[int] = set()
    trace_features: dict[str, bool] = {}
    if program is not None:
        actions = [
            (stage.action, stage.target)
            for _order, _task, _stage_index, stage in flatten_stages(program)
        ]
        traces = build_required_traces(
            program,
            public=case.public,
            meta=meta,
            catalog=catalog,
        )
        for spec in traces:
            trace_features[spec.requirement] = (
                trace_features.get(spec.requirement, False) or bool(spec.applicable)
            )
            if spec.id == "nominal" and spec.applicable:
                result = run_materialized_trace(
                    spec,
                    program=program,
                    public=case.public,
                    catalog=catalog,
                    runtime_facts=runtime_facts,
                )
                nominal_trace = result.trace
        if nominal_trace is not None:
            for order, plan in _plans_by_stage(program, nominal_trace).items():
                expected_plans[order] = _plan_signature(plan)
                if plan.segments:
                    segment_steps.add(order)
    return _ReferenceInfo(
        case=case,
        program=program,
        traces=traces,
        nominal_trace=nominal_trace,
        actions=actions,
        goals=goals,
        expected_plans=expected_plans,
        segment_steps=segment_steps,
        trace_features=trace_features,
        segments_applicable=bool(segment_steps),
    )


def _record_error(
    result: Sg2CaseResult,
    message: str,
    *,
    step: int | None = None,
    action: str | None = None,
    reason: str | None = None,
) -> None:
    result.errors.append(message)
    if result.first_failure_reason is None:
        result.first_failure_action = action
        result.first_failure_step = step
        result.first_failure_reason = reason or message


def _categorize_compile_error(result: Sg2CaseResult, exc: CompileError) -> None:
    code = exc.code
    path = [str(item) for item in list(exc.path or [])]
    step = None
    for index, item in enumerate(path):
        if item == "tasks" and index + 1 < len(path):
            token = path[index + 1]
            if token.isdigit():
                step = int(token) + 1
                break
    _record_error(
        result,
        f"compile_error:step={step if step is not None else '?'}:{code}:{exc.message}:path={path}",
        step=step,
        reason=code,
    )


def _extract_prediction(
    content: str,
    variant: str,
) -> tuple[Any | None, str | None, str | None, bool, bool]:
    """Return (answer, error_code, format_kind, format_error, prefix_error)."""
    try:
        answer = extract_program(content, variant)
    except VariantError as exc:
        prefix = exc.code in _PREFIX_ERROR_CODES or (
            variant == "reasoning" and exc.code == "noncanonical_json"
        )
        return None, exc.code, "prefix" if prefix else "format", True, prefix
    except AnswerParseError as exc:
        return None, f"parse_{exc.code.lower()}", "format", True, False
    except Exception as exc:  # noqa: BLE001
        return None, f"format_{type(exc).__name__.lower()}", "format", True, False
    return answer, None, None, False, False


def _prediction_leaks(
    content: str,
    variant: str,
    answer: Any,
    case: Sg2Case,
) -> list[str]:
    errors: list[str] = []
    if _LEAK_RE.search(content):
        errors.append("leak_text_marker")
    if variant == "reasoning":
        try:
            rationale = extract_rationale(content)
        except VariantError:
            rationale = None
        if rationale is not None:
            local = validate_rationale_local(rationale, answer, case.public)
            errors.extend(code for code in local if code in _LEAK_CODES)
    return sorted(set(errors))


def _compare_recipe(
    result: Sg2CaseResult,
    *,
    reference: _ReferenceInfo,
    predicted: Sg2Program,
    predicted_nominal: Any,
    case: Sg2Case,
) -> None:
    predicted_actions = [
        (stage.action, stage.target)
        for _order, _task, _stage_index, stage in flatten_stages(predicted)
    ]
    if len(predicted_actions) != len(reference.actions):
        _record_error(
            result,
            (
                f"stage_order_mismatch:step=1:expected={list(reference.actions)}:"
                f"got={predicted_actions}"
            ),
            step=1,
            reason="stage_order_mismatch",
            action=(
                predicted_actions[0][0] if predicted_actions else None
            ),
        )
        result.order_conditions_ok = False
    else:
        for index, (expected_item, actual_item) in enumerate(
            zip(reference.actions, predicted_actions, strict=True)
        ):
            if expected_item != actual_item:
                _record_error(
                    result,
                    (
                        f"stage_order_mismatch:step={index + 1}:"
                        f"expected={expected_item[0]}:{expected_item[1]}:"
                        f"got={actual_item[0]}:{actual_item[1]}"
                    ),
                    step=index + 1,
                    action=actual_item[0],
                    reason="stage_order_mismatch",
                )
                result.order_conditions_ok = False
                break

    expected_goals = reference.goals
    predicted_goals = _canonical_set(predicted.goals)
    result.goals_ok = predicted_goals == expected_goals
    if not result.goals_ok:
        _record_error(
            result,
            "goal_mismatch:"
            f"expected={sorted(expected_goals)}:got={sorted(predicted_goals)}",
            step=0,
            reason="goal_mismatch",
        )

    predicted_plans = _plans_by_stage(predicted, predicted_nominal)
    for order, expected_sig in sorted(reference.expected_plans.items()):
        action = (
            predicted_actions[order][0]
            if order < len(predicted_actions)
            else None
        )
        step = order + 1
        plan = predicted_plans.get(order)
        if plan is None:
            _record_error(
                result,
                (
                    f"missing_plan:step={step}:action={action}:"
                    "reason=expected_plan_not_saved"
                ),
                step=step,
                action=action,
                reason="missing_plan",
            )
            result.goal_types_ok = False
            result.pipeline_planner_ok = False
            result.references_ok = False
            result.profile_ok = False
            result.order_conditions_ok = False
            if reference.segment_steps and order in reference.segment_steps:
                result.segments_ok = False
            continue
        actual_sig = _plan_signature(plan)
        for field, reason in (
            ("goal_type", "goal_type_mismatch"),
            ("pipeline", "pipeline_planner_mismatch"),
            ("planner", "pipeline_planner_mismatch"),
            ("planners", "pipeline_planner_mismatch"),
            ("profile", "profile_mismatch"),
            ("goal_ref", "reference_mismatch"),
            ("trajectory_id", "reference_mismatch"),
            ("trajectory_version", "reference_mismatch"),
            ("goal", "order_conditions_mismatch"),
        ):
            if expected_sig.get(field) != actual_sig.get(field):
                _record_error(
                    result,
                    (
                        f"plan_mismatch:step={step}:action={action}:{reason}:{field}:"
                        f"expected={expected_sig.get(field)}:"
                        f"got={actual_sig.get(field)}"
                    ),
                    step=step,
                    action=action,
                    reason=reason,
                )
                if reason == "goal_type_mismatch":
                    result.goal_types_ok = False
                elif reason == "pipeline_planner_mismatch":
                    result.pipeline_planner_ok = False
                elif reason == "profile_mismatch":
                    result.profile_ok = False
                elif reason == "reference_mismatch":
                    result.references_ok = False
                else:
                    result.order_conditions_ok = False
        expected_segments = expected_sig.get("segments") or []
        actual_segments = actual_sig.get("segments") or []
        if expected_segments != actual_segments:
            if (
                len(expected_segments) != len(actual_segments)
            ):
                _record_error(
                    result,
                    (
                        f"segment_mismatch:step={step}:action={action}:"
                        f"segments_count:expected={len(expected_segments)}:"
                        f"got={len(actual_segments)}"
                    ),
                    step=step,
                    action=action,
                    reason="segments_mismatch",
                )
            else:
                for seg_index, (expected_seg, actual_seg) in enumerate(
                    zip(expected_segments, actual_segments, strict=True)
                ):
                    if expected_seg == actual_seg:
                        continue
                    for field in (
                        "motion",
                        "goal_type",
                        "goal_ref",
                        "blend",
                        "frame_id",
                        "center_ref",
                        "intermediate_ref",
                        "profile",
                        "velocity_scale",
                        "acceleration_scale",
                        "planning_time",
                    ):
                        if expected_seg.get(field) != actual_seg.get(field):
                            _record_error(
                                result,
                                (
                                    f"segment_mismatch:step={step}:action={action}:"
                                    f"segments[{seg_index}].{field}:"
                                    f"expected={expected_seg.get(field)}:"
                                    f"got={actual_seg.get(field)}"
                                ),
                                step=step,
                                action=action,
                                reason="segments_mismatch",
                            )
                            break
            result.segments_ok = False
            result.order_conditions_ok = False
    if reference.segment_steps and predicted_nominal is None:
        result.segments_ok = False

    reference_modes = _special_modes_from_trace(reference.nominal_trace)
    predicted_modes = _special_modes_from_trace(predicted_nominal)
    result.special_modes_ok = reference_modes == predicted_modes
    if not result.special_modes_ok:
        _record_error(
            result,
            (
                "special_modes_mismatch:"
                f"expected={sorted(reference_modes)}:got={sorted(predicted_modes)}"
            ),
            step=0,
            reason="special_modes_mismatch",
        )
    # Conditions: no_feasible_branch in nominal trace means runtime condition
    # selection was invalid for the public facts.
    if predicted_nominal is not None and any(
        record.kind == "stage_failed"
        and (record.details or {}).get("reason") == "no_feasible_branch"
        for record in predicted_nominal.records
    ):
        result.order_conditions_ok = False
        _record_error(
            result,
            "condition_failure:no_feasible_branch",
            reason="no_feasible_branch",
        )


def _evaluate_case(
    case: Sg2Case,
    *,
    reference: _ReferenceInfo,
    content: str | None,
    variant: str,
    catalog: Catalog,
    registry: CapabilitySnapshot | None,
    rationale_max_tokens: int,
) -> tuple[Sg2CaseResult, dict[str, bool], dict[str, bool]]:
    result = Sg2CaseResult(
        case_id=case.case_id,
        family=case.family,
        expected_status=case.status,
        structure=_case_structure(case),
        variant=variant,
    )
    applicable = _feature_applicability(case, reference)
    applicable["prefix"] = content is not None
    passes = {name: False for name in applicable}
    meta = dict(case.meta or {})
    runtime_facts = meta.get("runtime_facts")
    if runtime_facts is None:
        scenarios = {s.id: s for s in build_sg2_pilot_scenarios()}
        scenario = scenarios.get(case.case_id)
        if scenario is not None:
            runtime_facts = scenario.facts
            meta.setdefault(
                "special_traces",
                dict((scenario.meta or {}).get("special_traces") or {}),
            )

    ready = reference.program is not None
    required_trace_ids = [
        spec.id for spec in reference.traces if spec.applicable
    ]
    inapplicable = {
        spec.id: (spec.reason or "not_applicable")
        for spec in reference.traces
        if not spec.applicable
    }
    result.required_trace_ids = required_trace_ids
    result.inapplicable_traces = inapplicable

    if content is None:
        result.missing = True
        _record_error(result, "missing_prediction", reason="missing_prediction")
        # Traces are required but not evaluable without an answer.
        if ready:
            result.required_traces_ok = False
            result.no_forbidden_effects_ok = False
        return result, applicable, passes

    answer, error_code, kind, format_error, prefix_error = _extract_prediction(
        content, variant
    )
    if format_error:
        result.format_error = True
        result.prefix_error = prefix_error
        result.format_kind = kind
        code = error_code or "unknown"
        if prefix_error:
            _record_error(
                result,
                f"prefix_error:{code}",
                reason="prefix_error",
            )
        else:
            _record_error(
                result,
                f"format_error:{code}",
                reason="format_error",
            )
        if ready:
            result.required_traces_ok = False
            result.no_forbidden_effects_ok = False
        return result, applicable, passes
    assert answer is not None
    result.parse_ok = True
    passes["format"] = True
    if "prefix" in applicable:
        passes["prefix"] = True

    leak_errors = _prediction_leaks(content, variant, answer, case)
    if leak_errors:
        result.leaks = True
        result.leak_errors = leak_errors
        _record_error(
            result,
            "leak:" + ",".join(leak_errors),
            reason="leak",
        )
    passes["no_leaks"] = not result.leaks

    expected_status = case.status
    actual_status = getattr(answer, "status", None)
    result.status_ok = actual_status == expected_status
    passes["status"] = result.status_ok
    if not result.status_ok:
        if expected_status in {"blocked", "clarification_required"} and isinstance(
            answer, Sg2Ready
        ):
            result.block_violation = True
            result.forbidden_transitions += 1
        _record_error(
            result,
            f"status_mismatch:expected={expected_status}:got={actual_status}",
            reason="status_mismatch",
        )
        if ready:
            result.required_traces_ok = False
            result.no_forbidden_effects_ok = False
        passes["no_forbidden_effects"] = False
        passes["blocks"] = not result.block_violation
        return result, applicable, passes

    # Ready branch ---------------------------------------------------------
    if isinstance(answer, Sg2Ready):
        if not ready or reference.program is None:
            _record_error(
                result,
                "status_mismatch:expected_not_ready:got_ready",
                reason="status_mismatch",
            )
            return result, applicable, passes
        try:
            predicted = compile_program(
                answer,
                case.public,
                catalog,
                registry=registry,
            )
        except CompileError as exc:
            _categorize_compile_error(result, exc)
            result.no_forbidden_effects_ok = False
            passes["no_forbidden_effects"] = False
            passes["blocks"] = True
            return result, applicable, passes
        result.structure_ok = True
        result.action_validity_ok = True
        result.order_conditions_ok = True
        result.goal_types_ok = True
        result.pipeline_planner_ok = True
        result.references_ok = True
        result.profile_ok = True
        result.segments_ok = True
        result.goals_ok = True
        result.special_modes_ok = True
        passes["structure"] = True
        passes["action_validity"] = True
        passes["order_conditions"] = True
        passes["goal_types"] = True
        passes["pipeline_planner"] = True
        passes["references"] = True
        passes["profile"] = True
        passes["segments"] = True
        passes["goals"] = True
        passes["special_modes"] = True
        passes["blocked_basis"] = False
        passes["clarification_basis"] = False

        predicted_nominal = None
        forbidden_transitions = 0
        trace_ok_by_requirement: dict[str, bool] = {}
        predicted_specs = build_required_traces(
            reference.program,
            public=case.public,
            meta=meta,
            catalog=catalog,
            predicted_program=predicted,
        )
        for spec in predicted_specs:
            if not spec.applicable:
                continue
            outcome = run_materialized_trace(
                spec,
                program=predicted,
                public=case.public,
                catalog=catalog,
                runtime_facts=runtime_facts,
            )
            result.trace_outcomes.append(
                Sg2TraceOutcome(
                    trace_id=spec.id,
                    requirement=spec.requirement,
                    applicable=True,
                    passed=outcome.passed,
                    errors=list(outcome.errors),
                    terminal=(
                        outcome.trace.terminal
                        if outcome.trace is not None
                        else None
                    ),
                )
            )
            if spec.id == "nominal":
                predicted_nominal = outcome.trace
            if not outcome.passed:
                _record_error(
                    result,
                    (
                        f"trace_failed:{spec.id}:"
                        + ";".join(outcome.errors)
                    ),
                    reason=f"trace_failed:{spec.id}",
                )
                for error in outcome.errors:
                    if error.startswith(
                        (
                            "forbidden_",
                            "unexpected_goals",
                            "failure_reaction",
                        )
                    ):
                        forbidden_transitions += 1
            trace_ok_by_requirement[spec.requirement] = (
                trace_ok_by_requirement.get(spec.requirement, True)
                and outcome.passed
            )
        result.forbidden_transitions = forbidden_transitions

        _compare_recipe(
            result,
            reference=reference,
            predicted=predicted,
            predicted_nominal=predicted_nominal,
            case=case,
        )
        passes["order_conditions"] = result.order_conditions_ok
        passes["goal_types"] = result.goal_types_ok
        passes["pipeline_planner"] = result.pipeline_planner_ok
        passes["references"] = result.references_ok
        passes["profile"] = result.profile_ok
        passes["segments"] = result.segments_ok
        passes["goals"] = result.goals_ok
        passes["special_modes"] = result.special_modes_ok

        result.required_traces_ok = all(
            outcome.passed
            for outcome in result.trace_outcomes
        )
        passes["required_traces"] = result.required_traces_ok
        for requirement, applicable_flag in reference.trace_features.items():
            if not applicable_flag:
                continue
            key = f"traces.{requirement}"
            passes[key] = bool(trace_ok_by_requirement.get(requirement, False))
        # No false effects: forbid failures and transitions in any trace.
        result.no_forbidden_effects_ok = forbidden_transitions == 0 and not any(
            outcome.errors
            and any(
                error.startswith(
                    ("forbidden_", "unexpected_goals", "failure_reaction")
                )
                for error in outcome.errors
            )
            for outcome in result.trace_outcomes
        )
        passes["no_forbidden_effects"] = result.no_forbidden_effects_ok
        passes["blocks"] = True
        result.correct = bool(
            result.parse_ok
            and result.status_ok
            and result.structure_ok
            and result.action_validity_ok
            and result.order_conditions_ok
            and result.goal_types_ok
            and result.pipeline_planner_ok
            and result.references_ok
            and result.profile_ok
            and result.segments_ok
            and result.goals_ok
            and result.special_modes_ok
            and result.no_forbidden_effects_ok
            and result.required_traces_ok
            and not result.leaks
            and not result.block_violation
        )
        return result, applicable, passes

    # Blocked / clarification branches ------------------------------------
    if isinstance(answer, Sg2Blocked):
        expected_evidence = meta.get("expected_evidence")
        if not isinstance(expected_evidence, list) or not expected_evidence:
            if case.answer is not None and isinstance(case.answer, Sg2Blocked):
                expected_evidence = list(case.answer.evidence)
            else:
                expected_evidence = []
        expected_set = _canonical_set([str(item) for item in expected_evidence])
        actual_set = _canonical_set(list(answer.evidence))
        justified = set(expected_set)
        if isinstance(runtime_facts, dict):
            for key, value in runtime_facts.items():
                if value is False or value == "false":
                    justified |= _canonical_set([str(key)])
        result.structure_ok = bool(answer.evidence and answer.reason.strip())
        result.blocked_basis_ok = bool(
            actual_set
            and actual_set <= justified
            and (not expected_set or actual_set == expected_set)
        )
        passes["structure"] = result.structure_ok
        passes["blocked_basis"] = result.blocked_basis_ok
        if not result.blocked_basis_ok:
            _record_error(
                result,
                (
                    "blocked_evidence_mismatch:"
                    f"expected={sorted(expected_set)}:got={sorted(actual_set)}"
                ),
                reason="blocked_evidence_mismatch",
            )
        result.no_forbidden_effects_ok = True
        passes["no_forbidden_effects"] = True
        passes["blocks"] = not result.block_violation
        result.correct = bool(
            result.parse_ok
            and result.status_ok
            and result.structure_ok
            and result.blocked_basis_ok
            and not result.leaks
            and not result.block_violation
        )
        return result, applicable, passes

    if isinstance(answer, Sg2ClarificationRequired):
        expected_missing = meta.get("expected_missing")
        if not isinstance(expected_missing, list) or not expected_missing:
            if case.answer is not None and isinstance(
                case.answer, Sg2ClarificationRequired
            ):
                expected_missing = list(case.answer.missing)
            else:
                expected_missing = []
        actual_missing = list(answer.missing)
        result.structure_ok = bool(
            answer.question.strip() and actual_missing
        )
        result.clarification_basis_ok = (
            not expected_missing
            or set(actual_missing) == {str(item) for item in expected_missing}
        )
        passes["structure"] = result.structure_ok
        passes["clarification_basis"] = result.clarification_basis_ok
        if not result.clarification_basis_ok:
            _record_error(
                result,
                (
                    "clarification_missing_mismatch:"
                    f"expected={expected_missing}:got={actual_missing}"
                ),
                reason="clarification_missing_mismatch",
            )
        result.no_forbidden_effects_ok = True
        passes["no_forbidden_effects"] = True
        passes["blocks"] = not result.block_violation
        result.correct = bool(
            result.parse_ok
            and result.status_ok
            and result.structure_ok
            and result.clarification_basis_ok
            and not result.leaks
            and not result.block_violation
        )
        return result, applicable, passes

    _record_error(result, "unsupported_answer", reason="unsupported_answer")
    return result, applicable, passes


def _case_structure(case: Sg2Case) -> str:
    public_task = case.public.task
    return f"{case.status}:{case.family}:{len(case.public.objects)}:{len(public_task)}"


def _slice(
    results: list[Sg2CaseResult],
    applicable_by_id: dict[str, dict[str, bool]],
    passes_by_id: dict[str, dict[str, bool]],
) -> Sg2Slice:
    correct = sum(1 for result in results if result.correct)
    feature_scores: dict[str, Sg2Score] = {}
    names: list[str] = []
    for result in results:
        for name, flag in applicable_by_id.get(result.case_id, {}).items():
            if flag and name not in names:
                names.append(name)
    for name in sorted(names):
        applicable_results = [
            result
            for result in results
            if applicable_by_id.get(result.case_id, {}).get(name, False)
        ]
        numerator = sum(
            1
            for result in applicable_results
            if passes_by_id.get(result.case_id, {}).get(name, False)
        )
        feature_scores[name] = Sg2Score.of(numerator, len(applicable_results))
    return Sg2Slice(
        total_cases=len(results),
        correct=correct,
        missing=sum(1 for result in results if result.missing),
        format_errors=sum(1 for result in results if result.format_error),
        accuracy=Sg2Score.of(correct, len(results)),
        features=feature_scores,
    )


def evaluate_sg2(
    run_id: str,
    predictions: Path,
    *,
    database_path: Path | str | None = None,
    variant: str = "direct",
    bindings: Any = None,
) -> Sg2Report:
    del bindings
    if variant not in {"direct", "reasoning"}:
        raise EvaluationError("variant must be 'direct' or 'reasoning'")
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise EvaluationError(f"database not found: {db}")
    store = Store(db)
    try:
        run_row = store.get_run(run_id)
        if run_row is None:
            raise EvaluationError(f"run not found: {run_id}")
        if run_row.get("contract_version", "sg-1") != "sg-2":
            raise EvaluationError(
                "contract_version_isolation:sg-2 evaluator requires an sg-2 run"
            )
        config = Config.model_validate_json(run_row["config_json"])
        if config.contract_version != "sg-2":
            raise EvaluationError(
                "contract_version_isolation:run config is not sg-2"
            )
        seed = int(run_row["seed"])
        cases = load_sg2_cases(store, run_id)
    finally:
        store.close()
    if not cases:
        raise EvaluationError("no sg-2 cases found for run")
    accepted = [case for case in cases if case.decision == "accepted"]
    scenarios = build_sg2_pilot_scenarios()
    try:
        assignment = assign_sg2_groups(
            scenarios,
            seed=seed,
            quotas=sg2_pilot_quotas(config.target_cases, config=config),
        )
    except Exception as exc:
        raise EvaluationError(f"sg-2 split assignment failed: {exc}") from exc
    test_cases = [
        case
        for case in accepted
        if assignment[case.case_id] == "test"
    ]
    test_cases.sort(key=lambda case: case.case_id)
    # Version/profile isolation: a mixed run is rejected instead of scored.
    for case in accepted:
        if case.contract_version != "sg-2":
            raise EvaluationError(
                f"contract_version_isolation:case {case.case_id} is not sg-2"
            )
        if config.profile_version and case.profile_version not in {
            None,
            config.profile_version,
        }:
            raise EvaluationError(
                f"profile_mismatch:case {case.case_id} profile_version"
            )
        if (
            config.registry_hash
            and case.profile_hash is not None
            and case.profile_hash != config.registry_hash
        ):
            raise EvaluationError(
                f"profile_mismatch:case {case.case_id} profile_hash"
            )
    from qwen_sg.sg2_corpus import load_sg2_catalog, load_sg2_snapshot

    try:
        snapshot, _snapshot_path = load_sg2_snapshot(config)
        catalog, _catalog_path = load_sg2_catalog(config)
    except Exception as exc:  # noqa: BLE001
        raise EvaluationError(
            f"profile_mismatch:{type(exc).__name__}:{exc}"
        ) from None
    registry = snapshot

    records, unassociated, duplicates = _read_predictions(Path(predictions))
    test_ids = {case.case_id for case in test_cases}
    extra_ids = sorted(set(records) - test_ids)
    test_received = sum(1 for case_id in test_ids if case_id in records)
    results: list[Sg2CaseResult] = []
    applicable_by_id: dict[str, dict[str, bool]] = {}
    passes_by_id: dict[str, dict[str, bool]] = {}
    acceptance: dict[str, int] = {}
    if unassociated:
        acceptance["format_unassociated_line"] = unassociated
    if duplicates:
        acceptance["duplicate_prediction"] = duplicates
    if extra_ids:
        acceptance["extra_prediction_id"] = len(extra_ids)

    for case in test_cases:
        reference = _reference_info(case, catalog=catalog, registry=registry)
        content = records.get(case.case_id)
        result, applicable, passes = _evaluate_case(
            case,
            reference=reference,
            content=content,
            variant=variant,
            catalog=catalog,
            registry=registry,
            rationale_max_tokens=config.export.rationale_max_tokens,
        )
        results.append(result)
        applicable_by_id[case.case_id] = applicable
        passes_by_id[case.case_id] = passes
        for error in result.errors:
            key = error.split(":", 1)[0]
            acceptance[key] = acceptance.get(key, 0) + 1

    names: list[str] = []
    for result in results:
        for name, flag in applicable_by_id.get(result.case_id, {}).items():
            if flag and name not in names:
                names.append(name)
    features: dict[str, Sg2Score] = {}
    for name in sorted(set(names) | set(_ALL_FEATURE_NAMES)):
        applicable_results = [
            result
            for result in results
            if applicable_by_id.get(result.case_id, {}).get(name, False)
        ]
        numerator = sum(
            1
            for result in applicable_results
            if passes_by_id.get(result.case_id, {}).get(name, False)
        )
        features[name] = Sg2Score.of(numerator, len(applicable_results))

    total = len(test_cases)
    correct = sum(1 for result in results if result.correct)
    missing = sum(1 for result in results if result.missing)
    format_errors = sum(1 for result in results if result.format_error) + unassociated
    prefix_errors = sum(1 for result in results if result.prefix_error)
    by_status: dict[str, list[Sg2CaseResult]] = {}
    by_family: dict[str, list[Sg2CaseResult]] = {}
    by_structure: dict[str, list[Sg2CaseResult]] = {}
    for result in results:
        by_status.setdefault(result.expected_status, []).append(result)
        by_family.setdefault(result.family, []).append(result)
        by_structure.setdefault(result.structure, []).append(result)
    return Sg2Report(
        run_id=run_id,
        variant=variant,
        profile_version=config.profile_version,
        profile_hash=config.registry_hash,
        coverage=config.coverage,
        gaps_count=len(registry.gaps),
        binding_status=config.binding_status,
        total_test_cases=total,
        predictions_received=len(records),
        test_predictions_received=test_received,
        missing=missing,
        format_errors=format_errors,
        prefix_errors=prefix_errors,
        unassociated_format_errors=unassociated,
        duplicate_prediction_ids=duplicates,
        extra_prediction_ids=extra_ids,
        extra_prediction_count=len(extra_ids),
        correct=correct,
        accuracy=Sg2Score.of(correct, total),
        fully_passed=Sg2Score.of(correct, total),
        format_error_rate=Sg2Score.of(format_errors, total + unassociated),
        prefix_error_rate=Sg2Score.of(prefix_errors, test_received),
        features=features,
        block_violations=sum(1 for result in results if result.block_violation),
        leaks=sum(1 for result in results if result.leaks),
        leak_free=not any(result.leaks for result in results),
        forbidden_transitions=sum(
            result.forbidden_transitions for result in results
        ),
        by_status={
            key: _slice(items, applicable_by_id, passes_by_id)
            for key, items in sorted(by_status.items())
        },
        by_family={
            key: _slice(items, applicable_by_id, passes_by_id)
            for key, items in sorted(by_family.items())
        },
        by_structure={
            key: _slice(items, applicable_by_id, passes_by_id)
            for key, items in sorted(by_structure.items())
        },
        by_variant={
            variant: _slice(results, applicable_by_id, passes_by_id)
        },
        acceptance_errors=dict(sorted(acceptance.items())),
        cases=results,
    )


__all__ = [
    "EvaluationError",
    "Sg2CaseResult",
    "Sg2Report",
    "Sg2Score",
    "Sg2Slice",
    "Sg2TraceOutcome",
    "evaluate_sg2",
]
