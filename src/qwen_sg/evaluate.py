"""Independent oracle evaluation of model predictions on the closed test split."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.assembly import (
    audit_assembly_program,
)
from qwen_sg.catalog import Catalog, load_default_catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.config import Config
from qwen_sg.engine import simulate
from qwen_sg.export import _assembly_catalog
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import (
    AnswerParseError,
    Blocked,
    Case,
    ClarificationRequired,
    Ready,
    StrictModel,
    parse_answer,
)
from qwen_sg.oracle import Expected, Verdict, check
from qwen_sg.split import (
    assign_groups,
    load_cases,
    metrics_for_case,
    structure_signature,
)
from qwen_sg.store import Store, default_database_path
from qwen_sg.variants import VariantError, extract_program
from qwen_sg.world import Event, World

_METRIC_KEYS: tuple[str, ...] = (
    "format",
    "status",
    "structure",
    "action_validity",
    "references",
    "order",
    "goals",
    "planner_switch",
    "branch_switch",
    "recovery",
    "replan",
    "continuation",
)


class EvaluationError(RuntimeError):
    pass


class Score(StrictModel):
    numerator: int
    denominator: int
    percentage: float | None

    @classmethod
    def of(cls, numerator: int, denominator: int) -> Score:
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


class CaseResult(StrictModel):
    case_id: str
    family: str
    expected_status: str
    correct: bool = False
    missing: bool = False
    format_error: bool = False
    parse_ok: bool = False
    status_ok: bool = False
    structure_ok: bool = False
    action_validity_ok: bool = False
    references_ok: bool = False
    order_ok: bool = False
    goals_ok: bool = False
    planner_switch_ok: bool = False
    branch_switch_ok: bool = False
    recovery_ok: bool = False
    replan_ok: bool = False
    continuation_ok: bool = False
    structure: str
    errors: list[str] = Field(default_factory=list)
    extra_calls: int = 0
    wait_ticks: int = 0
    duration_ticks: int = 0


class SliceReport(StrictModel):
    total_cases: int
    correct: int
    missing: int
    format_errors: int
    accuracy: Score
    metrics: dict[str, Score] = Field(default_factory=dict)


class Report(StrictModel):
    version: Literal["eval-1"] = "eval-1"
    run_id: str
    variant: str | None = None
    split: str = "test"
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    total_test_cases: int = 0
    predictions_received: int = 0
    missing: int = 0
    format_errors: int = 0
    unassociated_format_errors: int = 0
    correct: int = 0
    accuracy: Score
    metrics: dict[str, Score] = Field(default_factory=dict)
    by_split: dict[str, SliceReport] = Field(default_factory=dict)
    by_family: dict[str, SliceReport] = Field(default_factory=dict)
    by_class: dict[str, SliceReport] = Field(default_factory=dict)
    by_structure: dict[str, SliceReport] = Field(default_factory=dict)
    acceptance_errors: dict[str, int] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)
    extra_calls: int = 0
    wait_ticks: int = 0
    duration_ticks: int = 0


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


def _catalog_for_case(
    case: Case, assembly: Any, config_assembly: Any = None
) -> Catalog:
    name = case.public.catalog
    if name == "handover_v1":
        return load_default_catalog("handover_v1")
    cat = config_assembly or assembly
    return cat.sg1_catalog()


def _canonical_set(values: list[str]) -> set[str]:
    out: set[str] = set()
    for value in values:
        try:
            from qwen_sg.predicates import parse_predicate

            out.add(parse_predicate(value).canonical())
        except Exception:  # noqa: BLE001
            out.add(value)
    return out


def _case_traces(case: Case):
    specs = []
    raw_traces = case.meta.get("traces")
    if not isinstance(raw_traces, list):
        return specs
    for raw in raw_traces:
        if not isinstance(raw, dict):
            continue
        try:
            events = [Event.model_validate(e) for e in raw.get("events") or []]
            expected = Expected.model_validate(raw.get("expected") or {})
        except Exception:  # noqa: BLE001, S112
            continue
        specs.append((str(raw.get("id") or "trace"), events, expected))
    return specs


def _result_for(
    case: Case,
    *,
    content: str | None,
    missing: bool,
    assembly_catalog: Any,
    catalog: Catalog,
    acceptance: Counter[str],
) -> CaseResult:
    structure = structure_signature(case)
    result = CaseResult(
        case_id=case.case_id,
        family=case.family,
        expected_status=case.status,
        structure=structure,
        missing=missing,
    )
    reference_answer = case.answer

    if missing:
        result.errors.append("missing_prediction")
        acceptance["missing_prediction"] += 1
        return result
    assert content is not None
    try:
        predicted = parse_answer(content)
    except AnswerParseError as exc:
        result.format_error = True
        code = f"format_{exc.code.lower()}"
        result.errors.append(f"{code}:{exc.message}")
        acceptance[code] += 1
        return result
    except Exception as exc:  # noqa: BLE001
        result.format_error = True
        result.errors.append(f"format_error:{type(exc).__name__}")
        acceptance["format_error"] += 1
        return result
    result.parse_ok = True
    result.status_ok = predicted.status == case.status
    if not result.status_ok:
        result.errors.append(
            f"status_mismatch:expected_{case.status}:got_{predicted.status}"
        )
        acceptance["status_mismatch"] += 1
        return result

    if isinstance(predicted, Ready):
        try:
            program = compile_program(predicted, case.public, catalog)
            result.structure_ok = True
            result.references_ok = True
        except CompileError as exc:
            result.errors.append(f"compile_error:{exc.code}:{exc.path}")
            acceptance[f"compile_{exc.code.lower()}"] += 1
            return result

        audit_ok = True
        if case.public.catalog != "handover_v1":
            secondary = (
                [case.secondary_family] if case.secondary_family else []
            )
            audit = audit_assembly_program(
                predicted,
                case.public,
                program,
                assembly_catalog,
                case.family,
                secondary=secondary,
                patterns=list(case.patterns),
            )
            audit_ok = audit.passed
            if not audit.passed:
                result.errors.append(
                    "audit_failed:" + ",".join(audit.errors)
                )
                acceptance["audit_failed"] += 1
        result.action_validity_ok = audit_ok

        required_goals = case.meta.get("required")
        if isinstance(required_goals, list) and required_goals:
            expected_goals = _canonical_set([str(g) for g in required_goals])
        elif reference_answer is not None and isinstance(reference_answer, Ready):
            expected_goals = _canonical_set(reference_answer.goals)
        else:
            expected_goals = _canonical_set(predicted.goals)
        predicted_goals = _canonical_set(predicted.goals)
        result.goals_ok = predicted_goals == expected_goals
        if not result.goals_ok:
            result.errors.append("goal_mismatch")
            acceptance["goal_mismatch"] += 1

        specs = _case_traces(case)
        all_traces_ok = True
        all_orders_ok = True
        all_planners_ok = True
        if not specs:
            result.errors.append("oracle_traces_missing")
            all_traces_ok = False
            all_orders_ok = False
        world_facts = case.meta.get("world_facts")
        for trace_id, events, expected in specs:
            world = World.handover_v1(case.public)
            if isinstance(world_facts, dict) and world_facts:
                world = world.with_facts(world_facts)
            trace = simulate(program, world, list(events))
            verdict: Verdict = check(trace, expected)
            result.duration_ticks += trace.ticks
            result.wait_ticks += sum(
                1
                for record in trace.records
                if record.decision in {"idle_wait", "wait_confirmation"}
            )
            counts: Counter[tuple[str, str | None]] = Counter()
            for command in trace.commands:
                if command.action in {
                    "close_gripper",
                    "confirm_handover",
                    "open_gripper",
                    "place_on_seat",
                    "confirm_placement",
                    "dispense_path",
                    "scan_label",
                    "mark_point",
                }:
                    counts[(command.action, command.target)] += 1
            result.extra_calls += sum(max(0, count - 1) for count in counts.values())
            if not verdict.passed:
                all_traces_ok = False
                result.errors.append(
                    f"trace_failed:{trace_id}:{';'.join(verdict.errors)}"
                )
            if trace.order != expected.order:
                all_orders_ok = False
            if expected.first_planner is not None and trace.first_planner != expected.first_planner:
                all_planners_ok = False
        result.order_ok = all_orders_ok
        if not all_traces_ok:
            acceptance["trace_failed"] += 1
        result.planner_switch_ok = all_traces_ok and all_planners_ok
        result.branch_switch_ok = all_traces_ok
        result.recovery_ok = all_traces_ok
        result.replan_ok = all_traces_ok
        result.continuation_ok = all_traces_ok
        result.correct = bool(
            result.status_ok
            and result.structure_ok
            and result.action_validity_ok
            and result.goals_ok
            and all_traces_ok
        )
        return result

    if isinstance(predicted, Blocked):
        expected_evidence: set[str] = set()
        if isinstance(reference_answer, Blocked):
            expected_evidence = _canonical_set(reference_answer.evidence)
        world_facts = case.meta.get("world_facts")
        justified: set[str] = set()
        if isinstance(world_facts, dict):
            for key, value in world_facts.items():
                if value is False:
                    justified.update(_canonical_set([str(key)]))
        justified |= expected_evidence
        predicted_evidence = _canonical_set(predicted.evidence)
        evidence_ok = bool(predicted_evidence) and predicted_evidence <= justified
        if not evidence_ok:
            result.errors.append("evidence_not_justified")
            acceptance["evidence_not_justified"] += 1
        result.correct = bool(result.status_ok and evidence_ok)
        return result

    if isinstance(predicted, ClarificationRequired):
        expected_missing: set[str] = set()
        if isinstance(reference_answer, ClarificationRequired):
            expected_missing = set(reference_answer.missing)
        missing_ok = (
            set(predicted.missing) == expected_missing
            if expected_missing
            else True
        )
        if not missing_ok:
            result.errors.append("missing_mismatch")
            acceptance["missing_mismatch"] += 1
        result.correct = bool(result.status_ok and missing_ok)
        return result

    result.correct = False
    result.errors.append("unsupported_answer")
    return result


def _slice(results: list[CaseResult], *, extra_denominator: int = 0) -> SliceReport:
    total = len(results) + extra_denominator
    correct = sum(1 for r in results if r.correct)
    missing = sum(1 for r in results if r.missing)
    format_errors = sum(1 for r in results if r.format_error) + extra_denominator
    metrics: dict[str, Score] = {}

    def add(name: str, applicable: list[CaseResult], predicate) -> None:
        denom = len(applicable)
        num = sum(1 for item in applicable if predicate(item))
        metrics[name] = Score.of(num, denom)

    add("format", results, lambda r: r.parse_ok)
    add("status", results, lambda r: r.status_ok)
    ready_results = [r for r in results if r.expected_status == "ready"]
    add("structure", ready_results, lambda r: r.structure_ok)
    add("action_validity", ready_results, lambda r: r.action_validity_ok)
    add("references", ready_results, lambda r: r.references_ok)
    add("order", ready_results, lambda r: r.order_ok)
    add("goals", ready_results, lambda r: r.goals_ok)

    # Behavioral sub-metrics are filled by _build_slice with reference
    # applicability; keep zero-denominator placeholders for empty slices.
    for metric_name in (
        "planner_switch",
        "branch_switch",
        "recovery",
        "replan",
        "continuation",
    ):
        metrics.setdefault(metric_name, Score.of(0, 0))
    return SliceReport(
        total_cases=total,
        correct=correct,
        missing=missing,
        format_errors=format_errors,
        accuracy=Score.of(correct, total),
        metrics=metrics,
    )


def _build_slice(
    results: list[CaseResult],
    applicability: dict[str, set[str]],
    *,
    extra_denominator: int = 0,
) -> SliceReport:
    base = _slice(results, extra_denominator=extra_denominator)
    metrics = dict(base.metrics)
    field_map = {
        "planner_switch": "planner_switch_ok",
        "branch_switch": "branch_switch_ok",
        "recovery": "recovery_ok",
        "replan": "replan_ok",
        "continuation": "continuation_ok",
    }
    for metric_name, field_name in field_map.items():
        ids = applicability.get(metric_name, set())
        applicable = [r for r in results if r.case_id in ids]
        num = sum(1 for r in applicable if getattr(r, field_name))
        metrics[metric_name] = Score.of(num, len(applicable))
    return base.model_copy(update={"metrics": metrics})


def evaluate(
    run_id: str,
    predictions: Path,
    *,
    database_path: Path | str | None = None,
    variant: str = "direct",
) -> Report:
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise EvaluationError(f"database not found: {db}")
    store = Store(db)
    try:
        run_row = store.get_run(run_id)
        if run_row is None:
            raise EvaluationError(f"run not found: {run_id}")
        config = Config.model_validate_json(run_row["config_json"])
        if (
            config.contract_version == "sg-2"
            or run_row.get("contract_version", "sg-1") == "sg-2"
        ):
            if (
                config.contract_version != "sg-2"
                or run_row.get("contract_version", "sg-1") != "sg-2"
            ):
                raise EvaluationError(
                    "contract_version_isolation:mixed run/config contract versions"
                )
            store.close()
            from qwen_sg.sg2_evaluate import evaluate_sg2

            return evaluate_sg2(  # type: ignore[return-value]
                run_id,
                predictions,
                database_path=db,
                variant=variant,
            )
        if (
            config.contract_version == "v1"
            or run_row.get("contract_version", "sg-1") == "v1"
        ):
            if (
                config.contract_version != "v1"
                or run_row.get("contract_version", "sg-1") != "v1"
            ):
                raise EvaluationError(
                    "contract_version_isolation:mixed run/config contract versions"
                )
            store.close()
            from qwen_sg.v1_evaluate import evaluate_v1

            return evaluate_v1(  # type: ignore[return-value]
                run_id,
                predictions,
                database_path=db,
                variant=variant,
            )
        seed = int(run_row["seed"])
        cases = load_cases(store, run_id)
    finally:
        store.close()
    accepted = [case for case in cases if case.decision == "accepted"]
    assignment = assign_groups(accepted, seed=seed, catalog=None)
    test_cases = [
        case for case in accepted if assignment[case.case_id] == "test"
    ]
    test_cases.sort(key=lambda case: case.case_id)

    assembly_catalog = _assembly_catalog(config)
    records, unassociated, duplicates = _read_predictions(Path(predictions))
    acceptance: Counter[str] = Counter()
    if unassociated:
        acceptance["format_unassociated_line"] += unassociated
    if duplicates:
        acceptance["duplicate_prediction"] += duplicates

    results: list[CaseResult] = []
    applicability: dict[str, set[str]] = {
        name: set() for name in ("planner_switch", "branch_switch", "recovery", "replan", "continuation")
    }
    for case in test_cases:
        catalog = _catalog_for_case(case, assembly_catalog)
        content = records.get(case.case_id)
        missing = content is None
        result = _result_for(
            case,
            content=content,
            missing=missing,
            assembly_catalog=assembly_catalog,
            catalog=catalog,
            acceptance=acceptance,
        )
        ref_metrics = metrics_for_case(case)
        for metric_name, metric_ids in applicability.items():
            if metric_name in ref_metrics:
                metric_ids.add(case.case_id)
        results.append(result)

    overall = _build_slice(results, applicability, extra_denominator=unassociated)
    by_split = {"test": overall}
    by_family_results: dict[str, list[CaseResult]] = {}
    by_family_app: dict[str, dict[str, set[str]]] = {}
    by_structure_results: dict[str, list[CaseResult]] = {}
    by_structure_app: dict[str, dict[str, set[str]]] = {}
    for result in results:
        by_family_results.setdefault(result.family, []).append(result)
        by_family_app.setdefault(
            result.family,
            {name: set() for name in applicability},
        )
        by_structure_results.setdefault(result.structure, []).append(result)
        by_structure_app.setdefault(
            result.structure,
            {name: set() for name in applicability},
        )
        for metric_name, ids in applicability.items():
            if result.case_id in ids:
                by_family_app[result.family][metric_name].add(result.case_id)
                by_structure_app[result.structure][metric_name].add(result.case_id)
    by_family = {
        family: _build_slice(items, by_family_app[family])
        for family, items in by_family_results.items()
    }
    by_structure = {
        structure: _build_slice(items, by_structure_app[structure])
        for structure, items in by_structure_results.items()
    }
    correct = sum(1 for result in results if result.correct)
    report_acceptance = dict(acceptance)
    missing_count = sum(1 for result in results if result.missing)
    format_errors = sum(1 for result in results if result.format_error) + unassociated
    return Report(
        run_id=run_id,
        total_test_cases=len(test_cases),
        predictions_received=len(records),
        missing=missing_count,
        format_errors=format_errors,
        unassociated_format_errors=unassociated,
        correct=correct,
        accuracy=overall.accuracy,
        metrics=overall.metrics,
        by_split=by_split,
        by_family=by_family,
        by_class=by_family,
        by_structure=by_structure,
        acceptance_errors=report_acceptance,
        cases=results,
        extra_calls=sum(result.extra_calls for result in results),
        wait_ticks=sum(result.wait_ticks for result in results),
        duration_ticks=sum(result.duration_ticks for result in results),
    )


class CompareCase(StrictModel):
    case_id: str
    matching_program: bool = False
    format_error_a: bool = False
    format_error_b: bool = False
    code_a: str | None = None
    code_b: str | None = None
    correct_a: bool = False
    correct_b: bool = False
    tokens_a: int | None = None
    tokens_b: int | None = None
    latency_ms_a: float | None = None
    latency_ms_b: float | None = None


class CompareReport(StrictModel):
    version: Literal["compare-1"] = "compare-1"
    run_id: str
    split: str = "test"
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    variant_a: str
    variant_b: str
    total_test_cases: int = 0
    matching_programs: int = 0
    program_mismatch_cases: list[str] = Field(default_factory=list)
    broken_cases_a: list[str] = Field(default_factory=list)
    broken_cases_b: list[str] = Field(default_factory=list)
    missing_a: int = 0
    missing_b: int = 0
    format_errors_a: int = 0
    format_errors_b: int = 0
    prefix_errors_a: int = 0
    prefix_errors_b: int = 0
    correct_a: int = 0
    correct_b: int = 0
    both_correct: int = 0
    only_a_correct: int = 0
    only_b_correct: int = 0
    neither_correct: int = 0
    accuracy_a: Score
    accuracy_b: Score
    metrics_a: dict[str, Score] = Field(default_factory=dict)
    metrics_b: dict[str, Score] = Field(default_factory=dict)
    acceptance_errors_a: dict[str, int] = Field(default_factory=dict)
    acceptance_errors_b: dict[str, int] = Field(default_factory=dict)
    format_breakdown_a: dict[str, int] = Field(default_factory=dict)
    format_breakdown_b: dict[str, int] = Field(default_factory=dict)
    tokens_total_a: int = 0
    tokens_total_b: int = 0
    tokens_mean_a: float | None = None
    tokens_mean_b: float | None = None
    latency_ms_total_a: float = 0.0
    latency_ms_total_b: float = 0.0
    latency_ms_mean_a: float | None = None
    latency_ms_mean_b: float | None = None
    metrics_rows_a: int = 0
    metrics_rows_b: int = 0
    latency_rows_a: int = 0
    latency_rows_b: int = 0
    cases: list[CompareCase] = Field(default_factory=list)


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
}


def _read_prediction_records(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], int, int]:
    records: dict[str, dict[str, Any]] = {}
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
        tokens = obj.get("tokens")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
            tokens = None
        latency = obj.get("latency_ms")
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or not float(latency) >= 0.0
        ):
            latency = None
        records[case_id] = {
            "content": obj["content"],
            "tokens": tokens,
            "latency_ms": float(latency) if latency is not None else None,
        }
    return records, unassociated, duplicates


def _extract_for_compare(
    content: str, variant: str
) -> tuple[Any | None, str | None, str | None]:
    """Return (answer, error_code, format_class); never cuts JSON by regex."""
    try:
        answer = extract_program(content, variant)
    except VariantError as exc:
        kind = "prefix_error" if (
            exc.code in _PREFIX_ERROR_CODES
            or exc.code == "think_tag_in_direct"
            or (variant == "reasoning" and exc.code == "noncanonical_json")
        ) else "format_error"
        return None, exc.code, kind
    except AnswerParseError as exc:
        return None, f"parse_{exc.code.lower()}", "format_error"
    except Exception as exc:  # noqa: BLE001
        return None, f"format_{type(exc).__name__.lower()}", "format_error"
    return answer, None, None


def _compare_side(
    *,
    run_id: str,
    variant: str,
    records: dict[str, dict[str, Any]],
    unassociated: int,
    duplicates: int,
    test_cases: list[Case],
    assembly_catalog: Any,
    seed: int,
) -> tuple[list[CaseResult], list[str], list[str], dict[str, Any]]:
    """Evaluate one side after strict variant extraction."""
    del run_id, seed
    acceptance: Counter[str] = Counter()
    format_breakdown: Counter[str] = Counter()
    broken: list[str] = []
    if unassociated:
        acceptance["format_unassociated_line"] += unassociated
        format_breakdown["unassociated_line"] += unassociated
    if duplicates:
        acceptance["duplicate_prediction"] += duplicates
    results: list[CaseResult] = []
    for case in test_cases:
        catalog = _catalog_for_case(case, assembly_catalog)
        record = records.get(case.case_id)
        if record is None:
            result = _result_for(
                case,
                content=None,
                missing=True,
                assembly_catalog=assembly_catalog,
                catalog=catalog,
                acceptance=acceptance,
            )
            results.append(result)
            continue
        answer, error_code, kind = _extract_for_compare(
            record["content"], variant
        )
        if answer is None:
            broken.append(case.case_id)
            code = error_code or "unknown"
            format_breakdown[code] += 1
            acceptance[f"format_{code}"] += 1
            result = CaseResult(
                case_id=case.case_id,
                family=case.family,
                expected_status=case.status,
                structure=structure_signature(case),
                missing=False,
                format_error=True,
                errors=[f"format_{kind}:{code}"],
            )
            results.append(result)
            continue
        canonical = canonical_json(answer.model_dump(mode="json"))
        result = _result_for(
            case,
            content=canonical,
            missing=False,
            assembly_catalog=assembly_catalog,
            catalog=catalog,
            acceptance=acceptance,
        )
        results.append(result)
    return results, broken, [], {
        "acceptance": dict(acceptance),
        "format_breakdown": dict(format_breakdown),
    }


def compare(
    run_id: str,
    predictions_a: Path,
    predictions_b: Path,
    *,
    database_path: Path | str | None = None,
    variant_a: str = "direct",
    variant_b: str = "reasoning",
) -> CompareReport:
    """Compare two prediction sets over the same closed-test case ids.

    Each side is strictly extracted with its variant's parser first; program
    metrics are then computed on the extracted sg-1 answers.  Format/prefix
    errors and missing predictions are counted separately and remain in the
    closed-test denominator.  Optional ``tokens`` and ``latency_ms`` row fields
    are aggregated without affecting correctness denominators.
    """
    if variant_a not in {"direct", "reasoning"} or variant_b not in {
        "direct",
        "reasoning",
    }:
        raise EvaluationError(
            "variant must be 'direct' or 'reasoning'"
        )
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise EvaluationError(f"database not found: {db}")
    store = Store(db)
    try:
        run_row = store.get_run(run_id)
        if run_row is None:
            raise EvaluationError(f"run not found: {run_id}")
        config = Config.model_validate_json(run_row["config_json"])
        if (
            config.contract_version == "sg-2"
            or run_row.get("contract_version", "sg-1") == "sg-2"
        ):
            if (
                config.contract_version != "sg-2"
                or run_row.get("contract_version", "sg-1") != "sg-2"
            ):
                raise EvaluationError(
                    "contract_version_isolation:mixed run/config contract versions"
                )
            store.close()
            return _compare_sg2(
                run_id,
                Path(predictions_a),
                Path(predictions_b),
                database_path=db,
                variant_a=variant_a,
                variant_b=variant_b,
            )
        if (
            config.contract_version == "v1"
            or run_row.get("contract_version", "sg-1") == "v1"
        ):
            if (
                config.contract_version != "v1"
                or run_row.get("contract_version", "sg-1") != "v1"
            ):
                raise EvaluationError(
                    "contract_version_isolation:mixed run/config contract versions"
                )
            store.close()
            from qwen_sg.v1_evaluate import compare_v1

            return compare_v1(
                run_id,
                Path(predictions_a),
                Path(predictions_b),
                database_path=db,
                variant_a=variant_a,
                variant_b=variant_b,
            )
        seed = int(run_row["seed"])
        cases = load_cases(store, run_id)
    finally:
        store.close()
    accepted = [case for case in cases if case.decision == "accepted"]
    assignment = assign_groups(accepted, seed=seed, catalog=None)
    test_cases = [
        case for case in accepted if assignment[case.case_id] == "test"
    ]
    test_cases.sort(key=lambda case: case.case_id)
    assembly_catalog = _assembly_catalog(config)

    records_a, unassociated_a, duplicates_a = _read_prediction_records(
        Path(predictions_a)
    )
    records_b, unassociated_b, duplicates_b = _read_prediction_records(
        Path(predictions_b)
    )

    results_a, broken_a, _, meta_a = _compare_side(
        run_id=run_id,
        variant=variant_a,
        records=records_a,
        unassociated=unassociated_a,
        duplicates=duplicates_a,
        test_cases=test_cases,
        assembly_catalog=assembly_catalog,
        seed=seed,
    )
    results_b, broken_b, _, meta_b = _compare_side(
        run_id=run_id,
        variant=variant_b,
        records=records_b,
        unassociated=unassociated_b,
        duplicates=duplicates_b,
        test_cases=test_cases,
        assembly_catalog=assembly_catalog,
        seed=seed,
    )

    applicability: dict[str, set[str]] = {
        name: set()
        for name in (
            "planner_switch",
            "branch_switch",
            "recovery",
            "replan",
            "continuation",
        )
    }
    for case in test_cases:
        ref_metrics = metrics_for_case(case)
        for metric_name, ids in applicability.items():
            if metric_name in ref_metrics:
                ids.add(case.case_id)
    slice_a = _build_slice(
        results_a,
        applicability,
        extra_denominator=unassociated_a,
    )
    slice_b = _build_slice(
        results_b,
        applicability,
        extra_denominator=unassociated_b,
    )
    # _slice adds extra_denominator to format_errors and total; include
    # unassociated lines in correctness denominator exactly like evaluate.
    # (results already include all closed test ids; unassociated is extra.)

    by_id_a = {result.case_id: result for result in results_a}
    by_id_b = {result.case_id: result for result in results_b}
    tokens_total_a = sum(
        int(record["tokens"])
        for case in test_cases
        if (record := records_a.get(case.case_id)) is not None
        and record["tokens"] is not None
    )
    tokens_total_b = sum(
        int(record["tokens"])
        for case in test_cases
        if (record := records_b.get(case.case_id)) is not None
        and record["tokens"] is not None
    )
    token_rows_a = sum(
        1
        for case in test_cases
        if (record := records_a.get(case.case_id)) is not None
        and record["tokens"] is not None
    )
    token_rows_b = sum(
        1
        for case in test_cases
        if (record := records_b.get(case.case_id)) is not None
        and record["tokens"] is not None
    )
    latency_total_a = sum(
        float(record["latency_ms"])
        for case in test_cases
        if (record := records_a.get(case.case_id)) is not None
        and record["latency_ms"] is not None
    )
    latency_total_b = sum(
        float(record["latency_ms"])
        for case in test_cases
        if (record := records_b.get(case.case_id)) is not None
        and record["latency_ms"] is not None
    )
    latency_rows_a = sum(
        1
        for case in test_cases
        if (record := records_a.get(case.case_id)) is not None
        and record["latency_ms"] is not None
    )
    latency_rows_b = sum(
        1
        for case in test_cases
        if (record := records_b.get(case.case_id)) is not None
        and record["latency_ms"] is not None
    )

    prefix_errors_a = 0
    prefix_errors_b = 0
    format_errors_a = unassociated_a
    format_errors_b = unassociated_b
    compare_cases: list[CompareCase] = []
    matching_programs = 0
    mismatch_cases: list[str] = []
    both_correct = only_a = only_b = neither = 0
    for case in test_cases:
        ra = by_id_a[case.case_id]
        rb = by_id_b[case.case_id]
        rec_a = records_a.get(case.case_id)
        rec_b = records_b.get(case.case_id)
        code_a: str | None = None
        code_b: str | None = None
        format_a = False
        format_b = False
        answer_a = None
        answer_b = None
        if rec_a is None:
            format_a = ra.format_error
        else:
            answer_a, code_a, kind_a = _extract_for_compare(
                rec_a["content"], variant_a
            )
            format_a = answer_a is None
            if format_a:
                format_errors_a += 1
                if kind_a == "prefix_error":
                    prefix_errors_a += 1
        if rec_b is None:
            format_b = rb.format_error
        else:
            answer_b, code_b, kind_b = _extract_for_compare(
                rec_b["content"], variant_b
            )
            format_b = answer_b is None
            if format_b:
                format_errors_b += 1
                if kind_b == "prefix_error":
                    prefix_errors_b += 1
        matching = False
        if answer_a is not None and answer_b is not None:
            canon_a = canonical_json(answer_a.model_dump(mode="json"))
            canon_b = canonical_json(answer_b.model_dump(mode="json"))
            matching = canon_a == canon_b
            if matching:
                matching_programs += 1
            else:
                mismatch_cases.append(case.case_id)
        if ra.correct and rb.correct:
            both_correct += 1
        elif ra.correct:
            only_a += 1
        elif rb.correct:
            only_b += 1
        else:
            neither += 1
        compare_cases.append(
            CompareCase(
                case_id=case.case_id,
                matching_program=matching,
                format_error_a=format_a,
                format_error_b=format_b,
                code_a=code_a,
                code_b=code_b,
                correct_a=ra.correct,
                correct_b=rb.correct,
                tokens_a=rec_a["tokens"] if rec_a else None,
                tokens_b=rec_b["tokens"] if rec_b else None,
                latency_ms_a=rec_a["latency_ms"] if rec_a else None,
                latency_ms_b=rec_b["latency_ms"] if rec_b else None,
            )
        )

    missing_a = sum(1 for r in results_a if r.missing)
    missing_b = sum(1 for r in results_b if r.missing)
    return CompareReport(
        run_id=run_id,
        variant_a=variant_a,
        variant_b=variant_b,
        total_test_cases=len(test_cases),
        matching_programs=matching_programs,
        program_mismatch_cases=sorted(mismatch_cases),
        broken_cases_a=sorted(broken_a),
        broken_cases_b=sorted(broken_b),
        missing_a=missing_a,
        missing_b=missing_b,
        format_errors_a=format_errors_a,
        format_errors_b=format_errors_b,
        prefix_errors_a=prefix_errors_a,
        prefix_errors_b=prefix_errors_b,
        correct_a=sum(1 for r in results_a if r.correct),
        correct_b=sum(1 for r in results_b if r.correct),
        both_correct=both_correct,
        only_a_correct=only_a,
        only_b_correct=only_b,
        neither_correct=neither,
        accuracy_a=slice_a.accuracy,
        accuracy_b=slice_b.accuracy,
        metrics_a=slice_a.metrics,
        metrics_b=slice_b.metrics,
        acceptance_errors_a=meta_a["acceptance"],
        acceptance_errors_b=meta_b["acceptance"],
        format_breakdown_a=meta_a["format_breakdown"],
        format_breakdown_b=meta_b["format_breakdown"],
        tokens_total_a=tokens_total_a,
        tokens_total_b=tokens_total_b,
        tokens_mean_a=(
            tokens_total_a / token_rows_a if token_rows_a else None
        ),
        tokens_mean_b=(
            tokens_total_b / token_rows_b if token_rows_b else None
        ),
        latency_ms_total_a=latency_total_a,
        latency_ms_total_b=latency_total_b,
        latency_ms_mean_a=(
            latency_total_a / latency_rows_a if latency_rows_a else None
        ),
        latency_ms_mean_b=(
            latency_total_b / latency_rows_b if latency_rows_b else None
        ),
        metrics_rows_a=token_rows_a,
        metrics_rows_b=token_rows_b,
        latency_rows_a=latency_rows_a,
        latency_rows_b=latency_rows_b,
        cases=compare_cases,
    )


def _compare_sg2(
    run_id: str,
    predictions_a: Path,
    predictions_b: Path,
    *,
    database_path: Path,
    variant_a: str,
    variant_b: str,
) -> CompareReport:
    from qwen_sg.sg2_evaluate import evaluate_sg2

    report_a = evaluate_sg2(
        run_id,
        predictions_a,
        database_path=database_path,
        variant=variant_a,
    )
    report_b = evaluate_sg2(
        run_id,
        predictions_b,
        database_path=database_path,
        variant=variant_b,
    )
    test_ids = [case.case_id for case in report_a.cases]
    records_a, _unassociated_a, _duplicates_a = _read_prediction_records(predictions_a)
    records_b, _unassociated_b, _duplicates_b = _read_prediction_records(predictions_b)
    correct_a = {case.case_id: case.correct for case in report_a.cases}
    correct_b = {case.case_id: case.correct for case in report_b.cases}
    format_a = {case.case_id: case.format_error for case in report_a.cases}
    format_b = {case.case_id: case.format_error for case in report_b.cases}
    compare_cases: list[CompareCase] = []
    matching = 0
    mismatch: list[str] = []
    broken_a: list[str] = []
    broken_b: list[str] = []
    both = only_a = only_b = neither = 0
    tokens_total_a = tokens_total_b = tokens_rows_a = tokens_rows_b = 0
    latency_total_a = latency_total_b = latency_rows_a = latency_rows_b = 0
    for case_id in test_ids:
        rec_a = records_a.get(case_id)
        rec_b = records_b.get(case_id)
        answer_a = None
        answer_b = None
        code_a = code_b = None
        if rec_a is not None:
            answer_a, code_a, _kind_a = _extract_for_compare(
                rec_a["content"], variant_a
            )
            if answer_a is None and format_a.get(case_id):
                broken_a.append(case_id)
        elif format_a.get(case_id):
            broken_a.append(case_id)
        if rec_b is not None:
            answer_b, code_b, _kind_b = _extract_for_compare(
                rec_b["content"], variant_b
            )
            if answer_b is None and format_b.get(case_id):
                broken_b.append(case_id)
        elif format_b.get(case_id):
            broken_b.append(case_id)
        is_match = False
        if answer_a is not None and answer_b is not None:
            is_match = canonical_json(answer_a.model_dump(mode="json")) == canonical_json(
                answer_b.model_dump(mode="json")
            )
            if is_match:
                matching += 1
            else:
                mismatch.append(case_id)
        ca = bool(correct_a.get(case_id))
        cb = bool(correct_b.get(case_id))
        if ca and cb:
            both += 1
        elif ca:
            only_a += 1
        elif cb:
            only_b += 1
        else:
            neither += 1
        tokens_a = rec_a["tokens"] if rec_a is not None else None
        tokens_b = rec_b["tokens"] if rec_b is not None else None
        lat_a = rec_a["latency_ms"] if rec_a is not None else None
        lat_b = rec_b["latency_ms"] if rec_b is not None else None
        if tokens_a is not None:
            tokens_total_a += int(tokens_a)
            tokens_rows_a += 1
        if tokens_b is not None:
            tokens_total_b += int(tokens_b)
            tokens_rows_b += 1
        if lat_a is not None:
            latency_total_a += float(lat_a)
            latency_rows_a += 1
        if lat_b is not None:
            latency_total_b += float(lat_b)
            latency_rows_b += 1
        compare_cases.append(
            CompareCase(
                case_id=case_id,
                matching_program=is_match,
                format_error_a=bool(format_a.get(case_id)),
                format_error_b=bool(format_b.get(case_id)),
                code_a=code_a,
                code_b=code_b,
                correct_a=ca,
                correct_b=cb,
                tokens_a=tokens_a,
                tokens_b=tokens_b,
                latency_ms_a=lat_a,
                latency_ms_b=lat_b,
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
        broken_cases_a=sorted(broken_a),
        broken_cases_b=sorted(broken_b),
        missing_a=report_a.missing,
        missing_b=report_b.missing,
        format_errors_a=report_a.format_errors,
        format_errors_b=report_b.format_errors,
        prefix_errors_a=report_a.prefix_errors,
        prefix_errors_b=report_b.prefix_errors,
        correct_a=report_a.correct,
        correct_b=report_b.correct,
        both_correct=both,
        only_a_correct=only_a,
        only_b_correct=only_b,
        neither_correct=neither,
        accuracy_a=Score.of(report_a.correct, total),
        accuracy_b=Score.of(report_b.correct, total),
        metrics_a={
            key: Score.of(score.numerator, score.denominator)
            for key, score in report_a.features.items()
        },
        metrics_b={
            key: Score.of(score.numerator, score.denominator)
            for key, score in report_b.features.items()
        },
        acceptance_errors_a=report_a.acceptance_errors,
        acceptance_errors_b=report_b.acceptance_errors,
        format_breakdown_a={
            key: value
            for key, value in report_a.acceptance_errors.items()
            if key.startswith(("format_", "prefix_"))
        },
        format_breakdown_b={
            key: value
            for key, value in report_b.acceptance_errors.items()
            if key.startswith(("format_", "prefix_"))
        },
        tokens_total_a=tokens_total_a,
        tokens_total_b=tokens_total_b,
        tokens_mean_a=(tokens_total_a / tokens_rows_a if tokens_rows_a else None),
        tokens_mean_b=(tokens_total_b / tokens_rows_b if tokens_rows_b else None),
        latency_ms_total_a=latency_total_a,
        latency_ms_total_b=latency_total_b,
        latency_ms_mean_a=(
            latency_total_a / latency_rows_a if latency_rows_a else None
        ),
        latency_ms_mean_b=(
            latency_total_b / latency_rows_b if latency_rows_b else None
        ),
        metrics_rows_a=tokens_rows_a,
        metrics_rows_b=tokens_rows_b,
        latency_rows_a=latency_rows_a,
        latency_rows_b=latency_rows_b,
        cases=compare_cases,
    )


__all__ = [
    "CaseResult",
    "CompareCase",
    "CompareReport",
    "EvaluationError",
    "Report",
    "Score",
    "SliceReport",
    "compare",
    "evaluate",
]
