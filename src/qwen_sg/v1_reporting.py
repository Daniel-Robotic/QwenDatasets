"""Shared v1 run metrics for generation summaries and ``status``.

All values are derived from persisted rows only.  Costs remain marked as
estimates whenever any reservation was reconciled without real usage or when
stored prices are synthetic; secrets are redacted from diagnostics/events.
"""

from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from typing import Any

from qwen_sg.v1_diagnostics import (
    diagnostic_details,
    sanitize_diagnostic_text,
    summarize_diagnostics,
)


def _decimal(value: Any) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def v1_run_metrics(
    *,
    cases: list[dict[str, Any]],
    attempts: list[dict[str, Any]],
    reservations: list[dict[str, Any]],
    diagnostics: list[dict[str, Any]],
    versions: list[dict[str, Any]],
    run_row: dict[str, Any] | None = None,
    traces: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    accepted = [row for row in cases if row.get("status") == "accepted"]
    rejected = [row for row in cases if row.get("status") == "rejected"]
    repair_versions = [
        item
        for item in versions
        if str(item.get("variant") or "").startswith("repair")
    ]
    repairs_by_case: dict[str, int] = {}
    for item in repair_versions:
        case_id = str(item["case_id"])
        repairs_by_case[case_id] = repairs_by_case.get(case_id, 0) + 1
    program_attempts_by_case: dict[str, int] = {}
    for attempt in attempts:
        if (
            attempt.get("stage") == "program"
            and attempt.get("status") not in {"aborted", "reserved"}
        ):
            case_id = str(attempt["case_id"])
            program_attempts_by_case[case_id] = (
                program_attempts_by_case.get(case_id, 0) + 1
            )
    first_attempt_accepted = 0
    accepted_after_repair = 0
    for case in accepted:
        case_id = str(case["case_id"])
        if repairs_by_case.get(case_id, 0) > 0:
            accepted_after_repair += 1
        elif program_attempts_by_case.get(case_id, 0) <= 1:
            first_attempt_accepted += 1
    uncertain = [
        item
        for item in attempts
        if item.get("status") == "uncertain"
    ]
    uncertain_resolved = [
        item
        for item in attempts
        if item.get("status") == "uncertain_resolved"
    ]
    cost = Decimal(0)
    reserved = Decimal(0)
    tokens = 0
    reserved_tokens = 0
    unknown_cost = 0
    estimates = 0
    for reservation in reservations:
        status = str(reservation.get("status"))
        if status == "reconciled":
            actual = _decimal(reservation.get("actual_usd"))
            if actual is None:
                unknown_cost += 1
            else:
                cost += actual
            tokens += int(reservation.get("actual_tokens") or 0)
            if reservation.get("estimate"):
                estimates += 1
        if status in {"reserved", "sent", "uncertain"}:
            reserved_value = _decimal(reservation.get("reserved_usd"))
            if reserved_value is not None:
                reserved += reserved_value
            reserved_tokens += int(reservation.get("reserved_tokens") or 0)
    known_attempts: dict[tuple[str, str], list[int]] = {}
    for attempt in attempts:
        key = (str(attempt.get("case_id")), str(attempt.get("stage")))
        value = int(attempt.get("attempt") or 0)
        if (
            value > 0
            and attempt.get("status") != "aborted"
            and value not in known_attempts.setdefault(key, [])
        ):
            known_attempts[key].append(value)
    for version in versions:
        key = (str(version.get("case_id")), "program")
        value = int(version.get("attempt") or 0)
        if value > 0 and value not in known_attempts.setdefault(key, []):
            known_attempts[key].append(value)
    for values in known_attempts.values():
        values.sort()
    details = diagnostic_details(diagnostics, known_attempts=known_attempts)
    summary = summarize_diagnostics(diagnostics, known_attempts=known_attempts)
    from qwen_sg.v1_corpus import v1_case_identity_from_rows

    identity = v1_case_identity_from_rows(cases)
    accepted_ids = {str(row.get("case_id")) for row in accepted}
    complete_pairs = 0
    prepared_continuations = 0
    rationale_repair_count = 0
    families: dict[str, int] = {}
    statuses: dict[str, int] = {}
    modes: dict[str, int] = {}
    operations: dict[str, int] = {}
    patterns: dict[str, int] = {}
    rejections_by_reason: dict[str, int] = {}
    for row in accepted:
        family = str(row.get("family") or "unknown")
        families[family] = families.get(family, 0) + 1
        answer_status = str(row.get("answer_status") or "unknown")
        statuses[answer_status] = statuses.get(answer_status, 0) + 1
        mode = str(row.get("mode") or "unknown")
        modes[mode] = modes.get(mode, 0) + 1
        operation = str(row.get("operation") or "unknown")
        operations[operation] = operations.get(operation, 0) + 1
        try:
            meta = json.loads(row.get("meta_json") or "{}")
        except Exception:  # noqa: BLE001
            meta = {}
        if isinstance(meta, dict):
            rationale_repair_count += int(meta.get("rationale_repairs") or 0)
        try:
            pats = json.loads(row.get("patterns_json") or "[]")
        except Exception:  # noqa: BLE001
            pats = []
        for pattern in pats if isinstance(pats, list) else []:
            patterns[str(pattern)] = patterns.get(str(pattern), 0) + 1
        parent_id = row.get("parent_case_id")
        if parent_id:
            if parent_id in accepted_ids and meta.get("pair_status") in {
                None,
                "complete_pair",
            }:
                complete_pairs += 1
            else:
                prepared_continuations += 1
    for row in rejected:
        reason = str(row.get("reason") or "unknown")
        rejections_by_reason[reason] = rejections_by_reason.get(reason, 0) + 1
    accepted_count = len(accepted)
    cost_per_accepted = (
        str(cost / Decimal(accepted_count)) if accepted_count else None
    )
    unique_tasks = int(identity.get("unique_tasks") or 0)
    cost_per_unique = (
        str(cost / Decimal(unique_tasks)) if unique_tasks else None
    )
    providers_seen = sorted(
        {
            str(item.get("provider") or item.get("profile") or "")
            for item in attempts
            if item.get("provider") or item.get("profile")
        }
    )
    fixture_attempts = sum(
        1
        for item in attempts
        if any(
            token in str(item.get(key) or "").lower()
            for key in ("provider", "profile", "model")
            for token in ("offline", "fixture", "fake")
        )
    )
    external_attempts = max(0, len(attempts) - fixture_attempts)
    fixture_results = bool(attempts) and external_attempts == 0
    from qwen_sg.config import Config
    from qwen_sg.v1_corpus import (
        evaluate_v1_acceptance,
        is_v1_accumulation_config,
    )

    accumulation = False
    acceptance_target: int | None = None
    raw_config = (run_row or {}).get("config_json")
    if raw_config:
        try:
            run_config = Config.model_validate_json(str(raw_config))
        except Exception:  # noqa: BLE001
            run_config = None
        if run_config is not None:
            accumulation = is_v1_accumulation_config(run_config)
            if accumulation:
                acceptance_target = run_config.target_cases
    acceptance_gate = evaluate_v1_acceptance(
        cases,
        run_status=(
            str(run_row.get("status"))
            if run_row is not None and run_row.get("status")
            else None
        ),
        uncertain_requests=len(uncertain),
        require_completed=run_row is not None and bool(run_row.get("status")),
        accumulation=accumulation,
        target_cases=acceptance_target,
    )
    return {
        "completed_cases": len(accepted) + len(rejected),
        "accepted": accepted_count,
        "rejected": len(rejected),
        "acceptance_gate": acceptance_gate.model_dump(mode="json"),
        "acceptance_fraction": acceptance_gate.fraction,
        "acceptance_threshold_met": acceptance_gate.meets_threshold,
        "acceptance_reasons": list(acceptance_gate.reasons),
        "acceptance_warnings": list(acceptance_gate.warnings),
        "accepted_unique": unique_tasks,
        "unique_tasks": unique_tasks,
        "duplicate_accepted": int(identity.get("duplicate_accepted") or 0),
        "unique_cases": unique_tasks,
        "complete_pairs": complete_pairs,
        "prepared_continuations": prepared_continuations,
        "first_attempt_accepted": first_attempt_accepted,
        "accepted_after_repair": accepted_after_repair,
        "first_attempt_acceptance_rate": (
            round(first_attempt_accepted / accepted_count * 100.0, 4)
            if accepted_count
            else None
        ),
        "repair_count": len(repair_versions),
        "program_repairs": len(repair_versions),
        "rationale_repair_count": rationale_repair_count,
        "uncertain_requests": len(uncertain),
        "uncertain_resolved_requests": len(uncertain_resolved),
        "uncertain_resolved_attempts": [
            {
                "case_id": item.get("case_id"),
                "stage": item.get("stage"),
                "attempt": item.get("attempt"),
                "error_class": item.get("error_class"),
                "reservation_id": item.get("reservation_id"),
            }
            for item in uncertain_resolved
        ],
        "uncertain_attempts": [
            {
                "case_id": item.get("case_id"),
                "stage": item.get("stage"),
                "attempt": item.get("attempt"),
                "error_class": item.get("error_class"),
                "reservation_id": item.get("reservation_id"),
            }
            for item in uncertain
        ],
        "cost_usd": str(cost),
        "reserved_usd": str(reserved),
        "cost_per_accepted_case": cost_per_accepted,
        "cost_per_unique_task": cost_per_unique,
        "tokens": tokens,
        "reserved_tokens": reserved_tokens,
        "unknown_cost_calls": unknown_cost,
        "estimate_charges": estimates,
        "cost_estimated": bool(estimates or unknown_cost),
        "tokens_estimated": bool(estimates),
        "diversity": {
            "families": dict(sorted(families.items())),
            "statuses": dict(sorted(statuses.items())),
            "modes": dict(sorted(modes.items())),
            "operations": dict(sorted(operations.items())),
            "patterns": dict(sorted(patterns.items())),
            "families_total": len(families),
        },
        "rejections_by_reason": dict(sorted(rejections_by_reason.items())),
        "results_separation": {
            "fixture_results": "present" if fixture_attempts else "not_run",
            "external_generation": "present" if external_attempts else "not_run",
            "qwen_evaluation": "not_evaluated",
            "fixture_only": bool(attempts) and external_attempts == 0,
            "fixture_attempts": fixture_attempts,
            "external_attempts": external_attempts,
            "qwen_evaluation_measured": False,
        },
        "executed_coverage": _executed_coverage_metrics(cases, traces),
        "diagnostic_summary": summary,
        "diagnostic_details": details,
        "pause_reason": (
            run_row.get("pause_reason")
            if run_row is not None
            else None
        )
        or (
            str(run_row.get("error_class"))
            if run_row is not None and run_row.get("status") == "paused" and run_row.get("error_class")
            else None
        ),
        "consecutive_rejections": int(
            (run_row or {}).get("consecutive_rejections") or 0
        ),
    }


def _executed_coverage_metrics(
    cases: list[dict[str, Any]],
    traces: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if not traces:
        return {
            "available": False,
            "note": "no trace rows supplied; coverage report has executed coverage",
        }
    from qwen_sg.v1_models import V1Ready, parse_v1_answer

    case_rows = {str(row.get("case_id")): row for row in cases}
    answers: dict[str, Any] = {}
    for case_id, row in case_rows.items():
        if row.get("status") != "accepted" or not row.get("answer_json"):
            continue
        try:
            answer = parse_v1_answer(str(row["answer_json"]))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(answer, V1Ready):
            answers[case_id] = answer.node_map()
    executed_pairs: dict[str, int] = {}
    executed_by_split: dict[str, dict[str, int]] = {}
    executed_goal_types: dict[str, set[str]] = {}
    for trace_row in traces:
        case_id = str(trace_row.get("case_id"))
        nodes = answers.get(case_id)
        if nodes is None:
            continue
        payload_raw = trace_row.get("payload_json")
        try:
            payload = json.loads(payload_raw) if isinstance(payload_raw, str) else payload_raw
        except Exception:  # noqa: BLE001
            continue
        trace_data = payload.get("trace") if isinstance(payload, dict) else None
        if not isinstance(trace_data, dict):
            continue
        row = case_rows.get(case_id, {})
        try:
            meta_obj = json.loads(row.get("meta_json") or "{}")
        except Exception:  # noqa: BLE001
            meta_obj = {}
        split = str(row.get("split") or (meta_obj.get("split") if isinstance(meta_obj, dict) else "") or "")
        for record in trace_data.get("records") or []:
            if not isinstance(record, dict) or record.get("outcome") != "done":
                continue
            node = nodes.get(str(record.get("node_id")))
            if node is None or getattr(node, "type", None) != "motion":
                continue
            pair_id = f"{node.pipeline}/{node.planner}"
            executed_pairs[pair_id] = executed_pairs.get(pair_id, 0) + 1
            executed_goal_types.setdefault(pair_id, set()).add(node.goal_type)
            if split in {"train", "validation", "test"}:
                bucket = executed_by_split.setdefault(split, {})
                bucket[pair_id] = bucket.get(pair_id, 0) + 1
    return {
        "available": True,
        "executed_pairs": dict(sorted(executed_pairs.items())),
        "executed_pairs_by_split": {
            split: dict(sorted(values.items()))
            for split, values in sorted(executed_by_split.items())
        },
        "executed_goal_types_by_pair": {
            pair: sorted(values) for pair, values in sorted(executed_goal_types.items())
        },
        "executed_pair_count": len(executed_pairs),
    }


def sanitize_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for event in events:
        item = dict(event)
        payload = item.get("payload")
        if isinstance(payload, dict):
            item["payload"] = {
                str(key): sanitize_diagnostic_text(value)
                if isinstance(value, str)
                else value
                for key, value in payload.items()
            }
        if item.get("reason") is not None:
            item["reason"] = sanitize_diagnostic_text(item["reason"])
        out.append(item)
    return out


__all__ = ["sanitize_events", "v1_run_metrics"]
