"""Offline/online v1 generation pipeline (separate from sg-1/sg-2).

Each role runs in an isolated strict request/response contract through the
shared budget/dispatch coordinator.  Format errors, provider failures and
validator negatives are never turned into teaching ``blocked`` answers.
Generation stores additive v1 case rows/traces/prompt snapshots and supports
resume without repeating accepted cases or saved successful attempts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from qwen_sg.config import Config
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    canonical_json,
    redact_secrets,
)
from qwen_sg.models import Message
from qwen_sg.pipeline import (
    RunSummary,
    _Dispatcher,
    _RunFailure,
    _StageOutcome,
    _count_attempts,
    _mark_attempt,
    _run_coroutine,
)
from qwen_sg.providers import Profile, build_provider
from qwen_sg.v1_catalog import classify_capabilities, get_vocabulary
from qwen_sg.v1_corpus import (
    V1Case,
    V1ProfileError,
    V1ProfileError as _V1ProfileError,
    assign_v1_groups,
    event_source_for_case,
    is_v1_accumulation_config,
    load_v1_cases,
    load_v1_vocabulary,
    preflight_v1,
    v1_pilot_quotas,
    v1_profile_hash,
    validate_v1_corpus,
)
from qwen_sg.v1_diagnostics import (
    check_result_diagnostics,
    graph_report_diagnostics,
)
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_limits import check_v1_context_bound
from qwen_sg.v1_models import (
    V1Answer,
    V1Blocked,
    V1ClarificationRequired,
    V1Ready,
    canonical_v1_json,
    parse_v1_answer,
    parse_v1_public,
)
from qwen_sg.v1_planner import (
    plan_answer_v1,
    validate_rationale_v1_local,
)
from qwen_sg.v1_planner_guide import (
    GUIDE_VERSION,
    validate_catalog_pairs,
    validate_public_catalog,
    v1_planner_guide_hash,
)
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    messages_snapshot,
    parse_check_output,
    parse_program_output,
    parse_rationale_output,
    parse_task_output,
    prompt_set_hash,
    render_program,
    render_program_check,
    render_program_repair,
    render_rationale,
    render_rationale_check,
    render_rationale_repair,
    render_task,
    render_task_check,
    render_task_repair,
)
from qwen_sg.v1_registry import (
    PREFERENCE_RULES_VERSION,
    V1_PAIR_IDS,
    V1_REGISTRY_VERSION,
)
from qwen_sg.v1_reporting import v1_run_metrics
from qwen_sg.v1_assurance import (
    assert_no_closed_leak,
    run_open_simulations as _run_open_simulations,
    sanitize_public_diagnostics,
)
from qwen_sg.v1_runtime import V1Trace, SymbolicExecutor
from qwen_sg.v1_scenarios import (
    V1ClosedEvent,
    V1Scenario,
    build_v1_pilot_scenarios,
)
from qwen_sg.v1_smoke import (
    V1_SMOKE_CASE_IDS,
    build_smoke_report,
    select_smoke_scenarios,
)
from qwen_sg.v1_task_compat import (
    validate_blocked_reason_public,
    validate_clarification_question_public,
    validate_task_compatibility,
)
from qwen_sg.v1_traces import make_event_source, validate_replan_continuation
from qwen_sg.store import Store, set_default_database_path


class V1RunFailure(_RunFailure):
    pass


def _catalog_hash(vocabulary_payload: dict[str, Any], config: Config) -> str:
    payload = {
        "vocabulary": vocabulary_payload,
        "pairs": list(V1_PAIR_IDS),
        "registry_version": V1_REGISTRY_VERSION,
        "preference_rules_version": PREFERENCE_RULES_VERSION,
        "guide_version": GUIDE_VERSION,
        "guide_hash": v1_planner_guide_hash(),
        "schema": canonical_v1_json(
            __import__("qwen_sg.v1_models", fromlist=["v1_result_schema"]).v1_result_schema()
        ),
        "config_vocabulary": config.vocabulary or "v1-families-1",
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _v1_fingerprint(
    config: Config,
    *,
    catalog_hash: str,
    quotas: Any,
    sample_ids: list[str] | None = None,
) -> str:
    return config.fingerprint(
        catalog_hash=catalog_hash,
        template_hash=prompt_set_hash(),
        profile_hash=v1_profile_hash(),
        profile_version=config.profile_version or "iiwa_arm_31-1.0",
        coverage=config.coverage or "pilot",
        quotas=quotas.model_dump(mode="json"),
        sample_ids=sample_ids,
    )


def _task_fields(public: Any, scenario: V1Scenario) -> dict[str, Any]:
    normalized = public.public_dict()
    catalog = normalized["catalog"]
    return {
        "scene": normalized["scene"],
        "robot": normalized["robot"],
        "tools": normalized["tools"],
        "requirements": normalized["requirements"],
        "catalog": {
            "vocabulary": catalog["vocabulary"],
            "pairs": catalog["pairs"],
            "actions": catalog["actions"],
            "goals": catalog["goals"],
            **(
                {"mark_points": catalog["mark_points"]}
                if catalog.get("mark_points")
                else {}
            ),
            **(
                {"planning_capabilities": catalog["planning_capabilities"]}
                if catalog.get("planning_capabilities")
                else {}
            ),
            **(
                {"profile_permissions": catalog["profile_permissions"]}
                if catalog.get("profile_permissions")
                else {}
            ),
            **(
                {"events": catalog["events"]}
                if catalog.get("events")
                else {}
            ),
            **(
                {"conditions": catalog["conditions"]}
                if catalog.get("conditions")
                else {}
            ),
        },
        "goal": {
            "family": scenario.family,
            "goals": catalog["goals"],
            "mark_points": catalog.get("mark_points") or [],
            "requirements": normalized["requirements"],
        },
        "allowed_goal_family": scenario.family,
        "language": "ru",
        "style": "natural_operator_request",
    }


def _snapshot_role(
    store: Store,
    run_id: str,
    case_id: str,
    role: str,
    messages: list[Message],
    variant: str = "direct",
) -> dict[str, Any]:
    snapshot = messages_snapshot(messages)
    store.save_v1_prompt_snapshot(
        run_id,
        case_id,
        role,
        variant,
        snapshot["sha256"],
        canonical_json(snapshot),
    )
    return snapshot


def _check_request_bound(
    config: Config,
    request: StageRequest,
    *,
    case_id: str,
) -> None:
    try:
        check_v1_context_bound(request, config)
    except ProviderError as exc:
        raise V1RunFailure(exc.error_class, exc.message) from None


def _request_catalog_pairs_content(messages: list[Message]) -> list[str] | None:
    for message in messages:
        if message.role != "user":
            continue
        try:
            data = json.loads(message.content)
        except Exception:  # noqa: BLE001
            continue
        candidates: list[Any] = [data]
        if isinstance(data, dict):
            if "public_input" in data:
                candidates.append(data["public_input"])
            if "public" in data:
                candidates.append(data["public"])
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            catalog = candidate.get("catalog")
            if isinstance(catalog, dict) and isinstance(catalog.get("pairs"), list):
                return list(catalog["pairs"])
    return None


async def _call_role(
    dispatcher: _Dispatcher,
    store: Store,
    run_id: str,
    case_id: str,
    stage: str,
    request: StageRequest,
    config: Config,
    snapshots: dict[str, dict[str, Any]],
    *,
    variant: str = "direct",
    snapshot_key: str | None = None,
    catalog_restriction: Any | None = None,
    expected_catalog_pairs: list[str] | None = None,
) -> tuple[_StageOutcome, str]:
    serialized_pairs = _request_catalog_pairs_content(request.messages)
    if serialized_pairs is None and expected_catalog_pairs is not None:
        raise V1RunFailure(
            "catalog_invalid",
            f"case {case_id!r}: serialized request is missing catalog.pairs",
        )
    if serialized_pairs is not None:
        report = validate_catalog_pairs(
            serialized_pairs,
            case_id=case_id,
            restriction=catalog_restriction,
        )
        if not report.ok:
            from qwen_sg.v1_planner_guide import V1CatalogValidationError

            raise V1RunFailure(
                "catalog_invalid", str(V1CatalogValidationError(report))
            )
        if expected_catalog_pairs is not None and set(serialized_pairs) != set(
            expected_catalog_pairs
        ):
            missing = sorted(set(expected_catalog_pairs) - set(serialized_pairs))
            unexpected = sorted(set(serialized_pairs) - set(expected_catalog_pairs))
            raise V1RunFailure(
                "catalog_request_mismatch",
                f"case {case_id!r}: serialized catalog pairs differ from public input; "
                f"missing={missing}; unexpected={unexpected}",
            )
    _assert_public_messages(request.messages)
    snapshots[snapshot_key or stage] = _snapshot_role(
        store, run_id, case_id, stage, request.messages, variant
    )
    _check_request_bound(config, request, case_id=case_id)
    outcome = await dispatcher.call_stage(case_id, request)
    return outcome, outcome.result.text.strip()


_SAFE_CHECK_CODE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")


def _safe_public_check_code(value: Any, fallback: str = "PROGRAM_CHECK_REJECTED") -> str:
    text = str(value or "").strip()
    if not _SAFE_CHECK_CODE_RE.fullmatch(text):
        return fallback
    low = text.casefold()
    if any(
        marker in low
        for marker in (
            "ignore", "instruction", "expected", "hidden", "closed",
            "secret", "token", "prompt",
        )
    ):
        return fallback
    return text


def _program_check_public_diagnostics(
    answer: V1Answer,
    issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sanitized public diagnostics for repair; never forwards raw checker text."""
    nodes = answer.node_map() if isinstance(answer, V1Ready) else {}
    out: list[dict[str, Any]] = []
    for index, item in enumerate(issues or []):
        code = _safe_public_check_code(item.get("code"))
        raw_node = item.get("node_id")
        node = nodes.get(raw_node) if isinstance(raw_node, str) else None
        node_label = _safe_public_check_code(node.id, "") if node is not None else ""
        action = (
            _safe_public_check_code(getattr(node, "action", None), "")
            if node is not None
            else ""
        )
        target = (
            _safe_public_check_code(getattr(node, "target", None), "")
            if node is not None
            else ""
        )
        out.append(
            {
                "code": code,
                "path": ["program_check", index],
                "message": (
                    "Независимая проверка графа отклонила ответ по публичным "
                    f"условиям (код={code}, узел={node_label or '-'}, "
                    f"действие={action or '-'}, цель={target or '-'}); "
                    "нарушение инварианта: граф должен выполнять публичную цель "
                    "без недоказанных шагов и опасных действий; направление "
                    "исправления: исправь указанный узел или переход и верни "
                    "полный граф по публичному входу."
                ),
            }
        )
    if not out:
        out.append(
            {
                "code": "PROGRAM_CHECK_REJECTED",
                "path": ["program_check", 0],
                "message": (
                    "Независимая проверка графа отклонила ответ; исправь граф "
                    "по публичному входу и верни полный JSON."
                ),
            }
        )
    return sanitize_public_diagnostics(out)


def _task_check_public_diagnostics(
    issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for index, item in enumerate(issues or []):
        code = _safe_public_check_code(item.get("code"), "TASK_CHECK_REJECTED")
        out.append(
            {
                "code": code,
                "path": ["task_check", index],
                "message": (
                    "Независимая проверка формулировки отклонила задание по "
                    f"публичным условиям (код={code}); нарушение инварианта: "
                    "просьба должна сохранять публичные факты, цель, ограничения "
                    "и семейство без выдуманных или противоречащих деталей; "
                    "направление исправления: переформулируй задание по публичному "
                    "входу и верни один объект с полем instruction."
                ),
            }
        )
    if not out:
        out.append(
            {
                "code": "TASK_CHECK_REJECTED",
                "path": ["task_check", 0],
                "message": (
                    "Независимая проверка формулировки отклонила задание; "
                    "переформулируй его по публичному входу."
                ),
            }
        )
    return sanitize_public_diagnostics(out)


def _diagnostic_dicts(records: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for record in records:
        item = record.model_dump(mode="json") if hasattr(record, "model_dump") else dict(record)
        out.append(item)
    return out


def _save_case_diagnostics(
    store: Store,
    run_id: str,
    *,
    case_id: str,
    family: str,
    stage: str,
    attempt: int,
    records: list[Any],
) -> None:
    items = _diagnostic_dicts(records)
    for item in items:
        item.setdefault("case_id", case_id)
        item.setdefault("family", family)
        item.setdefault("stage", stage)
        item.setdefault("attempt", max(1, int(attempt)))
    if items:
        store.save_v1_diagnostics(
            run_id, case_id, stage, max(1, int(attempt)), items
        )


def _attempt_row(
    store: Store, run_id: str, case_id: str, stage: str, attempt: int | None
) -> dict[str, Any] | None:
    if attempt is None:
        return None
    for row in store.attempts_for_case(run_id, case_id):
        if row.get("stage") == stage and int(row.get("attempt") or 0) == int(attempt):
            return row
    return None


def _save_program_version(
    store: Store,
    run_id: str,
    case_id: str,
    *,
    request: StageRequest,
    outcome: _StageOutcome | None,
    attempt: int,
    variant: str,
    status: str,
    answer_json: str | None = None,
    raw_text: str | None = None,
    verification: dict[str, Any] | None = None,
    snapshot_sha256: str | None = None,
) -> None:
    attempt_row = _attempt_row(store, run_id, case_id, "program", attempt)
    store.save_v1_program_version(
        run_id,
        case_id,
        attempt,
        request_hash=request.request_key(),
        variant=variant,
        status=status,
        answer_json=answer_json,
        raw_text=raw_text,
        verification=verification,
        cost_usd=(attempt_row or {}).get("cost_usd"),
        tokens=(attempt_row or {}).get("tokens"),
        estimate=bool((attempt_row or {}).get("estimate")),
        prompt_snapshot_sha256=snapshot_sha256,
    )


def _program_attempt_count(store: Store, run_id: str, case_id: str) -> int:
    return sum(
        1
        for row in store.attempts_for_case(run_id, case_id)
        if row.get("stage") == "program"
        and row.get("status") not in {"aborted", "reserved"}
    )


def _rationale_attempt_count(
    store: Store, run_id: str, case_id: str, stage: str = "rationale"
) -> int:
    return sum(
        1
        for row in store.attempts_for_case(run_id, case_id)
        if row.get("stage") == stage
        and row.get("status") not in {"aborted", "reserved"}
    )


def _prior_repair_count(
    store: Store,
    run_id: str,
    case_id: str,
    *,
    role: str,
    variant_prefix: str,
) -> int:
    variants: set[str] = set()
    for row in store.v1_prompt_snapshots_for_case(run_id, case_id):
        if row.get("role") != role:
            continue
        variant = str(row.get("variant") or "")
        if variant.startswith(variant_prefix):
            variants.add(variant)
    if role == "program":
        for row in store.v1_program_versions_for_case(run_id, case_id):
            variant = str(row.get("variant") or "")
            if variant.startswith(variant_prefix):
                variants.add(variant)
    return len(variants)


def _graph_sha(answer: Any, canonical: str | None = None) -> str:
    text = canonical if canonical is not None else canonical_v1_json(answer)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assert_public_messages(messages: list[Message]) -> None:
    assert_no_closed_leak(messages=messages)


def _record_reject(
    store: Store,
    run_id: str,
    scenario: V1Scenario,
    *,
    public_json: str,
    answer_status: str | None,
    answer_json: str | None,
    program_json: str | None,
    reason: str,
    checks: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    meta: dict[str, Any],
    profile_version: str,
    profile_hash: str,
) -> None:
    store.finalize_v1_case(
        run_id,
        scenario.id,
        group_id=scenario.group_id,
        episode_id=scenario.episode_id,
        family=scenario.family,
        status="rejected",
        reason=reason,
        public_json=public_json,
        answer_status=answer_status,
        answer_json=answer_json,
        program_json=program_json,
        rationale=None,
        traces=traces,
        checks=checks,
        patterns=list(scenario.patterns),
        test_only=bool(scenario.test_only),
        operation=scenario.operation,
        secondary_family=None,
        meta=meta,
        profile_version=profile_version,
        profile_hash=profile_hash,
        parent_case_id=scenario.parent_case_id,
        source_trace_id=scenario.source_trace_id,
        split=scenario.meta.get("split"),
        mode=scenario.public.mode,
        vocabulary=scenario.public.catalog.vocabulary,
        rules_version=PREFERENCE_RULES_VERSION,
        preference={
            "rules_version": PREFERENCE_RULES_VERSION,
            "prompt_set_hash": prompt_set_hash(),
            "vocabulary": scenario.public.catalog.vocabulary,
            "guide_version": GUIDE_VERSION,
            "guide_hash": v1_planner_guide_hash(),
            "catalog_restriction": (
                scenario.catalog_restriction.model_dump(mode="json")
                if scenario.catalog_restriction is not None
                else None
            ),
        },
        hidden_checks=meta.get("hidden_checks"),
    )


def _run_closed_traces(
    scenario: V1Scenario,
    answer: V1Answer,
    public: Any,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    from qwen_sg.v1_assurance import run_closed_traces

    if not isinstance(answer, V1Ready):
        hidden = {
            "expected_status": scenario.status,
            "expected_reason": scenario.expected_reason,
            "expected_question": scenario.expected_question,
            "closed_events": [
                event.model_dump(mode="json") for event in scenario.closed_events
            ],
        }
        return [], [], hidden
    return run_closed_traces(scenario, answer, public)


def _check_continuation_link(
    store: Store,
    run_id: str,
    scenario: V1Scenario,
    case_public: Any,
    split: str,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify that an accepted parent replan transition matches this child.

    A continuation whose parent is rejected is still allowed as a separately
    marked prepared continuation, never as a complete accepted pair.
    """
    if not scenario.parent_case_id:
        return True, [], {}
    parent_row = store.get_case(run_id, scenario.parent_case_id)
    if parent_row is None or parent_row.get("status") != "accepted":
        return True, [], {
            "pair_status": "prepared_continuation",
            "parent_accepted": False,
            "full_pair": False,
            "pair_reason": "parent_not_accepted",
        }
    if not parent_row.get("answer_json") or not parent_row.get("public_json"):
        return False, ["parent_answer_missing"], {"pair_status": "invalid_parent"}
    try:
        parent_public = parse_v1_public(json.loads(parent_row["public_json"]))
        parent_answer = parse_v1_answer(parent_row["answer_json"])
    except Exception as exc:  # noqa: BLE001
        return False, [f"parent_parse_error:{type(exc).__name__}"], {}
    if not isinstance(parent_answer, V1Ready):
        return False, ["parent_not_ready_graph"], {}
    parent_trace = None
    for trace_row in store.traces_for_case(run_id, scenario.parent_case_id):
        try:
            payload = json.loads(trace_row.get("payload_json") or "{}")
        except Exception:  # noqa: BLE001
            payload = {}
        if payload.get("closed_event") != "confirmed_replacement":
            continue
        trace_data = payload.get("trace")
        if not isinstance(trace_data, dict):
            continue
        try:
            from qwen_sg.v1_runtime import V1Trace

            candidate = V1Trace.model_validate(trace_data)
        except Exception:  # noqa: BLE001
            continue
        if candidate.terminal == "replan":
            parent_trace = candidate
            break
    if parent_trace is None:
        return False, ["parent_replan_trace_missing"], {}
    link = validate_replan_continuation(
        parent_answer,
        parent_public,
        parent_trace,
        case_public,
        parent_case_id=str(parent_row["case_id"]),
        continuation_case_id=scenario.id,
        parent_group_id=str(parent_row.get("group_id") or ""),
        continuation_group_id=scenario.group_id,
        parent_episode_id=str(parent_row.get("episode_id") or ""),
        continuation_episode_id=scenario.episode_id,
        parent_split=str(parent_row.get("split") or split),
        continuation_split=split,
    )
    meta = {
        "pair_status": "complete_pair" if link.ok else "link_failed",
        "parent_accepted": True,
        "full_pair": bool(link.ok),
        "link_errors": list(link.errors),
        "link_checked": link.checked,
    }
    return link.ok, list(link.errors), meta


async def _process_v1_scenario(
    scenario: V1Scenario,
    *,
    split: str,
    config: Config,
    store: Store,
    run_id: str,
    dispatcher: _Dispatcher,
    profile_version: str,
    profile_hash: str,
) -> None:
    max_attempts = config.budget.max_attempts_per_stage
    max_repairs = config.budget.max_program_repairs
    public = scenario.public
    meta: dict[str, Any] = {
        "split": split,
        "episode_id": scenario.episode_id,
        "parent_case_id": scenario.parent_case_id,
        "source_trace_id": scenario.source_trace_id,
        "operation": scenario.operation,
        "expected_status": scenario.status,
        "expected_reason": scenario.expected_reason,
        "expected_question": scenario.expected_question,
        "closed_events": [event.model_dump(mode="json") for event in scenario.closed_events],
        "contract_version": "v1",
        "profile_version": profile_version,
        "profile_hash": profile_hash,
        "vocabulary": public.catalog.vocabulary,
        "rules_version": PREFERENCE_RULES_VERSION,
        "guide_version": GUIDE_VERSION,
        "guide_hash": v1_planner_guide_hash(),
        "catalog_restriction": (
            scenario.catalog_restriction.model_dump(mode="json")
            if scenario.catalog_restriction is not None
            else None
        ),
    }
    snapshots: dict[str, dict[str, Any]] = {}
    checks: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    public_json_current = canonical_json(public.public_dict())

    def reject(reason: str, *, answer_status: str | None = None,
               answer_json: str | None = None, program_json: str | None = None) -> None:
        _record_reject(
            store,
            run_id,
            scenario,
            public_json=public_json_current,
            answer_status=answer_status,
            answer_json=answer_json,
            program_json=program_json,
            reason=reason,
            checks=checks,
            traces=traces,
            meta=meta,
            profile_version=profile_version,
            profile_hash=profile_hash,
        )

    def save_compat_diagnostics(
        report: Any, *, attempt: int
    ) -> str:
        records = [
            {
                "case_id": scenario.id,
                "family": scenario.family,
                "stage": "task_check",
                "attempt": max(1, int(attempt)),
                "artifact": "task_compatibility",
                "code": issue.code,
                "path": ["task_check", *issue.path],
                "message": issue.message
                + (f": {issue.evidence}" if issue.evidence else ""),
            }
            for issue in report.issues
        ]
        _save_case_diagnostics(
            store,
            run_id,
            case_id=scenario.id,
            family=scenario.family,
            stage="task_check",
            attempt=max(1, int(attempt)),
            records=records,
        )
        return str(report.issues[0].code)

    # Protected prompt examples and demonstrations (and label-stripped
    # derivatives) are never accepted into a generated corpus.
    from qwen_sg.v1_corpus import protected_sample_reason

    protected_reason = protected_sample_reason(public)
    if protected_reason is not None:
        reject(f"protected_sample_leak:{protected_reason}")
        return

    # Exact profile / explicitly marked restricted catalog check before any role.
    catalog_report = validate_public_catalog(
        public,
        case_id=scenario.id,
        restriction=scenario.catalog_restriction,
    )
    if not catalog_report.ok:
        constructed = catalog_report.model_dump(mode="json")
        _save_case_diagnostics(
            store,
            run_id,
            case_id=scenario.id,
            family=scenario.family,
            stage="input_check",
            attempt=1,
            records=[
                {
                    "case_id": scenario.id,
                    "family": scenario.family,
                    "stage": "input_check",
                    "attempt": 1,
                    "artifact": "catalog_validation",
                    "code": issue.code,
                    "path": ["input_check", *issue.path],
                    "message": issue.message,
                }
                for issue in catalog_report.issues
            ],
        )
        reject("catalog_invalid")
        return

    # Structural input contradiction/reachability check before any paid role.
    if scenario.status == "ready":
        pre_report = validate_task_compatibility(
            public, allowed_family=scenario.family
        )
        if not pre_report.ok:
            first = pre_report.issues[0]
            records = [
                {
                    "case_id": scenario.id,
                    "family": scenario.family,
                    "stage": "input_check",
                    "attempt": 1,
                    "artifact": "task_compatibility",
                    "code": issue.code,
                    "path": ["input_check", *issue.path],
                    "message": issue.message,
                }
                for issue in pre_report.issues
            ]
            _save_case_diagnostics(
                store,
                run_id,
                case_id=scenario.id,
                family=scenario.family,
                stage="input_check",
                attempt=1,
                records=records,
            )
            reject(str(first.code))
            return

    # 1/2. task + task_check (skipped for replan continuation).
    # A public contradiction detected by task_check or the deterministic
    # compatibility check triggers a bounded task rewrite with sanitized
    # public diagnostics and a fresh task_check before any program call.
    case_public = public
    if public.mode == "initial":
        fields = _task_fields(public, scenario)
        task_round = 0
        previous_task_instruction: str | None = None
        previous_task_diags: list[dict[str, Any]] = []
        while True:
            if _rationale_attempt_count(store, run_id, scenario.id, "task") >= max_attempts:
                reject("task_attempts_exhausted")
                return
            if previous_task_instruction is None:
                task_request = StageRequest(
                    stage="task", messages=render_task(fields)
                )
                task_variant = "direct"
                task_snapshot_key = "task"
            else:
                task_request = StageRequest(
                    stage="task",
                    messages=render_task_repair(
                        fields,
                        previous_task_instruction,
                        previous_task_diags,
                    ),
                )
                task_variant = f"task-repair-{task_round}"
                task_snapshot_key = f"task:repair-{task_round}"
            task_outcome, task_text = await _call_role(
                dispatcher, store, run_id, scenario.id, "task",
                task_request, config, snapshots,
                variant=task_variant,
                snapshot_key=task_snapshot_key,
                catalog_restriction=scenario.catalog_restriction,
                expected_catalog_pairs=list(case_public.catalog.pairs),
            )
            try:
                task_data = parse_task_output(task_text)
            except Exception as exc:  # noqa: BLE001
                _mark_attempt(store, run_id, scenario.id, "task", task_outcome,
                              f"invalid_task:{type(exc).__name__}")
                reject(f"invalid_task:{type(exc).__name__}")
                return
            instruction = task_data["instruction"]
            try:
                case_public = parse_v1_public(
                    {**public.public_dict(), "instruction": instruction}
                )
            except Exception as exc:  # noqa: BLE001
                _mark_attempt(store, run_id, scenario.id, "task", task_outcome,
                              "invalid_instruction_payload")
                reject("invalid_instruction_payload")
                return
            public_json_current = canonical_json(case_public.public_dict())
            if _rationale_attempt_count(store, run_id, scenario.id, "task_check") >= max_attempts:
                reject("task_check_attempts_exhausted")
                return
            check_request = StageRequest(
                stage="task_check",
                messages=render_task_check(
                    fields,
                    instruction,
                    catalog=case_public.catalog.model_dump(mode="json"),
                ),
            )
            check_variant = (
                "direct" if task_round == 0 else f"task-check-{task_round}"
            )
            check_snapshot_key = (
                "task_check"
                if task_round == 0
                else f"task_check:repair-{task_round}"
            )
            check_outcome, check_text = await _call_role(
                dispatcher, store, run_id, scenario.id, "task_check",
                check_request, config, snapshots,
                variant=check_variant,
                snapshot_key=check_snapshot_key,
                catalog_restriction=scenario.catalog_restriction,
                expected_catalog_pairs=list(case_public.catalog.pairs),
            )
            try:
                task_check = parse_check_output(check_text)
            except Exception as exc:  # noqa: BLE001
                _mark_attempt(store, run_id, scenario.id, "task_check", check_outcome,
                              f"invalid_task_check:{type(exc).__name__}")
                reject(f"invalid_task_check:{type(exc).__name__}")
                return
            checks = [
                item for item in checks if item.get("check_id") != "task_check"
            ]
            checks.append(
                {
                    "check_id": "task_check",
                    "passed": bool(task_check["accept"]),
                    "payload_json": canonical_json(task_check),
                }
            )
            diag_code: str | None = None
            public_diags: list[dict[str, Any]] = []
            if not task_check["accept"]:
                attempt = check_outcome.attempt or 1
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="task_check",
                    attempt=attempt,
                    records=check_result_diagnostics(
                        case_id=scenario.id,
                        family=scenario.family,
                        stage="task_check",
                        attempt=attempt,
                        artifact="task_check",
                        issues=[
                            {
                                "code": item["code"],
                                "path": ["issue", index],
                                "message": item["evidence"],
                                "node_id": item.get("node_id"),
                            }
                            for index, item in enumerate(task_check["issues"])
                        ],
                    ),
                )
                _mark_attempt(store, run_id, scenario.id, "task_check", check_outcome,
                              "task_check_rejected")
                _mark_attempt(store, run_id, scenario.id, "task", task_outcome,
                              "task_check_rejected")
                diag_code = "task_check_rejected"
                public_diags = _task_check_public_diagnostics(
                    list(task_check["issues"])
                )
            else:
                compatibility = validate_task_compatibility(
                    case_public, allowed_family=scenario.family
                )
                if not compatibility.ok:
                    code = save_compat_diagnostics(
                        compatibility, attempt=check_outcome.attempt or 1
                    )
                    _mark_attempt(store, run_id, scenario.id, "task_check", check_outcome, code)
                    _mark_attempt(store, run_id, scenario.id, "task", task_outcome, code)
                    diag_code = code
                    public_diags = sanitize_public_diagnostics(
                        [
                            {
                                "code": issue.code,
                                "path": ["task_check", *issue.path],
                                "message": issue.message,
                            }
                            for issue in compatibility.issues
                        ]
                    )
                else:
                    break
            can_retry = (
                _rationale_attempt_count(store, run_id, scenario.id, "task")
                < max_attempts
                and _rationale_attempt_count(
                    store, run_id, scenario.id, "task_check"
                )
                < max_attempts
            )
            if can_retry:
                previous_task_instruction = instruction
                previous_task_diags = public_diags
                task_round += 1
                continue
            reject(diag_code or "task_check_rejected")
            return
        meta["task_repairs"] = task_round
    else:
        compatibility = validate_task_compatibility(
            case_public, allowed_family=scenario.family
        )
        if not compatibility.ok:
            code = save_compat_diagnostics(compatibility, attempt=1)
            reject(code)
            return

    # 3. program strict output + static graph + closed traces (with limited
    # public-validator repair).  Hidden causes never trigger a repair.
    vocab, _ = load_v1_vocabulary(config)
    answer: V1Answer | None = None
    program_outcome: _StageOutcome | None = None
    program_canonical: str | None = None
    repairs_used = _prior_repair_count(
        store,
        run_id,
        scenario.id,
        role="program",
        variant_prefix="repair-",
    )
    mode = "initial"
    previous_answer: Any = None
    previous_diags: list[dict[str, Any]] = []
    while True:
        if _program_attempt_count(store, run_id, scenario.id) >= max_attempts:
            reason = (
                "program_attempts_exhausted_after_repair"
                if repairs_used
                else "program_attempts_exhausted"
            )
            reject(
                reason,
                answer_status=getattr(answer, "status", None),
                answer_json=program_canonical,
                program_json=program_canonical,
            )
            return
        if mode == "initial":
            program_request = StageRequest(
                stage="program",
                messages=render_program(case_public, vocabulary=vocab, variant="direct"),
            )
            variant = "direct"
            snapshot_key = "program"
        else:
            repair_index = repairs_used
            program_request = StageRequest(
                stage="program",
                messages=render_program_repair(
                    case_public,
                    previous_answer,
                    previous_diags,
                    vocabulary=vocab,
                    variant="direct",
                ),
            )
            variant = f"repair-{repair_index}"
            snapshot_key = f"program:repair-{repair_index}"
            try:
                _check_request_bound(
                    config, program_request, case_id=scenario.id
                )
            except V1RunFailure as failure:
                if failure.error_class != "context_overflow":
                    raise
                attempt_guard = _program_attempt_count(store, run_id, scenario.id) + 1
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program_repair",
                    attempt=attempt_guard,
                    records=[
                        {
                            "case_id": scenario.id,
                            "family": scenario.family,
                            "stage": "program_repair",
                            "attempt": attempt_guard,
                            "artifact": "repair_guard",
                            "code": "repair_context_overflow",
                            "path": ["program", "request"],
                            "message": failure.message,
                        }
                    ],
                )
                reject(
                    "repair_context_overflow",
                    answer_status=getattr(answer, "status", None),
                    answer_json=program_canonical,
                    program_json=program_canonical,
                )
                return
        program_outcome, program_text = await _call_role(
            dispatcher, store, run_id, scenario.id, "program",
            program_request, config, snapshots,
            variant=variant, snapshot_key=snapshot_key,
            catalog_restriction=scenario.catalog_restriction,
            expected_catalog_pairs=list(case_public.catalog.pairs),
        )
        attempt_no = program_outcome.attempt or _program_attempt_count(
            store, run_id, scenario.id
        )
        snapshot_sha = snapshots.get(snapshot_key, {}).get("sha256")
        try:
            parsed, _ = parse_program_output(program_text, variant="direct")
        except Exception as exc:  # noqa: BLE001
            code = f"invalid_program:{type(exc).__name__}"
            _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
            parse_diags = [
                {
                    "code": "INVALID_PROGRAM_JSON",
                    "path": ["program"],
                    "message": (
                        "Ответ не является допустимым JSON-объектом v1; "
                        "верни один полный объект по схеме."
                    ),
                }
            ]
            _save_case_diagnostics(
                store,
                run_id,
                case_id=scenario.id,
                family=scenario.family,
                stage="program",
                attempt=attempt_no,
                records=[
                    {
                        "case_id": scenario.id,
                        "family": scenario.family,
                        "stage": "program",
                        "attempt": attempt_no,
                        "artifact": "program_parse",
                        "code": parse_diags[0]["code"],
                        "path": parse_diags[0]["path"],
                        "message": parse_diags[0]["message"],
                    }
                ],
            )
            _save_program_version(
                store,
                run_id,
                scenario.id,
                request=program_request,
                outcome=program_outcome,
                attempt=attempt_no,
                variant=variant,
                status="invalid_program",
                raw_text=program_text,
                verification={
                    "parse_error": type(exc).__name__,
                    "repair_source": "public_parse_validation",
                },
                snapshot_sha256=snapshot_sha,
            )
            can_repair = (
                repairs_used < max_repairs
                and _program_attempt_count(store, run_id, scenario.id)
                < max_attempts
            )
            if can_repair:
                # Latest raw output is passed as inert data to the next
                # request; the previous diagnostics are never stale.
                previous_answer = program_text
                previous_diags = parse_diags
                repairs_used += 1
                mode = "repair"
                continue
            reason = (
                "invalid_program_after_repair"
                if repairs_used
                else "invalid_program"
            )
            reject(
                reason,
                answer_status=getattr(answer, "status", None),
                answer_json=program_canonical,
                program_json=program_canonical,
            )
            return
        answer = parsed
        canonical = canonical_v1_json(answer)
        program_canonical = canonical
        if answer.status != scenario.status:
            code = "answer_status_mismatch"
            _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
            _save_program_version(
                store,
                run_id,
                scenario.id,
                request=program_request,
                outcome=program_outcome,
                attempt=attempt_no,
                variant=variant,
                status="answer_status_mismatch",
                answer_json=canonical,
                raw_text=program_text,
                verification={
                    "public_validator_issue": False,
                    "repair_forbidden": "hidden_expected_status",
                },
                snapshot_sha256=snapshot_sha,
            )
            reject(
                code,
                answer_status=answer.status,
                answer_json=canonical,
                program_json=canonical,
            )
            return
        if isinstance(answer, V1Blocked):
            basis = validate_blocked_reason_public(case_public, answer.reason)
            if not basis.ok:
                code = "blocked_reason_mismatch:" + basis.code
                _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
                _save_program_version(
                    store, run_id, scenario.id, request=program_request,
                    outcome=program_outcome, attempt=attempt_no, variant=variant,
                    status="blocked_reason_mismatch", answer_json=canonical,
                    raw_text=program_text,
                    verification={
                        "public_basis_check": basis.code,
                        "categories": basis.categories,
                        "matched_categories": basis.matched_categories,
                    },
                    snapshot_sha256=snapshot_sha,
                )
                reject(code, answer_status=answer.status, answer_json=canonical)
                return
        if isinstance(answer, V1ClarificationRequired):
            basis = validate_clarification_question_public(
                case_public, answer.question
            )
            if not basis.ok:
                code = "clarification_question_mismatch:" + basis.code
                _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
                _save_program_version(
                    store, run_id, scenario.id, request=program_request,
                    outcome=program_outcome, attempt=attempt_no, variant=variant,
                    status="clarification_question_mismatch", answer_json=canonical,
                    raw_text=program_text,
                    verification={
                        "public_basis_check": basis.code,
                        "categories": basis.categories,
                        "matched_categories": basis.matched_categories,
                    },
                    snapshot_sha256=snapshot_sha,
                )
                reject(code, answer_status=answer.status, answer_json=canonical)
                return
        if isinstance(answer, V1Ready):
            graph_report = validate_graph(answer, case_public, vocab=vocab)
            checks.append(
                {
                    "check_id": "graph_static",
                    "passed": graph_report.valid,
                    "payload_json": canonical_json(graph_report.model_dump(mode="json")),
                }
            )
            if not graph_report.valid:
                codes = [issue.code for issue in graph_report.issues]
                code = "graph_invalid:" + ",".join(codes)
                records = graph_report_diagnostics(
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program",
                    attempt=attempt_no,
                    report=graph_report,
                    artifact="graph_static",
                )
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program",
                    attempt=attempt_no,
                    records=records,
                )
                _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
                _save_program_version(
                    store,
                    run_id,
                    scenario.id,
                    request=program_request,
                    outcome=program_outcome,
                    attempt=attempt_no,
                    variant=variant,
                    status="graph_invalid",
                    answer_json=canonical,
                    raw_text=program_text,
                    verification={
                        "valid": False,
                        "codes": codes,
                        "issue_count": len(graph_report.issues),
                    },
                    snapshot_sha256=snapshot_sha,
                )
                can_repair = (
                    repairs_used < max_repairs
                    and _program_attempt_count(store, run_id, scenario.id) < max_attempts
                )
                if can_repair:
                    previous_answer = answer.model_dump(mode="json")
                    previous_diags = [
                        {
                            "code": issue.code,
                            "path": list(issue.path),
                            "message": issue.message,
                        }
                        for issue in graph_report.issues
                    ]
                    repairs_used += 1
                    mode = "repair"
                    continue
                if repairs_used > 0:
                    reason = "graph_invalid_after_repair:" + ",".join(codes)
                elif max_repairs > 0 and _program_attempt_count(store, run_id, scenario.id) >= max_attempts:
                    reason = "program_attempts_exhausted:" + ",".join(codes)
                else:
                    reason = code
                reject(
                    reason,
                    answer_status=answer.status,
                    answer_json=canonical,
                    program_json=canonical,
                )
                return
            # Public/open simulations run before the independent closed exam.
            # Only public diagnostics from these checks may feed a repair.
            open_records, open_failures, open_report = _run_open_simulations(
                scenario, answer, case_public
            )
            meta["open_checks"] = open_report
            if open_failures:
                code = "open_checks_failed:" + "|".join(open_failures)
                _mark_attempt(
                    store, run_id, scenario.id, "program", program_outcome, code
                )
                public_diags = sanitize_public_diagnostics(
                    list(open_report.get("diagnostics") or [])
                )
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program",
                    attempt=max(1, int(attempt_no)),
                    records=[
                        {
                            "case_id": scenario.id,
                            "family": scenario.family,
                            "stage": "program",
                            "attempt": max(1, int(attempt_no)),
                            "artifact": "open_simulations",
                            "code": item["code"],
                            "path": item["path"],
                            "message": item["message"],
                        }
                        for item in public_diags
                    ],
                )
                _save_program_version(
                    store,
                    run_id,
                    scenario.id,
                    request=program_request,
                    outcome=program_outcome,
                    attempt=attempt_no,
                    variant=variant,
                    status="open_checks_failed",
                    answer_json=canonical,
                    raw_text=program_text,
                    verification={
                        "open_checks_passed": False,
                        "open_failure_count": len(open_failures),
                        "open_failures": list(open_failures),
                        "repair_source": "public_open_simulation",
                    },
                    snapshot_sha256=snapshot_sha,
                )
                can_repair = (
                    repairs_used < max_repairs
                    and _program_attempt_count(store, run_id, scenario.id)
                    < max_attempts
                )
                if can_repair:
                    previous_answer = answer.model_dump(mode="json")
                    previous_diags = public_diags or [
                        {
                            "code": "OPEN_SIMULATION_FAILED",
                            "path": ["open_checks", 0],
                            "message": "Открытая проверка графа не прошла; исправь граф.",
                        }
                    ]
                    repairs_used += 1
                    mode = "repair"
                    continue
                reason = (
                    "open_checks_failed_after_repair:" + "|".join(open_failures)
                    if repairs_used
                    else code
                )
                reject(
                    reason,
                    answer_status=answer.status,
                    answer_json=canonical,
                    program_json=canonical,
                )
                return
            # Independent public program check runs before the final closed
            # exam.  Repairable public issues are forwarded only as sanitized
            # structured diagnostics; every repaired version gets its own
            # fresh independent check call.
            program_check_request = StageRequest(
                stage="program_check",
                messages=render_program_check(
                    case_public, answer, capability_rules=vocab.public_payload()
                ),
            )
            pcheck_variant = (
                "direct" if variant == "direct" else f"program-check-{repairs_used}"
            )
            pcheck_snapshot_key = (
                "program_check"
                if variant == "direct"
                else f"program_check:repair-{repairs_used}"
            )
            check_outcome, check_text = await _call_role(
                dispatcher, store, run_id, scenario.id, "program_check",
                program_check_request, config, snapshots,
                variant=pcheck_variant,
                snapshot_key=pcheck_snapshot_key,
                catalog_restriction=scenario.catalog_restriction,
                expected_catalog_pairs=list(case_public.catalog.pairs),
            )
            try:
                program_check = parse_check_output(check_text)
            except Exception as exc:  # noqa: BLE001
                code = f"invalid_program_check:{type(exc).__name__}"
                _mark_attempt(
                    store, run_id, scenario.id, "program_check",
                    check_outcome, code,
                )
                _save_program_version(
                    store, run_id, scenario.id, request=program_request,
                    outcome=program_outcome, attempt=attempt_no, variant=variant,
                    status="invalid_program_check", answer_json=canonical,
                    raw_text=program_text,
                    verification={"program_check_passed": False, "error": code},
                    snapshot_sha256=snapshot_sha,
                )
                reject(
                    code,
                    answer_status=answer.status,
                    answer_json=canonical,
                    program_json=canonical,
                )
                return
            checks = [
                item for item in checks if item.get("check_id") != "program_check"
            ]
            checks.append(
                {
                    "check_id": "program_check",
                    "passed": bool(program_check["accept"]),
                    "payload_json": canonical_json(program_check),
                }
            )
            if not program_check["accept"]:
                check_attempt = check_outcome.attempt or 1
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program_check",
                    attempt=check_attempt,
                    records=check_result_diagnostics(
                        case_id=scenario.id,
                        family=scenario.family,
                        stage="program_check",
                        attempt=check_attempt,
                        artifact="program_check",
                        issues=[
                            {
                                "code": item["code"],
                                "path": ["issue", index],
                                "message": item["evidence"],
                                "node_id": item.get("node_id"),
                            }
                            for index, item in enumerate(program_check["issues"])
                        ],
                    ),
                )
                public_diags = _program_check_public_diagnostics(
                    answer, list(program_check["issues"])
                )
                _save_program_version(
                    store, run_id, scenario.id, request=program_request,
                    outcome=program_outcome, attempt=attempt_no, variant=variant,
                    status="program_check_rejected", answer_json=canonical,
                    raw_text=program_text,
                    verification={
                        "valid": True,
                        "open_checks_passed": True,
                        "program_check_passed": False,
                        "public_check_codes": [item["code"] for item in public_diags],
                    },
                    snapshot_sha256=snapshot_sha,
                )
                _mark_attempt(
                    store, run_id, scenario.id, "program", program_outcome,
                    "program_check_rejected",
                )
                _mark_attempt(
                    store, run_id, scenario.id, "program_check",
                    check_outcome, "program_check_rejected",
                )
                can_repair = (
                    repairs_used < max_repairs
                    and _program_attempt_count(store, run_id, scenario.id)
                    < max_attempts
                )
                if can_repair:
                    previous_answer = answer.model_dump(mode="json")
                    previous_diags = public_diags
                    repairs_used += 1
                    mode = "repair"
                    continue
                reject(
                    "program_check_rejected_after_repair"
                    if repairs_used
                    else "program_check_rejected",
                    answer_status=answer.status,
                    answer_json=canonical,
                    program_json=canonical,
                )
                return
            traces, trace_failures, hidden = _run_closed_traces(
                scenario, answer, case_public
            )
            meta["hidden_checks"] = hidden
            if trace_failures:
                code = "trace_failed:" + "|".join(trace_failures)
                _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
                trace_diagnostics = [
                    {
                        "case_id": scenario.id,
                        "family": scenario.family,
                        "stage": "program",
                        "attempt": max(1, int(attempt_no)),
                        "artifact": "closed_traces",
                        "code": "trace_failed",
                        "path": ["closed_traces", trace_index],
                        "message": message,
                    }
                    for trace_index, message in enumerate(trace_failures)
                ]
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program",
                    attempt=max(1, int(attempt_no)),
                    records=trace_diagnostics,
                )
                _save_program_version(
                    store, run_id, scenario.id, request=program_request,
                    outcome=program_outcome, attempt=attempt_no, variant=variant,
                    status="trace_failed", answer_json=canonical,
                    raw_text=program_text,
                    verification={
                        "repair_forbidden": "hidden_closed_trace",
                        "program_check_passed": True,
                        "closed_trace_failed_count": len(trace_failures),
                        "closed_trace_failures": list(trace_failures),
                    },
                    snapshot_sha256=snapshot_sha,
                )
                reject(
                    code,
                    answer_status=answer.status,
                    answer_json=canonical,
                    program_json=canonical,
                )
                return
            _save_program_version(
                store, run_id, scenario.id, request=program_request,
                outcome=program_outcome, attempt=attempt_no, variant=variant,
                status="graph_valid", answer_json=canonical,
                raw_text=program_text,
                verification={
                    "valid": True,
                    "open_checks_passed": True,
                    "program_check_passed": True,
                    "closed_traces_passed": True,
                    "trace_count": len(traces),
                },
                snapshot_sha256=snapshot_sha,
            )
            break
        _save_program_version(
            store, run_id, scenario.id, request=program_request,
            outcome=program_outcome, attempt=attempt_no, variant=variant,
            status="status_valid", answer_json=canonical,
            raw_text=program_text,
            verification={"status": answer.status},
            snapshot_sha256=snapshot_sha,
        )
        break
    if answer is None or program_outcome is None or program_canonical is None:
        reject("invalid_program")
        return
    canonical = program_canonical

    # Independent public program_check is mandatory for non-graph answers too
    # (blocked / clarification_required).  The check receives only the public
    # input and candidate answer, is recorded in checks/snapshots, and its
    # failure is final without a repair attempt.
    if not isinstance(answer, V1Ready):
        program_check_request = StageRequest(
            stage="program_check",
            messages=render_program_check(
                case_public, answer, capability_rules=vocab.public_payload()
            ),
        )
        check_outcome, check_text = await _call_role(
            dispatcher, store, run_id, scenario.id, "program_check",
            program_check_request, config, snapshots,
            variant="direct",
            snapshot_key="program_check",
            catalog_restriction=scenario.catalog_restriction,
            expected_catalog_pairs=list(case_public.catalog.pairs),
        )
        try:
            program_check = parse_check_output(check_text)
        except Exception as exc:  # noqa: BLE001
            code = f"invalid_program_check:{type(exc).__name__}"
            _mark_attempt(
                store, run_id, scenario.id, "program_check",
                check_outcome, code,
            )
            _save_program_version(
                store, run_id, scenario.id, request=program_request,
                outcome=program_outcome, attempt=attempt_no, variant=variant,
                status="invalid_program_check", answer_json=canonical,
                raw_text=program_text,
                verification={
                    "status": answer.status,
                    "program_check_passed": False,
                    "error": code,
                },
                snapshot_sha256=snapshot_sha,
            )
            reject(
                code,
                answer_status=answer.status,
                answer_json=canonical,
                program_json=canonical,
            )
            return
        checks = [
            item for item in checks if item.get("check_id") != "program_check"
        ]
        checks.append(
            {
                "check_id": "program_check",
                "passed": bool(program_check["accept"]),
                "payload_json": canonical_json(program_check),
            }
        )
        if not program_check["accept"]:
            check_attempt = check_outcome.attempt or 1
            _save_case_diagnostics(
                store,
                run_id,
                case_id=scenario.id,
                family=scenario.family,
                stage="program_check",
                attempt=check_attempt,
                records=check_result_diagnostics(
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="program_check",
                    attempt=check_attempt,
                    artifact="program_check",
                    issues=[
                        {
                            "code": item["code"],
                            "path": ["issue", index],
                            "message": item["evidence"],
                            "node_id": item.get("node_id"),
                        }
                        for index, item in enumerate(program_check["issues"])
                    ],
                ),
            )
            public_diags = _program_check_public_diagnostics(
                answer, list(program_check["issues"])
            )
            _save_program_version(
                store, run_id, scenario.id, request=program_request,
                outcome=program_outcome, attempt=attempt_no, variant=variant,
                status="program_check_rejected", answer_json=canonical,
                raw_text=program_text,
                verification={
                    "status": answer.status,
                    "program_check_passed": False,
                    "public_check_codes": [item["code"] for item in public_diags],
                },
                snapshot_sha256=snapshot_sha,
            )
            _mark_attempt(
                store, run_id, scenario.id, "program_check",
                check_outcome, "program_check_rejected",
            )
            reject(
                "program_check_rejected",
                answer_status=answer.status,
                answer_json=canonical,
                program_json=canonical,
            )
            return
        _save_program_version(
            store, run_id, scenario.id, request=program_request,
            outcome=program_outcome, attempt=attempt_no, variant=variant,
            status="status_valid", answer_json=canonical,
            raw_text=program_text,
            verification={
                "status": answer.status,
                "program_check_passed": True,
            },
            snapshot_sha256=snapshot_sha,
        )

    # 4/5. public rationale, public-only corrections and independent check.
    # The accepted graph is fixed after the closed exam; every rationale
    # correction must preserve its canonical hash.
    max_rationale_repairs = config.budget.max_rationale_repairs
    graph_before = _graph_sha(answer, canonical)
    accepted_rationale: str | None = None
    rationale_rejection: str | None = None
    rationale_repairs_used = _prior_repair_count(
        store,
        run_id,
        scenario.id,
        role="rationale",
        variant_prefix="rationale-repair-",
    )
    previous_rationale: str | None = None
    previous_rationale_diags: list[dict[str, Any]] = []
    rationale_versions: list[dict[str, Any]] = []
    while True:
        if _rationale_attempt_count(store, run_id, scenario.id, "rationale") >= max_attempts:
            rationale_rejection = (
                "rationale_repair_exhausted:rationale_attempts_exhausted"
                if rationale_repairs_used
                else "rationale_attempts_exhausted"
            )
            break
        if previous_rationale is None:
            rationale_request = StageRequest(
                stage="rationale",
                messages=render_rationale(case_public, answer),
            )
            rationale_variant = "direct"
            rationale_snapshot_key = "rationale"
        else:
            repair_index = rationale_repairs_used
            rationale_request = StageRequest(
                stage="rationale",
                messages=render_rationale_repair(
                    case_public,
                    answer,
                    previous_rationale,
                    previous_rationale_diags,
                ),
            )
            rationale_variant = f"rationale-repair-{repair_index}"
            rationale_snapshot_key = f"rationale:repair-{repair_index}"
            try:
                _check_request_bound(
                    config, rationale_request, case_id=scenario.id
                )
            except V1RunFailure as failure:
                if failure.error_class != "context_overflow":
                    raise
                guard_attempt = _rationale_attempt_count(
                    store, run_id, scenario.id, "rationale"
                ) + 1
                _save_case_diagnostics(
                    store,
                    run_id,
                    case_id=scenario.id,
                    family=scenario.family,
                    stage="rationale",
                    attempt=guard_attempt,
                    records=[
                        {
                            "case_id": scenario.id,
                            "family": scenario.family,
                            "stage": "rationale",
                            "attempt": guard_attempt,
                            "artifact": "rationale_repair_guard",
                            "code": "rationale_repair_context_overflow",
                            "path": ["rationale", "request"],
                            "message": failure.message,
                        }
                    ],
                )
                reject(
                    "rationale_repair_context_overflow",
                    answer_status=answer.status,
                    answer_json=canonical,
                    program_json=canonical,
                )
                return
        rationale_outcome, rationale_text_raw = await _call_role(
            dispatcher, store, run_id, scenario.id, "rationale",
            rationale_request, config, snapshots,
            variant=rationale_variant,
            snapshot_key=rationale_snapshot_key,
            catalog_restriction=scenario.catalog_restriction,
            expected_catalog_pairs=list(case_public.catalog.pairs),
        )
        rationale_attempt = max(1, int(rationale_outcome.attempt or 1))
        rationale_version_entry: dict[str, Any] = {
            "variant": rationale_variant,
            "attempt": rationale_attempt,
            "raw_sha256": hashlib.sha256(
                rationale_text_raw.encode("utf-8")
            ).hexdigest(),
            "accepted": False,
            "diagnostics": [],
        }
        try:
            rationale_text = parse_rationale_output(rationale_text_raw)["rationale"]
        except Exception as exc:  # noqa: BLE001
            code = f"invalid_rationale_output:{type(exc).__name__}"
            _mark_attempt(store, run_id, scenario.id, "rationale", rationale_outcome, code)
            rationale_rejection = code
            rationale_version_entry["diagnostics"] = [
                {"code": code, "path": ["rationale"], "message": str(exc)}
            ]
            rationale_versions.append(rationale_version_entry)
            if (
                rationale_repairs_used < max_rationale_repairs
                and _rationale_attempt_count(store, run_id, scenario.id, "rationale")
                < max_attempts
            ):
                rationale_repairs_used += 1
                previous_rationale = rationale_text_raw
                previous_rationale_diags = [
                    {
                        "code": code,
                        "path": ["rationale"],
                        "message": "ответ должен содержать только JSON с полем rationale",
                    }
                ]
                continue
            break
        local_issues = validate_rationale_v1_local(
            rationale_text, answer, case_public,
            max_tokens=config.export.rationale_max_tokens,
        )
        if local_issues:
            code = "rationale_local:" + ",".join(
                str(i.get("code") or "rationale_issue") for i in local_issues
            )
            _mark_attempt(store, run_id, scenario.id, "rationale", rationale_outcome, code)
            _save_case_diagnostics(
                store,
                run_id,
                case_id=scenario.id,
                family=scenario.family,
                stage="rationale",
                attempt=rationale_attempt,
                records=[
                    {
                        "case_id": scenario.id,
                        "family": scenario.family,
                        "stage": "rationale",
                        "attempt": rationale_attempt,
                        "artifact": "rationale_local",
                        "code": str(item.get("code") or "rationale_issue"),
                        "path": ["rationale", index],
                        "message": str(item.get("evidence") or item.get("code") or ""),
                        "node_id": item.get("node_id"),
                    }
                    for index, item in enumerate(local_issues)
                ],
            )
            public_diags = sanitize_public_diagnostics(
                [
                    {
                        "code": str(item.get("code") or "rationale_issue"),
                        "path": ["rationale", index],
                        "message": str(
                            item.get("evidence") or item.get("code") or "rationale issue"
                        ),
                    }
                    for index, item in enumerate(local_issues)
                ]
            )
            rationale_version_entry["diagnostics"] = public_diags
            rationale_versions.append(rationale_version_entry)
            rationale_rejection = code
            if (
                rationale_repairs_used < max_rationale_repairs
                and _rationale_attempt_count(store, run_id, scenario.id, "rationale")
                < max_attempts
            ):
                rationale_repairs_used += 1
                previous_rationale = rationale_text
                previous_rationale_diags = public_diags
                continue
            break
        rationale_check_request = StageRequest(
            stage="rationale_check",
            messages=render_rationale_check(case_public, answer, rationale_text),
        )
        rc_variant = (
            rationale_variant
            if rationale_variant == "direct"
            else f"rationale-check-{rationale_repairs_used}"
        )
        rc_snapshot_key = (
            "rationale_check"
            if rationale_variant == "direct"
            else f"rationale_check:repair-{rationale_repairs_used}"
        )
        rc_outcome, rc_text = await _call_role(
            dispatcher, store, run_id, scenario.id, "rationale_check",
            rationale_check_request, config, snapshots,
            variant=rc_variant,
            snapshot_key=rc_snapshot_key,
            catalog_restriction=scenario.catalog_restriction,
            expected_catalog_pairs=list(case_public.catalog.pairs),
        )
        rc_attempt = max(1, int(rc_outcome.attempt or 1))
        try:
            rc = parse_check_output(rc_text)
        except Exception as exc:  # noqa: BLE001
            code = f"invalid_rationale_check:{type(exc).__name__}"
            _mark_attempt(store, run_id, scenario.id, "rationale_check", rc_outcome, code)
            rationale_rejection = code
            rationale_version_entry["diagnostics"] = [
                {"code": code, "path": ["rationale_check"], "message": str(exc)}
            ]
            rationale_versions.append(rationale_version_entry)
            if (
                rationale_repairs_used < max_rationale_repairs
                and _rationale_attempt_count(store, run_id, scenario.id, "rationale")
                < max_attempts
            ):
                rationale_repairs_used += 1
                previous_rationale = rationale_text
                previous_rationale_diags = [
                    {
                        "code": code,
                        "path": ["rationale_check"],
                        "message": "проверка обоснования вернула некорректный ответ",
                    }
                ]
                continue
            break
        checks.append(
            {
                "check_id": "rationale_check",
                "passed": bool(rc["accept"]),
                "payload_json": canonical_json(rc),
            }
        )
        if canonical_v1_json(answer) != canonical or _graph_sha(answer) != graph_before:
            reject(
                "graph_changed_during_rationale",
                answer_status=answer.status,
                answer_json=canonical,
                program_json=canonical,
            )
            return
        if rc["accept"]:
            accepted_rationale = rationale_text
            rationale_version_entry["accepted"] = True
            rationale_versions.append(rationale_version_entry)
            break
        rc_diagnostics = sanitize_public_diagnostics(
            [
                {
                    "code": item["code"],
                    "path": ["issue", index],
                    "message": item["evidence"],
                }
                for index, item in enumerate(rc["issues"])
            ]
        )
        _save_case_diagnostics(
            store,
            run_id,
            case_id=scenario.id,
            family=scenario.family,
            stage="rationale_check",
            attempt=rc_attempt,
            records=check_result_diagnostics(
                case_id=scenario.id,
                family=scenario.family,
                stage="rationale_check",
                attempt=rc_attempt,
                artifact="rationale_check",
                issues=[
                    {
                        "code": item["code"],
                        "path": ["issue", index],
                        "message": item["evidence"],
                        "node_id": item.get("node_id"),
                    }
                    for index, item in enumerate(rc["issues"])
                ],
            ),
        )
        _mark_attempt(
            store,
            run_id,
            scenario.id,
            "rationale_check",
            rc_outcome,
            "rationale_check_rejected",
        )
        rationale_version_entry["diagnostics"] = rc_diagnostics
        rationale_versions.append(rationale_version_entry)
        rationale_rejection = "rationale_check_rejected"
        if (
            rationale_repairs_used < max_rationale_repairs
            and _rationale_attempt_count(store, run_id, scenario.id, "rationale")
            < max_attempts
        ):
            rationale_repairs_used += 1
            previous_rationale = rationale_text
            previous_rationale_diags = rc_diagnostics
            continue
        break
    if accepted_rationale is None:
        reason = (
            "rationale_repair_exhausted:" + (rationale_rejection or "rationale_rejected")
            if rationale_repairs_used
            else (rationale_rejection or "rationale_rejected")
        )
        reject(
            reason,
            answer_status=answer.status,
            answer_json=canonical,
            program_json=canonical,
        )
        return
    if _graph_sha(answer, canonical) != graph_before:
        reject(
            "graph_changed_during_rationale",
            answer_status=answer.status,
            answer_json=canonical,
            program_json=canonical,
        )
        return

    # Linked episode check: only an accepted parent + reproduced transition
    # forms a complete pair; otherwise mark as prepared continuation.
    link_ok, link_errors, link_meta = _check_continuation_link(
        store, run_id, scenario, case_public, split
    )
    if link_meta:
        meta.update(link_meta)
    if not link_ok:
        code = "continuation_link_failed:" + ",".join(link_errors)
        reject(
            code,
            answer_status=answer.status,
            answer_json=canonical,
            program_json=canonical,
        )
        return

    # Mark the selected accepted program version separately from prior repairs.
    versions = store.v1_program_versions_for_case(run_id, scenario.id)
    if versions:
        last = versions[-1]
        verification = dict(last.get("verification") or {})
        verification["selected"] = True
        verification["case_accepted"] = True
        store.save_v1_program_version(
            run_id,
            scenario.id,
            int(last["attempt"]),
            request_hash=str(last["request_hash"]),
            variant=str(last["variant"]),
            status="accepted",
            answer_json=str(last.get("answer_json") or canonical),
            raw_text=last.get("raw_text"),
            verification=verification,
            cost_usd=last.get("cost_usd"),
            tokens=last.get("tokens"),
            estimate=bool(last.get("estimate")),
            prompt_snapshot_sha256=last.get("prompt_snapshot_sha256"),
        )

    meta["prompt_snapshots"] = {
        role: snapshot["sha256"] for role, snapshot in sorted(snapshots.items())
    }
    meta["prompt_version"] = PROMPT_VERSION
    meta["prompt_set_hash"] = prompt_set_hash()
    meta["repairs"] = repairs_used
    meta["rationale_repairs"] = rationale_repairs_used
    meta["rationale_versions"] = rationale_versions
    meta["graph_sha256"] = graph_before
    store.finalize_v1_case(
        run_id,
        scenario.id,
        group_id=scenario.group_id,
        episode_id=scenario.episode_id,
        family=scenario.family,
        status="accepted",
        reason=None,
        public_json=canonical_json(case_public.public_dict()),
        answer_status=answer.status,
        answer_json=canonical,
        program_json=canonical,
        rationale=accepted_rationale,
        traces=traces,
        checks=checks,
        patterns=list(scenario.patterns),
        test_only=bool(scenario.test_only),
        operation=scenario.operation,
        secondary_family=None,
        meta=meta,
        profile_version=profile_version,
        profile_hash=profile_hash,
        parent_case_id=scenario.parent_case_id,
        source_trace_id=scenario.source_trace_id,
        split=split,
        mode=case_public.mode,
        vocabulary=case_public.catalog.vocabulary,
        rules_version=PREFERENCE_RULES_VERSION,
        preference={
            "rules_version": PREFERENCE_RULES_VERSION,
            "prompt_set_hash": prompt_set_hash(),
            "vocabulary": case_public.catalog.vocabulary,
            "available_pairs": list(case_public.catalog.pairs),
            "requirements": case_public.requirements.model_dump(mode="json"),
            "guide_version": GUIDE_VERSION,
            "guide_hash": v1_planner_guide_hash(),
            "catalog_restriction": (
                scenario.catalog_restriction.model_dump(mode="json")
                if scenario.catalog_restriction is not None
                else None
            ),
        },
        hidden_checks=meta.get("hidden_checks"),
    )

def _accumulation_split_for(
    acc: Any,
    scenario: V1Scenario,
    group_splits: dict[str, str],
    quotas: Any,
) -> str:
    group_id = scenario.group_id
    if group_id in group_splits:
        return group_splits[group_id]
    size = 2 if (
        "paired" in scenario.patterns
        or "continuation" in scenario.patterns
        or "contrast" in scenario.patterns
        or "contrast_free" in scenario.patterns
        or scenario.parent_case_id is not None
    ) else 1
    status = scenario.status
    family = scenario.family if status == "ready" else None
    candidates: list[tuple[tuple[int, int, int], str]] = []
    from qwen_sg.v1_corpus import SPLITS

    for split_index, split in enumerate(SPLITS):
        total_remaining = int(quotas.split_sizes.get(split, 0)) - int(
            acc.counts.get(f"total::{split}", 0)
        )
        status_remaining = int(
            quotas.status.get(split, {}).get(status, 0)
        ) - int(
            acc.counts.get(f"status::{split}.status.{status}", 0)
        )
        family_remaining = (
            int(quotas.families_ready.get(split, {}).get(family, 0))
            - int(acc.counts.get(f"family::{split}.ready_family.{family}", 0))
            if status == "ready" and family
            else total_remaining
        )
        fits_full = min(total_remaining, status_remaining, family_remaining) >= size
        fits_any = min(total_remaining, status_remaining, family_remaining) >= 1
        if not fits_any:
            continue
        priority = 0 if fits_full else 1
        candidates.append(
            (
                (
                    priority,
                    -total_remaining,
                    split_index,
                ),
                split,
            )
        )
    if not candidates:
        # Deterministic fallback; deficits are recorded by corpus validation.
        split = SPLITS[0]
    else:
        candidates.sort(key=lambda item: item[0])
        split = candidates[0][1]
    group_splits[group_id] = split
    return split


def _accumulation_snapshot_from_store(
    store: Store,
    run_id: str,
    *,
    config: Config,
    quotas: Any,
    vocabulary: Any,
) -> Any:
    from qwen_sg.v1_corpus import V1CorpusAccumulator, SPLITS, load_v1_cases

    acc = V1CorpusAccumulator(
        target_cases=config.target_cases,
        max_candidates=config.max_candidates,
        quotas=quotas,
        config=config,
        seed=config.seed,
    )
    candidates = store.candidates_for_run(run_id)
    final_statuses = {"accepted", "rejected", "duplicate", "suspect"}
    acc.considered = sum(
        1 for row in candidates if row.get("status") in final_statuses
    )
    acc.duplicate_candidates = sum(
        1 for row in candidates if row.get("status") in {"duplicate", "suspect"}
    )
    acc.rejected_candidates = sum(
        1 for row in candidates if row.get("status") == "rejected"
    )
    for case in load_v1_cases(store, run_id):
        if case.decision != "accepted":
            continue
        split = case.split or case.meta.get("split") or SPLITS[0]
        acc.index.register(case.case_id, case.public, group_id=case.group_id)
        acc.accepted_ids.add(case.case_id)
        acc.accepted_unique += 1
        acc._add_counts(
            split,
            case.status,
            case.family if case.status == "ready" else None,
        )
    acc._update_status()
    return acc.snapshot()


async def _run_v1_accumulation_async(
    *,
    config: Config,
    store: Store,
    run_id: str,
    dispatcher: _Dispatcher,
    quotas: Any,
    profile_version: str,
    profile_hash: str,
    scenario_list: list[V1Scenario],
    vocabulary: Any,
) -> RunSummary | None:
    from qwen_sg.v1_corpus import (
        SPLITS,
        V1CorpusAccumulator,
        load_v1_cases,
        validate_v1_corpus,
    )
    from qwen_sg.v1_scenarios import iter_v1_accumulation_scenarios

    acc = V1CorpusAccumulator(
        target_cases=config.target_cases,
        max_candidates=config.max_candidates,
        quotas=quotas,
        config=config,
        seed=config.seed,
    )
    existing_rows = store.candidates_for_run(run_id)
    existing_by_ordinal = {int(row["ordinal"]): row for row in existing_rows}
    final_statuses = {"accepted", "rejected", "duplicate", "suspect"}
    # Crash window recovery: finalize_v1_case may have committed before
    # record_candidate.  Recover the final candidate status from the finalized
    # case without re-running the provider/model stages or overwriting it.
    for ordinal, row in sorted(existing_by_ordinal.items()):
        if row.get("status") != "processing":
            continue
        scenario_id = str(row.get("scenario_id"))
        case_row = store.get_case(run_id, scenario_id)
        if case_row is None or case_row.get("status") not in {"accepted", "rejected"}:
            continue
        final_status = str(case_row["status"])
        final_reason = case_row.get("reason")
        try:
            row_meta = json.loads(row.get("meta_json") or "{}")
        except Exception:  # noqa: BLE001
            row_meta = {}
        if not isinstance(row_meta, dict):
            row_meta = {}
        row_meta["recovered_after_finalize"] = True
        store.record_candidate(
            run_id,
            ordinal,
            scenario_id,
            final_status,
            group_id=row.get("group_id") or case_row.get("group_id"),
            reason=final_reason,
            meta=row_meta,
        )
        existing_by_ordinal[ordinal] = {
            **row,
            "status": final_status,
            "reason": final_reason,
            "meta_json": json.dumps(row_meta, ensure_ascii=False, sort_keys=True),
        }
    existing_rows = [
        existing_by_ordinal[key] for key in sorted(existing_by_ordinal)
    ]
    acc.considered = sum(
        1 for row in existing_rows if row.get("status") in final_statuses
    )
    acc.duplicate_candidates = sum(
        1 for row in existing_rows if row.get("status") in {"duplicate", "suspect"}
    )
    acc.rejected_candidates = sum(
        1 for row in existing_rows if row.get("status") == "rejected"
    )
    group_splits: dict[str, str] = {}
    for row in existing_rows:
        if not row.get("group_id"):
            continue
        try:
            row_meta = json.loads(row.get("meta_json") or "{}")
        except Exception:  # noqa: BLE001
            row_meta = {}
        split = row_meta.get("split") if isinstance(row_meta, dict) else None
        if split in SPLITS:
            group_splits.setdefault(str(row["group_id"]), str(split))
    for case in load_v1_cases(store, run_id):
        if case.decision != "accepted":
            continue
        split = case.split or case.meta.get("split") or SPLITS[0]
        group_splits.setdefault(case.group_id, split)
        acc.index.register(case.case_id, case.public, group_id=case.group_id)
        acc.accepted_ids.add(case.case_id)
        acc.accepted_unique += 1
        acc._add_counts(split, case.status, case.family if case.status == "ready" else None)
    acc._update_status()

    def _save_pause_report(pause_reason: str, message: str) -> None:
        snapshot = acc.snapshot().model_copy(
            update={"stop_reason": pause_reason}
        )
        cases = load_v1_cases(store, run_id)
        report = validate_v1_corpus(
            cases,
            None,
            config=config,
            vocabulary=vocabulary,
            run_id=run_id,
        )
        report = report.model_copy(
            update={
                "passed": False,
                "accumulation": snapshot.model_dump(mode="json"),
                "errors": [
                    *report.errors,
                    f"{pause_reason}:{message}",
                ],
            }
        )
        store.save_v1_report(run_id, report.model_dump_json())

    stream = (
        iter(scenario_list)
        if scenario_list
        else iter(iter_v1_accumulation_scenarios(config.seed))
    )
    ordinal = 0
    exhausted = False
    exhausted_reason = "max_candidates_exhausted"
    while True:
        if acc.accepted_unique >= config.target_cases:
            break
        if acc.considered >= config.max_candidates:
            exhausted = True
            exhausted_reason = "max_candidates_exhausted"
            break
        try:
            scenario = next(stream)
        except StopIteration:
            exhausted = True
            exhausted_reason = "candidate_stream_exhausted"
            break
        ordinal += 1
        existing_candidate = existing_by_ordinal.get(ordinal)
        if (
            existing_candidate is not None
            and existing_candidate.get("status") in final_statuses
        ):
            continue
        # Validate the candidate catalog before any provider call.
        catalog_report = validate_public_catalog(
            scenario.public,
            case_id=scenario.id,
            restriction=scenario.catalog_restriction,
        )
        if not catalog_report.ok:
            raise V1ProfileError(
                "v1_catalog_invalid",
                f"case {scenario.id!r}: missing={catalog_report.missing!r} "
                f"unexpected={catalog_report.unexpected!r} "
                f"duplicates={catalog_report.duplicates!r} "
                f"codes={catalog_report.codes!r}",
            )
        decision = acc.index.decide(
            scenario.id,
            scenario.public,
            group_id=scenario.group_id,
            register=False,
        )
        if decision.status in {"duplicate", "suspect"}:
            acc.record_duplicate_only(decision.reason)
            store.record_candidate(
                run_id,
                ordinal,
                scenario.id,
                "duplicate" if decision.status == "duplicate" else "suspect",
                group_id=scenario.group_id,
                reason=decision.reason,
                meta={
                    "duplicate_of": decision.duplicate_of,
                    "base_scene_id": decision.base_scene_id,
                    "similarity": decision.similarity,
                },
            )
            continue
        preset_split = scenario.meta.get("split")
        if preset_split in SPLITS and (
            scenario.group_id not in group_splits
            or group_splits[scenario.group_id] == preset_split
        ):
            group_splits[scenario.group_id] = str(preset_split)
        split = scenario.group_id in group_splits and group_splits[
            scenario.group_id
        ] or _accumulation_split_for(acc, scenario, group_splits, quotas)
        scenario.meta["split"] = split
        store.record_candidate(
            run_id,
            ordinal,
            scenario.id,
            "processing",
            group_id=scenario.group_id,
            meta={"split": split},
        )
        await _process_v1_scenario(
            scenario,
            split=split,
            config=config,
            store=store,
            run_id=run_id,
            dispatcher=dispatcher,
            profile_version=profile_version,
            profile_hash=profile_hash,
        )
        case_row = store.get_case(run_id, scenario.id)
        if case_row is None:
            continue
        if case_row.get("status") == "accepted":
            acc.record_accepted(
                scenario.id,
                scenario.public,
                split=split,
                status=scenario.status,
                family=scenario.family if scenario.status == "ready" else None,
                group_id=scenario.group_id,
            )
            store.record_candidate(
                run_id,
                ordinal,
                scenario.id,
                "accepted",
                group_id=scenario.group_id,
                meta={"split": split},
            )
            store.reset_consecutive_rejections(run_id)
        elif case_row.get("status") == "rejected":
            reason = str(case_row.get("reason") or "rejected")
            acc.record_rejected_only(reason)
            store.record_candidate(
                run_id,
                ordinal,
                scenario.id,
                "rejected",
                group_id=scenario.group_id,
                reason=reason,
                meta={"split": split},
            )
            counter = store.increment_consecutive_rejections(run_id)
            threshold = config.budget.pause_after_rejections
            if (
                threshold > 0
                and counter >= threshold
                and acc.accepted_unique < config.target_cases
                and acc.considered < config.max_candidates
            ):
                message = (
                    f"consecutive_rejections: {counter} rejected cases "
                    f"reached threshold {threshold}"
                )
                store.update_run_status(
                    run_id,
                    "paused",
                    error_class="consecutive_rejections",
                    error_message=message,
                    pause_reason="consecutive_rejections",
                )
                store.record_v1_event(
                    run_id,
                    kind="paused_consecutive_rejections",
                    reason="consecutive_rejections",
                    counter=counter,
                    threshold=threshold,
                    payload={"last_case_id": scenario.id},
                )
                _save_pause_report("consecutive_rejections", message)
                return _summarize_v1(
                    store,
                    run_id,
                    scenario_list,
                    status="paused",
                    error_class="consecutive_rejections",
                    error_message=message,
                )
    if exhausted:
        snapshot = acc.snapshot().model_copy(
            update={"stop_reason": exhausted_reason}
        )
        message = (
            f"{exhausted_reason}: accepted {acc.accepted_unique} of "
            f"{config.target_cases} after {acc.considered} candidates"
        )
        _save_pause_report(exhausted_reason, message)
        store.update_run_status(
            run_id,
            "paused",
            error_class=exhausted_reason,
            error_message=message,
            pause_reason=exhausted_reason,
        )
        store.record_v1_event(
            run_id,
            kind="accumulation_exhausted",
            reason=exhausted_reason,
            counter=acc.accepted_unique,
            threshold=config.target_cases,
            payload=snapshot.model_dump(mode="json"),
        )
        return _summarize_v1(
            store,
            run_id,
            scenario_list,
            status="paused",
            error_class=exhausted_reason,
            error_message=message,
        )
    return None


def _summarize_v1(
    store: Store,
    run_id: str,
    scenarios: list[V1Scenario],
    *,
    status: str,
    error_class: str | None = None,
    error_message: str | None = None,
) -> RunSummary:
    from qwen_sg.v1_reporting import v1_run_metrics

    rows = store.list_v1_cases(run_id)
    accepted = [row for row in rows if row.get("status") == "accepted"]
    rejected = [row for row in rows if row.get("status") == "rejected"]
    status_counts = {"ready": 0, "blocked": 0, "clarification_required": 0}
    families: dict[str, int] = {}
    for row in accepted:
        answer_status = row.get("answer_status")
        if answer_status in status_counts:
            status_counts[answer_status] += 1
        family = row.get("family") or "unknown"
        families[family] = families.get(family, 0) + 1
    run_row = store.get_run(run_id)
    metrics = v1_run_metrics(
        cases=rows,
        attempts=store.attempts_for_run(run_id),
        reservations=store.reservations_for_run(run_id),
        diagnostics=store.v1_diagnostics_for_run(run_id),
        versions=store.v1_program_versions_for_run(run_id),
        run_row=run_row,
        traces=store.traces_for_run(run_id),
    )
    smoke_report = store.load_v1_smoke_report(run_id)
    return RunSummary(
        run_id=run_id,
        status=status,  # type: ignore[arg-type]
        total_cases=len(rows),
        accepted=len(accepted),
        rejected=len(rejected),
        ready=status_counts["ready"],
        blocked=status_counts["blocked"],
        clarification_required=status_counts["clarification_required"],
        families=families,
        error_class=error_class or (run_row or {}).get("error_class"),
        error_message=redact_secrets(
            error_message or (run_row or {}).get("error_message") or ""
        ) or None,
        completed_cases=int(metrics["completed_cases"]),
        first_attempt_accepted=int(metrics["first_attempt_accepted"]),
        accepted_after_repair=int(metrics["accepted_after_repair"]),
        repair_count=int(metrics["repair_count"]),
        unique_tasks=int(metrics.get("unique_tasks") or 0),
        complete_pairs=int(metrics.get("complete_pairs") or 0),
        prepared_continuations=int(
            metrics.get("prepared_continuations") or 0
        ),
        uncertain_requests=int(metrics["uncertain_requests"]),
        uncertain_resolved_requests=int(
            metrics.get("uncertain_resolved_requests") or 0
        ),
        cost_usd=str(metrics["cost_usd"]),
        cost_per_accepted_case=metrics.get("cost_per_accepted_case"),
        cost_per_unique_task=metrics.get("cost_per_unique_task"),
        results_separation=dict(metrics.get("results_separation") or {}),
        executed_coverage=dict(metrics.get("executed_coverage") or {}),
        tokens=int(metrics["tokens"]),
        estimate_charges=int(metrics["estimate_charges"]),
        cost_estimated=bool(metrics["cost_estimated"]),
        tokens_estimated=bool(metrics["tokens_estimated"]),
        diagnostic_summary=dict(metrics["diagnostic_summary"]),
        diagnostic_details=list(metrics["diagnostic_details"]),
        pause_reason=metrics.get("pause_reason"),
        consecutive_rejections=int(metrics.get("consecutive_rejections") or 0),
        acceptance_gate=dict(metrics.get("acceptance_gate") or {}),
        acceptance_fraction=str(metrics.get("acceptance_fraction") or "0/0"),
        acceptance_threshold_met=bool(
            metrics.get("acceptance_threshold_met")
        ),
        acceptance_reasons=list(metrics.get("acceptance_reasons") or []),
        acceptance_warnings=list(metrics.get("acceptance_warnings") or []),
        smoke_report=smoke_report,
    )


def _write_review_safe(database_path: str | Path, run_id: str) -> None:
    try:
        from qwen_sg.v1_review import generate_run_review

        db = Path(database_path)
        generate_run_review(run_id, db, runs_root=db.resolve().parent)
    except Exception:  # noqa: BLE001 - report must not break generation/verification
        return


def generate_v1(
    config: Config,
    run_id: str,
    *,
    scenarios: list[V1Scenario] | None = None,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
    after_stage: Callable[[str, str], None] | None = None,
    hooks: DispatchHooks | None = None,
    smoke: bool = False,
) -> RunSummary:
    if smoke and config.run_mode != "smoke":
        config = config.model_copy(update={"run_mode": "smoke"})
    set_default_database_path(config.database_path)
    try:
        summary = _run_coroutine(
            _generate_v1_async(
                config,
                run_id,
                database_path=config.database_path,
                scenarios=scenarios,
                env=env,
                async_http_client=async_http_client,
                provider_factory=provider_factory,
                after_stage=after_stage,
                hooks=hooks,
            )
        )
    except BaseException:
        _write_review_safe(config.database_path, run_id)
        raise
    _write_review_safe(config.database_path, run_id)
    return summary


async def _generate_v1_async(
    config: Config,
    run_id: str,
    *,
    database_path: str | Path,
    scenarios: list[V1Scenario] | None,
    env: Mapping[str, str] | None,
    async_http_client: Any,
    provider_factory: Callable[[Profile], ProviderRunnable] | None,
    after_stage: Callable[[str, str], None] | None,
    hooks: DispatchHooks | None,
) -> RunSummary:
    from qwen_sg.v1_reporting import v1_run_metrics

    preflight = preflight_v1(config)
    if not preflight.ok:
        raise V1ProfileError(
            "v1_preflight_failed", "; ".join(preflight.errors)
        )
    vocabulary, vocabulary_name = load_v1_vocabulary(config)
    accumulation_mode = is_v1_accumulation_config(config)
    quotas = v1_pilot_quotas(config.target_cases, config=config)
    if accumulation_mode:
        full_scenario_list = list(scenarios) if scenarios is not None else []
        scenario_list = full_scenario_list
        sample_ids: list[str] | None = None
        assignment = None
        for scenario in full_scenario_list:
            catalog_report = validate_public_catalog(
                scenario.public,
                case_id=scenario.id,
                restriction=scenario.catalog_restriction,
            )
            if not catalog_report.ok:
                raise V1ProfileError(
                    "v1_catalog_invalid",
                    f"case {scenario.id!r}: missing={catalog_report.missing!r} "
                    f"unexpected={catalog_report.unexpected!r} "
                    f"duplicates={catalog_report.duplicates!r} "
                    f"codes={catalog_report.codes!r}",
                )
    else:
        full_scenario_list = (
            list(scenarios)
            if scenarios is not None
            else build_v1_pilot_scenarios(config.seed)
        )
        if config.run_mode == "smoke":
            try:
                scenario_list = select_smoke_scenarios(full_scenario_list)
            except ValueError as exc:
                raise V1ProfileError("v1_smoke_sample_invalid", str(exc)) from exc
            sample_ids = list(V1_SMOKE_CASE_IDS)
        else:
            scenario_list = full_scenario_list
            sample_ids = None
        # Validate the exact catalog of every generated input (including smoke)
        # before any provider request.  Restricted controls require an explicit
        # CatalogRestriction marker on the scenario.
        for scenario in full_scenario_list:
            catalog_report = validate_public_catalog(
                scenario.public,
                case_id=scenario.id,
                restriction=scenario.catalog_restriction,
            )
            if not catalog_report.ok:
                raise V1ProfileError(
                    "v1_catalog_invalid",
                    f"case {scenario.id!r}: missing={catalog_report.missing!r} "
                    f"unexpected={catalog_report.unexpected!r} "
                    f"duplicates={catalog_report.duplicates!r} "
                    f"codes={catalog_report.codes!r}",
                )
        try:
            assignment = assign_v1_groups(
                full_scenario_list, seed=config.seed, quotas=quotas
            )
        except Exception as exc:  # noqa: BLE001
            raise V1ProfileError(
                "v1_quota_assignment_failed", f"{type(exc).__name__}: {exc}"
            ) from exc
        # Ensure each scenario has split metadata for storage/debugging.
        for scenario in full_scenario_list:
            scenario.meta["split"] = assignment[scenario.id]
    catalog_hash = _catalog_hash(vocabulary.public_payload(), config)
    profile_version = config.profile_version or "iiwa_arm_31-1.0"
    profile_hash = v1_profile_hash()
    fingerprint = _v1_fingerprint(
        config,
        catalog_hash=catalog_hash,
        quotas=quotas,
        sample_ids=sample_ids,
    )
    store = Store(database_path)
    owner: str | None = None
    try:
        owner = store.acquire_run_lock(run_id)
        previous_run = store.get_run(run_id)
        previous_pause_reason = None
        previous_counter = 0
        if previous_run is not None:
            if (
                previous_run.get("status") == "paused"
                and previous_run.get("error_class") == "consecutive_rejections"
            ):
                previous_pause_reason = previous_run.get("pause_reason") or "consecutive_rejections"
                previous_counter = int(
                    previous_run.get("consecutive_rejections") or 0
                )
        store.create_or_verify_run(
            run_id,
            fingerprint=fingerprint,
            config_json=config.config_json(),
            seed=config.seed,
            catalog_hash=catalog_hash,
            template_hash=prompt_set_hash(),
            contract_version="v1",
            profile_version=profile_version,
            profile_hash=profile_hash,
        )
        if previous_pause_reason is not None:
            threshold = config.budget.pause_after_rejections
            store.record_v1_event(
                run_id,
                kind="resume_after_consecutive_rejections",
                reason="explicit resume after consecutive_rejections",
                counter=previous_counter,
                threshold=threshold,
                payload={
                    "old_counter": previous_counter,
                    "old_pause_reason": previous_pause_reason,
                },
            )
            store.reset_consecutive_rejections(run_id)
        store.recover_stale_attempts(run_id)
        uncertain = store.uncertain_attempts(run_id)
        if uncertain:
            store.update_run_status(
                run_id,
                "paused",
                error_class="uncertain_attempts",
                error_message=(
                    f"{len(uncertain)} uncertain attempt(s) require reconciliation "
                    "or explicit operator decision; no automatic paid repeat"
                ),
                pause_reason="uncertain_attempts",
            )
            return _summarize_v1(
                store, run_id, scenario_list,
                status="paused",
                error_class="uncertain_attempts",
                error_message="uncertain attempts require explicit decision",
            )

        def default_factory(profile: Profile) -> ProviderRunnable:
            return build_provider(
                profile, env=env, async_http_client=async_http_client
            )

        dispatcher = _Dispatcher(
            config=config,
            store=store,
            run_id=run_id,
            provider_factory=provider_factory or default_factory,
            after_stage=after_stage,
            hooks=hooks,
            env=env,
            async_http_client=async_http_client,
        )
        try:
            if accumulation_mode:
                accumulation_summary = await _run_v1_accumulation_async(
                    config=config,
                    store=store,
                    run_id=run_id,
                    dispatcher=dispatcher,
                    quotas=quotas,
                    profile_version=profile_version,
                    profile_hash=profile_hash,
                    scenario_list=full_scenario_list,
                    vocabulary=vocabulary,
                )
                if accumulation_summary is not None:
                    return accumulation_summary
            for index, scenario in enumerate([] if accumulation_mode else scenario_list):
                existing = store.get_case(run_id, scenario.id)
                if existing is not None and existing["status"] in {"accepted", "rejected"}:
                    continue
                await _process_v1_scenario(
                    scenario,
                    split=assignment[scenario.id],
                    config=config,
                    store=store,
                    run_id=run_id,
                    dispatcher=dispatcher,
                    profile_version=profile_version,
                    profile_hash=profile_hash,
                )
                case_row = store.get_case(run_id, scenario.id)
                if case_row is None:
                    continue
                if case_row.get("status") == "accepted":
                    store.reset_consecutive_rejections(run_id)
                elif case_row.get("status") == "rejected":
                    counter = store.increment_consecutive_rejections(run_id)
                    threshold = config.budget.pause_after_rejections
                    if threshold > 0 and counter >= threshold:
                        later_unprocessed = any(
                            (store.get_case(run_id, later.id) or {}).get("status")
                            not in {"accepted", "rejected"}
                            for later in scenario_list[index + 1 :]
                        )
                        if later_unprocessed:
                            message = (
                                f"consecutive_rejections: {counter} rejected cases "
                                f"reached threshold {threshold}"
                            )
                            store.update_run_status(
                                run_id,
                                "paused",
                                error_class="consecutive_rejections",
                                error_message=message,
                                pause_reason="consecutive_rejections",
                            )
                            store.record_v1_event(
                                run_id,
                                kind="paused_consecutive_rejections",
                                reason="consecutive_rejections",
                                counter=counter,
                                threshold=threshold,
                                payload={"last_case_id": scenario.id},
                            )
                            return _summarize_v1(
                                store,
                                run_id,
                                scenario_list,
                                status="paused",
                                error_class="consecutive_rejections",
                                error_message=message,
                            )
        except _RunFailure as failure:
            status = (
                "paused"
                if failure.error_class in {
                    "uncertain",
                    "uncertain_attempts",
                    "subscription_exhausted",
                    "quota_exhausted",
                    "insufficient_quota",
                    "budget_exhausted",
                }
                else "failed"
            )
            store.update_run_status(
                run_id,
                status,
                error_class=failure.error_class,
                error_message=redact_secrets(failure.message),
                pause_reason=failure.error_class if status == "paused" else None,
            )
            if config.run_mode == "smoke":
                rows = store.list_v1_cases(run_id)
                metrics = v1_run_metrics(
                    cases=rows,
                    attempts=store.attempts_for_run(run_id),
                    reservations=store.reservations_for_run(run_id),
                    diagnostics=store.v1_diagnostics_for_run(run_id),
                    versions=store.v1_program_versions_for_run(run_id),
                    run_row=store.get_run(run_id),
                    traces=store.traces_for_run(run_id),
                )
                smoke_report = build_smoke_report(
                    run_id=run_id,
                    scenarios=full_scenario_list,
                    case_rows=rows,
                    metrics=metrics,
                    versions=store.v1_program_versions_for_run(run_id),
                    config=config,
                )
                store.save_v1_smoke_report(run_id, smoke_report.model_dump_json())
            return _summarize_v1(
                store,
                run_id,
                scenario_list,
                status=status,
                error_class=failure.error_class,
                error_message=failure.message,
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            store.update_run_status(
                run_id,
                "interrupted",
                error_class="interrupted",
                error_message="interrupted by user; progress preserved",
            )
            raise
        if config.run_mode == "smoke":
            rows = store.list_v1_cases(run_id)
            metrics = v1_run_metrics(
                cases=rows,
                attempts=store.attempts_for_run(run_id),
                reservations=store.reservations_for_run(run_id),
                diagnostics=store.v1_diagnostics_for_run(run_id),
                versions=store.v1_program_versions_for_run(run_id),
                run_row=store.get_run(run_id),
                traces=store.traces_for_run(run_id),
            )
            smoke_report = build_smoke_report(
                run_id=run_id,
                scenarios=full_scenario_list,
                case_rows=rows,
                metrics=metrics,
                versions=store.v1_program_versions_for_run(run_id),
                config=config,
            )
            store.save_v1_smoke_report(run_id, smoke_report.model_dump_json())
            if smoke_report.passed:
                store.update_run_status(run_id, "completed")
                return _summarize_v1(
                    store, run_id, scenario_list, status="completed"
                )
            message = "smoke failed: " + ", ".join(smoke_report.reasons)
            store.update_run_status(
                run_id,
                "failed",
                error_class="smoke_failed",
                error_message=message,
            )
            return _summarize_v1(
                store,
                run_id,
                scenario_list,
                status="failed",
                error_class="smoke_failed",
                error_message=message,
            )
        cases = load_v1_cases(store, run_id)
        report = validate_v1_corpus(
            cases,
            assignment,
            config=config,
            vocabulary=vocabulary,
            run_id=run_id,
        )
        if accumulation_mode:
            snapshot = _accumulation_snapshot_from_store(
                store,
                run_id,
                config=config,
                quotas=quotas,
                vocabulary=vocabulary,
            )
            report = report.model_copy(
                update={"accumulation": snapshot.model_dump(mode="json")}
            )
        store.save_v1_report(run_id, report.model_dump_json())
        store.update_run_status(run_id, "completed")
        return _summarize_v1(
            store, run_id, scenario_list, status="completed"
        )
    finally:
        if owner is not None:
            store.release_run_lock(run_id, owner)
        store.close()

def resume_v1(
    config: Config | None,
    run_id: str,
    *,
    database_path: str | Path | None = None,
    scenarios: list[V1Scenario] | None = None,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
    after_stage: Callable[[str, str], None] | None = None,
    hooks: DispatchHooks | None = None,
    budget_decision: Mapping[str, Any] | None = None,
    abandon_uncertain: bool = False,
) -> RunSummary:
    from qwen_sg.store import RunBudgetError, RunConfigMismatch, default_database_path

    if database_path is not None:
        db = Path(database_path)
    elif config is not None:
        db = Path(config.database_path)
    else:
        db = default_database_path()
    if not db.exists():
        raise FileNotFoundError(f"database not found: {db}")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        if row is None:
            raise KeyError(f"run not found: {run_id}")
        stored = Config.model_validate_json(row["config_json"])
        if (
            stored.contract_version != "v1"
            or row.get("contract_version", "sg-1") != "v1"
        ):
            raise RunConfigMismatch(run_id)
        if config is not None and config.contract_version != "v1":
            raise RunConfigMismatch(run_id)
        effective = stored.model_copy(deep=True)
        if config is not None:
            old_data = stored.model_dump(mode="python")
            new_data = config.model_dump(mode="python")
            old_budget = dict(old_data.pop("budget"))
            new_budget = dict(new_data.pop("budget"))
            if old_data != new_data:
                raise RunConfigMismatch(run_id)
            old_rest = {k: v for k, v in old_budget.items() if k not in {"max_usd", "max_total_tokens"}}
            new_rest = {k: v for k, v in new_budget.items() if k not in {"max_usd", "max_total_tokens"}}
            if old_rest != new_rest:
                raise RunConfigMismatch(run_id)
            old_usd, new_usd = old_budget.get("max_usd"), new_budget.get("max_usd")
            old_tokens, new_tokens = old_budget.get("max_total_tokens"), new_budget.get("max_total_tokens")
        else:
            old_usd = new_usd = stored.budget.max_usd
            old_tokens = new_tokens = stored.budget.max_total_tokens
        decision_data = dict(budget_decision or {})
        if config is None and decision_data:
            if decision_data.get("raise_max_usd") is not None:
                new_usd = float(decision_data["raise_max_usd"])
            if decision_data.get("raise_max_total_tokens") is not None:
                new_tokens = int(decision_data["raise_max_total_tokens"])
        if config is not None and decision_data.get("raise_max_usd") is not None:
            if float(decision_data["raise_max_usd"]) != float(new_usd):
                raise RunBudgetError(
                    "decision raise_max_usd does not match the requested budget",
                    error_class="budget_decision_mismatch",
                )
        if config is not None and decision_data.get("raise_max_total_tokens") is not None:
            if int(decision_data["raise_max_total_tokens"]) != int(new_tokens):
                raise RunBudgetError(
                    "decision raise_max_total_tokens does not match the requested budget",
                    error_class="budget_decision_mismatch",
                )
        usd_changed = new_usd != old_usd
        tokens_changed = new_tokens != old_tokens
        if usd_changed and (new_usd is None or (old_usd is not None and float(new_usd) < float(old_usd))):
            raise RunBudgetError("resume may only raise the budget", error_class="budget_decrease_forbidden")
        if tokens_changed and (new_tokens is None or (old_tokens is not None and int(new_tokens) < int(old_tokens))):
            raise RunBudgetError("resume may only raise the token budget", error_class="budget_decrease_forbidden")
        if usd_changed or tokens_changed:
            if not decision_data or not str(decision_data.get("reason") or "").strip():
                raise RunBudgetError(
                    "changing the budget on resume requires an explicit registered decision with reason",
                    error_class="budget_change_requires_decision",
                )
            effective = effective.model_copy(
                update={
                    "budget": effective.budget.model_copy(
                        update={"max_usd": new_usd, "max_total_tokens": new_tokens}
                    )
                }
            )
            quotas = v1_pilot_quotas(effective.target_cases, config=effective)
            vocabulary, _ = load_v1_vocabulary(effective)
            new_fp = _v1_fingerprint(
                effective,
                catalog_hash=_catalog_hash(vocabulary.public_payload(), effective),
                quotas=quotas,
                sample_ids=(
                    list(V1_SMOKE_CASE_IDS)
                    if effective.run_mode == "smoke"
                    else None
                ),
            )
            store.record_budget_decision(
                run_id,
                kind="raise_budget",
                field="budget.max_usd" if usd_changed else "budget.max_total_tokens",
                old_value=str(old_usd if usd_changed else old_tokens),
                new_value=str(new_usd if usd_changed else new_tokens),
                reason=str(decision_data["reason"]),
                config_hash_before=str(row["fingerprint"]),
                config_hash_after=new_fp,
                payload={
                    "old_max_usd": old_usd,
                    "new_max_usd": new_usd,
                    "old_max_total_tokens": old_tokens,
                    "new_max_total_tokens": new_tokens,
                    "reason": str(decision_data["reason"]),
                },
            )
            store.update_run_fingerprint(run_id, fingerprint=new_fp, config_json=effective.config_json())
        quotas = v1_pilot_quotas(effective.target_cases, config=effective)
        vocabulary, _ = load_v1_vocabulary(effective)
        expected_fp = _v1_fingerprint(
            effective,
            catalog_hash=_catalog_hash(vocabulary.public_payload(), effective),
            quotas=quotas,
            sample_ids=(
                list(V1_SMOKE_CASE_IDS)
                if effective.run_mode == "smoke"
                else None
            ),
        )
        row = store.get_run(run_id)
        if row is None or row.get("fingerprint") != expected_fp:
            raise RunConfigMismatch(run_id)
        scenario_list = list(scenarios) if scenarios is not None else build_v1_pilot_scenarios(effective.seed)
        if row.get("status") == "completed":
            summary = _summarize_v1(store, run_id, scenario_list, status="completed")
            store.close()
            _write_review_safe(db, run_id)
            return summary
        store.recover_stale_attempts(run_id)
        uncertain = store.uncertain_attempts(run_id)
        if uncertain and not abandon_uncertain:
            store.update_run_status(
                run_id, "paused", error_class="uncertain_attempts",
                error_message="uncertain attempts require explicit decision",
                pause_reason="uncertain_attempts",
            )
            summary = _summarize_v1(
                store, run_id, scenario_list, status="paused",
                error_class="uncertain_attempts",
                error_message="uncertain attempts require explicit decision",
            )
            store.close()
            _write_review_safe(db, run_id)
            return summary
        if abandon_uncertain:
            resolved = store.resolve_uncertain_attempts(run_id, outcome="abandon")
            if resolved:
                store.record_budget_decision(
                    run_id,
                    kind="abandon_uncertain",
                    reason="operator decision: abandon uncertain attempts and retry explicitly",
                    payload={"resolved": resolved},
                )
    finally:
        store.close()
    set_default_database_path(db)
    try:
        summary = _run_coroutine(
            _generate_v1_async(
                effective,
                run_id,
                database_path=db,
                scenarios=scenarios,
                env=env,
                async_http_client=async_http_client,
                provider_factory=provider_factory,
                after_stage=after_stage,
                hooks=hooks,
            )
        )
    except BaseException:
        _write_review_safe(db, run_id)
        raise
    _write_review_safe(db, run_id)
    return summary


__all__ = ["V1ProfileError", "V1RunFailure", "generate_v1", "resume_v1"]
