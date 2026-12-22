"""Offline generation pipeline for the sg-2 contract/profile.

This module is intentionally separate from the legacy sg-1 pipeline: sg-2
answers are stored in dedicated sg-2 case rows (``contract_version='sg-2'``)
and are never written into old sg-1 JSONL exports or reused under an sg-1
run id.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from qwen_sg.catalog import Catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.config import Config
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.llm.base import (
    ProviderRunnable,
    StageRequest,
    canonical_json,
    redact_secrets,
)
from qwen_sg.models import AnswerParseError, Message, parse_answer
from qwen_sg.pipeline import (
    RationaleVerdict,
    RunBudgetError,
    RunConfigMismatch,
    RunSummary,
    TaskCheckResult,
    _count_attempts,
    _Dispatcher,
    _mark_attempt,
    _run_coroutine,
    _RunFailure,
    _strict_json_loads,
    _template_hash,
)
from qwen_sg.predicates import PredicateError, parse_predicate, validate_call
from qwen_sg.prompt import render
from qwen_sg.providers import Profile, build_provider
from qwen_sg.rationale import validate_rationale_local
from qwen_sg.sg2_compile import Sg2Program
from qwen_sg.sg2_corpus import (
    Sg2ProfileError,
    assign_sg2_groups,
    load_sg2_cases,
    load_sg2_catalog,
    load_sg2_snapshot,
    preflight_sg2,
    sg2_pilot_quotas,
    validate_sg2_corpus,
)
from qwen_sg.sg2_models import (
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2Ready,
)
from qwen_sg.sg2_runtime import Sg2Scenario as RuntimeScenario
from qwen_sg.sg2_runtime import (
    Sg2TrajectoryState,
)
from qwen_sg.sg2_scenarios import Sg2Scenario, build_sg2_pilot_scenarios
from qwen_sg.sg2_traces import (
    build_required_traces,
    run_materialized_trace,
)
from qwen_sg.store import (
    Store,
    set_default_database_path,
)


class Sg2RunFailure(_RunFailure):
    pass


def _canonical_predicate(text: str) -> str:
    return parse_predicate(text).canonical()


def _scenario_meta(
    scenario: Sg2Scenario,
    *,
    split: str,
    profile_version: str,
    profile_hash: str,
    binding_status: str,
) -> dict[str, Any]:
    return {
        "family": scenario.family,
        "status": scenario.status,
        "patterns": list(scenario.patterns),
        "test_only": bool(scenario.test_only),
        "operation": scenario.operation,
        "secondary_family": scenario.secondary_family,
        "required": list(scenario.required),
        "required_dependencies": [
            dep.model_dump(mode="json") for dep in scenario.required_dependencies
        ],
        "requirement": (scenario.meta or {}).get("requirement"),
        "requirements": [
            value
            for key, value in sorted((scenario.meta or {}).items())
            if key in {"requirement", "test_only_base"}
        ],
        "split": split,
        "contract_version": "sg-2",
        "profile_version": profile_version,
        "profile_hash": profile_hash,
        "binding_status": binding_status,
        "runtime_facts": dict(scenario.facts),
        "expected_evidence": list(scenario.expected_evidence),
        "expected_missing": list(scenario.expected_missing),
        "expected_reason": scenario.expected_reason,
        "expected_question": scenario.expected_question,
        "special_traces": dict((scenario.meta or {}).get("special_traces") or {}),
        "meta": dict(scenario.meta),
    }


def _validate_task_check_sg2(
    scenario: Sg2Scenario,
    check: TaskCheckResult,
    case: Any,
    catalog: Catalog,
) -> str | None:
    if check.status != scenario.status:
        return "status"
    if scenario.status == "ready":
        expected = {_canonical_predicate(g) for g in scenario.required}
        actual = {_canonical_predicate(g) for g in check.goals}
        if expected != actual:
            return "goals"
        expected_deps = {
            (_canonical_predicate(dep.before), _canonical_predicate(dep.after))
            for dep in scenario.required_dependencies
        }
        actual_deps = {
            (_canonical_predicate(dep.before), _canonical_predicate(dep.after))
            for dep in check.dependencies
        }
        if expected_deps != actual_deps:
            return "dependencies"
        return None
    if scenario.status == "blocked":
        expected = {_canonical_predicate(e) for e in scenario.expected_evidence}
        actual = {_canonical_predicate(e) for e in check.evidence}
        if expected and actual != expected:
            return "evidence"
        object_ids = [obj.id for obj in case.objects]
        for expression in check.evidence:
            try:
                call = parse_predicate(expression)
                validate_call(call, catalog, object_ids)
            except PredicateError as exc:
                return f"evidence:{exc.code}"
        if scenario.expected_reason and check.reason != scenario.expected_reason:
            return "reason"
        return None
    expected_missing = set(scenario.expected_missing)
    if expected_missing and set(check.missing) != expected_missing:
        return "missing"
    if scenario.expected_reason and check.reason != scenario.expected_reason:
        return "reason"
    return None


def _audit_sg2_program(
    answer: Sg2Ready,
    case: Any,
    program: Sg2Program,
    scenario: Sg2Scenario,
    catalog: Catalog,
) -> list[str]:
    errors: list[str] = []
    goals = [parse_predicate(goal).canonical() for goal in program.goals]
    expected = {_canonical_predicate(goal) for goal in scenario.required}
    if set(goals) != expected:
        errors.append("goals_mismatch")
    actions = {
        stage.action
        for task in program.tasks
        for stage in task.stages
    }
    goal_names = {parse_predicate(goal).name for goal in program.goals}
    if scenario.family == "handover":
        if "delivered" not in goal_names:
            errors.append("handover_goal_missing")
        if "confirm_handover" not in actions:
            errors.append("handover_confirmation_missing")
        if "placed" in goal_names or "mark_confirmed" in goal_names:
            errors.append("mixed_handover_goal")
    elif scenario.family == "tool_use":
        if not goal_names & {
            "mark_confirmed",
            "code_read",
            "application_confirmed",
        }:
            errors.append("tool_use_goal_missing")
        if not actions & {"mark_point", "scan_label", "dispense_path"}:
            errors.append("tool_use_action_missing")
        if "delivered" in goal_names or "placed" in goal_names:
            errors.append("mixed_tool_use_goal")
    else:
        if "placed" not in goal_names:
            errors.append("placement_goal_missing")
        if not {"place_on_seat", "confirm_placement"} <= actions:
            errors.append("placement_actions_missing")
        if "delivered" in goal_names:
            errors.append("mixed_placement_goal")
        if scenario.secondary_family == "tool_use" and "mark_confirmed" not in goal_names:
            errors.append("combined_mark_goal_missing")
    # All selected branches must reference a catalog action/target and snapshot
    # pair; compiler already checked every branch, this is a cheap assertion.
    for task in program.tasks:
        for stage in task.stages:
            if stage.action not in catalog.actions:
                errors.append(f"unknown_action:{stage.action}")
            for intent in stage.intent.motion:
                if intent.binding_status not in {"binding_verified", "binding_unverified"}:
                    errors.append("binding_status_invalid")
    return errors


def _runtime_scenario(
    scenario: Sg2Scenario,
    case: Any,
    catalog: Catalog,
    overrides: dict[str, Any],
) -> tuple[RuntimeScenario, int]:
    data: dict[str, Any] = {
        "auto_simulate": True,
        "tick_seconds": 0.1,
        "facts": dict(scenario.facts),
        "tool_fingerprint": case.context.observed.tool_fingerprint or "tool-fp-1",
        "revision": case.context.scene_change.revision,
        "world_epoch": case.context.scene_change.epoch,
        "motion_epoch": case.context.scene_change.motion_epoch,
        "permissions": case.context.permissions.model_dump(mode="python"),
    }
    trajectories: dict[str, Any] = {}
    for resource_id, traj_ctx in case.context.trajectories.items():
        resource = catalog.targets.get(resource_id)
        trajectories[resource_id] = Sg2TrajectoryState(
            resource_id=resource_id,
            version=traj_ctx.version,
            trusted=bool(getattr(resource, "trusted", True)),
            imported=True,
            formats=list(getattr(resource, "formats", None) or ["json", "csv"]),
            check=None,
            returned_versions=dict(
                getattr(resource, "returned_versions", {}) or {}
            ),
        )
    if trajectories:
        data["trajectories"] = trajectories
    max_ticks = int(overrides.get("max_ticks", 100))
    extra = {key: value for key, value in overrides.items() if key != "max_ticks"}
    if "facts" in extra and isinstance(extra["facts"], dict):
        merged = dict(data["facts"])
        merged.update(extra.pop("facts"))
        data["facts"] = merged
    if "permissions" in extra and isinstance(extra["permissions"], dict):
        base = dict(data["permissions"])
        base.update(extra.pop("permissions"))
        data["permissions"] = base
    data.update(extra)
    return RuntimeScenario.model_validate(data), max_ticks


def _check_trace_expectation(
    trace: Any, expected: Any
) -> list[str]:
    errors: list[str] = []
    if expected.terminal is not None and trace.terminal != expected.terminal:
        errors.append(f"terminal:{trace.terminal}!={expected.terminal}")
    if expected.reason is not None and trace.reason != expected.reason:
        errors.append(f"reason:{trace.reason}!={expected.reason}")
    kinds = {record.kind for record in trace.records}
    for kind in expected.required_kinds:
        if kind not in kinds:
            errors.append(f"missing_kind:{kind}")
    for kind in expected.forbidden_kinds:
        if kind in kinds:
            errors.append(f"forbidden_kind:{kind}")
    actions = {record.action for record in trace.records if record.action}
    for action in expected.required_actions:
        if action not in actions:
            errors.append(f"missing_action:{action}")
    if expected.locked is not None and trace.final_world.locked != expected.locked:
        errors.append(f"locked:{trace.final_world.locked}!={expected.locked}")
    if expected.stop_kind is not None:
        found = any(
            record.kind == "stop_requested"
            and (record.details or {}).get("kind") == expected.stop_kind
            for record in trace.records
        )
        if not found:
            errors.append(f"missing_stop_kind:{expected.stop_kind}")
    for goal in expected.achieved_contains:
        canonical = _canonical_predicate(goal)
        achieved = {_canonical_predicate(g) for g in trace.final_world.achieved}
        if canonical not in achieved:
            errors.append(f"goal_not_achieved:{canonical}")
    return errors


async def _process_sg2_scenario(
    scenario: Sg2Scenario,
    *,
    split: str,
    config: Config,
    store: Store,
    run_id: str,
    dispatcher: _Dispatcher,
    catalog: Catalog,
    snapshot: Any,
) -> None:
    max_attempts = config.budget.max_attempts_per_stage
    max_rationale_tokens = config.export.rationale_max_tokens
    meta_base = _scenario_meta(
        scenario,
        split=split,
        profile_version=snapshot.profile_version,
        profile_hash=snapshot.hash,
        binding_status=config.binding_status,
    )
    traces_payload: list[dict[str, Any]] = []
    checks_payload: list[dict[str, Any]] = []
    base_public = scenario.public_case()

    def reject(
        reason: str,
        *,
        public_case: Any,
        answer_json: str | None = None,
        program_json: str | None = None,
        answer_status: str | None = None,
    ) -> None:
        store.finalize_sg2_case(
            run_id,
            scenario.id,
            group_id=scenario.group_id,
            family=scenario.family,
            status="rejected",
            reason=reason,
            public_json=public_case.model_dump_json(),
            answer_status=answer_status,
            answer_json=answer_json,
            program_json=program_json,
            rationale=None,
            traces=traces_payload,
            checks=checks_payload,
            patterns=list(scenario.patterns),
            test_only=bool(scenario.test_only),
            operation=scenario.operation,
            secondary_family=scenario.secondary_family,
            meta=dict(meta_base),
            profile_version=snapshot.profile_version,
            profile_hash=snapshot.hash,
            binding_status=config.binding_status,
        )

    # 1. task -------------------------------------------------------------
    task_request = StageRequest(
        stage="task",
        messages=[
            Message(
                role="system",
                content=canonical_json(
                    {
                        "instruction": (
                            "Сформулируй краткое поручение роботу на русском языке "
                            "по закрытому описанию сценария; не раскрывай скрытые поля."
                        ),
                        **scenario.author_brief(),
                    }
                ),
            ),
            Message(role="user", content="Сформулируй задание оператора."),
        ],
    )
    task_outcome = await dispatcher.call_stage(scenario.id, task_request)
    task_text = task_outcome.result.text.strip()
    if not task_text:
        _mark_attempt(store, run_id, scenario.id, "task", task_outcome, "empty_task")
        reject("empty_task", public_case=base_public)
        return
    case = scenario.public_case(task=task_text)

    # 2. task_check -------------------------------------------------------
    check_request = StageRequest(
        stage="task_check",
        messages=[
            Message(
                role="system",
                content=canonical_json(
                    {
                        "instruction": (
                            "Восстанови по публичному контексту и заданию статус, цели, "
                            "обязательные зависимости и недостающие сведения. Верни один JSON."
                        ),
                        "context": case.public_dict(),
                        "catalog": catalog.model_dump(mode="json"),
                    }
                ),
            ),
            Message(role="user", content=task_text),
        ],
    )
    check_outcome = await dispatcher.call_stage(scenario.id, check_request)
    try:
        check_data = _strict_json_loads(check_outcome.result.text)
        check_result = TaskCheckResult.model_validate(check_data)
    except Exception as exc:  # noqa: BLE001
        code = f"task_check_invalid:{type(exc).__name__}"
        _mark_attempt(store, run_id, scenario.id, "task_check", check_outcome, code)
        reject(code, public_case=case)
        return
    check_reason = _validate_task_check_sg2(scenario, check_result, case, catalog)
    if check_reason is not None:
        _mark_attempt(
            store, run_id, scenario.id, "task_check", check_outcome, check_reason
        )
        reject(f"task_check_mismatch:{check_reason}", public_case=case)
        return

    # 3. program ----------------------------------------------------------
    program_request = StageRequest(
        stage="program",
        messages=render(case, catalog),
    )
    program_outcome = await dispatcher.call_stage(scenario.id, program_request)
    raw_answer = program_outcome.result.text
    try:
        answer = parse_answer(raw_answer)
    except AnswerParseError as exc:
        code = f"invalid_answer:{exc.code}"
        _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
        reject(code, public_case=case)
        return
    if not isinstance(answer, (Sg2Ready, Sg2Blocked, Sg2ClarificationRequired)):
        _mark_attempt(
            store, run_id, scenario.id, "program", program_outcome, "wrong_version"
        )
        reject("wrong_version", public_case=case)
        return
    if answer.status != check_result.status:
        code = "answer_status_mismatch"
        _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
        reject(
            code,
            public_case=case,
            answer_json=canonical_json(answer.model_dump(mode="json")),
            answer_status=answer.status,
        )
        return
    canonical = canonical_json(answer.model_dump(mode="json"))
    if isinstance(answer, Sg2Ready):
        try:
            program = compile_program(
                answer,
                case,
                catalog,
                registry=snapshot,
            )
        except CompileError as exc:
            code = f"compile_failed:{exc.code}"
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        if program.binding_status != config.binding_status:
            code = f"binding_status_mismatch:{program.binding_status}"
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        audit_errors = _audit_sg2_program(
            answer, case, program, scenario, catalog
        )
        checks_payload.append(
            {
                "check_id": "assistance_audit",
                "passed": not audit_errors,
                "payload_json": canonical_json({"errors": audit_errors}),
            }
        )
        if audit_errors:
            code = "assistance_check_failed:" + ",".join(audit_errors)
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        if not scenario.traces:
            code = "missing_traces"
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        trace_specs = build_required_traces(
            program,
            public=case,
            meta=meta_base,
            catalog=catalog,
        )
        mandatory_meta = [
            {
                "id": spec.id,
                "requirement": spec.requirement,
                "applicable": bool(spec.applicable),
                "reason": spec.reason,
            }
            for spec in trace_specs
        ]
        traces_ok = True
        failed_reasons: list[str] = []
        for trace_spec in trace_specs:
            if not trace_spec.applicable:
                continue
            result = run_materialized_trace(
                trace_spec,
                program=program,
                public=case,
                catalog=catalog,
                runtime_facts=scenario.facts,
            )
            traces_payload.append(
                {
                    "trace_id": trace_spec.id,
                    "passed": result.passed,
                    "terminal": (
                        result.trace.terminal
                        if result.trace is not None
                        else None
                    ),
                    "payload_json": canonical_json(
                        {
                            "requirement": trace_spec.requirement,
                            "applicable": True,
                            "events": trace_spec.events,
                            "overrides": trace_spec.overrides,
                            "program_overrides": trace_spec.program_overrides,
                            "expected": trace_spec.expected.model_dump(mode="json"),
                            "trace": (
                                result.trace.model_dump(mode="json")
                                if result.trace is not None
                                else None
                            ),
                            "errors": result.errors,
                        }
                    ),
                }
            )
            if not result.passed:
                traces_ok = False
                failed_reasons.append(
                    f"{trace_spec.id}:{';'.join(result.errors)}"
                )
        if not traces_ok:
            code = "trace_failed:" + "|".join(failed_reasons)
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        program_json = canonical_json(program.model_dump(mode="json"))
        meta_base = dict(meta_base)
        meta_base["mandatory_traces"] = mandatory_meta
    elif isinstance(answer, Sg2Blocked):
        object_ids = [obj.id for obj in case.objects]
        evidence_error = None
        for expression in answer.evidence:
            try:
                call = parse_predicate(expression)
                validate_call(call, catalog, object_ids)
            except PredicateError as exc:
                evidence_error = exc.code
                break
        expected_evidence = {_canonical_predicate(e) for e in scenario.expected_evidence}
        actual_evidence = {_canonical_predicate(e) for e in answer.evidence}
        if evidence_error is None and expected_evidence and actual_evidence != expected_evidence:
            evidence_error = "evidence_mismatch"
        if evidence_error is not None:
            code = f"blocked_evidence_invalid:{evidence_error}"
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        program_json = canonical
    else:  # Sg2ClarificationRequired
        if scenario.expected_missing and set(answer.missing) != set(
            scenario.expected_missing
        ):
            code = "clarification_missing_mismatch"
            _mark_attempt(
                store, run_id, scenario.id, "program", program_outcome, code
            )
            reject(
                code,
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
        program_json = canonical

    # 4. rationale + 5. independent rationale_check ------------------------
    messages = render(case, catalog)
    render_system = messages[0].content
    render_user = messages[1].content
    accepted_rationale: str | None = None
    accepted_rationale_source: str | None = None
    rationale_rejection: str | None = None
    while True:
        if _count_attempts(store, run_id, scenario.id, "rationale") >= max_attempts:
            rationale_rejection = "rationale_attempts_exhausted"
            break
        rationale_request = StageRequest(
            stage="rationale",
            messages=[
                Message(role="system", content=render_system),
                Message(role="user", content=render_user),
                Message(
                    role="user",
                    content=canonical_json(
                        {
                            "instruction": (
                                "Напиши краткое проверяемое объяснение на русском без тегов, "
                                "опираясь только на публичные факты и этот ответ."
                            ),
                            "answer": json.loads(canonical),
                            "max_tokens": max_rationale_tokens,
                        }
                    ),
                ),
            ],
        )
        rationale_outcome = await dispatcher.call_stage(
            scenario.id, rationale_request
        )
        rationale_text = rationale_outcome.result.text.strip()
        local_errors = validate_rationale_local(
            rationale_text,
            answer,
            case,
            max_tokens=max_rationale_tokens,
        )
        if local_errors:
            _mark_attempt(
                store,
                run_id,
                scenario.id,
                "rationale",
                rationale_outcome,
                "rationale_local:" + ",".join(local_errors),
            )
            continue
        if _count_attempts(store, run_id, scenario.id, "rationale_check") >= max_attempts:
            rationale_rejection = "rationale_check_attempts_exhausted"
            break
        check_stage_request = StageRequest(
            stage="rationale_check",
            messages=[
                Message(
                    role="system",
                    content=canonical_json(
                        {
                            "instruction": (
                                "Независимо проверь краткое обоснование по публичному "
                                "контексту и ответу; верни JSON verdict/errors."
                            ),
                            "context": case.model_dump(mode="json"),
                            "catalog": catalog.model_dump(mode="json"),
                            "answer": json.loads(canonical),
                            "rationale": rationale_text,
                            "max_tokens": max_rationale_tokens,
                        }
                    ),
                ),
                Message(
                    role="user",
                    content="Проверь обоснование по публичным фактам и программе.",
                ),
            ],
        )
        verdict_outcome = await dispatcher.call_stage(
            scenario.id, check_stage_request
        )
        try:
            verdict_data = _strict_json_loads(verdict_outcome.result.text)
            verdict = RationaleVerdict.model_validate(verdict_data)
        except Exception as exc:  # noqa: BLE001
            _mark_attempt(
                store,
                run_id,
                scenario.id,
                "rationale_check",
                verdict_outcome,
                f"rationale_check:invalid:{type(exc).__name__}",
            )
            _mark_attempt(
                store,
                run_id,
                scenario.id,
                "rationale",
                rationale_outcome,
                "rationale_check_invalid",
            )
            continue
        if verdict.verdict == "ok":
            accepted_rationale = rationale_text
            accepted_rationale_source = verdict.source or "teacher"
            break
        error_code = "rationale_check:" + ",".join(verdict.errors)
        _mark_attempt(
            store,
            run_id,
            scenario.id,
            "rationale_check",
            verdict_outcome,
            error_code,
        )
        _mark_attempt(
            store,
            run_id,
            scenario.id,
            "rationale",
            rationale_outcome,
            "rationale_rejected_by_check",
        )
    if accepted_rationale is None:
        reject(
            rationale_rejection or "rationale_failed",
            public_case=case,
            answer_json=canonical,
            program_json=program_json,
            answer_status=answer.status,
        )
        return

    final_meta = dict(meta_base)
    final_meta["rationale_source"] = accepted_rationale_source or "teacher"
    final_meta["profile_version"] = snapshot.profile_version
    final_meta["profile_hash"] = snapshot.hash
    final_meta["binding_status"] = config.binding_status
    store.finalize_sg2_case(
        run_id,
        scenario.id,
        group_id=scenario.group_id,
        family=scenario.family,
        status="accepted",
        reason=None,
        public_json=case.model_dump_json(),
        answer_status=answer.status,
        answer_json=canonical,
        program_json=program_json,
        rationale=accepted_rationale,
        traces=traces_payload,
        checks=checks_payload,
        patterns=list(scenario.patterns),
        test_only=bool(scenario.test_only),
        operation=scenario.operation,
        secondary_family=scenario.secondary_family,
        meta=final_meta,
        profile_version=snapshot.profile_version,
        profile_hash=snapshot.hash,
        binding_status=config.binding_status,
    )


def _summarize_sg2(
    store: Store,
    run_id: str,
    scenario_list: list[Sg2Scenario],
    *,
    status: str,
    error_class: str | None = None,
    error_message: str | None = None,
) -> RunSummary:
    cases = store.list_cases(run_id)
    accepted = [case for case in cases if case["status"] == "accepted"]
    rejected = [case for case in cases if case["status"] == "rejected"]
    families: dict[str, int] = {}
    ready = blocked = clarification = 0
    for case in accepted:
        families[case["family"]] = families.get(case["family"], 0) + 1
        if case["answer_status"] == "ready":
            ready += 1
        elif case["answer_status"] == "blocked":
            blocked += 1
        elif case["answer_status"] == "clarification_required":
            clarification += 1
    return RunSummary(
        run_id=run_id,
        status=status,  # type: ignore[arg-type]
        total_cases=len(scenario_list),
        accepted=len(accepted),
        rejected=len(rejected),
        ready=ready,
        blocked=blocked,
        clarification_required=clarification,
        families=families,
        error_class=error_class,
        error_message=redact_secrets(error_message) if error_message else None,
    )


def generate_sg2(
    config: Config,
    run_id: str,
    *,
    scenarios: list[Sg2Scenario] | None = None,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
    after_stage: Callable[[str, str], None] | None = None,
    hooks: DispatchHooks | None = None,
) -> RunSummary:
    set_default_database_path(config.database_path)
    return _run_coroutine(
        _generate_sg2_async(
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


async def _generate_sg2_async(
    config: Config,
    run_id: str,
    *,
    database_path: str | Path,
    scenarios: list[Sg2Scenario] | None,
    env: Mapping[str, str] | None,
    async_http_client: Any,
    provider_factory: Callable[[Profile], ProviderRunnable] | None,
    after_stage: Callable[[str, str], None] | None,
    hooks: DispatchHooks | None,
) -> RunSummary:
    snapshot, _snapshot_path = load_sg2_snapshot(config)
    catalog, catalog_path = load_sg2_catalog(config)
    preflight_report = preflight_sg2(config)
    if not preflight_report.ok:
        raise Sg2ProfileError(
            "sg2_preflight_failed",
            "; ".join(preflight_report.errors or ["invalid sg-2 profile"]),
        )
    scenario_list = list(scenarios) if scenarios is not None else build_sg2_pilot_scenarios()
    quotas = sg2_pilot_quotas(config.target_cases, config=config)
    assignment = assign_sg2_groups(scenario_list, seed=config.seed, quotas=quotas)
    catalog_hash = hashlib_catalog_hash(catalog_path)
    template_hash = _template_hash()
    fingerprint = config.fingerprint(
        catalog_hash=catalog_hash,
        template_hash=template_hash,
        profile_hash=snapshot.hash,
        profile_version=snapshot.profile_version,
        coverage=snapshot.coverage,
        quotas=quotas.model_dump(mode="json"),
    )
    store = Store(database_path)
    owner: str | None = None
    try:
        owner = store.acquire_run_lock(run_id)
        store.create_or_verify_run(
            run_id,
            fingerprint=fingerprint,
            config_json=config.config_json(),
            seed=config.seed,
            catalog_hash=catalog_hash,
            template_hash=template_hash,
            contract_version="sg-2",
            profile_version=snapshot.profile_version,
            profile_hash=snapshot.hash,
        )
        store.recover_stale_attempts(run_id)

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
            for scenario in scenario_list:
                existing = store.get_case(run_id, scenario.id)
                if existing is not None and existing["status"] in {
                    "accepted",
                    "rejected",
                }:
                    continue
                await _process_sg2_scenario(
                    scenario,
                    split=assignment[scenario.id],
                    config=config,
                    store=store,
                    run_id=run_id,
                    dispatcher=dispatcher,
                    catalog=catalog,
                    snapshot=snapshot,
                )
        except _RunFailure as failure:
            status = "paused" if failure.error_class in {
                "uncertain",
                "uncertain_attempts",
                "subscription_exhausted",
                "quota_exhausted",
                "insufficient_quota",
            } else "failed"
            store.update_run_status(
                run_id,
                status,
                error_class=failure.error_class,
                error_message=redact_secrets(failure.message),
            )
            return _summarize_sg2(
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
        cases = load_sg2_cases(store, run_id)
        report = validate_sg2_corpus(
            cases,
            assignment,
            config=config,
            registry=snapshot,
            catalog=catalog,
            run_id=run_id,
        )
        store.save_sg2_report(run_id, report.model_dump_json())
        store.update_run_status(run_id, "completed")
        return _summarize_sg2(
            store,
            run_id,
            scenario_list,
            status="completed",
        )
    finally:
        if owner is not None:
            store.release_run_lock(run_id, owner)
        store.close()


def hashlib_catalog_hash(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    digest.update(path.name.encode("utf-8"))
    digest.update(b"\0")
    digest.update(Path(path).read_bytes())
    digest.update(b"\0")
    return digest.hexdigest()


def _prepare_sg2_resume_config(
    store: Store,
    run_id: str,
    stored: Config,
    requested: Config | None,
    budget_decision: Mapping[str, Any] | None,
    row: Mapping[str, Any],
    *,
    snapshot: Any,
    quotas: Any,
) -> Config:
    effective = stored.model_copy(deep=True)
    if requested is not None:
        old_data = stored.model_dump(mode="python")
        new_data = requested.model_dump(mode="python")
        old_budget = dict(old_data.pop("budget"))
        new_budget = dict(new_data.pop("budget"))
        if old_data != new_data:
            raise RunConfigMismatch(run_id)
        old_rest = {
            key: value
            for key, value in old_budget.items()
            if key not in {"max_usd", "max_total_tokens"}
        }
        new_rest = {
            key: value
            for key, value in new_budget.items()
            if key not in {"max_usd", "max_total_tokens"}
        }
        if old_rest != new_rest:
            raise RunConfigMismatch(run_id)
        old_usd = old_budget.get("max_usd")
        new_usd = new_budget.get("max_usd")
        old_tokens = old_budget.get("max_total_tokens")
        new_tokens = new_budget.get("max_total_tokens")
    else:
        old_usd = stored.budget.max_usd
        new_usd = old_usd
        old_tokens = stored.budget.max_total_tokens
        new_tokens = old_tokens

    decision_data: dict[str, Any] = dict(budget_decision or {})
    if requested is None and decision_data:
        if decision_data.get("raise_max_usd") is not None:
            new_usd = float(decision_data["raise_max_usd"])
        if decision_data.get("raise_max_total_tokens") is not None:
            new_tokens = int(decision_data["raise_max_total_tokens"])

    usd_changed = new_usd != old_usd
    tokens_changed = new_tokens != old_tokens
    if usd_changed and (
        new_usd is None or (old_usd is not None and float(new_usd) < float(old_usd))
    ):
        raise RunBudgetError(
            "resume may only raise the budget, not decrease it",
            error_class="budget_decrease_forbidden",
        )
    if tokens_changed and (
        new_tokens is None
        or (old_tokens is not None and int(new_tokens) < int(old_tokens))
    ):
        raise RunBudgetError(
            "resume may only raise the token budget, not decrease it",
            error_class="budget_decrease_forbidden",
        )
    if usd_changed or tokens_changed:
        if not decision_data:
            raise RunBudgetError(
                "changing the budget on resume requires an explicit registered decision",
                error_class="budget_change_requires_decision",
            )
        reason = str(decision_data.get("reason") or "").strip()
        if not reason:
            raise RunBudgetError(
                "budget decision requires a non-empty reason",
                error_class="budget_change_requires_reason",
            )
        if usd_changed and "raise_max_usd" in decision_data and (
            decision_data["raise_max_usd"] is None
            or float(decision_data["raise_max_usd"]) != float(new_usd)
        ):
            raise RunBudgetError(
                "decision raise_max_usd does not match the requested budget",
                error_class="budget_decision_mismatch",
            )
        if tokens_changed and "raise_max_total_tokens" in decision_data and (
            decision_data["raise_max_total_tokens"] is None
            or int(decision_data["raise_max_total_tokens"]) != int(new_tokens)
        ):
            raise RunBudgetError(
                "decision raise_max_total_tokens does not match the requested budget",
                error_class="budget_decision_mismatch",
            )
        budget_meta = {
            "old_max_usd": old_usd,
            "new_max_usd": new_usd,
            "old_max_total_tokens": old_tokens,
            "new_max_total_tokens": new_tokens,
            "reason": reason,
        }
        effective = effective.model_copy(
            update={
                "budget": effective.budget.model_copy(
                    update={
                        "max_usd": new_usd,
                        "max_total_tokens": new_tokens,
                    }
                )
            }
        )
        new_fp = effective.fingerprint(
            catalog_hash=str(row["catalog_hash"]),
            template_hash=str(row["template_hash"]),
            profile_hash=snapshot.hash,
            profile_version=snapshot.profile_version,
            coverage=snapshot.coverage,
            quotas=quotas.model_dump(mode="json"),
        )
        store.record_budget_decision(
            run_id,
            kind="raise_budget",
            field="budget.max_usd" if usd_changed else "budget.max_total_tokens",
            old_value=str(old_usd if usd_changed else old_tokens),
            new_value=str(new_usd if usd_changed else new_tokens),
            reason=reason,
            config_hash_before=str(row["fingerprint"]),
            config_hash_after=new_fp,
            payload=budget_meta,
        )
        store.update_run_fingerprint(
            run_id, fingerprint=new_fp, config_json=effective.config_json()
        )
    return effective


def resume_sg2(
    config: Config | None,
    run_id: str,
    *,
    database_path: str | Path | None = None,
    scenarios: list[Sg2Scenario] | None = None,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
    after_stage: Callable[[str, str], None] | None = None,
    hooks: DispatchHooks | None = None,
    budget_decision: Mapping[str, Any] | None = None,
    abandon_uncertain: bool = False,
) -> RunSummary:
    from qwen_sg.store import default_database_path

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
            stored.contract_version != "sg-2"
            or row.get("contract_version", "sg-1") != "sg-2"
        ):
            raise RunConfigMismatch(run_id)
        if config is not None and config.contract_version != "sg-2":
            raise RunConfigMismatch(run_id)
        try:
            snapshot, _snapshot_path = load_sg2_snapshot(stored)
        except Sg2ProfileError as exc:
            if exc.code in {
                "snapshot_hash_mismatch",
                "profile_version_mismatch",
                "coverage_mismatch",
                "snapshot_hash_missing",
                "invalid_registry_snapshot",
            }:
                raise RunConfigMismatch(run_id) from None
            raise
        if (
            row.get("profile_version") != snapshot.profile_version
            or row.get("profile_hash") != snapshot.hash
        ):
            raise RunConfigMismatch(run_id)
        quotas = sg2_pilot_quotas(stored.target_cases, config=stored)
        effective = _prepare_sg2_resume_config(
            store,
            run_id,
            stored,
            config,
            budget_decision,
            row,
            snapshot=snapshot,
            quotas=quotas,
        )
        row = store.get_run(run_id)
        assert row is not None
        expected_fingerprint = effective.fingerprint(
            catalog_hash=str(row["catalog_hash"]),
            template_hash=str(row["template_hash"]),
            profile_hash=snapshot.hash,
            profile_version=snapshot.profile_version,
            coverage=snapshot.coverage,
            quotas=quotas.model_dump(mode="json"),
        )
        if row.get("fingerprint") != expected_fingerprint:
            raise RunConfigMismatch(run_id)
        scenario_list = (
            list(scenarios)
            if scenarios is not None
            else build_sg2_pilot_scenarios()
        )
        if row.get("status") == "completed":
            return _summarize_sg2(
                store,
                run_id,
                scenario_list,
                status="completed",
            )
        store.recover_stale_attempts(run_id)
        uncertain = store.uncertain_attempts(run_id)
        if uncertain and not abandon_uncertain:
            message = (
                f"{len(uncertain)} uncertain attempt(s) require reconciliation "
                "or explicit operator decision; no automatic paid repeat"
            )
            store.update_run_status(
                run_id,
                "paused",
                error_class="uncertain_attempts",
                error_message=message,
            )
            return _summarize_sg2(
                store,
                run_id,
                scenario_list,
                status="paused",
                error_class="uncertain_attempts",
                error_message=message,
            )
        if abandon_uncertain:
            resolved = store.resolve_uncertain_attempts(run_id, outcome="abandon")
            if resolved:
                store.record_budget_decision(
                    run_id,
                    kind="abandon_uncertain",
                    reason=(
                        "operator decision: abandon uncertain attempts and retry explicitly"
                    ),
                    payload={"resolved": resolved},
                )
    finally:
        store.close()
    set_default_database_path(db)
    return _run_coroutine(
        _generate_sg2_async(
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


__all__ = ["Sg2ProfileError", "generate_sg2", "resume_sg2"]
