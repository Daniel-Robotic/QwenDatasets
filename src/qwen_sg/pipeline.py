"""Generation pipeline: five LangChain stages, validation, traces and storage."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from qwen_sg.assembly import (
    PHYSICAL_FEASIBILITY,
    AssemblyCatalog,
    audit_assembly_program,
    load_assembly_catalog,
    load_default_assembly_catalog,
)
from qwen_sg.budget import BudgetManager
from qwen_sg.catalog import Catalog, load_catalog, load_default_catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.config import Config
from qwen_sg.dispatch import DispatchCoordinator, DispatchHooks
from qwen_sg.engine import simulate
from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    canonical_json,
    redact_secrets,
)
from qwen_sg.models import (
    Answer,
    AnswerParseError,
    Blocked,
    Dependency,
    Message,
    PublicCase,
    Ready,
    StrictModel,
    parse_answer,
)
from qwen_sg.oracle import check
from qwen_sg.predicates import (
    PredicateError,
    parse_predicate,
    validate_call,
)
from qwen_sg.prompt import render
from qwen_sg.providers import (
    Profile,
    build_provider,
    catalog_path_for_name,
)
from qwen_sg.rationale import validate_rationale_local
from qwen_sg.scenarios import (
    Scenario,
    StructuralPlanner,
    build_scenarios,
    canonical_answer,
    has_scale_fields,
    iter_structural_scenarios,
)
from qwen_sg.store import (
    RunBudgetError,
    RunConfigMismatch,
    RunLockedError,
    Store,
    default_database_path,
    set_default_database_path,
)
from qwen_sg.world import World

Status = Literal["ready", "blocked", "clarification_required"]


class TaskCheckResult(StrictModel):
    status: Status
    goals: list[str] = Field(default_factory=list)
    dependencies: list[Dependency] = Field(default_factory=list)
    preferences: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    question: str | None = None
    reason: str | None = None

    @field_validator("goals", "preferences", "evidence")
    @classmethod
    def _predicates(cls, values: list[str]) -> list[str]:
        for value in values:
            try:
                parse_predicate(value)
            except PredicateError as exc:
                raise ValueError(f"invalid predicate {value!r}: {exc}") from exc
        return values

    @model_validator(mode="after")
    def _shape(self) -> TaskCheckResult:
        if self.status == "ready":
            if not self.goals:
                raise ValueError("ready task check requires goals")
        elif self.status == "blocked":
            if not self.evidence:
                raise ValueError("blocked task check requires evidence")
            if self.goals:
                raise ValueError("blocked task check must not contain goals")
        else:
            if not self.missing:
                raise ValueError("clarification task check requires missing")
            if self.goals:
                raise ValueError("clarification task check must not contain goals")
        return self


class RationaleVerdict(StrictModel):
    verdict: Literal["ok", "reject"]
    errors: list[str] = Field(default_factory=list)
    source: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> RationaleVerdict:
        if self.verdict == "ok" and self.errors:
            raise ValueError("ok verdict must not carry errors")
        if self.verdict == "reject" and not self.errors:
            raise ValueError("reject verdict must carry errors")
        return self


class RunSummary(StrictModel):
    run_id: str
    status: Literal["completed", "failed", "paused", "interrupted"]
    total_cases: int = 0
    accepted: int = 0
    rejected: int = 0
    ready: int = 0
    blocked: int = 0
    clarification_required: int = 0
    families: dict[str, int] = Field(default_factory=dict)
    error_class: str | None = None
    error_message: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    completed_cases: int = 0
    first_attempt_accepted: int = 0
    accepted_after_repair: int = 0
    repair_count: int = 0
    unique_tasks: int = 0
    complete_pairs: int = 0
    prepared_continuations: int = 0
    uncertain_requests: int = 0
    uncertain_resolved_requests: int = 0
    cost_usd: str = "0"
    cost_per_accepted_case: str | None = None
    cost_per_unique_task: str | None = None
    results_separation: dict[str, Any] = Field(default_factory=dict)
    executed_coverage: dict[str, Any] = Field(default_factory=dict)
    tokens: int = 0
    estimate_charges: int = 0
    cost_estimated: bool = False
    tokens_estimated: bool = False
    diagnostic_summary: dict[str, Any] = Field(default_factory=dict)
    diagnostic_details: list[dict[str, Any]] = Field(default_factory=list)
    pause_reason: str | None = None
    consecutive_rejections: int = 0
    acceptance_gate: dict[str, Any] = Field(default_factory=dict)
    acceptance_fraction: str = "0/0"
    acceptance_threshold_met: bool = False
    acceptance_reasons: list[str] = Field(default_factory=list)
    acceptance_warnings: list[str] = Field(default_factory=list)
    smoke_report: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.status == "completed"


class _RunFailure(Exception):
    def __init__(self, error_class: str, message: str) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.message = message


class _StageOutcome(StrictModel):
    result: ProviderResult
    attempt: int | None = None
    reused: bool = False


def canonical_answer_json(answer: Answer) -> str:
    return canonical_answer(answer)


def _strict_json_loads(raw: str) -> Any:
    def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key {key!r}")
            out[key] = value
        return out

    def _constant(token: str) -> Any:
        raise ValueError(f"non-finite JSON constant {token!r}")

    def _float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    return json.loads(
        raw,
        object_pairs_hook=_pairs,
        parse_constant=_constant,
        parse_float=_float,
    )


def _canonical_predicate(text: str) -> str:
    return parse_predicate(text).canonical()


def _template_hash() -> str:
    import qwen_sg.prompt as prompt_module

    source = Path(prompt_module.__file__).read_bytes()
    digest = hashlib.sha256()
    digest.update(b"qwen-sg-template-v1\0")
    digest.update(source)
    return digest.hexdigest()


def _catalog_hash(files: dict[str, Path]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(Path(files[name]).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _resolve_catalogs(
    scenario_list: list[Scenario], config: Config
) -> tuple[dict[str, Catalog], dict[str, AssemblyCatalog], dict[str, Path]]:
    catalogs: dict[str, Catalog] = {}
    assembly_catalogs: dict[str, AssemblyCatalog] = {}
    files: dict[str, Path] = {}
    for scenario in scenario_list:
        name = scenario.catalog_name
        if name in catalogs:
            continue
        if name == "handover_v1":
            path = catalog_path_for_name("handover_v1.yaml")
            catalogs[name] = load_default_catalog("handover_v1")
            files[name] = path
        elif name == "assembly_v1":
            configured = Path(config.assembly_catalog)
            if not configured.exists():
                configured = catalog_path_for_name(config.assembly_catalog)
            if configured.exists():
                assembly = load_assembly_catalog(configured)
                files[name] = configured
            else:
                assembly = load_default_assembly_catalog()
                files[name] = Path(__file__).resolve().parent / "catalogs" / "assembly.yaml"
            assembly_catalogs[name] = assembly
            catalogs[name] = assembly.sg1_catalog()
        else:
            path = catalog_path_for_name(f"{name}.yaml")
            catalogs[name] = load_catalog(path)
            files[name] = path
    return catalogs, assembly_catalogs, files


class _Dispatcher:
    """Pipeline adapter over the shared dispatch coordinator."""

    def __init__(
        self,
        *,
        config: Config,
        store: Store,
        run_id: str,
        provider_factory: Callable[[Profile], ProviderRunnable],
        after_stage: Callable[[str, str], None] | None,
        hooks: DispatchHooks | None = None,
        env: Mapping[str, str] | None = None,
        async_http_client: Any = None,
    ) -> None:
        self.config = config
        self.store = store
        self.run_id = run_id
        self.after_stage = after_stage
        user_hooks = hooks or DispatchHooks()

        def chain_after_record(
            case_id: str, stage: str, attempt: int
        ) -> None:
            if user_hooks.after_record is not None:
                user_hooks.after_record(case_id, stage, attempt)
            if self.after_stage is not None:
                self.after_stage(stage, case_id)

        combined = DispatchHooks(
            before_send=user_hooks.before_send,
            after_send=user_hooks.after_send,
            after_record=chain_after_record,
        )
        budget_manager = BudgetManager(config)
        budget_manager.restore_from_store(store, run_id)
        self.coordinator = DispatchCoordinator(
            config,
            env=env,
            async_http_client=async_http_client,
            provider_factory=provider_factory,
            store=store,
            run_id=run_id,
            budget_manager=budget_manager,
            hooks=combined,
        )

    async def call_stage(self, case_id: str, request: StageRequest) -> _StageOutcome:
        try:
            outcome = await self.coordinator.invoke_stage_outcome(
                case_id, request
            )
        except ProviderError as exc:
            raise _RunFailure(exc.error_class, exc.message) from None
        return _StageOutcome(
            result=outcome.result,
            attempt=outcome.attempt,
            reused=outcome.reused,
        )


def _mark_attempt(
    store: Store,
    run_id: str,
    case_id: str,
    stage: str,
    outcome: _StageOutcome,
    code: str,
) -> None:
    if outcome.attempt is not None and not outcome.reused:
        store.mark_attempt_rejected(
            run_id, case_id, stage, outcome.attempt, code
        )


async def _process_scenario(
    scenario: Scenario,
    *,
    config: Config,
    store: Store,
    run_id: str,
    dispatcher: _Dispatcher,
    catalogs: dict[str, Catalog],
    assembly_catalogs: dict[str, AssemblyCatalog],
) -> None:
    catalog = catalogs[scenario.catalog_name]
    assembly_catalog = assembly_catalogs.get(scenario.catalog_name)
    max_attempts = config.budget.max_attempts_per_stage
    max_rationale_tokens = config.export.rationale_max_tokens
    traces_payload: list[dict[str, Any]] = []
    checks_payload: list[dict[str, Any]] = []
    scenario_meta = _scenario_meta(scenario)

    def reject(reason: str, *, public_case: PublicCase, answer_json: str | None = None,
               program_json: str | None = None, answer_status: str | None = None) -> None:
        store.finalize_case(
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
            assembly_checks=checks_payload,
            patterns=list(scenario.patterns),
            test_only=bool(scenario.test_only),
            operation=scenario.operation,
            secondary_family=scenario.secondary_family,
            meta=scenario_meta,
        )

    # 1. task (author) -----------------------------------------------------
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
        reject(
            "empty_task",
            public_case=scenario.public_case(),
        )
        return
    case = scenario.public_case(task=task_text)

    # 2. task_check (independent reconstruction) ---------------------------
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

    task_check_reason = _validate_task_check(scenario, check_result, case, catalog)
    if task_check_reason is not None:
        _mark_attempt(
            store, run_id, scenario.id, "task_check", check_outcome, task_check_reason
        )
        reject(
            f"task_check_mismatch:{task_check_reason}",
            public_case=case,
        )
        return

    # 3. program (planner sees only rendered public context + catalog) -----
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
    if answer.status != check_result.status:
        code = "answer_status_mismatch"
        _mark_attempt(store, run_id, scenario.id, "program", program_outcome, code)
        reject(
            code,
            public_case=case,
            answer_json=canonical_answer_json(answer),
            answer_status=answer.status,
        )
        return

    canonical = canonical_answer_json(answer)
    if isinstance(answer, Ready):
        try:
            program = compile_program(answer, case, catalog)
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
        if assembly_catalog is not None:
            secondary = (
                [scenario.secondary_family]
                if scenario.secondary_family is not None
                else []
            )
            verdict = audit_assembly_program(
                answer,
                case,
                program,
                assembly_catalog,
                scenario.family,
                secondary=secondary,
                patterns=list(scenario.patterns),
            )
            audit_payload = {
                "check_id": "role_audit",
                "passed": verdict.passed,
                "payload_json": verdict.model_dump_json(),
            }
            checks_payload.append(audit_payload)
            if not verdict.passed:
                code = "assembly_check_failed:" + ",".join(verdict.errors)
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
        traces_ok = True
        failed_reasons: list[str] = []
        for trace_spec in scenario.traces:
            world = World.handover_v1(case)
            if scenario.world_facts:
                world = world.with_facts(dict(scenario.world_facts))
            trace = simulate(program, world, list(trace_spec.events))
            verdict = check(trace, trace_spec.expected)
            traces_payload.append(
                {
                    "trace_id": trace_spec.id,
                    "passed": verdict.passed,
                    "terminal": trace.terminal,
                    "payload_json": canonical_json(
                        {
                            "verdict": verdict.model_dump(mode="json"),
                            "trace": trace.model_dump(mode="json"),
                        }
                    ),
                }
            )
            if not verdict.passed:
                traces_ok = False
                failed_reasons.append(f"{trace_spec.id}:{';'.join(verdict.errors)}")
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
    elif isinstance(answer, Blocked):
        evidence_error = _validate_evidence(answer.evidence, case, catalog, scenario)
        if evidence_error is not None:
            _mark_attempt(
                store,
                run_id,
                scenario.id,
                "program",
                program_outcome,
                f"blocked_evidence_invalid:{evidence_error}",
            )
            reject(
                f"blocked_evidence_invalid:{evidence_error}",
                public_case=case,
                answer_json=canonical,
                program_json=canonical,
                answer_status=answer.status,
            )
            return
    else:  # ClarificationRequired already validated by strict model
        pass

    # 4. rationale + 5. independent rationale_check ------------------------
    render_messages = render(case, catalog)
    render_system = render_messages[0].content
    render_user = render_messages[1].content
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
            program_json=canonical,
            answer_status=answer.status,
        )
        return

    final_meta = dict(scenario_meta)
    final_meta["rationale_source"] = accepted_rationale_source or "teacher"
    store.finalize_case(
        run_id,
        scenario.id,
        group_id=scenario.group_id,
        family=scenario.family,
        status="accepted",
        reason=None,
        public_json=case.model_dump_json(),
        answer_status=answer.status,
        answer_json=canonical,
        program_json=canonical,
        rationale=accepted_rationale,
        traces=traces_payload,
        assembly_checks=checks_payload,
        patterns=list(scenario.patterns),
        test_only=bool(scenario.test_only),
        operation=scenario.operation,
        secondary_family=scenario.secondary_family,
        meta=final_meta,
    )


def _scenario_meta(scenario: Scenario) -> dict[str, Any]:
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
        "world_facts": dict(scenario.world_facts),
        "traces": [
            {
                "id": trace.id,
                "events": [event.model_dump(mode="json") for event in trace.events],
                "expected": trace.expected.model_dump(mode="json"),
            }
            for trace in scenario.traces
        ],
    }


def _count_attempts(store: Store, run_id: str, case_id: str, stage: str) -> int:
    return len(
        [
            attempt
            for attempt in store.attempts_for_case(run_id, case_id)
            if attempt["stage"] == stage
        ]
    )


def _validate_task_check(
    scenario: Scenario,
    check_result: TaskCheckResult,
    case: PublicCase,
    catalog: Catalog,
) -> str | None:
    if check_result.status != scenario.status:
        return "status"
    if scenario.status == "ready":
        expected_goals = {_canonical_predicate(goal) for goal in scenario.required}
        actual_goals = {_canonical_predicate(goal) for goal in check_result.goals}
        if actual_goals != expected_goals:
            return "goals"
        expected_deps = {
            (_canonical_predicate(dep.before), _canonical_predicate(dep.after))
            for dep in scenario.required_dependencies
        }
        actual_deps = {
            (_canonical_predicate(dep.before), _canonical_predicate(dep.after))
            for dep in check_result.dependencies
        }
        if actual_deps != expected_deps:
            return "dependencies"
        return None
    if scenario.status == "blocked":
        expected = {
            _canonical_predicate(item)
            for item in (scenario.answer.get("evidence") or [])
        }
        actual = {
            _canonical_predicate(item) for item in check_result.evidence
        }
        if expected and actual != expected:
            return "evidence"
        error = _validate_evidence(
            check_result.evidence, case, catalog, scenario
        )
        if error is not None:
            return f"evidence:{error}"
        return None
    expected_missing = set(scenario.answer.get("missing") or [])
    if expected_missing and set(check_result.missing) != expected_missing:
        return "missing"
    return None


def _validate_evidence(
    evidence: list[str],
    case: PublicCase,
    catalog: Catalog,
    scenario: Scenario,
) -> str | None:
    object_ids = [obj.id for obj in case.objects]
    known_facts = {
        _canonical_predicate(key)
        for key in scenario.world_facts
        if isinstance(key, str)
    }
    for expression in evidence:
        try:
            call = parse_predicate(expression)
            resolved = validate_call(call, catalog, object_ids)
        except PredicateError as exc:
            return exc.code
        canonical = resolved.canonical()
        if known_facts and canonical not in known_facts:
            return "unknown_fact"
    return None


def _summarize(
    store: Store,
    config: Config,
    run_id: str,
    scenario_list: list[Scenario],
    *,
    status: str,
    error_class: str | None = None,
    error_message: str | None = None,
    total_cases: int | None = None,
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
        total_cases=(
            total_cases if total_cases is not None else len(scenario_list)
        ),
        accepted=len(accepted),
        rejected=len(rejected),
        ready=ready,
        blocked=blocked,
        clarification_required=clarification,
        families=families,
        error_class=error_class,
        error_message=redact_secrets(error_message) if error_message else None,
        physical_feasibility=PHYSICAL_FEASIBILITY,
    )


def _run_coroutine(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Allow synchronous ``generate`` calls from tests/tools that already have
    # an event loop (for example an async httpx.MockTransport fixture).
    import threading

    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def generate(
    config: Config,
    run_id: str,
    *,
    scenarios: list[Scenario] | None = None,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
    after_stage: Callable[[str, str], None] | None = None,
    hooks: DispatchHooks | None = None,
    smoke: bool = False,
) -> RunSummary:
    """Generate and atomically store all cases for one run id."""
    if smoke and config.contract_version != "v1":
        raise ValueError("smoke mode is only available for contract_version: v1")
    if config.contract_version == "sg-2":
        from qwen_sg.sg2_pipeline import generate_sg2

        return generate_sg2(
            config,
            run_id,
            scenarios=scenarios,  # type: ignore[arg-type]
            env=env,
            async_http_client=async_http_client,
            provider_factory=provider_factory,
            after_stage=after_stage,
            hooks=hooks,
        )
    if config.contract_version == "v1":
        from qwen_sg.v1_pipeline import generate_v1

        return generate_v1(
            config,
            run_id,
            scenarios=scenarios,  # type: ignore[arg-type]
            env=env,
            async_http_client=async_http_client,
            provider_factory=provider_factory,
            after_stage=after_stage,
            hooks=hooks,
            smoke=smoke,
        )
    scale_mode = scenarios is None and has_scale_fields(config)
    if scale_mode:
        scenario_list: list[Scenario] = []
    else:
        scenario_list = (
            list(scenarios) if scenarios is not None else build_scenarios(config)
        )
        if len(scenario_list) > config.max_candidates:
            scenario_list = scenario_list[: config.max_candidates]
    set_default_database_path(config.database_path)
    return _run_coroutine(
        _generate_async(
            config,
            run_id,
            database_path=config.database_path,
            scenario_list=scenario_list,
            env=env,
            async_http_client=async_http_client,
            provider_factory=provider_factory,
            after_stage=after_stage,
            hooks=hooks,
            resume_mode=False,
            abandon_uncertain=False,
            scale_mode=scale_mode,
        )
    )


async def _generate_async(
    config: Config,
    run_id: str,
    *,
    database_path: str | Path,
    scenario_list: list[Scenario],
    env: Mapping[str, str] | None,
    async_http_client: Any,
    provider_factory: Callable[[Profile], ProviderRunnable] | None,
    after_stage: Callable[[str, str], None] | None,
    hooks: DispatchHooks | None,
    resume_mode: bool,
    abandon_uncertain: bool,
    scale_mode: bool,
) -> RunSummary:
    if scale_mode:
        sample_scenarios = iter_structural_scenarios(1, seed=config.seed)
    else:
        sample_scenarios = scenario_list
    catalogs, assembly_catalogs, catalog_files = _resolve_catalogs(
        sample_scenarios, config
    )
    catalog_hash = _catalog_hash(catalog_files)
    template_hash = _template_hash()
    fingerprint = config.fingerprint(
        catalog_hash=catalog_hash, template_hash=template_hash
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
        )
        store.recover_stale_attempts(run_id)
        if abandon_uncertain:
            resolved = store.resolve_uncertain_attempts(
                run_id, outcome="abandon"
            )
            if resolved:
                store.record_budget_decision(
                    run_id,
                    kind="abandon_uncertain",
                    reason="operator decision: abandon uncertain attempts and retry explicitly",
                    payload={"resolved": resolved},
                )
        uncertain = store.uncertain_attempts(run_id)
        if uncertain and not abandon_uncertain:
            store.update_run_status(
                run_id,
                "paused",
                error_class="uncertain_attempts",
                error_message=(
                    f"{len(uncertain)} uncertain attempt(s) require reconciliation "
                    "or explicit operator decision; no automatic paid repeat"
                ),
            )
            return _summarize(
                store,
                config,
                run_id,
                scenario_list,
                status="paused",
                error_class="uncertain_attempts",
                error_message=(
                    f"{len(uncertain)} uncertain attempt(s); resume requires an "
                    "explicit decision"
                ),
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
            if scale_mode:
                from qwen_sg.dedup import DedupIndex
                from qwen_sg.split import load_cases

                existing_cases = load_cases(store, run_id)
                accepted_cases = [
                    case for case in existing_cases if case.decision == "accepted"
                ]
                planner = StructuralPlanner(config, seed=config.seed)
                planner.restore_from_store(store, run_id)
                dedup = DedupIndex(
                    dedup_config=config.dedup,
                    store=store,
                    run_id=run_id,
                )
                dedup.restore_from_store()
                for case in accepted_cases:
                    if case.case_id not in dedup.entries:
                        dedup.add_case(case)
                while len(accepted_cases) < config.target_cases:
                    candidate = planner.next_candidate(accepted_cases)
                    if candidate is None:
                        if planner.ordinal >= config.max_candidates:
                            error_class = "max_candidates_reached"
                            message = (
                                f"max_candidates={config.max_candidates} reached with "
                                f"{len(accepted_cases)}/{config.target_cases} accepted "
                                "unique cases; full export is forbidden"
                            )
                        else:
                            error_class = "insufficient_unique_cases"
                            message = (
                                "structural planner exhausted at "
                                f"{len(accepted_cases)}/{config.target_cases} accepted "
                                "unique cases; full export is forbidden"
                            )
                        store.update_run_status(
                            run_id,
                            "failed",
                            error_class=error_class,
                            error_message=message,
                        )
                        return _summarize(
                            store,
                            config,
                            run_id,
                            scenario_list,
                            status="failed",
                            error_class=error_class,
                            error_message=message,
                            total_cases=len(store.list_cases(run_id)),
                        )
                    scenario = candidate.scenario
                    existing = store.get_case(run_id, scenario.id)
                    if existing is None or existing["status"] not in {
                        "accepted",
                        "rejected",
                    }:
                        await _process_scenario(
                            scenario,
                            config=config,
                            store=store,
                            run_id=run_id,
                            dispatcher=dispatcher,
                            catalogs=catalogs,
                            assembly_catalogs=assembly_catalogs,
                        )
                    case_row = store.get_case(run_id, scenario.id)
                    if case_row is not None and case_row["status"] == "accepted":
                        from qwen_sg.split import load_case as _load_case

                        case_obj = _load_case(store, run_id, scenario.id)
                        if case_obj is not None:
                            decision = dedup.add_case(case_obj)
                            if decision.status in {"duplicate", "quarantine"}:
                                reason = (
                                    f"dedup:{decision.reason}:{decision.duplicate_of}"
                                )
                                store.update_case_status(
                                    run_id,
                                    scenario.id,
                                    status="rejected",
                                    reason=reason,
                                )
                                candidate_status = "rejected"
                                candidate_reason = reason
                            else:
                                accepted_cases.append(case_obj)
                                candidate_status = "accepted"
                                candidate_reason = None
                        else:
                            candidate_status = "rejected"
                            candidate_reason = "case_load_failed"
                    elif case_row is not None:
                        candidate_status = "rejected"
                        candidate_reason = case_row.get("reason")
                    else:
                        candidate_status = "rejected"
                        candidate_reason = "no_case"
                    store.record_candidate(
                        run_id,
                        candidate.ordinal,
                        scenario.id,
                        candidate_status,
                        group_id=scenario.group_id,
                        reason=candidate_reason,
                        meta={
                            "template": candidate.template,
                            "local": candidate.local_index,
                        },
                    )
            else:
                for scenario in scenario_list:
                    existing = store.get_case(run_id, scenario.id)
                    if existing is not None and existing["status"] in {
                        "accepted",
                        "rejected",
                    }:
                        continue
                    await _process_scenario(
                        scenario,
                        config=config,
                        store=store,
                        run_id=run_id,
                        dispatcher=dispatcher,
                        catalogs=catalogs,
                        assembly_catalogs=assembly_catalogs,
                    )
        except _RunFailure as failure:
            status = (
                "paused"
                if failure.error_class
                in {
                    "uncertain",
                    "uncertain_attempts",
                    "subscription_exhausted",
                    "quota_exhausted",
                    "insufficient_quota",
                }
                else "failed"
            )
            store.update_run_status(
                run_id,
                status,
                error_class=failure.error_class,
                error_message=redact_secrets(failure.message),
            )
            return _summarize(
                store,
                config,
                run_id,
                scenario_list,
                status=status,  # type: ignore[arg-type]
                error_class=failure.error_class,
                error_message=failure.message,
                total_cases=(
                    len(store.list_cases(run_id)) if scale_mode else None
                ),
            )
        except (KeyboardInterrupt, asyncio.CancelledError):
            store.update_run_status(
                run_id,
                "interrupted",
                error_class="interrupted",
                error_message="interrupted by user; progress preserved",
            )
            raise
        store.update_run_status(run_id, "completed")
        return _summarize(
            store,
            config,
            run_id,
            scenario_list,
            status="completed",
            total_cases=(len(store.list_cases(run_id)) if scale_mode else None),
        )
    finally:
        if owner is not None:
            store.release_run_lock(run_id, owner)
        store.close()


class StatusReport(StrictModel):
    version: Literal["status-1"] = "status-1"
    run_id: str
    status: str
    error_class: str | None = None
    error_message: str | None = None
    target_cases: int = 0
    max_candidates: int = 0
    accepted: int = 0
    rejected: int = 0
    ready: int = 0
    blocked: int = 0
    clarification_required: int = 0
    deficits: dict[str, int] = Field(default_factory=dict)
    stage: str | None = None
    stages: dict[str, dict[str, int]] = Field(default_factory=dict)
    attempts: dict[str, int] = Field(default_factory=dict)
    attempts_total: int = 0
    reservations: dict[str, int] = Field(default_factory=dict)
    cost_usd: str = "0"
    reserved_usd: str = "0"
    tokens: int = 0
    reserved_tokens: int = 0
    unknown_cost_calls: int = 0
    estimate_charges: int = 0
    speed: dict[str, float] = Field(default_factory=dict)
    reasons: dict[str, int] = Field(default_factory=dict)
    uncertain_attempts: list[dict[str, Any]] = Field(default_factory=list)
    export_allowed: bool = False
    ok: bool = True
    contract_version: str = "sg-1"
    profile_version: str | None = None
    profile_hash: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    completed_cases: int = 0
    first_attempt_accepted: int = 0
    accepted_after_repair: int = 0
    repair_count: int = 0
    unique_tasks: int = 0
    complete_pairs: int = 0
    prepared_continuations: int = 0
    uncertain_requests: int = 0
    uncertain_resolved_requests: int = 0
    cost_per_accepted_case: str | None = None
    cost_per_unique_task: str | None = None
    results_separation: dict[str, Any] = Field(default_factory=dict)
    executed_coverage: dict[str, Any] = Field(default_factory=dict)
    cost_estimated: bool = False
    tokens_estimated: bool = False
    diagnostic_summary: dict[str, Any] = Field(default_factory=dict)
    diagnostic_details: list[dict[str, Any]] = Field(default_factory=list)
    pause_reason: str | None = None
    consecutive_rejections: int = 0
    events: list[dict[str, Any]] = Field(default_factory=list)
    smoke_report: dict[str, Any] | None = None


def run_status(
    run_id: str, *, database_path: str | Path | None = None
) -> StatusReport:
    from decimal import Decimal

    from qwen_sg.quotas import _compute_quotas

    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise FileNotFoundError(f"database not found: {db}")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        if row is None:
            raise KeyError(f"run not found: {run_id}")
        config = Config.model_validate_json(row["config_json"])
        cases = store.list_cases(run_id)
        attempts = store.attempts_for_run(run_id)
        reservations = store.reservations_for_run(run_id)
        uncertain = store.uncertain_attempts(run_id)
        current_stage = store.current_stage(run_id)
        diagnostics_v1 = (
            store.v1_diagnostics_for_run(run_id)
            if config.contract_version == "v1"
            else []
        )
        versions_v1 = (
            store.v1_program_versions_for_run(run_id)
            if config.contract_version == "v1"
            else []
        )
        events_v1 = (
            store.v1_events_for_run(run_id)
            if config.contract_version == "v1"
            else []
        )
        smoke_v1 = (
            store.load_v1_smoke_report(run_id)
            if config.contract_version == "v1"
            else None
        )
        traces_v1 = (
            store.traces_for_run(run_id)
            if config.contract_version == "v1"
            else []
        )
    finally:
        store.close()
    accepted = [c for c in cases if c["status"] == "accepted"]
    rejected = [c for c in cases if c["status"] == "rejected"]
    ready = sum(1 for c in accepted if c["answer_status"] == "ready")
    blocked = sum(1 for c in accepted if c["answer_status"] == "blocked")
    clarification = sum(
        1 for c in accepted if c["answer_status"] == "clarification_required"
    )
    deficits: dict[str, int] = {}
    if len(accepted) < config.target_cases:
        deficits["cases"] = config.target_cases - len(accepted)
    if config.contract_version == "v1":
        from qwen_sg.v1_corpus import v1_pilot_quotas
        from qwen_sg.split import SPLITS as _V1_SPLITS

        quotas = v1_pilot_quotas(config.target_cases, config=config)
        accepted_status = {
            "ready": ready,
            "blocked": blocked,
            "clarification_required": clarification,
        }
        for status, count in accepted_status.items():
            need = sum(
                int(quotas.status.get(split, {}).get(status, 0))
                for split in _V1_SPLITS
            )
            if count < need:
                deficits[f"status.{status}"] = need - count
        ready_families: dict[str, int] = {}
        for case in accepted:
            if case["answer_status"] == "ready":
                ready_families[case["family"]] = ready_families.get(case["family"], 0) + 1
        for family in ("transfer", "handover", "tool_use", "composite"):
            need = sum(
                int(quotas.families_ready.get(split, {}).get(family, 0))
                for split in _V1_SPLITS
            )
            have = ready_families.get(family, 0)
            if have < need:
                deficits[f"family.{family}"] = need - have
    elif any(
        getattr(config, field, None) is not None
        for field in ("splits", "status_weights", "ready_family_weights")
    ):
        qerrors: list[str] = []
        quotas = _compute_quotas(config, qerrors)
        accepted_status = {
            "ready": ready,
            "blocked": blocked,
            "clarification_required": clarification,
        }
        needed_status = {
            status: sum(
                quotas["status_quotas"][split].get(status, 0)
                for split in quotas["status_quotas"]
            )
            for status in accepted_status
        }
        for status, need in needed_status.items():
            if accepted_status[status] < need:
                deficits[f"status.{status}"] = need - accepted_status[status]
        ready_families: dict[str, int] = {}
        for case in accepted:
            if case["answer_status"] == "ready":
                ready_families[case["family"]] = (
                    ready_families.get(case["family"], 0) + 1
                )
        for family in quotas["families"]:
            need = sum(
                quotas["family_quotas"][split].get(family, 0)
                for split in quotas["family_quotas"]
            )
            have = ready_families.get(family, 0)
            if have < need:
                deficits[f"family.{family}"] = need - have
    attempt_status: dict[str, int] = {}
    attempt_stage: dict[str, dict[str, int]] = {}
    error_classes: dict[str, int] = {}
    for attempt in attempts:
        status = str(attempt.get("status"))
        attempt_status[status] = attempt_status.get(status, 0) + 1
        stage = str(attempt.get("stage"))
        stage_map = attempt_stage.setdefault(stage, {})
        stage_map[status] = stage_map.get(status, 0) + 1
        if attempt.get("error_class"):
            cls = str(attempt["error_class"])
            error_classes[cls] = error_classes.get(cls, 0) + 1
    reasons: dict[str, int] = {}
    for case in cases:
        if case.get("reason"):
            reason = str(case["reason"])
            reasons[reason] = reasons.get(reason, 0) + 1
    reasons.update(error_classes)
    res_status: dict[str, int] = {}
    cost = Decimal(0)
    reserved = Decimal(0)
    tokens = 0
    reserved_tokens = 0
    unknown_cost = 0
    estimates = 0
    for reservation in reservations:
        status = str(reservation.get("status"))
        res_status[status] = res_status.get(status, 0) + 1
        if status == "reconciled":
            if reservation.get("actual_usd") is None:
                unknown_cost += 1
            else:
                cost += Decimal(str(reservation["actual_usd"]))
            tokens += int(reservation.get("actual_tokens") or 0)
            if reservation.get("estimate"):
                estimates += 1
        if status in {"reserved", "sent", "uncertain"}:
            if reservation.get("reserved_usd") is not None:
                reserved += Decimal(str(reservation["reserved_usd"]))
            reserved_tokens += int(reservation.get("reserved_tokens") or 0)
    started = row.get("started_at") or row.get("updated_at")
    updated = row.get("updated_at") or started
    elapsed = max(float(updated - started), 0.0) if started and updated else 0.0
    accepted_speed = (len(accepted) / elapsed) if elapsed > 0 else 0.0
    attempt_speed = (len(attempts) / elapsed) if elapsed > 0 else 0.0
    v1_extra: dict[str, Any] = {}
    if config.contract_version == "v1":
        from qwen_sg.v1_reporting import sanitize_events, v1_run_metrics

        v1_metrics = v1_run_metrics(
            cases=cases,
            attempts=attempts,
            reservations=reservations,
            diagnostics=diagnostics_v1,
            versions=versions_v1,
            run_row=row,
            traces=traces_v1,
        )
        v1_extra = {
            "completed_cases": v1_metrics["completed_cases"],
            "first_attempt_accepted": v1_metrics["first_attempt_accepted"],
            "accepted_after_repair": v1_metrics["accepted_after_repair"],
            "repair_count": v1_metrics["repair_count"],
            "unique_tasks": int(v1_metrics.get("unique_tasks") or 0),
            "complete_pairs": int(v1_metrics.get("complete_pairs") or 0),
            "prepared_continuations": int(
                v1_metrics.get("prepared_continuations") or 0
            ),
            "uncertain_requests": v1_metrics["uncertain_requests"],
            "uncertain_resolved_requests": int(
                v1_metrics.get("uncertain_resolved_requests") or 0
            ),
            "cost_per_accepted_case": v1_metrics.get("cost_per_accepted_case"),
            "cost_per_unique_task": v1_metrics.get("cost_per_unique_task"),
            "results_separation": dict(
                v1_metrics.get("results_separation") or {}
            ),
            "executed_coverage": dict(
                v1_metrics.get("executed_coverage") or {}
            ),
            "cost_estimated": v1_metrics["cost_estimated"],
            "tokens_estimated": v1_metrics["tokens_estimated"],
            "diagnostic_summary": v1_metrics["diagnostic_summary"],
            "diagnostic_details": v1_metrics["diagnostic_details"],
            "pause_reason": v1_metrics["pause_reason"],
            "consecutive_rejections": v1_metrics["consecutive_rejections"],
            "events": sanitize_events(events_v1),
            "smoke_report": smoke_v1,
        }
    return StatusReport(
        run_id=run_id,
        status=str(row["status"]),
        error_class=row.get("error_class"),
        error_message=row.get("error_message"),
        target_cases=config.target_cases,
        max_candidates=config.max_candidates,
        accepted=len(accepted),
        rejected=len(rejected),
        ready=ready,
        blocked=blocked,
        clarification_required=clarification,
        deficits=deficits,
        stage=current_stage,
        stages=attempt_stage,
        attempts=attempt_status,
        attempts_total=len(attempts),
        reservations=res_status,
        cost_usd=str(cost),
        reserved_usd=str(reserved),
        tokens=tokens,
        reserved_tokens=reserved_tokens,
        unknown_cost_calls=unknown_cost,
        estimate_charges=estimates,
        speed={
            "elapsed_seconds": round(elapsed, 6),
            "accepted_per_second": round(accepted_speed, 6),
            "attempts_per_second": round(attempt_speed, 6),
        },
        reasons=reasons,
        uncertain_attempts=[
            {
                "case_id": item["case_id"],
                "stage": item["stage"],
                "attempt": item["attempt"],
                "error_class": item.get("error_class"),
                "reservation_id": item.get("reservation_id"),
            }
            for item in uncertain
        ],
        export_allowed=str(row["status"]) == "completed",
        ok=str(row["status"]) == "completed",
        contract_version=config.contract_version,
        profile_version=row.get("profile_version") or config.profile_version,
        profile_hash=row.get("profile_hash"),
        **v1_extra,
    )


def _prepare_resume_config(
    store: Store,
    run_id: str,
    stored: Config,
    requested: Config | None,
    budget_decision: Mapping[str, Any] | None,
    row: Mapping[str, Any],
) -> Config:
    effective = stored.model_copy(deep=True)
    budget_meta: dict[str, Any] = {}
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
        if "raise_max_usd" in decision_data and decision_data["raise_max_usd"] is not None:
            new_usd = float(decision_data["raise_max_usd"])
        if (
            "raise_max_total_tokens" in decision_data
            and decision_data["raise_max_total_tokens"] is not None
        ):
            new_tokens = int(decision_data["raise_max_total_tokens"])

    usd_changed = new_usd != old_usd
    tokens_changed = new_tokens != old_tokens
    if usd_changed and (
        new_usd is None or (old_usd is not None and float(new_usd) < float(old_usd))
    ):
        raise RunBudgetError(
            "budget_decrease_forbidden",
            "resume may only raise the budget, not decrease it",
        )
    if tokens_changed and (
        new_tokens is None
        or (old_tokens is not None and int(new_tokens) < int(old_tokens))
    ):
        raise RunBudgetError(
            "budget_decrease_forbidden",
            "resume may only raise the token budget, not decrease it",
        )
    if usd_changed or tokens_changed:
        if not decision_data:
            raise RunBudgetError(
                "budget_change_requires_decision",
                "changing the budget on resume requires an explicit registered decision",
            )
        reason = str(decision_data.get("reason") or "").strip()
        if not reason:
            raise RunBudgetError(
                "budget_change_requires_reason",
                "budget decision requires a non-empty reason",
            )
        if usd_changed and "raise_max_usd" in decision_data and (
            decision_data["raise_max_usd"] is None
            or float(decision_data["raise_max_usd"]) != float(new_usd)
        ):
            raise RunBudgetError(
                "budget_decision_mismatch",
                "decision raise_max_usd does not match the requested budget",
            )
        if (
            tokens_changed
            and "raise_max_total_tokens" in decision_data
            and (
                decision_data["raise_max_total_tokens"] is None
                or int(decision_data["raise_max_total_tokens"]) != int(new_tokens)
            )
        ):
            raise RunBudgetError(
                "budget_decision_mismatch",
                "decision raise_max_total_tokens does not match the requested budget",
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


def resume(
    config: Config | None,
    run_id: str,
    *,
    database_path: str | Path | None = None,
    scenarios: list[Scenario] | None = None,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
    after_stage: Callable[[str, str], None] | None = None,
    hooks: DispatchHooks | None = None,
    budget_decision: Mapping[str, Any] | None = None,
    abandon_uncertain: bool = False,
) -> RunSummary:
    """Resume a run using its stored configuration and hashes."""
    db = Path(database_path) if database_path is not None else None
    if db is None:
        db = Path(config.database_path) if config is not None else default_database_path()
    if not db.exists():
        raise FileNotFoundError(f"database not found: {db}")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        if row is None:
            raise KeyError(f"run not found: {run_id}")
        stored = Config.model_validate_json(row["config_json"])
        if stored.contract_version == "sg-2" or (
            config is not None and config.contract_version == "sg-2"
        ):
            store.close()
            from qwen_sg.sg2_pipeline import resume_sg2

            return resume_sg2(
                config,
                run_id,
                database_path=db,
                scenarios=scenarios,
                env=env,
                async_http_client=async_http_client,
                provider_factory=provider_factory,
                after_stage=after_stage,
                hooks=hooks,
                budget_decision=budget_decision,
                abandon_uncertain=abandon_uncertain,
            )
        if stored.contract_version == "v1" or (
            config is not None and config.contract_version == "v1"
        ):
            store.close()
            from qwen_sg.v1_pipeline import resume_v1

            return resume_v1(
                config,
                run_id,
                database_path=db,
                scenarios=scenarios,  # type: ignore[arg-type]
                env=env,
                async_http_client=async_http_client,
                provider_factory=provider_factory,
                after_stage=after_stage,
                hooks=hooks,
                budget_decision=budget_decision,
                abandon_uncertain=abandon_uncertain,
            )
        effective = _prepare_resume_config(
            store, run_id, stored, config, budget_decision, row
        )
        if row.get("status") == "completed":
            scenario_list = (
                list(scenarios) if scenarios is not None else build_scenarios(effective)
            )
            return _summarize(
                store,
                effective,
                run_id,
                scenario_list,
                status="completed",
            )
    finally:
        store.close()
    scale_mode = scenarios is None and has_scale_fields(effective)
    if scale_mode:
        scenario_list: list[Scenario] = []
    else:
        scenario_list = (
            list(scenarios) if scenarios is not None else build_scenarios(effective)
        )
        if len(scenario_list) > effective.max_candidates:
            scenario_list = scenario_list[: effective.max_candidates]
    set_default_database_path(db)
    return _run_coroutine(
        _generate_async(
            effective,
            run_id,
            database_path=db,
            scenario_list=scenario_list,
            env=env,
            async_http_client=async_http_client,
            provider_factory=provider_factory,
            after_stage=after_stage,
            hooks=hooks,
            resume_mode=True,
            abandon_uncertain=abandon_uncertain,
            scale_mode=scale_mode,
        )
    )


__all__ = [
    "RunBudgetError",
    "RunConfigMismatch",
    "RunLockedError",
    "RunSummary",
    "StatusReport",
    "TaskCheckResult",
    "canonical_answer_json",
    "generate",
    "resume",
    "run_status",
]
