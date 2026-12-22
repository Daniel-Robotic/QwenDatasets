from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_sg.config import Config, load_config
from qwen_sg.export import ExportError, export_run
from qwen_sg.llm.base import ProviderResult, StageRequest
from qwen_sg.models import parse_answer
from qwen_sg.pipeline import generate
from qwen_sg.providers import Profile, ProviderRunnable, build_provider
from qwen_sg.rationale import (
    OFFLINE_SOURCE,
    RationaleCheckResult,
    RationaleDraft,
    author_rationale,
    rationale_check_result,
    validate_rationale_local,
)
from qwen_sg.scenarios import (
    build_scenarios,
    canonical_answer,
    two_cubes_scenario,
)
from qwen_sg.store import Store
from qwen_sg.variants import (
    THINK_CLOSE,
    THINK_OPEN,
    VariantError,
    extract_program,
    serialize_pair,
)

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"


def _pilot_config(tmp_path: Path, **updates) -> Config:
    config = load_config(PILOT)
    data = config.model_dump(mode="python")
    data["database_path"] = str(tmp_path / "runs.sqlite3")
    data.update(updates)
    return Config.model_validate(data)


def _scenario_for_status(status: str):
    return next(
        s for s in build_scenarios(load_config(PILOT)) if s.status == status
    )


@pytest.mark.parametrize("status", ["ready", "blocked", "clarification_required"])
def test_all_three_statuses_serialize_extract_and_are_byte_reversible(
    status: str,
) -> None:
    scenario = _scenario_for_status(status)
    answer = parse_answer(canonical_answer(scenario.answer))
    draft = author_rationale(answer, context=scenario.public_case().public_dict())
    assert isinstance(draft, RationaleDraft)
    assert draft.source == OFFLINE_SOURCE
    rationale = draft.text
    assert rationale

    pair = serialize_pair(answer, rationale)
    canon = canonical_answer(answer)
    assert pair.direct == canon
    # design §6: "<think>\n" + R + "\n</think>\n\n" + J
    assert pair.reasoning == (
        THINK_OPEN + "\n" + rationale + "\n" + THINK_CLOSE + "\n\n" + canon
    )

    direct_answer = extract_program(pair.direct, "direct")
    reasoning_answer = extract_program(pair.reasoning, "reasoning")
    assert canonical_answer(direct_answer) == canon
    assert canonical_answer(reasoning_answer) == canon

    # Bytewise reverse: re-serializing extracted answer + rationale gives
    # exactly the same bytes for both variants.
    again = serialize_pair(reasoning_answer, rationale)
    assert again.direct == pair.direct
    assert again.reasoning.encode("utf-8") == pair.reasoning.encode("utf-8")

    # Offline rationale check carries explicit source marking.
    cached = rationale_check_result(
        answer,
        rationale,
        context=scenario.public_case().public_dict(),
    )
    assert cached["verdict"] == "ok", cached
    assert cached["source"] == OFFLINE_SOURCE
    result = RationaleCheckResult(
        verdict=cached["verdict"],
        errors=cached["errors"],
        source=cached["source"],
    )
    assert result.verdict == "ok"
    assert result.errors == []


def test_offline_variants_record_direct_and_reasoning_and_reject_bad_prefix() -> None:
    scenario = _scenario_for_status("ready")
    answer = parse_answer(canonical_answer(scenario.answer))
    pair = serialize_pair(answer, "Краткое обоснование выбора.")
    # direct must not contain think tags and must be strict JSON only.
    with pytest.raises(VariantError) as err:
        extract_program(pair.reasoning, "direct")
    assert err.value.code in {"think_tag_in_direct", "invalid_json"}
    with pytest.raises(VariantError) as err2:
        extract_program(pair.direct, "unknown")
    assert err2.value.code == "invalid_variant"

    # Damaged / missing prefix, extra prose, extra tags: no regex rescue.
    json_part = pair.direct
    for bad, code in (
        ("объяснение\n" + json_part, "missing_think_prefix"),
        (THINK_OPEN + "\nобоснование\n" + json_part, "damaged_close_tag"),
        (
            THINK_OPEN + "\nA\n" + THINK_CLOSE + "\n" + json_part,
            "damaged_separator",
        ),
        (
            THINK_OPEN + "\nA\n" + THINK_CLOSE + "\n\n" + json_part + " хвост",
            "trailing_data",
        ),
        (
            THINK_OPEN + "\nA\n" + THINK_CLOSE + "\n\n" + json_part.replace("}", ""),
            "invalid_json",
        ),
    ):
        with pytest.raises(VariantError) as exc:
            extract_program(bad, "reasoning")
        assert exc.value.code == code, (bad, exc.value.code)

    # Not canonical JSON after the prefix must be rejected.
    noncanonical = json.dumps(json.loads(json_part), ensure_ascii=False, indent=2)
    with pytest.raises(VariantError) as exc:
        extract_program(
            THINK_OPEN + "\nA\n" + THINK_CLOSE + "\n\n" + noncanonical,
            "reasoning",
        )
    assert exc.value.code == "noncanonical_json"


def test_nested_and_duplicated_think_tags_are_rejected() -> None:
    scenario = _scenario_for_status("ready")
    answer = parse_answer(canonical_answer(scenario.answer))
    canon = canonical_answer(answer)
    good = serialize_pair(answer, "Обоснование выбора.")

    nested = (
        THINK_OPEN + "\nA " + THINK_OPEN + " B\n" + THINK_CLOSE + "\n\n" + canon
    )
    with pytest.raises(VariantError) as err:
        extract_program(nested, "reasoning")
    assert err.value.code == "nested_think_tag"

    duplicated_open = (
        THINK_OPEN
        + "\n"
        + THINK_OPEN
        + "\nA\n"
        + THINK_CLOSE
        + "\n\n"
        + canon
    )
    with pytest.raises(VariantError) as err2:
        extract_program(duplicated_open, "reasoning")
    assert err2.value.code in {"duplicate_think_tag", "nested_think_tag"}

    duplicated_close = (
        THINK_OPEN
        + "\nA\n"
        + THINK_CLOSE
        + THINK_CLOSE
        + "\n\n"
        + canon
    )
    with pytest.raises(VariantError) as err3:
        extract_program(duplicated_close, "reasoning")
    assert err3.value.code in {"duplicate_close_tag", "damaged_close_tag"}

    # Rationale author/serializer refuses tags and nested markup.
    for bad in (
        "Обоснование с " + THINK_OPEN + " внутри.",
        "Обоснование с " + THINK_CLOSE + " внутри.",
        "Обоснование с " + THINK_OPEN + " вложенным " + THINK_OPEN + ".",
        "Две строки\nобоснования.",
        "",
    ):
        with pytest.raises(VariantError) as exc:
            serialize_pair(answer, bad)
        assert exc.value.code == "invalid_rationale"

    # Local and independent checks reject nested/duplicated tags.
    assert "nested_think_tag" in validate_rationale_local(
        "Объяснение содержит " + THINK_OPEN + " вложенный блок.",
        answer,
        scenario.public_case(),
    )
    assert "duplicate_think_tag" in validate_rationale_local(
        "Два тега " + THINK_OPEN + " и ещё " + THINK_OPEN + " подряд.",
        answer,
        scenario.public_case(),
    )
    check = rationale_check_result(
        answer,
        "Объяснение содержит " + THINK_OPEN + " вложенный блок.",
        context=scenario.public_case().public_dict(),
    )
    assert check["verdict"] == "reject"
    assert "nested_think_tag" in check["errors"]
    assert good.reasoning != nested


def test_event_leak_and_hidden_markup_in_rationale_are_rejected() -> None:
    scenario = _scenario_for_status("ready")
    answer = parse_answer(canonical_answer(scenario.answer))
    case = scenario.public_case()
    bad_rationales = (
        "Человек уже перекрыл путь, поэтому событие during_approach не произойдет.",
        "В скрытой разметке private.world_facts указано ожидаемое событие.",
        'Вывод основан на <private>{"expected":"ready"}</private>.',
        "Событие after_delivery уже случилось, поэтому выбран первый вариант.",
        "В эталоне trace_id сохранён ответ blocked_case_00.",
    )
    for text in bad_rationales:
        errors = validate_rationale_local(text, answer, case)
        assert errors, text
        assert any(
            code
            in {
                "hidden_event_claim",
                "event_leak",
                "hidden_markup",
                "geometry_claim",
            }
            for code in errors
        ), (text, errors)
        check = rationale_check_result(
            answer, text, context=case.public_dict()
        )
        assert check["verdict"] == "reject"
        assert check["errors"]

    # A conditional explanation about a public alternative fact is allowed
    # only when it is phrased as a condition on public facts, not as an event
    # that has already happened.
    conditional = (
        "Если красный кубик будет недоступен, допустим выбор ветви обхода; "
        "сейчас доступность задана публичными условиями."
    )
    assert validate_rationale_local(conditional, answer, case) == []

    # Unknown $references are rejected as link errors.
    assert "unknown_reference" in validate_rationale_local(
        "Программа обращается к $ghost_object, которого нет в публичной сцене.",
        answer,
        case,
    )


def test_strict_order_permutation_claim_is_rejected() -> None:
    scenario = next(
        s
        for s in build_scenarios(load_config(PILOT))
        if s.status == "ready" and s.public_case().technology.dependencies
    )
    answer = parse_answer(canonical_answer(scenario.answer))
    case = scenario.public_case()
    goals = ", ".join(case.technology.dependencies[0].model_dump().values())
    good = (
        "Программа соблюдает обязательную зависимость по регламенту: "
        + goals
        + "; порядок задач не переставляется."
    )
    assert validate_rationale_local(good, answer, case) == []

    for bad in (
        "Задачи независимы, порядок не важен, их можно переставить местами.",
        "Допустим любой порядок выполнения задач, так как ограничений нет.",
        "Эту пару задач можно поменять местами без последствий.",
        "Обязательная зависимость не ограничивает перестановку подзадач.",
    ):
        errors = validate_rationale_local(bad, answer, case)
        assert "strict_order_permutation_claim" in errors, (bad, errors)
        check = rationale_check_result(answer, bad, context=case.public_dict())
        assert check["verdict"] == "reject"
        assert "strict_order_permutation_claim" in check["errors"]

    # When there are no strict dependencies, the same statement is not
    # rejected as a strict-order permutation claim.
    free_scenario = next(
        s
        for s in build_scenarios(load_config(PILOT))
        if s.status == "ready"
        and not s.public_case().technology.dependencies
    )
    free_answer = parse_answer(canonical_answer(free_scenario.answer))
    free_case = free_scenario.public_case()
    assert "strict_order_permutation_claim" not in validate_rationale_local(
        "Задачи независимы, порядок не важен, их можно переставить местами.",
        free_answer,
        free_case,
    )


def _flaky_factory(calls: list[str], *, bad_checks: int = 0, bad_local: int = 0):
    def factory(profile: Profile) -> ProviderRunnable:
        inner = build_provider(profile)
        state = {"check": 0, "local": 0}

        class Flaky(ProviderRunnable):
            async def ainvoke(
                self, request: StageRequest, config=None, **kwargs
            ) -> ProviderResult:
                calls.append(request.stage)
                if request.stage == "rationale" and state["local"] < bad_local:
                    state["local"] += 1
                    return ProviderResult(
                        text="Обоснование с <|im_start|> служебным токеном.",
                        provider="offline",
                        model="fixture",
                        profile="offline",
                    )
                if request.stage == "rationale_check" and state["check"] < bad_checks:
                    state["check"] += 1
                    return ProviderResult(
                        text=json.dumps(
                            {"verdict": "reject", "errors": ["unsupported_claim"]},
                            ensure_ascii=False,
                        ),
                        provider="offline",
                        model="fixture",
                        profile="offline",
                    )
                return await inner.ainvoke(request, config=config, **kwargs)

        return Flaky()

    return factory


def test_retry_only_rationale_and_check_without_touching_program(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path)
    scenario = two_cubes_scenario()
    calls: list[str] = []
    requests: list[tuple[str, str]] = []

    def factory(profile: Profile) -> ProviderRunnable:
        inner = _flaky_factory(calls, bad_checks=1, bad_local=1)(profile)

        class Recording(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs):
                requests.append(
                    (
                        request.stage,
                        json.dumps(
                            [
                                [m.role, m.content]
                                for m in request.messages
                            ],
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    )
                )
                return await inner.ainvoke(request, config=config, **kwargs)

        return Recording()

    summary = generate(
        config,
        "retry-pair",
        scenarios=[scenario],
        provider_factory=factory,
    )
    assert summary.status == "completed"
    assert summary.accepted == 1
    assert summary.rejected == 0
    assert calls.count("task") == 1
    assert calls.count("task_check") == 1
    assert calls.count("program") == 1
    assert calls.count("rationale") == 3
    assert calls.count("rationale_check") == 2

    rationale_requests = [
        payload for stage, payload in requests if stage == "rationale"
    ]
    assert len(rationale_requests) == 3
    assert len(set(rationale_requests)) == 1

    # Rationale request contains only public context/system/user and canonical
    # answer; no hidden scenario fields or teacher chain-of-thought fields.
    public_payload = rationale_requests[0]
    for forbidden in (
        "world_facts",
        "traces",
        "expected",
        "during_",
        "before_",
        "reasoning_content",
        "hidden",
        "private",
    ):
        assert forbidden not in public_payload, forbidden

    store = Store(config.database_path)
    try:
        attempts = store.attempts_for_run("retry-pair")
        assert [a for a in attempts if a["stage"] == "program"] and len(
            [a for a in attempts if a["stage"] == "program"]
        ) == 1
        bad_local = [
            a
            for a in attempts
            if a["stage"] == "rationale" and a["status"] == "rejected"
        ]
        assert bad_local and bad_local[0]["error_class"].startswith(
            "rationale_local:"
        )
        case = store.list_cases("retry-pair")[0]
        assert case["status"] == "accepted"
        answer = parse_answer(case["answer_json"])
        assert case["answer_json"] == canonical_answer(answer)
        assert case["program_json"] == case["answer_json"]
        assert case["rationale"]
    finally:
        store.close()


def test_exhausted_rationale_rejects_without_pair_and_program_is_preserved(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path)
    config = config.model_copy(
        update={
            "budget": config.budget.model_copy(
                update={"max_attempts_per_stage": 2}
            )
        }
    )
    scenario = two_cubes_scenario()
    calls: list[str] = []

    def factory(profile: Profile) -> ProviderRunnable:
        inner = build_provider(profile)

        class AlwaysReject(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs):
                calls.append(request.stage)
                if request.stage == "rationale_check":
                    return ProviderResult(
                        text=json.dumps(
                            {"verdict": "reject", "errors": ["unsupported_claim"]}
                        ),
                        provider="offline",
                        model="fixture",
                        profile="offline",
                    )
                return await inner.ainvoke(request, config=config, **kwargs)

        return AlwaysReject()

    out = tmp_path / "export"
    summary = generate(
        config,
        "exhausted-pair",
        scenarios=[scenario],
        provider_factory=factory,
    )
    assert summary.accepted == 0
    assert summary.rejected == 1
    assert calls.count("program") == 1
    assert calls.count("rationale") == 2
    assert calls.count("rationale_check") == 2

    store = Store(config.database_path)
    try:
        case = store.list_cases("exhausted-pair")[0]
        assert case["status"] == "rejected"
        assert case["rationale"] is None
        assert "rationale" in (case["reason"] or "")
        saved = parse_answer(case["program_json"])
        assert case["program_json"] == case["answer_json"] == canonical_answer(saved)
        reasons = [
            a["error_class"]
            for a in store.attempts_for_run("exhausted-pair")
            if a["stage"] == "rationale_check"
        ]
        assert any(r and r.startswith("rationale_check:") for r in reasons)
    finally:
        store.close()

    # No accepted pair => no publication at all, old output untouched.
    with pytest.raises(ExportError):
        export_run(
            "exhausted-pair",
            out,
            database_path=config.database_path,
        )
    assert not out.exists()
