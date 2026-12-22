from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from qwen_sg.config import Config, load_config
from qwen_sg.llm.base import ProviderResult, StageRequest
from qwen_sg.models import parse_answer
from qwen_sg.offline import OfflineProvider
from qwen_sg.pipeline import (
    RunConfigMismatch,
    RunSummary,
    TaskCheckResult,
    canonical_answer_json,
    generate,
)
from qwen_sg.providers import Profile, ProviderRunnable, build_provider
from qwen_sg.scenarios import (
    reconstruct_task_check,
    two_cubes_scenario,
    validate_rationale_local,
)
from qwen_sg.store import Store

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"
TWO_CUBES = ROOT / "openspec/changes/build-situational-dataset/examples/two-cubes.yaml"


def _pilot_config(tmp_path: Path, **updates) -> Config:
    config = load_config(PILOT)
    data = config.model_dump(mode="python")
    data["database_path"] = str(tmp_path / "runs.sqlite3")
    data.update(updates)
    return Config.model_validate(data)


def _api_config(tmp_path: Path, *, timeout_seconds: float = 0.2, max_attempts: int = 2) -> Config:
    data = _pilot_config(tmp_path).model_dump(mode="python")
    data["providers"] = {
        "api": {
            "name": "api",
            "driver": "openai_compatible",
            "auth": "api_key_env",
            "api_key_env": "TEST_TEACHER_KEY",
            "billing": "local",
            "base_url": "http://127.0.0.1:9999/v1",
            "model": "teacher-test",
            "timeout_seconds": timeout_seconds,
            "usd_per_million": {"input": 0, "output": 0},
        }
    }
    data["routes"] = {stage: ["api"] for stage in ("task", "task_check", "program", "rationale", "rationale_check")}
    data["budget"] = {"max_attempts_per_stage": max_attempts, "retry_backoff_seconds": 0.0, "request_timeout_seconds": 2.0}
    return Config.model_validate(data)


def _tables(path: Path) -> set[str]:
    con = sqlite3.connect(path)
    try:
        return {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        con.close()


def _db_bytes(path: Path) -> bytes:
    return path.read_bytes()


def test_offline_generate_is_deterministic_and_never_touches_network_or_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qwen_sg.llm.api as api_mod
    import qwen_sg.llm.cli as cli_mod

    def _forbidden(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("network/CLI must not be used in offline mode")

    monkeypatch.setattr(api_mod, "build_api_provider", _forbidden)
    monkeypatch.setattr(cli_mod, "build_cli_provider", _forbidden)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-must-not-be-read")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-must-not-be-read")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gem-must-not-be-read")

    config = _pilot_config(tmp_path, target_cases=2)
    summary = generate(config, "offline-run")
    assert isinstance(summary, RunSummary)
    assert summary.status == "completed"
    assert summary.accepted == 2
    assert summary.rejected == 0
    assert summary.ready == 2
    assert summary.physical_feasibility == "not_evaluated"

    db = Path(config.database_path)
    assert {"runs", "cases", "attempts", "traces", "assembly_checks"} <= _tables(db)
    raw = _db_bytes(db)
    assert b"sk-live-must-not-be-read" not in raw
    assert b"sk-ant-must-not-be-read" not in raw
    assert b"sk-gem-must-not-be-read" not in raw

    store = Store(db)
    try:
        cases = store.list_cases("offline-run")
        assert len(cases) == 2
        assert all(c["status"] == "accepted" for c in cases)
        attempts = store.attempts_for_run("offline-run")
        stages = {a["stage"] for a in attempts}
        assert stages == {"task", "task_check", "program", "rationale", "rationale_check"}
        before = len(attempts)
        for case in cases:
            ans = parse_answer(case["answer_json"])
            assert ans.status == "ready"
            prog = canonical_answer_json(ans)
            assert parse_answer(prog).status == "ready"
            assert case["rationale"]
            assert "<think" not in case["rationale"]
    finally:
        store.close()

    # Same run id and configuration yields the same answers without new attempts.
    summary2 = generate(config, "offline-run")
    assert summary2.accepted == summary.accepted
    store = Store(db)
    try:
        assert len(store.attempts_for_run("offline-run")) == before
    finally:
        store.close()


def test_program_stage_receives_only_public_messages_and_deterministic_offline(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path, target_cases=1)
    summary = generate(config, "public-only")
    assert summary.accepted == 1
    store = Store(config.database_path)
    try:
        attempts = [a for a in store.attempts_for_run("public-only") if a["stage"] == "program"]
        assert len(attempts) == 1
        req = StageRequest.model_validate_json(attempts[0]["request_json"])
        assert [m.role for m in req.messages] == ["system", "user"]
        system = json.loads(req.messages[0].content)
        assert set(system) == {"context", "catalog"}
        assert set(system["catalog"]) == {"name", "actions", "planners", "predicates", "profiles"}
        # Hidden expectations/future events never appear in the planner prompt.
        assert "traces" not in req.messages[0].content
        assert "protected" not in req.messages[0].content
        assert "required_results" not in req.messages[0].content
        assert "world_facts" not in req.messages[0].content
        assert "expected" not in system["context"]
    finally:
        store.close()

    offline = build_provider(Profile(driver="offline", auth="none", billing="local", model="fixture"))
    assert isinstance(offline, OfflineProvider)
    result = asyncio.run(
        offline.ainvoke(
            StageRequest(
                stage="task_check",
                messages=[
                    {
                        "role": "system",
                        "content": json.dumps(
                            {
                                "instruction": "restore meaning",
                                "context": {
                                    "objects": [
                                        {"id": "red", "type": "cube", "color": "red"},
                                        {"id": "blue", "type": "cube", "color": "blue"},
                                        {"id": "operator", "type": "human"},
                                        {"id": "station", "type": "handover_zone"},
                                    ],
                                    "robot": {"tool": "gripper", "holding": None},
                                    "technology": {"requires": [], "preferences": []},
                                },
                                "catalog": {"predicates": {"delivered": {"arg_types": ["object"]}}},
                            },
                            ensure_ascii=False,
                        ),
                    },
                    {"role": "user", "content": "Подай мне красный кубик."},
                ],
            )
        )
    )
    payload = json.loads(result.text)
    assert payload["status"] == "ready"
    assert payload["goals"] == ["delivered(red)"]


def test_lost_goal_is_rejected_by_independent_check_before_program(tmp_path: Path) -> None:
    scenario = two_cubes_scenario()
    scenario = scenario.model_copy(update={"task_text": "Подай мне красный кубик."})
    config = _pilot_config(tmp_path)
    calls: list[str] = []

    def factory(profile: Profile) -> ProviderRunnable:
        inner = build_provider(profile)

        class Counting(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                calls.append(request.stage)
                return await inner.ainvoke(request, config=config, **kwargs)

        return Counting()

    summary = generate(config, "lost-goal", scenarios=[scenario], provider_factory=factory)
    assert summary.status == "completed"
    assert summary.accepted == 0
    assert summary.rejected == 1
    assert "task_check" not in calls[2:]
    assert "program" not in calls
    store = Store(config.database_path)
    try:
        cases = store.list_cases("lost-goal")
        assert cases[0]["status"] == "rejected"
        assert "task_check" in (cases[0]["reason"] or "")
        stages = [a["stage"] for a in store.attempts_for_run("lost-goal")]
        assert "program" not in stages
    finally:
        store.close()


@pytest.mark.parametrize("kind", ["401", "429", "timeout"])
def test_mock_transport_errors_are_diagnosed_without_secret_or_sdk_retry(
    tmp_path: Path, kind: str
) -> None:
    config = _api_config(tmp_path, timeout_seconds=0.05, max_attempts=2)
    secret = "sk-test-secret-value-123"
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if kind == "401":
            return httpx.Response(
                401,
                json={"error": {"message": f"bad key {secret}", "type": "authentication_error"}},
            )
        if kind == "429":
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                json={"error": {"message": f"rate limited {secret}", "type": "rate_limit_error"}},
            )
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return generate(
                config,
                f"run-{kind}",
                scenarios=[two_cubes_scenario()],
                env={"TEST_TEACHER_KEY": secret},
                async_http_client=client,
            )

    summary = asyncio.run(run())
    assert summary.status in {"failed", "paused"}
    assert summary.accepted == 0
    assert summary.error_class is not None
    assert summary.error_message is not None
    assert secret not in summary.error_message
    if kind == "401":
        assert summary.status == "failed"
        assert summary.error_class == "auth"
        assert calls == 1  # no SDK retry, no pipeline retry, no fallback
    elif kind == "429":
        assert summary.status == "failed"
        assert summary.error_class == "rate_limit"
        assert calls == 2  # exactly the dispatcher's attempts; SDK retries disabled
    else:
        # §8: a timeout after send is ambiguous, marked uncertain, never
        # automatically retried.
        assert summary.status == "paused"
        assert summary.error_class == "uncertain"
        assert calls == 1
    db = Path(config.database_path)
    assert secret.encode() not in _db_bytes(db)
    store = Store(db)
    try:
        run_row = store.get_run(f"run-{kind}")
        assert run_row["status"] == summary.status
        attempts = store.attempts_for_run(f"run-{kind}")
        assert len(attempts) == calls
        if kind == "timeout":
            assert attempts[0]["status"] == "uncertain"
        else:
            assert all(a["status"] == "error" for a in attempts)
        assert all(secret not in json.dumps(a, ensure_ascii=False) for a in attempts)
    finally:
        store.close()


def test_401_stops_even_with_explicit_fallback_route(tmp_path: Path) -> None:
    data = _api_config(tmp_path).model_dump(mode="python")
    data["providers"]["backup"] = {
        "name": "backup",
        "driver": "offline",
        "auth": "none",
        "billing": "local",
        "model": "fixture",
    }
    data["routes"] = {stage: ["api", "backup"] for stage in ("task", "task_check", "program", "rationale", "rationale_check")}
    data["allow_metered_fallback"] = True
    config = Config.model_validate(data)
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "unauthorized"}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return generate(
                config,
                "run-401-fallback",
                scenarios=[two_cubes_scenario()],
                env={"TEST_TEACHER_KEY": "sk-test-key"},
                async_http_client=client,
            )

    summary = asyncio.run(run())
    assert summary.status == "failed"
    assert calls == 1
    assert summary.accepted == 0


def test_interrupt_after_saved_response_resumes_without_reasking_provider(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path, target_cases=1)
    interrupted = {"done": False}

    def interrupt(stage: str, case_id: str) -> None:
        if stage == "program" and not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "resume-run",
            scenarios=[two_cubes_scenario()],
            after_stage=interrupt,
        )

    store = Store(config.database_path)
    try:
        saved = store.saved_response(
            "resume-run",
            "two_cubes_example",
            "program",
            _request_hash(store, "resume-run", "two_cubes_example", "program"),
        )
        assert saved is not None
        assert store.list_cases("resume-run") == []
        assert len([a for a in store.attempts_for_run("resume-run") if a["stage"] == "program"]) == 1
    finally:
        store.close()

    calls: list[str] = []

    def factory(profile: Profile) -> ProviderRunnable:
        inner = build_provider(profile)

        class Counting(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                calls.append(request.stage)
                return await inner.ainvoke(request, config=config, **kwargs)

        return Counting()

    summary = generate(
        config,
        "resume-run",
        scenarios=[two_cubes_scenario()],
        provider_factory=factory,
    )
    assert summary.status == "completed"
    assert summary.accepted == 1
    assert "task" not in calls
    assert "task_check" not in calls
    assert "program" not in calls
    assert "rationale" in calls
    assert "rationale_check" in calls

    store = Store(config.database_path)
    try:
        program_attempts = [a for a in store.attempts_for_run("resume-run") if a["stage"] == "program"]
        assert len(program_attempts) == 1
    finally:
        store.close()

    # A different configuration on the same run id is a conflict.
    changed = _pilot_config(tmp_path, target_cases=2)
    with pytest.raises(RunConfigMismatch):
        generate(changed, "resume-run", scenarios=[two_cubes_scenario()])


def _request_hash(store: Store, run_id: str, case_id: str, stage: str) -> str:
    attempts = [
        a
        for a in store.attempts_for_run(run_id)
        if a["case_id"] == case_id and a["stage"] == stage and a["status"] == "ok"
    ]
    assert attempts
    return attempts[0]["request_hash"]


def test_rationale_failure_retries_only_explanation_and_check(tmp_path: Path) -> None:
    config = _pilot_config(tmp_path)
    config = config.model_copy(
        update={"budget": config.budget.model_copy(update={"max_attempts_per_stage": 3})}
    )
    calls: list[str] = []
    check_calls = 0

    def factory(profile: Profile) -> ProviderRunnable:
        inner = build_provider(profile)

        class FlakyCheck(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                nonlocal check_calls
                calls.append(request.stage)
                if request.stage == "rationale_check":
                    check_calls += 1
                    if check_calls == 1:
                        return ProviderResult(
                            text=json.dumps({"verdict": "reject", "errors": ["unsupported_claim"]}),
                            provider="offline",
                            model="fixture",
                            profile="offline",
                        )
                return await inner.ainvoke(request, config=config, **kwargs)

        return FlakyCheck()

    summary = generate(
        config,
        "retry-rationale",
        scenarios=[two_cubes_scenario()],
        provider_factory=factory,
    )
    assert summary.status == "completed"
    assert summary.accepted == 1
    assert calls.count("program") == 1
    assert calls.count("rationale") == 2
    assert calls.count("rationale_check") == 2

    store = Store(config.database_path)
    try:
        rationale_attempts = [a for a in store.attempts_for_run("retry-rationale") if a["stage"] == "rationale"]
        assert len(rationale_attempts) == 2
        assert len({a["request_json"] for a in rationale_attempts}) == 1
        case = store.list_cases("retry-rationale")[0]
        assert case["status"] == "accepted"
        assert parse_answer(case["answer_json"]).status == "ready"
    finally:
        store.close()


def test_exhausted_rationale_attempts_reject_without_publishing_pair(tmp_path: Path) -> None:
    config = _pilot_config(tmp_path)
    config = config.model_copy(
        update={"budget": config.budget.model_copy(update={"max_attempts_per_stage": 2})}
    )
    calls: list[str] = []

    def factory(profile: Profile) -> ProviderRunnable:
        inner = build_provider(profile)

        class AlwaysReject(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                calls.append(request.stage)
                if request.stage == "rationale_check":
                    return ProviderResult(
                        text=json.dumps({"verdict": "reject", "errors": ["not_supported"]}),
                        provider="offline",
                        model="fixture",
                        profile="offline",
                    )
                return await inner.ainvoke(request, config=config, **kwargs)

        return AlwaysReject()

    summary = generate(
        config,
        "bad-rationale",
        scenarios=[two_cubes_scenario()],
        provider_factory=factory,
    )
    assert summary.accepted == 0
    assert summary.rejected == 1
    assert calls.count("program") == 1
    assert calls.count("rationale") == 2
    assert calls.count("rationale_check") == 2
    store = Store(config.database_path)
    try:
        case = store.list_cases("bad-rationale")[0]
        assert case["status"] == "rejected"
        assert "rationale" in (case["reason"] or "")
        assert case["program_json"]
        assert case["rationale"] is None
    finally:
        store.close()


def test_local_checks_and_task_check_schema() -> None:
    scenario = two_cubes_scenario()
    answer = parse_answer(json.dumps(scenario.answer, ensure_ascii=False))
    case = scenario.public_case()
    for bad in (
        "текст с <|im_start|>",
        "человек уже перекрыл путь",
        "x" * 5000,
        "",
    ):
        assert validate_rationale_local(bad, answer, case, max_tokens=64)
    assert validate_rationale_local(
        "Программа передаёт красный кубик первым, затем синий, как задано приоритетом задач.",
        answer,
        case,
        max_tokens=64,
    ) == []

    meta = reconstruct_task_check(
        case.task,
        case.public_dict() | {"task": case.task},
        {},
    )
    assert meta["status"] == "ready"
    assert set(meta["goals"]) == {"delivered(red)", "delivered(blue)"}
    result = TaskCheckResult.model_validate(
        {
            "status": "ready",
            "goals": ["delivered(red)", "delivered(blue)"],
            "dependencies": [],
            "preferences": [],
            "missing": [],
            "evidence": [],
        }
    )
    assert result.status == "ready"
    with pytest.raises(ValueError):
        TaskCheckResult.model_validate({"status": "blocked", "goals": [], "evidence": []})
