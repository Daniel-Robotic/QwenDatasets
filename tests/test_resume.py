from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qwen_sg.cli import app
from qwen_sg.config import Config, load_config
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.llm.base import (
    ProviderResult,
    ProviderRunnable,
    StageRequest,
)
from qwen_sg.pipeline import RunConfigMismatch, generate, resume, run_status
from qwen_sg.providers import Profile
from qwen_sg.scenarios import two_cubes_scenario
from qwen_sg.store import RunLockedError, Store

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"
runner = CliRunner()


def _pilot_config(tmp_path: Path, **updates) -> Config:
    config = load_config(PILOT)
    data = config.model_dump(mode="python")
    data["database_path"] = str(tmp_path / "runs.sqlite3")
    data.update(updates)
    return Config.model_validate(data)


def _counting_factory(calls: list[str], *, interrupt: str | None = None, after=None):
    """Offline provider factory with optional interruption at a stage."""

    def factory(profile: Profile) -> ProviderRunnable:
        from qwen_sg.offline import OfflineProvider

        base = OfflineProvider(profile)

        class Counting(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                calls.append(request.stage)
                if after is not None:
                    after(request.stage)
                if interrupt == request.stage:
                    raise KeyboardInterrupt
                return await base.ainvoke(request, config=config, **kwargs)

        return Counting()

    return factory


def test_interrupt_before_send_releases_reservation_and_resumes(tmp_path: Path) -> None:
    config = _pilot_config(tmp_path, target_cases=1)
    calls: list[str] = []

    def before_send(case_id: str, stage: str, attempt: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "before-send",
            scenarios=[two_cubes_scenario()],
            provider_factory=_counting_factory(calls),
            hooks=DispatchHooks(before_send=before_send),
        )
    store = Store(config.database_path)
    try:
        run = store.get_run("before-send")
        assert run["status"] == "interrupted"
        assert calls == []
        attempts = store.attempts_for_run("before-send")
        assert attempts
        assert all(a["status"] in {"aborted", "reserved"} for a in attempts)
        reservations = store.reservations_for_run("before-send")
        assert reservations
        assert all(r["status"] == "released" for r in reservations)
        assert store.uncertain_attempts("before-send") == []
    finally:
        store.close()

    calls.clear()
    summary = resume(
        config,
        "before-send",
        scenarios=[two_cubes_scenario()],
        provider_factory=_counting_factory(calls),
    )
    assert summary.status == "completed"
    assert summary.accepted == 1
    assert calls[0] == "task"
    store = Store(config.database_path)
    try:
        successes = [a for a in store.attempts_for_run("before-send") if a["status"] == "ok"]
        assert {a["stage"] for a in successes} == {
            "task",
            "task_check",
            "program",
            "rationale",
            "rationale_check",
        }
    finally:
        store.close()


def test_interrupt_after_send_marks_uncertain_and_resume_does_not_repeat_paid_call(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path, target_cases=1)
    calls: list[str] = []

    def after_send(case_id: str, stage: str, attempt: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "after-send",
            scenarios=[two_cubes_scenario()],
            provider_factory=_counting_factory(calls),
            hooks=DispatchHooks(after_send=after_send),
        )
    store = Store(config.database_path)
    try:
        run = store.get_run("after-send")
        assert run["status"] == "interrupted"
        uncertain = store.uncertain_attempts("after-send")
        assert len(uncertain) == 1
        assert uncertain[0]["status"] == "uncertain"
        reservations = store.reservations_for_run("after-send")
        assert any(r["status"] == "uncertain" for r in reservations)
    finally:
        store.close()

    calls.clear()
    # Default resume stops on uncertain without sending anything.
    summary = resume(
        config,
        "after-send",
        scenarios=[two_cubes_scenario()],
        provider_factory=_counting_factory(calls),
    )
    assert summary.status in {"failed", "paused"}
    assert calls == []
    store = Store(config.database_path)
    try:
        assert len(store.uncertain_attempts("after-send")) == 1
    finally:
        store.close()

    # Explicit operator decision to abandon/retry the uncertain request.
    summary2 = resume(
        config,
        "after-send",
        scenarios=[two_cubes_scenario()],
        provider_factory=_counting_factory(calls),
        abandon_uncertain=True,
    )
    assert summary2.status == "completed"
    assert summary2.accepted == 1
    assert calls[0] == "task"
    # The uncertain reservation remains recorded and is not double counted as
    # a silent free release; operator accepted the risk explicitly.
    store = Store(config.database_path)
    try:
        assert store.uncertain_attempts("after-send") == []
        decisions = store.budget_decisions("after-send")
        assert any(d["kind"] == "abandon_uncertain" for d in decisions)
    finally:
        store.close()


def test_interrupt_after_recorded_result_reuses_saved_response(tmp_path: Path) -> None:
    config = _pilot_config(tmp_path, target_cases=1)
    calls: list[str] = []
    fired = {"done": False}

    def after_record(case_id: str, stage: str, attempt: int) -> None:
        if stage == "program" and not fired["done"]:
            fired["done"] = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "after-record",
            scenarios=[two_cubes_scenario()],
            provider_factory=_counting_factory(calls),
            hooks=DispatchHooks(after_record=after_record),
        )
    store = Store(config.database_path)
    try:
        assert store.get_run("after-record")["status"] == "interrupted"
        assert len(store.list_cases("after-record")) == 0
    finally:
        store.close()

    calls.clear()
    summary = resume(
        config,
        "after-record",
        scenarios=[two_cubes_scenario()],
        provider_factory=_counting_factory(calls),
    )
    assert summary.status == "completed"
    assert summary.accepted == 1
    assert "program" not in calls
    assert "task" not in calls
    assert "task_check" not in calls
    assert "rationale" in calls


def test_workers_1_and_8_produce_identical_results_on_fixed_offline_answers(
    tmp_path: Path,
) -> None:
    cfg1 = _pilot_config(tmp_path / "w1", target_cases=4, workers=1)
    cfg8 = _pilot_config(tmp_path / "w8", target_cases=4, workers=8)
    (tmp_path / "w1").mkdir()
    (tmp_path / "w8").mkdir()
    s1 = generate(cfg1, "workers-1")
    s8 = generate(cfg8, "workers-8")
    assert s1.status == s8.status == "completed"
    assert s1.accepted == s8.accepted == 4
    store1 = Store(cfg1.database_path)
    store8 = Store(cfg8.database_path)
    try:
        cases1 = store1.list_cases("workers-1")
        cases8 = store8.list_cases("workers-8")
        assert [c["case_id"] for c in cases1] == [c["case_id"] for c in cases8]
        for a, b in zip(cases1, cases8, strict=True):
            for field in (
                "status",
                "answer_status",
                "answer_json",
                "program_json",
                "rationale",
                "group_id",
            ):
                assert a[field] == b[field], field
        attempts1 = [
            (a["case_id"], a["stage"], a["attempt"], a["status"], a["text"])
            for a in store1.attempts_for_run("workers-1")
        ]
        attempts8 = [
            (a["case_id"], a["stage"], a["attempt"], a["status"], a["text"])
            for a in store8.attempts_for_run("workers-8")
        ]
        assert attempts1 == attempts8
    finally:
        store1.close()
        store8.close()


def test_single_owner_lock_rejects_second_coordinator(tmp_path: Path) -> None:
    config = _pilot_config(tmp_path, target_cases=1)
    store = Store(config.database_path)
    token = store.acquire_run_lock("locked-run")
    try:
        with pytest.raises(RunLockedError):
            store.acquire_run_lock("locked-run")
        with pytest.raises(RunLockedError):
            generate(
                config,
                "locked-run",
                scenarios=[two_cubes_scenario()],
            )
    finally:
        store.release_run_lock("locked-run", token)
        store.close()
    # Lock released -> generation is possible again.
    summary = generate(config, "locked-run", scenarios=[two_cubes_scenario()])
    assert summary.status == "completed"


def test_status_shows_progress_deficits_costs_reservations_speed_and_reasons(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path, target_cases=2)
    fired = {"done": False}

    def after_record(case_id: str, stage: str, attempt: int) -> None:
        if stage == "program" and not fired["done"]:
            fired["done"] = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "status-run",
            scenarios=[two_cubes_scenario()],
            provider_factory=_counting_factory(["x"][:0]),
            hooks=DispatchHooks(after_record=after_record),
        )
    payload = run_status("status-run", database_path=config.database_path).model_dump(
        mode="json"
    )
    assert payload["run_id"] == "status-run"
    assert payload["status"] == "interrupted"
    assert payload["accepted"] == 0
    assert payload["attempts"]
    assert "stage" in payload
    assert "reservation" in json.dumps(payload).lower() or "cost" in json.dumps(payload).lower()
    assert "deficits" in payload
    assert "speed" in payload
    assert "reasons" in payload
    assert payload["uncertain_attempts"] == []

    # CLI status returns the same JSON; stopped run cannot publish full export.
    result = runner.invoke(
        app,
        [
            "status",
            "--run-id",
            "status-run",
            "--database",
            config.database_path,
        ],
    )
    assert result.exit_code == 0, result.output
    cli_payload = json.loads(result.output)
    assert cli_payload["run_id"] == "status-run"
    assert cli_payload["status"] == "interrupted"

    exported = runner.invoke(
        app,
        [
            "export",
            "--run-id",
            "status-run",
            "--database",
            config.database_path,
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert exported.exit_code == 1
    assert not (tmp_path / "out" / "direct" / "train.jsonl").exists()


def test_budget_increase_requires_explicit_registered_decision_without_content_change(
    tmp_path: Path,
) -> None:
    config = _pilot_config(tmp_path, target_cases=2)
    (tmp_path / "runs.sqlite3").parent.mkdir(parents=True, exist_ok=True)
    from qwen_sg.store import Store as S

    # Interrupt after first case fully accepted so resume has work remaining.
    seen = {"n": 0}

    def after_record(case_id: str, stage: str, attempt: int) -> None:
        if stage == "rationale_check":
            seen["n"] += 1
            if seen["n"] == 1:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "budget-run",
            provider_factory=_counting_factory([]),
            hooks=DispatchHooks(after_record=after_record),
        )
    store = S(config.database_path)
    try:
        old = Config.model_validate_json(store.get_run("budget-run")["config_json"])
    finally:
        store.close()
    unchanged_content = old.model_dump(mode="python")
    unchanged_content["budget"]["max_usd"] = 5.0
    changed = Config.model_validate(unchanged_content)
    with pytest.raises(Exception) as err:
        resume(
            changed,
            "budget-run",
            provider_factory=_counting_factory([]),
        )
    assert "budget" in str(err.value).lower()

    # Explicit registered decision applies the budget increase only.
    summary = resume(
        changed,
        "budget-run",
        provider_factory=_counting_factory([]),
        budget_decision={"raise_max_usd": 5.0, "reason": "approved budget extension"},
    )
    assert summary.status == "completed"
    assert summary.accepted == 2
    store = S(config.database_path)
    try:
        decisions = store.budget_decisions("budget-run")
        assert decisions and decisions[-1]["reason"] == "approved budget extension"
        new = Config.model_validate_json(store.get_run("budget-run")["config_json"])
        assert new.budget.max_usd == 5.0
        assert new.target_cases == old.target_cases
        assert new.seed == old.seed
        assert new.routes == old.routes
    finally:
        store.close()

    # Changing a content setting is still rejected even with a decision.
    content_changed = old.model_dump(mode="python")
    content_changed["target_cases"] = 3
    content_changed["max_candidates"] = 600
    with pytest.raises(RunConfigMismatch):
        resume(
            Config.model_validate(content_changed),
            "budget-run",
            provider_factory=_counting_factory([]),
            budget_decision={"raise_max_usd": 5.0, "reason": "x"},
        )


def test_resume_cli_after_interruption(tmp_path: Path) -> None:
    config = _pilot_config(tmp_path, target_cases=1)

    def interrupt(case_id: str, stage: str, attempt: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            config,
            "cli-resume",
            hooks=DispatchHooks(after_record=interrupt),
            provider_factory=_counting_factory([]),
        )
    result = runner.invoke(
        app,
        [
            "resume",
            "--run-id",
            "cli-resume",
            "--database",
            config.database_path,
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "completed"
    assert payload["accepted"] == 1
