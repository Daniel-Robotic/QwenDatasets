from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from sg2_corpus_support import pilot_config
from sg2_phase3b_support import load_cases

from qwen_sg.config import Config, load_config
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.export import ExportError, export_run
from qwen_sg.llm.base import (
    ProviderResult,
    ProviderRunnable,
    StageRequest,
)
from qwen_sg.offline import OfflineProvider
from qwen_sg.pipeline import generate, resume
from qwen_sg.providers import Profile
from qwen_sg.sg2_corpus import load_sg2_cases
from qwen_sg.store import RunBudgetError, RunConfigMismatch, Store

ROOT = Path(__file__).resolve().parents[1]
SG1_PILOT = ROOT / "configs/pilot.yaml"


def _copy_sqlite(source: str | Path, target: str | Path) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(str(source))
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()
    return target


def _counting_factory(calls: list[str]):
    def factory(profile: Profile) -> ProviderRunnable:
        base = OfflineProvider(profile)

        class Counting(ProviderRunnable):
            async def ainvoke(
                self, request: StageRequest, config=None, **kwargs
            ) -> ProviderResult:
                calls.append(request.stage)
                return await base.ainvoke(request, config=config, **kwargs)

        return Counting()

    return factory


def _forbid_factory(calls: list[str]):
    def factory(profile: Profile) -> ProviderRunnable:
        class Forbidden(ProviderRunnable):
            async def ainvoke(
                self, request: StageRequest, config=None, **kwargs
            ) -> ProviderResult:
                calls.append(request.stage)
                raise AssertionError(f"provider must not be called: {request.stage}")

        return Forbidden()

    return factory


@pytest.fixture(scope="module")
def interrupted_sg2(tmp_path_factory: pytest.TempPathFactory) -> dict:
    tmp = tmp_path_factory.mktemp("sg2-interrupted")
    cfg = pilot_config(tmp)
    calls: list[str] = []
    fired = {"done": False}

    def after_record(case_id: str, stage: str, attempt: int) -> None:
        del case_id, attempt
        if stage == "program" and not fired["done"]:
            fired["done"] = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate(
            cfg,
            "sg2-interrupted",
            provider_factory=_counting_factory(calls),
            hooks=DispatchHooks(after_record=after_record),
        )
    return {"db": cfg.database_path, "config": cfg, "calls": calls, "dir": tmp}


def test_sg2_resume_after_interrupt_reuses_saved_attempts_and_stays_idempotent(
    interrupted_sg2: dict, tmp_path: Path
) -> None:
    db = _copy_sqlite(interrupted_sg2["db"], tmp_path / "resume.sqlite3")
    store = Store(db)
    try:
        row = store.get_run("sg2-interrupted")
        assert row is not None
        assert row["status"] == "interrupted"
        assert row["contract_version"] == "sg-2"
        attempts_before = store.attempts_for_run("sg2-interrupted")
        assert {a["stage"] for a in attempts_before} >= {
            "task",
            "task_check",
            "program",
        }
        assert not store.uncertain_attempts("sg2-interrupted")
        assert store.list_cases("sg2-interrupted") == []
    finally:
        store.close()

    calls: list[str] = []
    summary = resume(
        None,
        "sg2-interrupted",
        database_path=db,
        provider_factory=_counting_factory(calls),
    )
    assert summary.status == "completed", summary
    assert summary.accepted == 60
    assert summary.rejected == 0
    # The first case's task/task_check/program saved responses are reused; no
    # accepted step or paid provider call is repeated.
    assert calls.count("task") == 59
    assert calls.count("task_check") == 59
    assert calls.count("program") == 59
    assert calls.count("rationale") == 60
    assert calls.count("rationale_check") == 60
    assert len(calls) == 297
    store = Store(db)
    try:
        row = store.get_run("sg2-interrupted")
        assert row["status"] == "completed"
        cases = load_sg2_cases(store, "sg2-interrupted")
        assert len(cases) == 60
        assert all(case.decision == "accepted" for case in cases)
        report = store.load_sg2_report("sg2-interrupted")
        assert report is not None and report.passed is True
        assert store.uncertain_attempts("sg2-interrupted") == []
        reservations = store.reservations_for_run("sg2-interrupted")
        assert reservations
        assert all(
            item["status"] in {"reconciled", "released"}
            for item in reservations
        )
        # No duplicate attempt rows for one (case, stage, attempt).
        keys = [
            (a["case_id"], a["stage"], a["attempt"])
            for a in store.attempts_for_run("sg2-interrupted")
        ]
        assert len(keys) == len(set(keys))
        accepted_ids = {case.case_id for case in cases}
        assert len(accepted_ids) == 60
    finally:
        store.close()

    # Re-running resume on a completed run makes new provider calls? No.
    calls.clear()
    again = resume(
        None,
        "sg2-interrupted",
        database_path=db,
        provider_factory=_forbid_factory(calls),
    )
    assert again.status == "completed"
    assert again.accepted == 60
    assert calls == []


def test_sg2_resume_rejects_mismatch_mixing_and_incomplete_export(
    interrupted_sg2: dict, tmp_path: Path
) -> None:
    base_db = _copy_sqlite(interrupted_sg2["db"], tmp_path / "base.sqlite3")
    cfg = interrupted_sg2["config"]
    inherited = Config.model_validate_json(
        Store(interrupted_sg2["db"]).get_run("sg2-interrupted")["config_json"]  # type: ignore[index]
    )
    assert inherited.seed == cfg.seed
    # An interrupted/stopped run cannot publish a partial export.
    out = tmp_path / "incomplete-export"
    with pytest.raises(ExportError):
        export_run("sg2-interrupted", out, database_path=base_db)
    assert not out.exists()

    # Content/config change requires a new run_id.
    changed = inherited.model_copy(update={"max_candidates": 601})
    with pytest.raises(RunConfigMismatch):
        resume(
            changed,
            "sg2-interrupted",
            database_path=base_db,
            provider_factory=_forbid_factory([]),
        )
    # Changed snapshot hash/version requires a new run_id.
    changed_hash = inherited.model_copy(
        update={"registry_hash": "sha256:" + "1" * 64}
    )
    with pytest.raises(RunConfigMismatch):
        resume(
            changed_hash,
            "sg2-interrupted",
            database_path=base_db,
            provider_factory=_forbid_factory([]),
        )
    # Mixing contracts on either side is rejected before provider calls.
    sg1_cfg = load_config(SG1_PILOT).model_copy(
        update={"database_path": str(base_db)}
    )
    with pytest.raises(RunConfigMismatch):
        resume(
            sg1_cfg,
            "sg2-interrupted",
            database_path=base_db,
            provider_factory=_forbid_factory([]),
        )
    # Requested sg-2 config against an sg-1 run also refuses.
    sg1_db = tmp_path / "sg1.sqlite3"
    sg1_base = load_config(SG1_PILOT)
    sg1_data = sg1_base.model_dump(mode="python")
    sg1_data["database_path"] = str(sg1_db)
    sg1_data["target_cases"] = 1
    sg1_cfg_small = Config.model_validate(sg1_data)
    from qwen_sg.scenarios import two_cubes_scenario

    sg1_summary = generate(
        sg1_cfg_small,
        "sg1-run",
        scenarios=[two_cubes_scenario()],
        provider_factory=_counting_factory([]),
    )
    assert sg1_summary.status == "completed"
    sg2_cfg_on_sg1 = inherited.model_copy(update={"database_path": str(sg1_db)})
    with pytest.raises(RunConfigMismatch):
        resume(
            sg2_cfg_on_sg1,
            "sg1-run",
            database_path=sg1_db,
            provider_factory=_forbid_factory([]),
        )


def test_sg2_resume_uncertain_pauses_without_calls_and_abandon_continues(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = _copy_sqlite(sg2_pilot_session["db"], tmp_path / "uncertain.sqlite3")
    run_id = sg2_pilot_session["run_id"]
    cases = load_cases(db, run_id)
    target = max(cases, key=lambda case: case.case_id)
    store = Store(db)
    try:
        attempts = store.attempts_for_case(run_id, target.case_id)
        chosen = next(a for a in attempts if a["stage"] == "task")
        reservation_id = chosen["reservation_id"]
    finally:
        store.close()
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "DELETE FROM cases WHERE run_id=? AND case_id=?",
            (run_id, target.case_id),
        )
        conn.execute(
            "UPDATE attempts SET status='uncertain', error_class='uncertain' "
            "WHERE run_id=? AND case_id=? AND stage='task' AND attempt=?",
            (run_id, target.case_id, chosen["attempt"]),
        )
        if reservation_id:
            conn.execute(
                "UPDATE reservations SET status='uncertain', reason='simulated_after_send' "
                "WHERE run_id=? AND reservation_id=?",
                (run_id, reservation_id),
            )
        conn.execute(
            "UPDATE runs SET status='interrupted', error_class='interrupted', "
            "error_message='simulated interruption' WHERE run_id=?",
            (run_id,),
        )
        conn.commit()
    finally:
        conn.close()

    calls: list[str] = []
    first = resume(
        None,
        run_id,
        database_path=db,
        provider_factory=_counting_factory(calls),
    )
    assert first.status == "paused"
    assert first.error_class == "uncertain_attempts"
    assert calls == []
    store = Store(db)
    try:
        assert len(store.uncertain_attempts(run_id)) == 1
        assert store.get_run(run_id)["status"] == "paused"
    finally:
        store.close()

    # Explicit operator decision abandons/resolves the uncertain attempt and
    # continues from saved progress without re-running accepted cases.
    calls.clear()
    second = resume(
        None,
        run_id,
        database_path=db,
        abandon_uncertain=True,
        provider_factory=_counting_factory(calls),
    )
    assert second.status == "completed", second
    assert second.accepted == 60
    assert len(calls) <= 10, calls
    store = Store(db)
    try:
        assert store.uncertain_attempts(run_id) == []
        decisions = store.budget_decisions(run_id)
        assert any(d["kind"] == "abandon_uncertain" for d in decisions)
        report = store.load_sg2_report(run_id)
        assert report is not None and report.passed is True
    finally:
        store.close()


def test_sg2_resume_budget_increase_registered_without_provider_calls(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = _copy_sqlite(sg2_pilot_session["db"], tmp_path / "budget.sqlite3")
    run_id = sg2_pilot_session["run_id"]
    store = Store(db)
    try:
        cfg = Config.model_validate_json(store.get_run(run_id)["config_json"])  # type: ignore[index]
    finally:
        store.close()
    raised = cfg.model_copy(
        update={"budget": cfg.budget.model_copy(update={"max_usd": 5.0})}
    )
    with pytest.raises(RunBudgetError):
        resume(
            raised,
            run_id,
            database_path=db,
            provider_factory=_forbid_factory([]),
        )
    calls: list[str] = []
    summary = resume(
        raised,
        run_id,
        database_path=db,
        budget_decision={
            "raise_max_usd": 5.0,
            "reason": "approved budget extension",
        },
        provider_factory=_forbid_factory(calls),
    )
    assert summary.status == "completed"
    assert summary.accepted == 60
    assert calls == []
    store = Store(db)
    try:
        decisions = store.budget_decisions(run_id)
        assert decisions and decisions[-1]["kind"] == "raise_budget"
        assert decisions[-1]["reason"] == "approved budget extension"
        stored = Config.model_validate_json(store.get_run(run_id)["config_json"])
        assert stored.budget.max_usd == 5.0
        assert stored.target_cases == cfg.target_cases
        assert stored.seed == cfg.seed
    finally:
        store.close()
