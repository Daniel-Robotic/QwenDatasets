from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qwen_sg.cli import app
from qwen_sg.config import load_config
from qwen_sg.evaluate import CompareReport
from qwen_sg.export import ExportError, export_run, export_v1_run
from qwen_sg.llm.base import ProviderResult, ProviderRunnable, StageRequest
from qwen_sg.offline import offline_response_text
from qwen_sg.v1_corpus import (
    V1CoverageReport,
    assign_v1_groups,
    compute_v1_coverage,
    load_v1_cases,
    preflight_v1,
    v1_pilot_quotas,
    validate_v1_corpus,
)
from qwen_sg.v1_evaluate import evaluate_v1
from qwen_sg.v1_models import parse_v1_answer
from qwen_sg.v1_pipeline import generate_v1, resume_v1
from qwen_sg.v1_prompts import serialize_v1_pair
from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
from qwen_sg.store import Store

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def _temp_config(tmp_path: Path, name: str = "pilot.yaml"):
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path, load_config(path)


def _predictions_from_export(export_dir: Path, tmp_path: Path):
    answers = [
        json.loads(line)
        for line in (export_dir / "test_answers.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    direct = tmp_path / "pred_direct.jsonl"
    reasoning = tmp_path / "pred_reasoning.jsonl"
    with direct.open("w", encoding="utf-8") as fd, reasoning.open("w", encoding="utf-8") as fr:
        for row in answers:
            answer = parse_v1_answer(row["content"])
            pair = serialize_v1_pair(answer, row["rationale"])
            fd.write(json.dumps({"case_id": row["case_id"], "content": pair.direct}, ensure_ascii=False) + "\n")
            fr.write(json.dumps({"case_id": row["case_id"], "content": pair.reasoning}, ensure_ascii=False) + "\n")
    return direct, reasoning, answers


def test_v1_pilot_generate_validate_coverage_export_and_release_negative(tmp_path: Path) -> None:
    config_path, config = _temp_config(tmp_path)
    assert preflight_v1(config).ok
    summary = generate_v1(config, "v1-pilot-a")
    assert summary.status == "completed"
    assert summary.accepted == 60 and summary.rejected == 0
    assert (summary.ready, summary.blocked, summary.clarification_required) == (50, 5, 5)

    db = Path(config.database_path)
    store = Store(db)
    try:
        cases = load_v1_cases(store, "v1-pilot-a")
        snapshots = store.v1_prompt_snapshots_for_case("v1-pilot-a")
        report = store.load_v1_report("v1-pilot-a")
        assert snapshots
        roles = {s["role"] for s in snapshots}
        assert {"task", "task_check", "program", "program_check", "rationale", "rationale_check"} <= roles
    finally:
        store.close()
    assert len(cases) == 60 and all(c.decision == "accepted" for c in cases)
    assert report is not None and report.passed, report.errors[:5]
    scenarios = build_v1_pilot_scenarios(config.seed)
    assignment = assign_v1_groups(
        scenarios, seed=config.seed, quotas=v1_pilot_quotas(60, config=config)
    )
    # Whole groups and split quotas.
    group_splits: dict[str, set[str]] = {}
    for case in cases:
        group_splits.setdefault(case.group_id, set()).add(assignment[case.case_id])
    assert all(len(v) == 1 for v in group_splits.values())
    assert report.splits["train"]["total"] == 36
    assert report.splits["validation"]["total"] == 12
    assert report.splits["test"]["total"] == 12
    coverage = compute_v1_coverage(cases, assignment=assignment, config=config)
    assert coverage.status_accuracy.percentage == 100.0
    assert coverage.planner_valid.percentage == 100.0
    assert coverage.episode_success.percentage == 100.0
    assert coverage.unnecessary_replans == 0
    assert coverage.state_violations_total == 0
    assert coverage.selected_pairs  # actually selected nodes, not catalog mentions
    assert set(coverage.selected_pairs) <= {
        "pilz_industrial_motion_planner/PTP",
        "pilz_industrial_motion_planner/LIN",
        "ompl/RRTConnect",
    }
    assert coverage.full_release_allowed is False
    assert coverage.full_release_deficits
    assert coverage.branch_coverage["total"] > coverage.branch_coverage["visited"]
    assert coverage.branch_coverage["uncovered"]

    export_dir_a = tmp_path / "export-a"
    export_dir_b = tmp_path / "export-b"
    manifest_a = export_v1_run("v1-pilot-a", export_dir_a, database_path=db)
    manifest_b = export_v1_run("v1-pilot-a", export_dir_b, database_path=db)
    # Repeated export of the same run is byte-identical.
    for path in export_dir_a.rglob("*"):
        if path.is_file():
            rel = path.relative_to(export_dir_a)
            assert path.read_bytes() == (export_dir_b / rel).read_bytes(), rel
    assert manifest_a.version == "manifest-2"
    assert manifest_a.contract_version == "v1"
    assert manifest_a.profile_version == "iiwa_arm_31-1.0"
    assert manifest_a.coverage == "pilot"
    assert manifest_a.full_release_allowed is False
    assert manifest_a.full_release_reasons and manifest_a.full_release_deficits
    assert manifest_a.unique_cases == 60 and manifest_a.unique_groups == 35
    assert manifest_a.splits == {"train": 36, "validation": 12, "test": 12}
    assert manifest_a.physical_feasibility == "not_evaluated"
    assert manifest_a.prompt_set_hash
    assert manifest_a.layout == "flat"
    assert {
        "direct/train.jsonl", "direct/validation.jsonl", "direct/test.jsonl",
        "reasoning/train.jsonl", "reasoning/validation.jsonl", "reasoning/test.jsonl",
        "records.jsonl", "test_inputs.jsonl", "test_answers.jsonl", "report.json",
    } <= set(manifest_a.files)
    for rel, info in manifest_a.files.items():
        data = (export_dir_a / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info.sha256
        assert len(data) == info.bytes
    # Paired variant checks.
    direct_line = json.loads((export_dir_a / "direct/test.jsonl").read_text().splitlines()[0])
    reasoning_line = json.loads((export_dir_a / "reasoning/test.jsonl").read_text().splitlines()[0])
    assert direct_line["messages"][:2][1] == reasoning_line["messages"][:2][1]
    assert direct_line["messages"][0]["content"] != reasoning_line["messages"][0]["content"]
    assert "<think>" not in reasoning_line["messages"][2]["content"]
    wrapper = json.loads(reasoning_line["messages"][2]["content"])
    assert set(wrapper) == {"rationale", "answer"}
    assert wrapper["answer"] == json.loads(direct_line["messages"][2]["content"])
    test_input = json.loads((export_dir_a / "test_inputs.jsonl").read_text().splitlines()[0])
    assert set(test_input) == {"case_id", "messages"}
    assert "group_id" not in json.dumps(test_input)
    assert "expected_terminal" not in json.dumps(test_input)
    assert '"case_id"' not in json.dumps(test_input["messages"][0])
    assert "cube-fixture-01" not in json.dumps(test_input["messages"][0])
    assert "hidden_checks" not in json.dumps(test_input["messages"][0])
    # Test prediction evaluation direct/reasoning and compare.
    direct_preds, reasoning_preds, answers = _predictions_from_export(export_dir_a, tmp_path)
    assert len(answers) == 12
    eval_direct = evaluate_v1("v1-pilot-a", direct_preds, database_path=db, variant="direct")
    eval_reason = evaluate_v1("v1-pilot-a", reasoning_preds, database_path=db, variant="reasoning")
    assert eval_direct.total_test_cases == 12
    assert eval_direct.correct == 12 and eval_reason.correct == 12
    assert eval_direct.status_accuracy.percentage == 100.0
    assert eval_direct.valid_graph.percentage == 100.0
    assert eval_direct.episode_success.percentage == 100.0
    assert eval_direct.planner_valid.percentage == 100.0
    assert eval_direct.planner_preferred.percentage == 100.0
    assert eval_direct.unnecessary_replans == 0
    assert eval_direct.state_violations_total == 0
    assert eval_direct.paired_episodes >= 1
    assert eval_direct.continuation_on_reference
    # Missing and duplicate prediction rows are errors, not skipped denominator.
    bad_preds = tmp_path / "pred_bad.jsonl"
    lines = direct_preds.read_text().splitlines()
    bad_preds.write_text("\n".join(lines[:-1] + [lines[0], lines[0]]) + "\n", encoding="utf-8")
    eval_bad = evaluate_v1("v1-pilot-a", bad_preds, database_path=db, variant="direct")
    assert eval_bad.missing >= 1
    assert eval_bad.duplicate_predictions >= 2
    assert eval_bad.duplicate_prediction_ids >= 2
    assert eval_bad.correct < 12
    assert eval_bad.status_accuracy.denominator == 12
    # CLI routing: validate/coverage/token-limits/evaluate/compare.
    validated = runner.invoke(
        app, ["validate", "--run-id", "v1-pilot-a", "--database", str(db)]
    )
    assert validated.exit_code == 0, validated.output
    val_payload = json.loads(validated.output)
    assert val_payload["ok"] is True and val_payload["contract_version"] == "v1"
    assert val_payload["unique_cases"] == 60 and val_payload["deficits"] == {}
    covered = runner.invoke(
        app, ["coverage", "--run-id", "v1-pilot-a", "--database", str(db)]
    )
    assert covered.exit_code == 0, covered.output
    cov_payload = json.loads(covered.output)
    assert cov_payload["ok"] is True
    assert cov_payload["full_release_deficits"]
    limits = runner.invoke(
        app, ["token-limits", "--run-id", "v1-pilot-a", "--database", str(db)]
    )
    assert limits.exit_code == 0, limits.output
    limits_payload = json.loads(limits.output)
    assert limits_payload["ok"] is True and limits_payload["contract_version"] == "v1"
    assert limits_payload["real_qwen_tokenizer_available"] is False
    evaluated = runner.invoke(
        app,
        [
            "evaluate", "--run-id", "v1-pilot-a", "--predictions", str(direct_preds),
            "--variant", "direct", "--database", str(db),
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    assert json.loads(evaluated.output)["correct"] == 12
    compared = runner.invoke(
        app,
        [
            "compare", "--run-id", "v1-pilot-a",
            "--predictions-a", str(direct_preds),
            "--predictions-b", str(reasoning_preds),
            "--variant-a", "direct", "--variant-b", "reasoning",
            "--database", str(db),
        ],
    )
    assert compared.exit_code == 0, compared.output
    compare_payload = json.loads(compared.output)
    assert compare_payload["matching_programs"] == 12
    assert compare_payload["both_correct"] == 12
    # Negative release-check on the offline pilot fixture must fail non-zero.
    release = runner.invoke(
        app,
        [
            "release-check", "--config", str(config_path),
            "--run-id", "v1-pilot-a", "--database", str(db),
        ],
    )
    assert release.exit_code == 1
    release_payload = json.loads(release.output)
    assert release_payload["ok"] is False
    assert release_payload["full_release_allowed"] is False
    assert "fixtures_present" in release_payload["reasons"]
    assert release_payload["deficits"]
    assert release_payload["negative_validator_tests"]["passed"] is True
    assert release_payload["goal_negative_tests"]["passed"] is True
    assert release_payload["operation_matrix"]["passed"] is True


def test_old_database_migration_and_old_export_bytes_unchanged(tmp_path: Path) -> None:
    source_db = ROOT / "runs/qwen_sg.sqlite3"
    old_export = ROOT / "runs/pilot/export"
    if not source_db.exists() or not old_export.exists():
        pytest.skip("legacy run database/export not present")
    db = tmp_path / "old.sqlite3"
    shutil.copy2(source_db, db)
    store = Store(db)
    try:
        columns = {
            row[1]
            for row in store._conn.execute("PRAGMA table_info(cases)").fetchall()
        }
        assert {"episode_id", "parent_case_id", "source_trace_id", "split", "mode", "hidden_checks_json"} <= columns
        assert store.get_run("pilot")["status"] == "completed"
    finally:
        store.close()
    out = tmp_path / "old-export"
    export_run("pilot", out, database_path=db)
    old_files = sorted(p.relative_to(old_export) for p in old_export.rglob("*") if p.is_file())
    new_files = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    assert old_files == new_files
    for rel in old_files:
        assert (old_export / rel).read_bytes() == (out / rel).read_bytes(), rel


class _RecordingDriver(ProviderRunnable):
    def __init__(self, calls: list[tuple[str, str]]) -> None:
        self.calls = calls

    async def ainvoke(self, input: StageRequest, config=None, **kwargs):
        self.calls.append((input.stage, input.request_key()))
        return ProviderResult(
            text=offline_response_text(input),
            provider="offline",
            model="offline-fixture",
            profile="offline",
        )


def test_corrupt_provider_response_not_turned_into_blocked_case(tmp_path: Path) -> None:
    _, base_config = _temp_config(tmp_path)
    config = base_config.model_copy(
        update={"budget": base_config.budget.model_copy(update={"max_attempts_per_stage": 1})}
    )

    class CorruptProgramDriver(ProviderRunnable):
        async def ainvoke(self, input: StageRequest, config=None, **kwargs):
            if input.stage == "program":
                return ProviderResult(
                    text="```json\n{\"version\":\"v1\",\"status\":\"blocked\"}\n```",
                    provider="offline",
                    model="corrupt",
                    profile="offline",
                )
            return ProviderResult(
                text=offline_response_text(input),
                provider="offline",
                model="offline-fixture",
                profile="offline",
            )

    summary = generate_v1(
        config,
        "v1-corrupt",
        provider_factory=lambda profile: CorruptProgramDriver(),
    )
    assert summary.status == "completed"
    assert summary.accepted == 0 and summary.rejected == 60
    assert summary.blocked == 0
    store = Store(config.database_path)
    try:
        rows = store.list_v1_cases("v1-corrupt")
    finally:
        store.close()
    assert rows and all(row["status"] == "rejected" for row in rows)
    assert all("invalid_program" in (row["reason"] or "") for row in rows)
    assert all(row["answer_json"] is None and row["answer_status"] is None for row in rows)


def test_interrupted_generation_resumes_without_repeating_saved_attempts(tmp_path: Path) -> None:
    _, config = _temp_config(tmp_path)
    calls_first: list[tuple[str, str]] = []
    calls_resume: list[tuple[str, str]] = []
    interrupted = {"done": False}

    def after_stage(stage: str, case_id: str) -> None:
        if stage == "program" and not interrupted["done"]:
            interrupted["done"] = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate_v1(
            config,
            "v1-resume",
            provider_factory=lambda profile: _RecordingDriver(calls_first),
            after_stage=after_stage,
        )
    store = Store(config.database_path)
    try:
        row = store.get_run("v1-resume")
        assert row["status"] == "interrupted"
        attempts_before = store.attempts_for_run("v1-resume")
    finally:
        store.close()
    assert any(a["stage"] == "task" and a["status"] == "ok" for a in attempts_before)
    assert any(a["stage"] == "task_check" and a["status"] == "ok" for a in attempts_before)
    summary = resume_v1(
        config,
        "v1-resume",
        database_path=config.database_path,
        provider_factory=lambda profile: _RecordingDriver(calls_resume),
    )
    assert summary.status == "completed"
    assert summary.accepted == 60
    # The saved first task/task_check calls are reused on resume.
    first_task_hashes = {h for s, h in calls_first if s == "task"}
    resumed_task_hashes = {h for s, h in calls_resume if s == "task"}
    assert len(first_task_hashes) == 1
    assert not (first_task_hashes & resumed_task_hashes)
    assert len(resumed_task_hashes) <= 40
    # Re-resuming a completed run makes no provider calls.
    calls_again: list[tuple[str, str]] = []
    summary_again = resume_v1(
        config,
        "v1-resume",
        database_path=config.database_path,
        provider_factory=lambda profile: _RecordingDriver(calls_again),
    )
    assert summary_again.status == "completed"
    assert summary_again.accepted == 60
    assert calls_again == []
