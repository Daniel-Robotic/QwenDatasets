from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import pytest

from qwen_sg.evaluate import evaluate
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import Case, parse_answer
from qwen_sg.split import assign_groups, load_cases
from qwen_sg.store import Store

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"


def _test_cases(database: str, run_id: str) -> tuple[list[Case], dict[str, str]]:
    store = Store(database)
    try:
        cases = load_cases(store, run_id)
    finally:
        store.close()
    assignment = assign_groups(cases, seed=42)
    test_cases = [c for c in cases if assignment[c.case_id] == "test"]
    return test_cases, assignment


def _write_predictions(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(canonical_json(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _perfect_rows(cases: list[Case]) -> list[dict]:
    return [
        {"case_id": case.case_id, "content": case.answer_json or ""}
        for case in cases
    ]


def _rename_ready_graph(answer_json: str) -> str:
    data = json.loads(answer_json)
    procedures = data.get("procedures") or {}
    proc_map = {name: f"alt_{name}" for name in procedures}
    new_procedures: dict = {}
    for name, procedure in procedures.items():
        item = copy.deepcopy(procedure)
        if item.get("call") in proc_map:
            item["call"] = proc_map[item["call"]]
        new_procedures[proc_map[name]] = item
    task_map = {task["id"]: f"alt_{task['id']}" for task in data.get("tasks", [])}
    tasks = []
    for task in data.get("tasks", []):
        item = copy.deepcopy(task)
        item["id"] = task_map[task["id"]]
        item["after"] = [task_map.get(dep, dep) for dep in item.get("after", [])]
        if item.get("call") in proc_map:
            item["call"] = proc_map[item["call"]]
        tasks.append(item)
    data["procedures"] = new_procedures
    data["tasks"] = tasks
    return canonical_json(data)


def test_evaluate_perfect_predictions_and_alternative_correct_graph(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    cases, _ = _test_cases(database, run_id)
    assert len(cases) == 12
    rows = _perfect_rows(cases)

    # Replace one ready graph with renamed procedures/task ids.  It is a
    # different valid graph and must be accepted by the independent oracle.
    ready = next(
        c
        for c in cases
        if c.status == "ready"
        and c.family == "handover"
        and c.answer_json
        and json.loads(c.answer_json).get("procedures")
    )
    renamed = _rename_ready_graph(ready.answer_json or "")
    assert renamed != ready.answer_json
    for row in rows:
        if row["case_id"] == ready.case_id:
            row["content"] = renamed

    predictions = tmp_path / "predictions.jsonl"
    _write_predictions(predictions, rows)
    report = evaluate(run_id, predictions, database_path=database)

    assert report.physical_feasibility == "not_evaluated"
    assert report.total_test_cases == 12
    assert report.missing == 0
    assert report.format_errors == 0
    assert report.correct == 12
    assert report.accuracy.numerator == 12
    assert report.accuracy.denominator == 12
    assert report.accuracy.percentage == 100.0
    assert report.metrics["status"].percentage == 100.0
    assert report.metrics["structure"].denominator > 0
    assert report.metrics["action_validity"].denominator > 0
    assert report.metrics["order"].denominator > 0
    assert report.metrics["goals"].denominator > 0
    assert set(report.by_family) == {"handover", "tool_use", "simple_placement"}
    assert report.by_family["handover"].accuracy.percentage == 100.0
    assert report.by_split["test"].accuracy.numerator == 12
    assert report.acceptance_errors == {}
    renamed_result = next(r for r in report.cases if r.case_id == ready.case_id)
    assert renamed_result.correct is True, renamed_result.errors


def test_missing_and_format_errors_stay_in_denominator(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    cases, _ = _test_cases(database, run_id)
    rows = _perfect_rows(cases)
    missing_case = next(c for c in cases if c.status == "ready")
    format_case = next(c for c in cases if c.case_id != missing_case.case_id)
    rows = [row for row in rows if row["case_id"] != missing_case.case_id]
    for row in rows:
        if row["case_id"] == format_case.case_id:
            row["content"] = "{not a valid sg-1 answer"

    predictions = tmp_path / "partial.jsonl"
    _write_predictions(predictions, rows)
    report = evaluate(run_id, predictions, database_path=database)

    assert report.total_test_cases == 12
    assert report.missing == 1
    assert report.format_errors == 1
    assert report.correct == 10
    assert report.accuracy.numerator == 10
    assert report.accuracy.denominator == 12
    assert report.accuracy.percentage == round(10 / 12 * 100, 4)
    assert report.acceptance_errors["missing_prediction"] == 1
    assert any(key.startswith("format") for key in report.acceptance_errors)
    missing_result = next(r for r in report.cases if r.case_id == missing_case.case_id)
    assert missing_result.missing is True
    assert missing_result.correct is False
    format_result = next(r for r in report.cases if r.case_id == format_case.case_id)
    assert format_result.format_error is True
    assert format_result.correct is False


def test_independent_oracle_rejects_wrong_status_and_false_evidence(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    cases, _ = _test_cases(database, run_id)
    rows = _perfect_rows(cases)
    blocked = next(c for c in cases if c.status == "blocked")
    different_status = next(
        c for c in cases if c.status != blocked.status and c.case_id != blocked.case_id
    )
    wrong_blocked = {
        "version": "sg-1",
        "status": "blocked",
        "reason": "Выдуманная причина без фактического основания.",
        "evidence": [f"available({blocked.public.objects[0].id})"],
    }
    for row in rows:
        if row["case_id"] == blocked.case_id:
            row["content"] = canonical_json(wrong_blocked)
        if row["case_id"] == different_status.case_id:
            # Valid JSON but its status differs from the hidden expected one.
            if different_status.status == "ready":
                row["content"] = canonical_json(
                    {
                        "version": "sg-1",
                        "status": "clarification_required",
                        "question": "Уточните?",
                        "missing": ["x"],
                    }
                )
            else:
                row["content"] = canonical_json(
                    {
                        "version": "sg-1",
                        "status": "blocked",
                        "reason": "Неверный статус.",
                        "evidence": [f"available({different_status.public.objects[0].id})"],
                    }
                )

    predictions = tmp_path / "wrong.jsonl"
    _write_predictions(predictions, rows)
    report = evaluate(run_id, predictions, database_path=database)
    assert report.correct == 10
    bad = next(r for r in report.cases if r.case_id == blocked.case_id)
    assert bad.correct is False
    assert any("evidence" in err for err in bad.errors), bad.errors
    status_bad = next(
        r for r in report.cases if r.case_id == different_status.case_id
    )
    assert status_bad.correct is False
    assert status_bad.status_ok is False


def test_zero_denominator_percentages_are_null(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    cases, assignment = _test_cases(database, run_id)
    test_ids = [c.case_id for c in cases]

    # Empty test split variant of the run (isolated copy): a single-case
    # corpus is assigned to train, leaving test with zero cases.
    empty_db = tmp_path / "eval-empty.sqlite3"
    shutil.copy(database, empty_db)
    store = Store(empty_db)
    try:
        keep = test_ids[0]
        with store._conn:
            store._conn.execute(
                "DELETE FROM cases WHERE run_id=? AND case_id<>?",
                (run_id, keep),
            )
    finally:
        store.close()
    predictions = tmp_path / "empty.jsonl"
    predictions.write_text("", encoding="utf-8")
    report = evaluate(run_id, predictions, database_path=empty_db)
    assert report.total_test_cases == 0
    assert report.correct == 0
    assert report.accuracy.numerator == 0
    assert report.accuracy.denominator == 0
    assert report.accuracy.percentage is None
    assert all(score.percentage is None for score in report.metrics.values())
    assert all(
        slice_report.accuracy.percentage is None
        for slice_report in report.by_family.values()
    )
    assert assignment  # silence unused if assertions change


def _test_cases_sorted(database: str, run_id: str) -> list[Case]:
    from qwen_sg.split import assign_groups, load_cases
    from qwen_sg.store import Store

    store = Store(database)
    try:
        cases = load_cases(store, run_id)
    finally:
        store.close()
    accepted = [c for c in cases if c.decision == "accepted"]
    assignment = assign_groups(accepted, seed=42, catalog=None)
    test_cases = [c for c in accepted if assignment[c.case_id] == "test"]
    return sorted(test_cases, key=lambda c: c.case_id)


def _paired_rows(
    cases: list[Case], *, variant: str, tokens_base: int = 100
) -> list[dict]:
    from qwen_sg.variants import serialize_pair

    rows = []
    for index, case in enumerate(cases):
        answer = parse_answer(case.answer_json or "")
        if variant == "direct":
            content = case.answer_json or ""
        else:
            assert case.rationale, case.case_id
            content = serialize_pair(answer, case.rationale).reasoning
        rows.append(
            {
                "case_id": case.case_id,
                "content": content,
                "tokens": tokens_base + index,
                "latency_ms": 10.0 + index,
            }
        )
    return rows


def test_compare_same_closed_test_ids_programs_tokens_and_latency(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    from qwen_sg.evaluate import compare

    database, run_id = pilot_run
    cases = _test_cases_sorted(database, run_id)
    assert len(cases) == 12
    rows_a = _paired_rows(cases, variant="direct", tokens_base=100)
    rows_b = _paired_rows(cases, variant="reasoning", tokens_base=200)
    path_a = tmp_path / "direct.jsonl"
    path_b = tmp_path / "reasoning.jsonl"
    _write_predictions(path_a, rows_a)
    _write_predictions(path_b, rows_b)

    report = compare(
        run_id,
        path_a,
        path_b,
        database_path=database,
        variant_a="direct",
        variant_b="reasoning",
    )
    assert report.version == "compare-1"
    assert report.variant_a == "direct"
    assert report.variant_b == "reasoning"
    assert report.total_test_cases == 12
    assert report.matching_programs == 12
    assert report.program_mismatch_cases == []
    assert report.broken_cases_a == []
    assert report.broken_cases_b == []
    assert report.missing_a == 0
    assert report.missing_b == 0
    assert report.format_errors_a == 0
    assert report.format_errors_b == 0
    assert report.prefix_errors_a == 0
    assert report.prefix_errors_b == 0
    assert report.correct_a == 12
    assert report.correct_b == 12
    assert report.accuracy_a.percentage == 100.0
    assert report.accuracy_b.percentage == 100.0
    assert report.metrics_a["structure"].denominator > 0
    assert report.metrics_b["goals"].denominator > 0
    assert report.tokens_total_a == sum(range(100, 112))
    assert report.tokens_total_b == sum(range(200, 212))
    assert report.latency_ms_total_a == sum(10.0 + i for i in range(12))
    assert report.latency_ms_total_b == sum(10.0 + i for i in range(12))
    assert report.tokens_mean_a == (sum(range(100, 112)) / 12)
    assert report.metrics_rows_a == 12
    assert report.metrics_rows_b == 12
    assert report.physical_feasibility == "not_evaluated"
    assert len(report.cases) == 12
    first = report.cases[0]
    assert first.matching_program is True
    assert first.correct_a is True and first.correct_b is True
    assert first.tokens_a == 100 and first.tokens_b == 200
    assert first.latency_ms_a == 10.0 and first.latency_ms_b == 10.0


def test_compare_damaged_prefix_skip_mismatch_are_counted_separately(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    from qwen_sg.evaluate import compare

    database, run_id = pilot_run
    cases = _test_cases_sorted(database, run_id)
    rows_a = _paired_rows(cases, variant="direct")
    rows_b = _paired_rows(cases, variant="reasoning")

    # 1. Damaged reasoning prefix on one case: format/prefix error, stays in
    # denominator, never rescued by regex extraction.
    damaged_id = cases[0].case_id
    for row in rows_b:
        if row["case_id"] == damaged_id:
            row["content"] = row["content"].replace("\x3c/think\x3e", "thinking", 1)
    # 2. Skip a different case in A and yet another in B.
    skipped_a = cases[1].case_id
    skipped_b = cases[2].case_id
    rows_a = [r for r in rows_a if r["case_id"] != skipped_a]
    rows_b = [r for r in rows_b if r["case_id"] != skipped_b]
    # 3. Different valid program on one B case.
    mismatch_id = next(
        c.case_id for c in cases if c.status == "ready" and c.case_id not in {damaged_id, skipped_b}
    )
    for row in rows_b:
        if row["case_id"] == mismatch_id:
            data = json.loads(row["content"].split("\n\n")[-1])
            data["on_idle"]["wait_ticks"] = int(data["on_idle"]["wait_ticks"]) + 1
            prefix = row["content"][: row["content"].index("{\"")]
            row["content"] = prefix + canonical_json(data)

    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    _write_predictions(path_a, rows_a)
    _write_predictions(path_b, rows_b)
    report = compare(
        run_id,
        path_a,
        path_b,
        database_path=database,
    )
    assert report.total_test_cases == 12
    assert report.missing_a == 1
    assert report.missing_b == 1
    assert report.format_errors_a == 0
    damaged_result = next(c for c in report.cases if c.case_id == damaged_id)
    assert damaged_result.format_error_b is True
    assert damaged_result.code_b.startswith("damaged_close_tag") or "close" in damaged_result.code_b
    assert report.format_errors_b == 1
    assert report.prefix_errors_b == 1
    assert report.broken_cases_b == [damaged_id]
    assert report.acceptance_errors_b.get("format_damaged_close_tag", 0) == 1
    assert report.matching_programs == 8
    assert mismatch_id in report.program_mismatch_cases
    mismatch = next(c for c in report.cases if c.case_id == mismatch_id)
    assert mismatch.matching_program is False
    # Format errors are counted separately from program metrics; program
    # metrics keep the full closed test denominator (12).
    assert report.metrics_b["format"].numerator == 10
    assert report.metrics_b["format"].denominator == 12
    assert report.metrics_a["format"].denominator == 12
    assert report.correct_a == 11
    assert report.correct_b <= 10
    assert report.accuracy_a.denominator == 12
    assert report.accuracy_b.denominator == 12
    assert report.format_breakdown_b.get("damaged_close_tag") == 1
    assert report.format_breakdown_a == {}
    assert report.metrics_rows_a == 11
    assert report.metrics_rows_b == 11


def test_compare_unknown_ids_ignored_and_tokens_latency_partial(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    from qwen_sg.evaluate import compare

    database, run_id = pilot_run
    cases = _test_cases_sorted(database, run_id)
    rows_a = _paired_rows(cases, variant="direct")
    rows_b = _paired_rows(cases, variant="reasoning")
    # Unknown test-external ids do not affect denominators.
    rows_a.append({"case_id": "unknown_case", "content": "{bad", "tokens": 999})
    # Rows without tokens/latency are still evaluated but excluded from means.
    rows_b[0].pop("tokens")
    rows_b[1].pop("latency_ms")
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    _write_predictions(path_a, rows_a)
    _write_predictions(path_b, rows_b)
    report = compare(run_id, path_a, path_b, database_path=database)
    assert report.total_test_cases == 12
    assert report.format_errors_a == 0
    assert report.tokens_total_a == sum(range(100, 112))
    assert report.tokens_total_b == sum(range(101, 112))
    assert report.metrics_rows_b == 11
    assert report.prefix_errors_a == 0 and report.prefix_errors_b == 0


def test_cli_compare_reports_pairs_and_user_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pilot_run: tuple[str, str]
) -> None:
    from typer.testing import CliRunner

    from qwen_sg.cli import app
    from qwen_sg.evaluate import compare

    database, run_id = pilot_run
    cases = _test_cases_sorted(database, run_id)
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    _write_predictions(path_a, _paired_rows(cases, variant="direct"))
    _write_predictions(
        path_b, _paired_rows(cases, variant="reasoning")
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "compare",
            "--run-id",
            run_id,
            "--predictions-a",
            str(path_a),
            "--predictions-b",
            str(path_b),
            "--database",
            database,
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["version"] == "compare-1"
    assert payload["matching_programs"] == 12
    assert payload["total_test_cases"] == 12
    assert payload["physical_feasibility"] == "not_evaluated"
    assert "Qwen" not in json.dumps(payload["accuracy_a"])

    missing = runner.invoke(
        app,
        [
            "compare",
            "--run-id",
            run_id,
            "--predictions-a",
            str(tmp_path / "missing.jsonl"),
            "--predictions-b",
            str(path_b),
            "--database",
            database,
        ],
    )
    assert missing.exit_code == 1
    assert "predictions file not found" in missing.output
    assert "Traceback" not in missing.output
    assert isinstance(compare, object)
