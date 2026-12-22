from __future__ import annotations

import io
import sqlite3
from pathlib import Path

from qwen_sg.cli import _ProgressReporter


def _progress_db(tmp_path: Path) -> Path:
    db = tmp_path / "runs.sqlite3"
    con = sqlite3.connect(db)
    try:
        con.execute("CREATE TABLE cases (run_id TEXT, status TEXT)")
        con.executemany(
            "INSERT INTO cases(run_id, status) VALUES (?, ?)",
            [
                ("v1-run", "accepted"),
                ("v1-run", "accepted"),
                ("v1-run", "rejected"),
                ("other", "accepted"),
            ],
        )
        con.commit()
    finally:
        con.close()
    return db


def test_progress_reporter_shows_counts_stage_elapsed_and_eta(tmp_path: Path) -> None:
    db = _progress_db(tmp_path)
    stream = io.StringIO()
    reporter = _ProgressReporter(
        run_id="v1-run",
        database_path=db,
        target_cases=10,
        stream=stream,
        enabled=True,
    )

    reporter.start()
    reporter.before_send("v1-case-1", "program", 1)
    reporter.after_stage("program", "v1-case-1")
    reporter.finish("completed")

    output = stream.getvalue()
    assert "[progress v1-run]" in output
    assert "готово 3/10" in output
    assert "принято 2" in output
    assert "отклонено 1" in output
    assert "этап program (граф)" in output
    assert "кейс v1-case-1" in output
    assert "осталось ~" in output
    assert "Итог: completed" in output
    assert output.endswith("\n")


def test_progress_reporter_can_be_disabled() -> None:
    stream = io.StringIO()
    reporter = _ProgressReporter(
        run_id="v1-run",
        database_path=Path("/nonexistent/runs.sqlite3"),
        target_cases=10,
        stream=stream,
        enabled=False,
    )
    reporter.start()
    reporter.before_send("case-1", "program")
    reporter.after_stage("program", "case-1")
    reporter.finish("completed")
    assert stream.getvalue() == ""
