from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"
SG2_PILOT = ROOT / "configs/cobot_pilot.yaml"


@pytest.fixture(scope="session")
def pilot_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """One deterministic offline pilot run shared by export/eval/split tests."""
    from qwen_sg.config import Config, load_config
    from qwen_sg.pipeline import generate

    base = load_config(PILOT)
    data = base.model_dump(mode="python")
    db = tmp_path_factory.mktemp("pilot-run") / "runs.sqlite3"
    data["database_path"] = str(db)
    config = Config.model_validate(data)
    summary = generate(config, "pilot")
    assert summary.status == "completed"
    assert summary.accepted == 60, summary
    assert summary.rejected == 0, summary
    return str(db), "pilot"


@pytest.fixture(scope="session")
def sg2_pilot_session(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One cached deterministic sg-2 pilot run shared by phase 3.2 tests."""
    from qwen_sg.pipeline import generate

    if str(ROOT / "tests") not in sys.path:
        sys.path.insert(0, str(ROOT / "tests"))
    from sg2_corpus_support import pilot_config

    tmp = tmp_path_factory.mktemp("sg2-phase3b")
    config = pilot_config(tmp)
    run_id = "sg2-pilot"
    summary = generate(config, run_id)
    assert summary.status == "completed", summary
    assert summary.accepted == 60, summary
    assert summary.rejected == 0, summary
    return {
        "db": str(config.database_path),
        "run_id": run_id,
        "config": config,
        "dir": tmp,
    }


@pytest.fixture(scope="session")
def sg2_pilot_exported(sg2_pilot_session: dict, tmp_path_factory) -> dict:
    from qwen_sg.export import export_run

    out = tmp_path_factory.mktemp("sg2-phase3b-export") / "export"
    manifest = export_run(
        sg2_pilot_session["run_id"],
        out,
        database_path=sg2_pilot_session["db"],
    )
    return {**sg2_pilot_session, "export_dir": out, "manifest": manifest}


def copy_sqlite(source: str | Path, target: str | Path) -> Path:
    """Consistent copy of a SQLite database for isolated failure tests."""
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
