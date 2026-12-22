from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bench_scale_small_offline_interruption_resume_and_markers(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "bench"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "bench_scale.py"),
            "--cases",
            "120",
            "--workers",
            "2",
            "--offline",
            "--batch-size",
            "30",
            "--shard-cases",
            "25",
            "--out-dir",
            str(out_dir),
        ],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "Traceback" not in result.stdout
    report = json.loads(result.stdout)
    assert report["benchmark_fixture"] is True
    assert report["not_training_corpus"] is True
    assert report["offline"] is True
    assert report["cases_requested"] == 120
    assert report["workers"] == 2
    assert report["phases"]["initial"]["interrupted"] is True
    assert 0 < report["phases"]["initial"]["accepted_after"] < 120
    assert report["phases"]["resume"]["status"] == "completed"
    assert report["phases"]["resume"]["accepted_before"] == report["phases"]["initial"][
        "accepted_after"
    ]
    counters = report["counters"]
    assert counters["cases_accepted"] == 120
    assert counters["cases_rejected"] == 0
    assert counters["case_ids_unique"] == 120
    assert counters["attempts_total"] == 120
    assert counters["attempts_ok"] == 120
    assert counters["reservations_total"] == 120
    assert counters["reservations_reconciled"] == 120
    assert counters["cost_usd"] == "0"
    assert counters["reserved_usd_open"] == "0"
    assert counters["dedup_vectors"] == 120
    assert counters["dedup_fixture"] is True
    assert counters["dedup_restored_on_resume"] > 0
    assert counters["manifest_unique_cases"] == 120
    assert counters["manifest_variants"] == ["direct", "reasoning"]
    assert counters["direct_lines"] == counters["reasoning_lines"] == 120
    assert counters["identical_part_boundaries"] is True
    assert counters["checksums_verified"] is True
    assert counters["duplicate_probe"]["exact"] == "duplicate"
    assert counters["duplicate_probe"]["paraphrase"] == "duplicate"
    assert report["ok"] is True
    assert all(report["checks"].values())

    export_dir = Path(report["export_dir"])
    assert export_dir.name == "export_fixture"
    assert (out_dir / "BENCHMARK_FIXTURE.json").is_file()
    assert (export_dir / "BENCHMARK_FIXTURE.json").is_file()
    manifest = json.loads((export_dir / "manifest.json").read_text("utf-8"))
    assert manifest["layout"] == "sharded"
    assert manifest["shard_cases"] == 25
    assert manifest["versions"]["corpus"] == "benchmark_fixture_not_for_training"
    assert manifest["unique_cases"] == 120
    assert manifest["unique_groups"] == 120
    assert len(manifest["cases"]) == 120
    assert all(
        pos["direct"]["file"].split("/", 1)[1]
        == pos["reasoning"]["file"].split("/", 1)[1]
        for case in manifest["cases"]
        for pos in [case["positions"]]
    )
    assert not (ROOT / "runs" / report["run_id"] / "export").exists()
