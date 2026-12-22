from __future__ import annotations

import copy
import hashlib
import json
import shutil
import socket
import stat
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qwen_sg.catalog import load_catalog
from qwen_sg.cli import app
from qwen_sg.cobot_snapshot import (
    ENDPOINTS,
    SnapshotImportError,
    SnapshotWriteError,
    import_cobot_snapshot,
    import_cobot_snapshot_from_dir,
    load_api_documents,
    snapshot_yaml_bytes,
    write_snapshot,
)
from qwen_sg.registry import (
    MOVIT_BENCHMARK_IDS,
    load_registry,
    normalize_pair_id,
    verify_snapshot_hash,
)
from qwen_sg.sg2_limits import measure_sg2_run_limits
from qwen_sg.sg2_release import full_release_check

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / "tests/fixtures/cobot_api_sample"
CATALOG_PATH = ROOT / "src/qwen_sg/catalogs/cobot_v2.yaml"
PILOT_CONFIG = ROOT / "configs/cobot_pilot.yaml"
runner = CliRunner()


def _load_json_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


def _full_fixture_docs(*, with_extra: bool = False) -> dict:
    """Synthetic complete /api/v1 documents for offline acceptance tests only."""
    base_pairs = {
        ("pilz_industrial_motion_planner", "PTP"): ["joints", "pose", "named", "relative"],
        ("pilz_industrial_motion_planner", "LIN"): ["pose", "relative", "named"],
        ("pilz_industrial_motion_planner", "CIRC"): ["pose", "circular"],
        ("pilz_industrial_motion_planner", "SEQUENCE"): ["sequence"],
        ("ompl", "RRTConnect"): ["joints", "pose", "named", "relative", "cartesian"],
    }
    existing = {
        (normalize_pair_id(f"{pipeline}/{planner}")[1], planner)
        for pipeline, planner in base_pairs
    }
    for pair_id in MOVIT_BENCHMARK_IDS:
        _canonical, pipeline, planner = normalize_pair_id(pair_id)
        if (pipeline, planner) in existing:
            continue
        existing.add((pipeline, planner))
        base_pairs[(pipeline, planner)] = ["pose"]
    if with_extra:
        base_pairs[("ompl", "ExtraPlanner")] = ["pose"]
    pipelines: dict[str, list[dict]] = {}
    for (pipeline, planner), goals in base_pairs.items():
        item = {
            "name": planner,
            "supported_goals": goals,
            "capabilities": ["plan"]
            + (["cartesian_path"] if "cartesian" in goals else [])
            + (["sequence"] if "sequence" in goals else []),
            "parameters": ["velocity_scale", "acceleration_scale", "planning_time"],
        }
        pipelines.setdefault(pipeline, []).append(item)
    pipeline_doc = {
        "pipelines": [
            {"id": pipeline, "planners": sorted(items, key=lambda x: x["name"])}
            for pipeline, items in sorted(pipelines.items())
        ],
        "parameters": _load_json_fixture("planners_pipelines.json")["parameters"],
    }
    planners_doc = {
        "planners": [
            f"{pipeline}/{item['name']}"
            for pipeline, items in sorted(pipelines.items())
            for item in sorted(items, key=lambda x: x["name"])
        ]
    }
    docs = {
        "planners": planners_doc,
        "planners/pipelines": pipeline_doc,
        "positions": _load_json_fixture("positions.json"),
        "tools": _load_json_fixture("tools.json"),
        "robot/limits": _load_json_fixture("robot_limits.json"),
        "robot/frames": _load_json_fixture("robot_frames.json"),
    }
    assert set(docs) == set(ENDPOINTS)
    expected_count = len(MOVIT_BENCHMARK_IDS) + (1 if with_extra else 0)
    assert len(base_pairs) == expected_count
    return docs


def _write_pilot_config(tmp_path: Path, snapshot_path: Path, snapshot, *, name: str) -> Path:
    raw = yaml.safe_load(PILOT_CONFIG.read_text(encoding="utf-8"))
    raw.update(
        {
            "registry_snapshot": str(snapshot_path),
            "registry_hash": snapshot.hash,
            "profile_version": snapshot.profile_version,
            "coverage": snapshot.coverage,
            "database_path": str(tmp_path / "runs.sqlite3"),
        }
    )
    target = tmp_path / name
    target.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return target


def test_sg2_token_limits_estimates_no_truncation_and_cli(
    sg2_pilot_exported: dict,
) -> None:
    db = sg2_pilot_exported["db"]
    run_id = sg2_pilot_exported["run_id"]
    export_dir: Path = sg2_pilot_exported["export_dir"]
    report = measure_sg2_run_limits(run_id, database_path=db)
    assert report.ok is True, report.warnings
    assert report.real_qwen_tokenizer_available is False
    assert report.status == "per_call_ok_sequence_unverified"
    assert report.limits == {
        "max_input_per_call": 32768,
        "max_output_per_call": 4096,
        "rationale_max_tokens": 256,
        "max_seq_length": 8192,
    }
    assert all(report.checks.values()), report.checks
    obs = report.observed
    assert obs["cases"] == 60
    assert obs["max_public_input_estimate_tokens"] <= 32768
    assert obs["max_answer_estimate_tokens"] <= 4096
    assert obs["max_reasoning_output_estimate_tokens"] <= 4096
    assert obs["max_rationale_word_tokens"] <= 256
    # Honest limitation: conservative full-sequence estimate exceeds 8192,
    # while the fixture word estimate fits; no real Qwen tokenizer is present.
    assert obs["max_reasoning_total_estimate_tokens"] > 8192
    assert report.sequence_checks == {
        "conservative_estimate_within_max_seq_length": False,
        "fixture_word_estimate_within_max_seq_length": True,
        "real_qwen_tokenizer_verified": False,
    }
    assert any("real_qwen_tokenizer_not_available" in w for w in report.warnings)
    assert any("max_seq_length_conservative_estimate_exceeded" in w for w in report.warnings)

    # Exported rows keep the full catalog and complete reasoning answers.
    catalog = load_catalog(CATALOG_PATH)
    catalog_json = catalog.public_payload_json()
    reasoning_lines = (export_dir / "reasoning" / "train.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(reasoning_lines) == 36
    for raw_line in reasoning_lines:
        row = json.loads(raw_line)
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert messages[0]["content"].startswith('{"catalog":')
        assert catalog_json in messages[0]["content"]
        assert "think>" not in messages[0]["content"]
        assert messages[2]["content"].startswith("<" + "think>")

    result = runner.invoke(
        app, ["token-limits", "--run-id", run_id, "--database", str(db)]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["status"] == "per_call_ok_sequence_unverified"
    assert payload["real_qwen_tokenizer_available"] is False
    assert payload["observed"]["max_rationale_word_tokens"] <= 256
    assert "No real Qwen tokenizer" in payload["interpretation"]


def test_sg2_api_docs_import_partial_snapshot_no_secrets_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_network(*args, **kwargs):
        raise AssertionError("import must not open a network socket")

    with monkeypatch.context() as mp:
        mp.setattr(socket, "socket", _no_network)
        result = import_cobot_snapshot_from_dir(
            FIXTURE_DIR,
            profile_version="cobot-api-fixture-partial-1",
            code_version="fixture-code-0",
        )
    snap = result.snapshot
    assert snap.schema_version == "cobot-registry-1"
    assert snap.profile_version == "cobot-api-fixture-partial-1"
    assert snap.code_version == "fixture-code-0"
    assert snap.source.startswith("local-api-docs:")
    assert snap.hash.startswith("sha256:")
    assert verify_snapshot_hash(snap)
    assert snap.coverage == "partial"
    assert len(snap.gaps) == 26
    assert sorted(snap.pairs) == [
        "ompl/RRTConnect",
        "pilz/CIRC",
        "pilz/LIN",
        "pilz/PTP",
        "pilz/SEQUENCE",
    ]
    for name in ("PTP", "LIN", "CIRC", "SEQUENCE"):
        pair = snap.pairs[f"pilz/{name}"]
        assert pair.original_pipeline_id == "pilz_industrial_motion_planner"
        assert pair.original_pair_id == f"pilz_industrial_motion_planner/{name}"
    assert snap.pairs["ompl/RRTConnect"].original_pipeline_id == "ompl"
    assert snap.supported_goals == [
        "joints",
        "named",
        "pose",
        "relative",
        "cartesian",
        "circular",
        "sequence",
    ]
    assert snap.tools == ["dispenser", "gripper", "marker", "scanner"]
    assert sorted(snap.frames) == ["base_link", "camera", "tcp", "world"]
    assert sorted(snap.named_targets) == ["pre_work", "work"]
    assert snap.named_targets["work"].kind == "named_position"
    assert snap.named_targets["work"].goal_type == "named"
    assert snap.constraints.joint_groups["iiwa"].joint_names[0] == "joint1"
    assert len(snap.constraints.joint_groups["iiwa"].lower) == 7
    assert snap.constraints.servo_ttl_max == 2.0
    assert sorted(snap.profiles) == ["compare", "normal", "slow"]
    assert set(snap.parameters) >= {
        "velocity_scale",
        "acceleration_scale",
        "planning_time",
    }
    # Source document digests are recorded and raw secrets/coordinates are not.
    assert set(snap.source_documents) == set(ENDPOINTS)
    for endpoint, filename in (
        ("planners", "planners.json"),
        ("planners/pipelines", "planners_pipelines.json"),
        ("positions", "positions.json"),
        ("tools", "tools.json"),
        ("robot/limits", "robot_limits.json"),
        ("robot/frames", "robot_frames.json"),
    ):
        digest = hashlib.sha256((FIXTURE_DIR / filename).read_bytes()).hexdigest()
        assert snap.source_documents[endpoint] == f"sha256:{digest}"
    assert result.sensitive_fields_ignored == 2
    assert any("sensitive_fields_ignored:2" in item for item in result.warnings)
    serialized = snapshot_yaml_bytes(snap).decode("utf-8")
    assert "fixture-secret-must-not-appear" not in serialized
    assert "fixture-token-must-not-appear" not in serialized
    assert "0.1, 0.2, 0.3" not in serialized
    assert "joints: [0.1" not in serialized

    # Deterministic output and immutable write semantics.
    second = import_cobot_snapshot_from_dir(
        FIXTURE_DIR,
        profile_version="cobot-api-fixture-partial-1",
        code_version="fixture-code-0",
    )
    assert second.snapshot.hash == snap.hash
    out = tmp_path / "snapshot.yaml"
    assert write_snapshot(snap, out) is True
    assert out.read_bytes() == snapshot_yaml_bytes(snap)
    assert stat.S_IMODE(out.stat().st_mode) & 0o222 == 0
    assert write_snapshot(snap, out) is False
    changed = second.snapshot.model_copy(update={"profile_version": "other"})
    changed = changed.with_computed_hash()
    assert changed.hash != snap.hash
    with pytest.raises(SnapshotWriteError) as caught:
        write_snapshot(changed, out)
    assert caught.value.code == "snapshot_exists"
    assert write_snapshot(changed, out, overwrite=True) is True
    loaded = load_registry(out)
    assert loaded.hash == changed.hash
    assert verify_snapshot_hash(loaded)

    # Missing document and secret-like source are rejected before writing.
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    for name in (
        "planners.json",
        "planners_pipelines.json",
        "positions.json",
        "robot_limits.json",
        "robot_frames.json",
    ):
        shutil.copy(FIXTURE_DIR / name, incomplete / name)
    with pytest.raises(SnapshotImportError) as missing:
        import_cobot_snapshot_from_dir(
            incomplete, profile_version="v1", code_version="c1"
        )
    assert missing.value.code == "missing_api_document"
    with pytest.raises(SnapshotImportError) as secret:
        import_cobot_snapshot_from_dir(
            FIXTURE_DIR,
            profile_version="v1",
            code_version="c1",
            source="https://user:token@cobot.local/api/v1?token=abc",
        )
    assert secret.value.code == "source_contains_secret_like_data"

    # Explicit document mapping also works and rejects malformed goal names.
    docs = load_api_documents(FIXTURE_DIR)
    direct = import_cobot_snapshot(
        docs,
        profile_version="cobot-api-fixture-partial-1",
        code_version="fixture-code-0",
        source=snap.source,
    )
    assert direct.snapshot.hash == snap.hash
    bad = copy.deepcopy(docs.documents)
    bad["planners/pipelines"]["pipelines"][0]["planners"][0]["supported_goals"] = [
        "teleport"
    ]
    with pytest.raises(SnapshotImportError) as invalid_goal:
        import_cobot_snapshot(
            bad,
            profile_version="v1",
            code_version="c1",
            source="local:test",
        )
    assert invalid_goal.value.code == "invalid_goal_type"

    # CLI import-snapshot emits a deterministic summary and no network calls.
    cli_out = tmp_path / "cli-snapshot.yaml"
    args = [
        "import-snapshot",
        "--docs-dir",
        str(FIXTURE_DIR),
        "--out",
        str(cli_out),
        "--profile-version",
        "cobot-api-fixture-partial-1",
        "--code-version",
        "fixture-code-0",
        "--source",
        "local-capture:fixture",
    ]
    invoked = runner.invoke(app, args)
    assert invoked.exit_code == 0, invoked.output
    payload = json.loads(invoked.output)
    expected_cli = import_cobot_snapshot(
        docs,
        profile_version="cobot-api-fixture-partial-1",
        code_version="fixture-code-0",
        source="local-capture:fixture",
    ).snapshot.hash
    assert payload["written"] is True
    assert payload["coverage"] == "partial"
    assert payload["gaps_count"] == 26
    assert payload["network_requests"] == 0
    assert payload["snapshot_hash"] == expected_cli
    assert payload["sensitive_fields_ignored"] == 2
    again = runner.invoke(app, args)
    assert again.exit_code == 0, again.output
    assert json.loads(again.output)["written"] is False


def test_sg2_full_release_acceptance_offline_snapshots_and_cli(
    tmp_path: Path, sg2_pilot_session: dict
) -> None:
    catalog = load_catalog(CATALOG_PATH)
    partial_result = import_cobot_snapshot_from_dir(
        FIXTURE_DIR,
        profile_version="cobot-api-fixture-partial-1",
        code_version="fixture-code-0",
    )
    partial = partial_result.snapshot
    partial_cov = {
        "selected_pairs_by_split": {
            "train": {pair_id: 1 for pair_id in partial.pairs},
            "test": {pair_id: 1 for pair_id in partial.pairs},
        },
        "selected_goal_types_by_pair": {
            pair_id: list(pair.supported_goals)
            for pair_id, pair in partial.pairs.items()
        },
    }
    # Partial snapshot is always refused for full release.
    refused = full_release_check(
        partial,
        catalog,
        coverage=type("Cov", (), partial_cov)(),
        require_coverage=True,
    )
    assert refused.allowed is False
    assert "partial_snapshot" in refused.reasons
    assert "registry_incomplete" in refused.reasons
    assert "full_release_forbidden:partial_or_incomplete_snapshot" in refused.reasons
    assert refused.deficits["registry.gaps"] == 26
    assert refused.deficits["registry.missing_benchmark"] == 26
    assert refused.registry_complete is False
    assert len(refused.registry_missing) == 26
    assert len(refused.registry_discrepancies) == 26
    assert refused.snapshot_profile_version == partial.profile_version
    assert refused.snapshot_hash == partial.hash
    assert refused.coverage_evaluated is True

    # Synthetic complete snapshot (all 31 benchmark ids) passes acceptance.
    full_result = import_cobot_snapshot(
        _full_fixture_docs(),
        profile_version="cobot-api-fixture-full-1",
        code_version="fixture-code-1",
        source="local-capture:synthetic-full-fixture",
    )
    full = full_result.snapshot
    assert full.coverage == "full"
    assert full.gaps == []
    assert len(full.pairs) == len(MOVIT_BENCHMARK_IDS)
    assert verify_snapshot_hash(full)
    full_cov = {
        "selected_pairs_by_split": {
            "train": {pair_id: 1 for pair_id in full.pairs},
            "test": {pair_id: 1 for pair_id in full.pairs},
        },
        "selected_goal_types_by_pair": {
            pair_id: list(pair.supported_goals)
            for pair_id, pair in full.pairs.items()
        },
    }
    allowed = full_release_check(
        full,
        catalog,
        coverage=type("Cov", (), full_cov)(),
        require_coverage=True,
    )
    assert allowed.allowed is True, allowed.model_dump()
    assert allowed.reasons == []
    assert allowed.deficits == {}
    assert allowed.registry_complete is True
    assert allowed.registry_discrepancies == []
    assert allowed.registry_matching_count == len(MOVIT_BENCHMARK_IDS)
    assert allowed.registry_benchmark_count == len(MOVIT_BENCHMARK_IDS)
    assert allowed.forbidden_total == allowed.forbidden_passed > 0
    assert allowed.goal_negative_total == 7
    assert allowed.goal_negative_passed == 7
    assert allowed.missing_pair_goals == {}
    assert allowed.missing_algorithms_train == []
    assert allowed.missing_algorithms_test == []

    # Missing train/test selection is reported quantitatively.
    broken_cov = {
        "selected_pairs_by_split": {
            "train": {
                pair_id: 1 for pair_id in full.pairs if pair_id != "ompl/RRT"
            },
            "test": {
                pair_id: 1 for pair_id in full.pairs if pair_id != "stomp/STOMP"
            },
        },
        "selected_goal_types_by_pair": {
            pair_id: list(pair.supported_goals)[:1]
            for pair_id, pair in full.pairs.items()
        },
    }
    broken = full_release_check(
        full,
        catalog,
        coverage=type("Cov", (), broken_cov)(),
        require_coverage=True,
    )
    assert broken.allowed is False
    assert "pair_goal_uncovered" in broken.reasons
    assert "algorithm_missing_in_train" in broken.reasons
    assert "algorithm_missing_in_test" in broken.reasons
    assert broken.missing_algorithms_train == ["ompl/RRT"]
    assert broken.missing_algorithms_test == ["stomp/STOMP"]
    assert broken.deficits["pair_goal.missing"] > 0

    # Unexpected extra planner is reported as a discrepancy; coverage must
    # include it before release is allowed.
    extra_result = import_cobot_snapshot(
        _full_fixture_docs(with_extra=True),
        profile_version="cobot-api-fixture-full-extra-1",
        code_version="fixture-code-1",
        source="local-capture:synthetic-full-extra-fixture",
    )
    extra = extra_result.snapshot
    assert extra.coverage == "full"
    assert extra.pairs["ompl/ExtraPlanner"].original_pair_id == "ompl/ExtraPlanner"
    extra_refused = full_release_check(
        extra,
        catalog,
        coverage=type("Cov", (), full_cov)(),
        require_coverage=True,
    )
    assert extra_refused.allowed is False
    assert extra_refused.registry_unexpected == ["ompl/ExtraPlanner"]
    assert "unexpected:ompl/ExtraPlanner" in extra_refused.registry_discrepancies
    assert extra_refused.missing_pair_goals == {"ompl/ExtraPlanner": ["pose"]}
    extra_cov = {
        "selected_pairs_by_split": {
            "train": {pair_id: 1 for pair_id in extra.pairs},
            "test": {pair_id: 1 for pair_id in extra.pairs},
        },
        "selected_goal_types_by_pair": {
            pair_id: list(pair.supported_goals)
            for pair_id, pair in extra.pairs.items()
        },
    }
    extra_allowed = full_release_check(
        extra,
        catalog,
        coverage=type("Cov", (), extra_cov)(),
        require_coverage=True,
    )
    assert extra_allowed.allowed is True
    assert extra_allowed.registry_discrepancies == [
        "unexpected:ompl/ExtraPlanner"
    ]

    # CLI acceptance: full synthetic snapshot + explicit synthetic coverage
    # passes; the partial snapshot with the same coverage fails with exit 1.
    full_snap_path = tmp_path / "full_snapshot.yaml"
    write_snapshot(full, full_snap_path)
    full_config = _write_pilot_config(
        tmp_path, full_snap_path, full, name="full_config.yaml"
    )
    cov_path = tmp_path / "full_coverage.json"
    cov_path.write_text(json.dumps(full_cov), encoding="utf-8")
    ok = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(full_config),
            "--snapshot",
            str(full_snap_path),
            "--coverage-json",
            str(cov_path),
        ],
    )
    assert ok.exit_code == 0, ok.output
    payload = json.loads(ok.output)
    assert payload["allowed"] is True
    assert payload["registry_complete"] is True
    assert payload["network_requests"] == 0
    assert payload["physical_feasibility"] == "not_evaluated"

    partial_snap_path = tmp_path / "partial_snapshot.yaml"
    write_snapshot(partial, partial_snap_path)
    partial_config = _write_pilot_config(
        tmp_path, partial_snap_path, partial, name="partial_config.yaml"
    )
    partial_cov_path = tmp_path / "partial_coverage.json"
    partial_cov_path.write_text(json.dumps(partial_cov), encoding="utf-8")
    bad = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(partial_config),
            "--snapshot",
            str(partial_snap_path),
            "--coverage-json",
            str(partial_cov_path),
        ],
    )
    assert bad.exit_code == 1
    bad_payload = json.loads(bad.output)
    assert bad_payload["allowed"] is False
    assert "partial_snapshot" in bad_payload["reasons"]
    assert bad_payload["registry_gaps_count"] == 26

    # CLI with --run-id computes actual coverage from stored sg-2 traces.
    pilot_db = sg2_pilot_session["db"]
    pilot_run = sg2_pilot_session["run_id"]
    run_checked = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(partial_config),
            "--snapshot",
            str(partial_snap_path),
            "--run-id",
            pilot_run,
            "--database",
            str(pilot_db),
        ],
    )
    assert run_checked.exit_code == 1
    run_payload = json.loads(run_checked.output)
    assert run_payload["allowed"] is False
    assert run_payload["coverage_source"] == f"run:{pilot_run}"
    assert "partial_snapshot" in run_payload["reasons"]
    assert run_payload["snapshot_hash"] == partial.hash
