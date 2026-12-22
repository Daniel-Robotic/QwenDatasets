from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from sg2_corpus_support import registry
from sg2_phase3b_support import (
    force_run_profile,
    load_cases,
    synthetic_snapshot,
)

from qwen_sg.config import Config, load_config
from qwen_sg.export import ExportError, export_run, export_sg2_run
from qwen_sg.sg2_corpus import load_sg2_snapshot, sg2_pilot_quotas
from qwen_sg.store import Store
from qwen_sg.variants import extract_program, extract_rationale


def _sqlite_copy(source: str | Path, target: str | Path) -> Path:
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


def _update_case(db: Path, run_id: str, case_id: str, **fields) -> None:
    conn = sqlite3.connect(str(db))
    try:
        assignments = ", ".join(f"{name}=?" for name in fields)
        conn.execute(
            f"UPDATE cases SET {assignments} WHERE run_id=? AND case_id=?",
            (*fields.values(), run_id, case_id),
        )
        conn.commit()
    finally:
        conn.close()


def _update_run(db: Path, run_id: str, **fields) -> None:
    conn = sqlite3.connect(str(db))
    try:
        assignments = ", ".join(f"{name}=?" for name in fields)
        conn.execute(
            f"UPDATE runs SET {assignments} WHERE run_id=?",
            (*fields.values(), run_id),
        )
        conn.commit()
    finally:
        conn.close()


def test_sg2_pair_export_manifest_hashes_and_closed_test_inputs(
    sg2_pilot_exported: dict,
) -> None:
    export_dir: Path = sg2_pilot_exported["export_dir"]
    manifest = sg2_pilot_exported["manifest"]
    db = sg2_pilot_exported["db"]
    run_id = sg2_pilot_exported["run_id"]
    snap = registry()
    assert manifest.version == "manifest-2"
    assert manifest.contract_version == "sg-2"
    assert manifest.versions["manifest"] == "manifest-2"
    assert manifest.versions["dataset"] == "sg-2"
    assert manifest.versions["contract"] == "sg-2"
    assert manifest.physical_feasibility == "not_evaluated"
    assert manifest.profile_version == snap.profile_version
    assert manifest.profile_hash == snap.hash == manifest.snapshot_hash
    assert manifest.coverage == "partial"
    assert manifest.gaps == sorted(snap.gaps)
    assert manifest.gaps_count == 26
    assert manifest.binding_status == "binding_unverified"
    assert manifest.full_release_allowed is False
    assert "partial_snapshot" in manifest.full_release_reasons
    assert manifest.full_release_deficits["registry.gaps"] == 26
    assert manifest.splits == {"train": 36, "validation": 12, "test": 12}
    assert manifest.unique_cases == 60
    summary = manifest.coverage_summary
    assert summary["coverage"] == "partial"
    assert summary["full_release_allowed"] is False
    assert summary["variants"]["proposed"] > 0
    assert summary["variants"]["selected"] > 0
    assert "pilz/PTP" in summary["selected_pairs"]
    assert summary["mandatory_traces"]["nominal"]["passed"] == 40
    assert summary["mandatory_traces"]["receiver_not_ready"]["inapplicable"] == 20
    assert summary["mandatory_traces"]["servo_ttl_expiry"]["passed"] == 1
    assert manifest.layout == "flat"
    expected_files = {
        "direct/train.jsonl",
        "direct/validation.jsonl",
        "direct/test.jsonl",
        "reasoning/train.jsonl",
        "reasoning/validation.jsonl",
        "reasoning/test.jsonl",
        "test_inputs.jsonl",
        "test_answers.jsonl",
        "records.jsonl",
        "report.json",
    }
    assert (export_dir / "manifest.json").is_file()
    assert expected_files <= set(manifest.files)
    for relative, info in manifest.files.items():
        path = export_dir / relative
        assert path.is_file(), relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info.sha256
        assert path.stat().st_size == info.bytes
    # Every case has paired positions with matching file boundaries/lines.
    assert len(manifest.cases) == 60
    context_cache: dict[str, dict[str, str]] = {}
    for case in manifest.cases:
        assert case.contract_version == "sg-2"
        assert case.profile_version == snap.profile_version
        assert case.profile_hash == snap.hash
        assert case.binding_status == "binding_unverified"
        assert set(case.positions) == {"direct", "reasoning"}
        dpos = case.positions["direct"]
        rpos = case.positions["reasoning"]
        assert dpos.file == f"direct/{case.split}.jsonl"
        assert rpos.file == f"reasoning/{case.split}.jsonl"
        assert dpos.line == rpos.line
        assert len(case.answer_sha256) == 64
        assert len(case.rationale_sha256) == 64
        if case.status == "ready":
            assert case.trace_ids and "nominal" in case.trace_ids
            assert case.required_trace_ids
            assert "nominal" in case.required_trace_ids
            assert "traces_passed" in case.checks
            assert case.mandatory_traces_passed is True
            assert case.checks["traces_passed"] is True
        else:
            assert case.trace_ids == []
            assert case.required_trace_ids == []
        context_cache[case.case_id] = {}
    # Pair files: direct canonical JSON, reasoning exact single think prefix,
    # same system/user bytes, same canonical answer, no hidden fixtures.
    for split in ("train", "validation", "test"):
        d_lines = (export_dir / "direct" / f"{split}.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        r_lines = (export_dir / "reasoning" / f"{split}.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        split_cases = sorted(
            (case for case in manifest.cases if case.split == split),
            key=lambda case: case.case_id,
        )
        assert len(d_lines) == len(r_lines) == len(split_cases)
        assert [c.case_id for c in split_cases] == sorted(
            c.case_id for c in split_cases
        )
        for d_line, r_line, meta in zip(
            d_lines, r_lines, split_cases, strict=True
        ):
            d_obj = json.loads(d_line)
            r_obj = json.loads(r_line)
            assert set(d_obj) == {"messages"} and set(r_obj) == {"messages"}
            dm, rm = d_obj["messages"], r_obj["messages"]
            assert [m["role"] for m in dm] == ["system", "user", "assistant"]
            assert dm[:2] == rm[:2]
            d_answer = extract_program(dm[2]["content"], "direct")
            r_answer = extract_program(rm[2]["content"], "reasoning")
            assert (
                json.dumps(d_answer.model_dump(mode="json"), sort_keys=True)
                == json.dumps(r_answer.model_dump(mode="json"), sort_keys=True)
            )
            assert dm[2]["content"] == json.dumps(
                d_answer.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            rationale = extract_rationale(rm[2]["content"])
            assert rationale
            assert hashlib.sha256(rationale.encode()).hexdigest() == meta.rationale_sha256
            # Answers/rationales must not leak hidden facts/events/geometry.
            lowered = (dm[2]["content"] + " " + rationale).casefold()
            for forbidden in (
                "world_facts",
                "trace_id",
                "future_failure",
                "будущ",
                "событ",
                "геометр",
                "координат",
                "сустав",
            ):
                assert forbidden not in lowered, (meta.case_id, forbidden)

    # test_inputs contains only closed case_id + public system/user messages.
    test_inputs = [
        json.loads(line)
        for line in (export_dir / "test_inputs.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    test_ids = sorted(c.case_id for c in manifest.cases if c.split == "test")
    assert [row["case_id"] for row in test_inputs] == test_ids
    cases_by_id = {case.case_id: case for case in load_cases(db, run_id)}
    for row in test_inputs:
        assert set(row) == {"case_id", "messages"}
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert all(set(m) == {"role", "content"} for m in messages)
        system, user = messages[0]["content"], messages[1]["content"]
        source = cases_by_id[row["case_id"]]
        assert "assistant" not in system.lower()
        assert '"events"' not in system
        assert '"expected"' not in system
        assert '"trace_id"' not in system
        assert '"answer_json"' not in system
        assert source.answer_json not in system
        assert source.answer_json not in user
        assert source.rationale not in system
        for trace in source.traces:
            assert str(trace["trace_id"]) not in system
        assert user == source.public.task

    test_answers = [
        json.loads(line)
        for line in (export_dir / "test_answers.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [row["case_id"] for row in test_answers] == test_ids
    for row in test_answers:
        assert set(row) == {"case_id", "content", "rationale"}
        parsed_answer = json.loads(row["content"])
        assert parsed_answer["version"] == "sg-2"
        assert row["content"] == json.dumps(
            parsed_answer,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    records = [
        json.loads(line)
        for line in (export_dir / "records.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(records) == 60
    for record in records:
        assert record["contract_version"] == "sg-2"
        assert record["profile_version"] == snap.profile_version
        assert record["profile_hash"] == snap.hash
        assert record["binding_status"] == "binding_unverified"
        if record["status"] == "ready":
            assert record["required_trace_ids"]
            assert "nominal" in record["required_trace_ids"]
        else:
            assert record["required_trace_ids"] == []
        if record["test_only"] or record.get("test_only_base"):
            assert record["split"] == "test"
    assert all(c.split == "test" for c in manifest.cases if c.test_only)


def test_sg2_export_reproducible_and_atomic_without_partial_publication(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    export_dir: Path = sg2_pilot_exported["export_dir"]
    db = sg2_pilot_exported["db"]
    run_id = sg2_pilot_exported["run_id"]
    # Repeat export: identical manifest model and byte-for-byte files.
    out2 = tmp_path / "export-again"
    manifest2 = export_run(run_id, out2, database_path=db)
    assert manifest2 == sg2_pilot_exported["manifest"]
    for relative in manifest2.files:
        assert (out2 / relative).read_bytes() == (export_dir / relative).read_bytes()
    assert (out2 / "manifest.json").read_bytes() == (
        export_dir / "manifest.json"
    ).read_bytes()

    cases = load_cases(db, run_id)
    target = next(case for case in cases if case.decision == "accepted")
    # Existing publication is preserved on a broken/mixed copy; no partial
    # files or staging directories remain.
    for label, fields in (
        ("mixed_version", {"contract_version": "sg-1"}),
        ("bad_profile", {"profile_hash": "sha256:" + "0" * 64}),
        ("missing_rationale", {"rationale": None}),
        ("leaked_rationale", {"rationale": "Будущее событие отказа и координаты трассы."}),
    ):
        bad_db = _sqlite_copy(db, tmp_path / f"{label}.sqlite3")
        _update_case(bad_db, run_id, target.case_id, **fields)
        existing = tmp_path / f"existing-{label}"
        shutil.copytree(export_dir, existing)
        before = (existing / "manifest.json").read_bytes()
        with pytest.raises(ExportError):
            export_sg2_run(run_id, existing, database_path=bad_db)
        assert (existing / "manifest.json").read_bytes() == before
        fresh = tmp_path / f"fresh-{label}"
        with pytest.raises(ExportError):
            export_sg2_run(run_id, fresh, database_path=bad_db)
        assert not fresh.exists()
        leftovers = [
            p
            for p in tmp_path.iterdir()
            if p.name.startswith(f".{existing.name}.tmp-")
            or p.name.startswith(f".{fresh.name}.tmp-")
        ]
        assert leftovers == [], leftovers


def test_sg2_export_sharding_keeps_identical_pair_boundaries(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    db_src = sg2_pilot_exported["db"]
    run_id = sg2_pilot_exported["run_id"]
    db = _sqlite_copy(db_src, tmp_path / "shard.sqlite3")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        assert row is not None
        config = Config.model_validate_json(row["config_json"])
    finally:
        store.close()
    snapshot, _ = load_sg2_snapshot(config)
    quotas = sg2_pilot_quotas(config.target_cases, config=config)
    changed = config.model_copy(
        update={
            "export": config.export.model_copy(update={"shard_cases": 5})
        }
    )
    fingerprint = changed.fingerprint(
        catalog_hash=row["catalog_hash"],
        template_hash=row["template_hash"],
        profile_hash=snapshot.hash,
        profile_version=snapshot.profile_version,
        coverage=snapshot.coverage,
        quotas=quotas.model_dump(mode="json"),
    )
    _update_run(
        db,
        run_id,
        config_json=changed.config_json(),
        fingerprint=fingerprint,
    )
    out = tmp_path / "sharded-export"
    manifest = export_sg2_run(run_id, out, database_path=db)
    assert manifest.layout == "sharded"
    assert manifest.shard_cases == 5
    direct_parts = sorted(
        key for key in manifest.files if key.startswith("direct/")
    )
    reasoning_parts = sorted(
        key for key in manifest.files if key.startswith("reasoning/")
    )
    assert direct_parts
    assert len(direct_parts) == len(reasoning_parts)
    for key in direct_parts:
        suffix = key.split("/", 1)[1]
        assert f"reasoning/{suffix}" in manifest.files
        assert manifest.files[key].lines == manifest.files[f"reasoning/{suffix}"].lines
        assert manifest.files[key].lines <= 5
    # Same part names, line counts and pair positions across both variants.
    for case in manifest.cases:
        dpos = case.positions["direct"]
        rpos = case.positions["reasoning"]
        assert dpos.file.split("/", 1)[1] == rpos.file.split("/", 1)[1]
        assert dpos.line == rpos.line
    # test_inputs/test_answers remain sorted by case_id even across shards.
    test_ids = [
        json.loads(line)["case_id"]
        for line in (out / "test_inputs.jsonl").read_text().splitlines()
    ]
    assert test_ids == sorted(test_ids)
    assert len(test_ids) == 12


def test_sg2_export_full_release_refused_for_incomplete_snapshot_no_publish(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    db_src = sg2_pilot_exported["db"]
    run_id = sg2_pilot_exported["run_id"]
    db = _sqlite_copy(db_src, tmp_path / "full.sqlite3")
    snapshot_path, snapshot = synthetic_snapshot(tmp_path)
    force_run_profile(
        db,
        run_id,
        profile_version=snapshot.profile_version,
        profile_hash=snapshot.hash,
    )
    store = Store(db)
    try:
        row = store.get_run(run_id)
        assert row is not None
    finally:
        store.close()
    config = Config.model_validate_json(row["config_json"])
    new_config = config.model_copy(
        update={
            "registry_snapshot": str(snapshot_path),
            "registry_hash": snapshot.hash,
            "profile_version": snapshot.profile_version,
            "coverage": "full",
        }
    )
    _update_run(db, run_id, config_json=new_config.config_json())
    out = tmp_path / "full-export"
    with pytest.raises(ExportError) as caught:
        export_sg2_run(run_id, out, database_path=db)
    assert not out.exists()
    error = caught.value
    assert error.errors
    assert any(
        "full_release_forbidden" in item or "pair_goal_uncovered" in item
        for item in error.errors
    ), error.errors
    assert any(key.startswith("full_release.") for key in error.deficits), error.deficits
    assert any(
        "pair_goal.missing" in key for key in error.deficits
    ), error.deficits


def test_sg2_export_profile_version_mismatch_and_sg1_export_unchanged(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    db_src = sg2_pilot_exported["db"]
    run_id = sg2_pilot_exported["run_id"]
    db = _sqlite_copy(db_src, tmp_path / "profile.sqlite3")
    # Change profile version in the run row only (config still expects old).
    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "UPDATE runs SET profile_version=? WHERE run_id=?",
            ("other-profile", run_id),
        )
        conn.commit()
    finally:
        conn.close()
    out = tmp_path / "profile-out"
    with pytest.raises(ExportError, match="profile_mismatch"):
        export_sg2_run(run_id, out, database_path=db)
    assert not out.exists()
    # Old sg-1 config/export contract remains unchanged.
    sg1_pilot = Path(__file__).resolve().parents[1] / "configs/pilot.yaml"
    assert load_config(sg1_pilot).contract_version == "sg-1"
