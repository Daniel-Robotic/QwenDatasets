from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from qwen_sg.assembly import load_default_assembly_catalog
from qwen_sg.config import load_config
from qwen_sg.export import ExportError, export_run
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import Case, parse_answer
from qwen_sg.scenarios import build_scenarios
from qwen_sg.store import Store

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"


def _scenario_cases() -> list[Case]:
    return [Case.from_scenario(s) for s in build_scenarios(load_config(PILOT))]


def _changed_answer(case: Case) -> str:
    data = json.loads(case.answer_json or "{}")
    if data.get("status") == "ready":
        data["on_idle"]["wait_ticks"] = int(data["on_idle"]["wait_ticks"]) + 1
    elif data.get("status") == "blocked":
        data["reason"] = data["reason"] + " (alt)"
    else:
        data["question"] = data["question"] + " (alt)"
    return canonical_json(data)


def test_assign_groups_pilot_quotas_groups_patterns_and_metrics() -> None:
    from qwen_sg.split import assign_groups, metrics_for_case, validate_corpus

    cases = _scenario_cases()
    assert len(cases) == 60
    catalog = load_default_assembly_catalog()
    assignment = assign_groups(cases, seed=42)
    assert len(assignment) == 60

    by_split: dict[str, list[Case]] = {"train": [], "validation": [], "test": []}
    for case in cases:
        # Both group-id and case-id lookups resolve to the same split.
        assert assignment[case.group_id] == assignment[case.case_id]
        by_split[assignment[case.case_id]].append(case)
    assert {name: len(items) for name, items in by_split.items()} == {
        "train": 36,
        "validation": 12,
        "test": 12,
    }

    expected_status = {
        "train": {"ready": 24, "blocked": 6, "clarification_required": 6},
        "validation": {"ready": 8, "blocked": 2, "clarification_required": 2},
        "test": {"ready": 8, "blocked": 2, "clarification_required": 2},
    }
    for split, items in by_split.items():
        counts: dict[str, int] = {}
        for case in items:
            counts[case.status] = counts.get(case.status, 0) + 1
        assert counts == expected_status[split], (split, counts)

        ready = [case for case in items if case.status == "ready"]
        families = {
            family: sum(1 for case in ready if case.family == family)
            for family in ("handover", "tool_use", "simple_placement")
        }
        assert families == catalog.pilot_ready[split], (split, families)
        assert set(families) == {"handover", "tool_use", "simple_placement"}

        metrics = [metrics_for_case(case) for case in ready]
        assert sum("branch_switch" in m for m in metrics) >= len(ready) // 4
        assert sum("planner_switch" in m for m in metrics) >= max(1, len(ready) // 8)
        assert sum("continuation" in m for m in metrics) >= max(1, len(ready) // 8)
        assert sum("strict_order" in m for m in metrics) >= max(1, len(ready) // 8)

    test_items = by_split["test"]
    test_only_ids = {case.case_id for case in cases if case.test_only}
    assert test_only_ids == {
        "handover_kit_after_signal",
        "simple_placement_mark_then_place",
    }
    assert test_only_ids <= {case.case_id for case in test_items}
    # All seven execution tags are actually traced in train.
    train_patterns = {
        pattern
        for case in by_split["train"]
        if case.status == "ready"
        for pattern in case.patterns
    }
    assert train_patterns == set(catalog.execution_patterns)

    report = validate_corpus(cases, assignment, catalog=catalog, target_cases=60)
    assert report.passed, report.errors
    assert report.errors == []
    assert report.unique_cases == 60
    assert report.unique_groups == 60
    assert set(report.classes) == {"handover", "tool_use", "simple_placement"}
    assert report.structures
    assert report.acceptance_errors == {}


def test_paraphrases_in_one_group_never_cross_splits() -> None:
    from qwen_sg.split import assign_groups, validate_corpus

    cases = _scenario_cases()
    ready = [
        c
        for c in cases
        if c.status == "ready" and c.family == "handover" and not c.test_only
    ]
    a, b = ready[5], ready[6]
    updated = []
    for case in cases:
        if case.case_id in {a.case_id, b.case_id}:
            updated.append(case.model_copy(update={"group_id": "shared_origin"}))
        else:
            updated.append(case)
    assignment = assign_groups(updated, seed=42)
    assert assignment["shared_origin"] == assignment[a.case_id] == assignment[b.case_id]
    report = validate_corpus(updated, assignment, target_cases=60)
    assert report.passed, report.errors
    assert report.unique_groups == 59


def test_same_public_context_with_different_or_duplicate_answers_is_rejected() -> None:
    from qwen_sg.split import validate_corpus

    cases = _scenario_cases()
    base = next(c for c in cases if c.status == "ready" and c.family == "tool_use")
    conflict = base.model_copy(
        update={
            "case_id": "renamed_conflict",
            "group_id": "renamed_conflict",
            "answer_json": _changed_answer(base),
            "program_json": _changed_answer(base),
        }
    )
    report = validate_corpus(cases + [conflict], enforce_quotas=False)
    assert not report.passed
    assert any(
        "context" in error or "duplicate" in error or "conflict" in error
        for error in report.errors
    ), report.errors
    assert "conflicting_answers_same_context" in report.acceptance_errors

    duplicate = base.model_copy(
        update={"case_id": "renamed_duplicate", "group_id": "renamed_duplicate"}
    )
    report2 = validate_corpus(cases + [duplicate], enforce_quotas=False)
    assert not report2.passed
    assert "duplicate_public_request" in report2.acceptance_errors


def test_export_run_writes_stable_closed_files_and_verified_hashes(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    out1 = tmp_path / "export-one"
    out2 = tmp_path / "export-two"
    manifest1 = export_run(run_id, out1, database_path=database)
    manifest2 = export_run(run_id, out2, database_path=database)

    assert manifest1.unique_cases == 60
    assert manifest1.variants == ["direct", "reasoning"]
    assert manifest1.physical_feasibility == "not_evaluated"
    assert manifest1.splits == {"train": 36, "validation": 12, "test": 12}
    for relative in (
        "direct/train.jsonl",
        "direct/validation.jsonl",
        "direct/test.jsonl",
        "reasoning/train.jsonl",
        "reasoning/validation.jsonl",
        "reasoning/test.jsonl",
        "test_inputs.jsonl",
        "test_answers.jsonl",
        "manifest.json",
        "records.jsonl",
        "report.json",
    ):
        assert (out1 / relative).is_file(), relative
        assert (out1 / relative).read_bytes() == (out2 / relative).read_bytes(), relative
    assert manifest1 == manifest2

    # Manifest hashes really match the published bytes.
    for relative, info in manifest1.files.items():
        data = (out1 / relative).read_bytes()
        assert hashlib.sha256(data).hexdigest() == info.sha256
        assert len(data) == info.bytes

    for split in ("train", "validation", "test"):
        path = out1 / "direct" / f"{split}.jsonl"
        records = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        manifest_ids = [c.case_id for c in manifest1.cases if c.split == split]
        assert manifest_ids == sorted(manifest_ids)
        assert len(records) == len(manifest_ids) == manifest1.splits[split]
        # Each line is closed to the training schema only.
        for rec in records:
            assert set(rec) == {"messages"}
            assert [m["role"] for m in rec["messages"]] == [
                "system",
                "user",
                "assistant",
            ]
            assert all(
                isinstance(m["content"], str) and m["content"]
                for m in rec["messages"]
            )
            assert parse_answer(rec["messages"][2]["content"]) is not None
            assert "coordinate" not in rec["messages"][0]["content"]
        for line_no, rec in enumerate(records, start=1):
            expected_hash = manifest_ids[line_no - 1]
            assert expected_hash

    report = json.loads((out1 / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["physical_feasibility"] == "not_evaluated"
    assert report["classes"]["handover"] == 20
    assert report["classes"]["tool_use"] == 12
    assert report["classes"]["simple_placement"] == 8
    assert report["structures"]
    assert report["acceptance_errors"] == {}
    for manifest_case in manifest1.cases:
        if manifest_case.test_only:
            assert manifest_case.split == "test"


def test_export_refuses_empty_test_and_branch_deficit_without_partial_train(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    from qwen_sg.split import assign_groups, load_cases, metrics_for_case

    database, run_id = pilot_run

    # 1. Empty test split.
    empty_db = tmp_path / "empty-test.sqlite3"
    shutil.copy(database, empty_db)
    store = Store(empty_db)
    try:
        cases = load_cases(store, run_id)
        assignment = assign_groups(cases, seed=42)
        test_ids = [c.case_id for c in cases if assignment[c.case_id] == "test"]
        with store._conn:
            store._conn.executemany(
                "DELETE FROM cases WHERE run_id=? AND case_id=?",
                [(run_id, case_id) for case_id in test_ids],
            )
    finally:
        store.close()
    empty_out = tmp_path / "export-empty"
    with pytest.raises(ExportError) as err:
        export_run(run_id, empty_out, database_path=empty_db)
    assert not (empty_out / "direct" / "train.jsonl").exists()
    assert err.value.report is not None
    assert any("test" in error for error in err.value.report.errors)
    assert err.value.report.deficits

    # 2. Deficit of branching cases.
    deficit_db = tmp_path / "branch-deficit.sqlite3"
    shutil.copy(database, deficit_db)
    store = Store(deficit_db)
    try:
        cases = load_cases(store, run_id)
        branch_ids = [
            c.case_id for c in cases if "branch_switch" in metrics_for_case(c)
        ]
        assert branch_ids
        with store._conn:
            store._conn.executemany(
                "DELETE FROM cases WHERE run_id=? AND case_id=?",
                [(run_id, case_id) for case_id in branch_ids],
            )
    finally:
        store.close()
    deficit_out = tmp_path / "export-deficit"
    with pytest.raises(ExportError) as err2:
        export_run(run_id, deficit_out, database_path=deficit_db)
    assert not deficit_out.exists()
    report = err2.value.report
    assert report is not None
    assert any(
        "branch_switch" in item
        for item in list(report.errors) + list(report.deficits)
    )


def test_pilot_config_caps_candidates_for_online_runs() -> None:
    config = load_config(PILOT)
    assert config.max_candidates == 600
    assert config.target_cases <= config.max_candidates
    data = config.model_dump(mode="python")
    data["max_candidates"] = 10
    with pytest.raises(ValueError):
        type(config).model_validate(data)


def test_export_record_and_program_hashes_match_stored_run(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    out = tmp_path / "export-hash"
    manifest = export_run(run_id, out, database_path=database)
    manifest_data = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["unique_cases"] == 60
    first_file = next(iter(manifest.files))
    info = manifest.files[first_file]
    assert info.sha256 == hashlib.sha256((out / first_file).read_bytes()).hexdigest()
    assert all(len(c.program_sha256) == 64 for c in manifest.cases)
    assert all(len(c.context_sha256) == 64 for c in manifest.cases)
    store = Store(database)
    try:
        row = store.get_case(run_id, manifest.cases[0].case_id)
        assert row is not None
        assert manifest.cases[0].answer_sha256 == hashlib.sha256(
            row["answer_json"].encode("utf-8")
        ).hexdigest()
    finally:
        store.close()


def test_export_pairs_both_variants_manifest_test_inputs_and_answers(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    from qwen_sg.variants import (
        THINK_CLOSE,
        THINK_OPEN,
        extract_program,
        serialize_pair,
    )

    database, run_id = pilot_run
    out = tmp_path / "paired"
    manifest = export_run(run_id, out, database_path=database)
    assert manifest.variants == ["direct", "reasoning"]
    assert manifest.unique_cases == 60
    assert manifest.unique_groups == 60
    assert manifest.splits == {"train": 36, "validation": 12, "test": 12}
    assert manifest.versions["manifest"] == "manifest-2"
    assert manifest.versions["dataset"] == "sg-1"
    assert "export" in manifest.versions

    # Six JSONL files (3 splits x 2 variants) are in the manifest with hashes.
    for variant in ("direct", "reasoning"):
        for split in ("train", "validation", "test"):
            relative = f"{variant}/{split}.jsonl"
            assert relative in manifest.files
            assert manifest.files[relative].lines == manifest.splits[split]
            assert (
                hashlib.sha256((out / relative).read_bytes()).hexdigest()
                == manifest.files[relative].sha256
            )

    # Every case has positions and checks for both variants; lines align.
    for case in manifest.cases:
        assert set(case.positions) == {"direct", "reasoning"}
        assert case.file == case.positions["direct"].file
        assert case.line == case.positions["direct"].line == case.positions["reasoning"].line
        assert case.positions["direct"].file == f"direct/{case.split}.jsonl"
        assert case.positions["reasoning"].file == f"reasoning/{case.split}.jsonl"
        assert case.checks["canonical_json"] is True
        assert case.checks["rationale_checked"] is True
        assert case.checks["traces_passed"] == case.traces_passed
        assert case.checks["assembly_checks_passed"] == case.assembly_checks_passed

    store = Store(database)
    try:
        from qwen_sg.split import load_cases

        cases = {c.case_id: c for c in load_cases(store, run_id)}
    finally:
        store.close()

    for split in ("train", "validation", "test"):
        direct_lines = [
            json.loads(line)
            for line in (out / "direct" / f"{split}.jsonl")
            .read_text("utf-8")
            .splitlines()
        ]
        reasoning_lines = [
            json.loads(line)
            for line in (out / "reasoning" / f"{split}.jsonl")
            .read_text("utf-8")
            .splitlines()
        ]
        manifest_cases = [c for c in manifest.cases if c.split == split]
        assert len(direct_lines) == len(reasoning_lines) == len(manifest_cases)
        assert [c.case_id for c in manifest_cases] == sorted(
            c.case_id for c in manifest_cases
        )
        for case_meta, direct, reasoning in zip(
            manifest_cases, direct_lines, reasoning_lines
        ):
            assert set(direct) == set(reasoning) == {"messages"}
            for variant_line in (direct, reasoning):
                assert [m["role"] for m in variant_line["messages"]] == [
                    "system",
                    "user",
                    "assistant",
                ]
            assert (
                direct["messages"][0]["content"]
                == reasoning["messages"][0]["content"]
            )
            assert (
                direct["messages"][1]["content"]
                == reasoning["messages"][1]["content"]
            )
            content = cases[case_meta.case_id]
            answer = parse_answer(direct["messages"][2]["content"])
            rationale = content.rationale
            assert rationale
            pair = serialize_pair(answer, rationale)
            assert direct["messages"][2]["content"] == pair.direct
            assert reasoning["messages"][2]["content"] == pair.reasoning
            assert reasoning["messages"][2]["content"] == (
                THINK_OPEN
                + "\n"
                + rationale
                + "\n"
                + THINK_CLOSE
                + "\n\n"
                + direct["messages"][2]["content"]
            )
            assert (
                extract_program(reasoning["messages"][2]["content"], "reasoning")
                == extract_program(direct["messages"][2]["content"], "direct")
            )

    # test_inputs.jsonl: only closed test ids, two public messages, no
    # assistant and no reference answer/hidden fields.
    test_inputs = [
        json.loads(line)
        for line in (out / "test_inputs.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(test_inputs) == 12
    assert [row["case_id"] for row in test_inputs] == sorted(
        row["case_id"] for row in test_inputs
    )
    test_ids = {c.case_id for c in manifest.cases if c.split == "test"}
    assert {row["case_id"] for row in test_inputs} == test_ids
    for row in test_inputs:
        assert set(row) == {"case_id", "messages"}
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["system", "user"]
        assert all(set(m) == {"role", "content"} and m["content"] for m in messages)
        assert "assistant" not in json.dumps(messages, ensure_ascii=False)
    assert not any(
        "expected" in json.dumps(row["messages"], ensure_ascii=False)
        for row in test_inputs
    )

    # Answers separately, sorted, usable as predictions by evaluate.
    test_answers = [
        json.loads(line)
        for line in (out / "test_answers.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(test_answers) == 12
    assert [row["case_id"] for row in test_answers] == sorted(
        row["case_id"] for row in test_answers
    )
    for row in test_answers:
        assert set(row) == {"case_id", "content", "rationale"}
        assert parse_answer(row["content"]) is not None

    # Publishing twice is byte identical.
    out2 = tmp_path / "paired-again"
    manifest2 = export_run(run_id, out2, database_path=database)
    assert manifest2 == manifest
    for relative in manifest.files:
        assert (out / relative).read_bytes() == (out2 / relative).read_bytes()


def test_export_sharded_large_profile_keeps_same_pair_boundaries(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    shard_db = tmp_path / "shard.sqlite3"
    shutil.copy(database, shard_db)
    store = Store(shard_db)
    try:
        row = store.get_run(run_id)
        data = json.loads(row["config_json"])
        data["export"]["shard_cases"] = 5
        with store._conn:
            store._conn.execute(
                "UPDATE runs SET config_json=? WHERE run_id=?",
                (canonical_json(data), run_id),
            )
    finally:
        store.close()

    out = tmp_path / "sharded"
    manifest = export_run(run_id, out, database_path=shard_db)
    assert manifest.layout == "sharded"
    assert manifest.shard_cases == 5
    for split, expected_count in (("train", 36), ("validation", 12), ("test", 12)):
        direct_parts = sorted((out / "direct" / split).glob("part-*.jsonl"))
        reasoning_parts = sorted((out / "reasoning" / split).glob("part-*.jsonl"))
        assert [p.name for p in direct_parts] == [p.name for p in reasoning_parts]
        assert len(direct_parts) == (expected_count + 4) // 5
        counts = []
        for direct_part, reasoning_part in zip(direct_parts, reasoning_parts):
            d_lines = direct_part.read_text("utf-8").splitlines()
            r_lines = reasoning_part.read_text("utf-8").splitlines()
            assert len(d_lines) == len(r_lines)
            assert len(d_lines) <= 5
            counts.append(len(d_lines))
            for d_line, r_line in zip(d_lines, r_lines):
                d_obj = json.loads(d_line)
                r_obj = json.loads(r_line)
                assert d_obj["messages"][:2] == r_obj["messages"][:2]
                assert r_obj["messages"][2]["content"].endswith(
                    d_obj["messages"][2]["content"]
                )
        assert sum(counts) == expected_count
        # No flat legacy files in sharded mode.
        assert not (out / "direct" / f"{split}.jsonl").exists()

    # Manifest positions reference the matching part for both variants and
    # every case has the same part index in both variants.
    for case in manifest.cases:
        direct_pos = case.positions["direct"]
        reasoning_pos = case.positions["reasoning"]
        assert direct_pos.file.startswith(f"direct/{case.split}/part-")
        assert reasoning_pos.file.startswith(f"reasoning/{case.split}/part-")
        assert direct_pos.file.split("/")[-1] == reasoning_pos.file.split("/")[-1]
        assert direct_pos.line == reasoning_pos.line


def test_export_rejects_missing_rationale_broken_pair_and_preserves_old_output(
    tmp_path: Path,
    pilot_run: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database, run_id = pilot_run
    good_out = tmp_path / "published"
    good_manifest = export_run(run_id, good_out, database_path=database)
    before = {
        relative: (good_out / relative).read_bytes()
        for relative in good_manifest.files
    }
    before_manifest = (good_out / "manifest.json").read_bytes()

    # Missing rationale => lone direct remainder must not be published.
    broken_db = tmp_path / "missing-rationale.sqlite3"
    shutil.copy(database, broken_db)
    store = Store(broken_db)
    try:
        case = store.list_cases(run_id)[0]
        with store._conn:
            store._conn.execute(
                "UPDATE cases SET rationale=NULL WHERE run_id=? AND case_id=?",
                (run_id, case["case_id"]),
            )
    finally:
        store.close()
    with pytest.raises(ExportError) as err:
        export_run(run_id, good_out, database_path=broken_db)
    assert "rationale" in str(err.value).lower()
    assert not list(tmp_path.glob(".published.tmp-*"))
    for relative, data in before.items():
        assert (good_out / relative).read_bytes() == data
    assert (good_out / "manifest.json").read_bytes() == before_manifest
    assert not (tmp_path / "new-out").exists()

    # Broken pair (direct/reasoning no longer share canonical JSON) must be
    # refused before publication.
    from qwen_sg import export as export_module

    original = export_module.serialize_pair

    def broken_serialize(answer, rationale):
        pair = original(answer, rationale)
        bad_reasoning = pair.reasoning.replace('"sg-1"', '"sg-2"', 1)
        return type(pair)(direct=pair.direct, reasoning=bad_reasoning)

    monkeypatch.setattr(export_module, "serialize_pair", broken_serialize)
    broken_out = tmp_path / "broken-pair"
    with pytest.raises(ExportError):
        export_run(run_id, broken_out, database_path=database)
    assert not broken_out.exists()
    assert not list(tmp_path.glob(".broken-pair.tmp-*"))


def test_export_detects_damaged_staged_part_and_failure_before_publish(
    tmp_path: Path,
    pilot_run: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qwen_sg import export as export_module

    database, run_id = pilot_run

    # Damage one staged reasoning part after writing: verification must catch
    # it and no partial directory may appear.
    def corrupt_stage(stage_dir: Path, manifest) -> None:
        target = stage_dir / "reasoning/test.jsonl"
        lines = target.read_text("utf-8").splitlines()
        obj = json.loads(lines[0])
        obj["messages"][2]["content"] = obj["messages"][2]["content"].replace(
            "\x3c/think\x3e", "\x3cthink\x3e", 1
        )
        lines[0] = canonical_json(obj)
        target.write_text("\n".join(lines) + "\n", "utf-8")

    monkeypatch.setattr(export_module, "_after_stage_write", corrupt_stage)
    damaged_out = tmp_path / "damaged"
    with pytest.raises(ExportError):
        export_run(run_id, damaged_out, database_path=database)
    assert not damaged_out.exists()
    assert not list(tmp_path.glob(".damaged.tmp-*"))

    monkeypatch.setattr(export_module, "_after_stage_write", lambda *a, **k: None)
    # Simulated failure just before atomic publication keeps any previous
    # export untouched and leaves no staging directory.
    old = tmp_path / "old-export"
    export_run(run_id, old, database_path=database)
    manifest_before = (old / "manifest.json").read_bytes()

    def fail_publish(stage_dir: Path, out: Path) -> None:
        raise OSError("simulated publish failure")

    monkeypatch.setattr(export_module, "_publish_stage", fail_publish)
    new_out = tmp_path / "new-publish"
    with pytest.raises(ExportError):
        export_run(run_id, new_out, database_path=database)
    assert not new_out.exists()
    assert not list(tmp_path.glob(".new-publish.tmp-*"))
    with pytest.raises(ExportError):
        export_run(run_id, old, database_path=database)
    assert (old / "manifest.json").read_bytes() == manifest_before
    assert not list(tmp_path.glob(".old-export.tmp-*"))
