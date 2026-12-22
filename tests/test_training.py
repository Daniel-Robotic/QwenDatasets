from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qwen_sg.cli import app
from qwen_sg.export import export_run
from qwen_sg.training_check import check_training

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/unsloth_fixture"
CONFIG = ROOT / "configs/training.yaml"
runner = CliRunner()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture_meta(fixture_dir: Path = FIXTURE) -> dict:
    return json.loads((fixture_dir / "fixture.json").read_text("utf-8"))


def _profile_payload(
    fixture_dir: Path,
    *,
    tokenizer_revision: str | None = None,
    chat_template_sha256: str | None = None,
    max_transformers: str | None = None,
    max_unsloth: str | None = None,
    max_seq_length: int = 8192,
    backend: str = "fixture",
) -> dict:
    versions = _fixture_meta(fixture_dir)["versions"]
    return {
        "version": "training-profile-1",
        "backend": backend,
        "fixture_dir": str(fixture_dir),
        "tokenizer_path": str(fixture_dir / "tokenizer.json"),
        "tokenizer_revision": tokenizer_revision
        or "sha256:" + _sha(fixture_dir / "tokenizer.json"),
        "chat_template_sha256": chat_template_sha256
        or _sha(fixture_dir / "chat_template.json"),
        "max_transformers_version": max_transformers or versions["transformers"],
        "max_unsloth_version": max_unsloth or versions["unsloth"],
        "max_seq_length": max_seq_length,
        "model": "Qwen/Qwen3-0.6B-Fixture",
        "base_model": "Qwen/Qwen3-0.6B-Fixture",
        "seed": 42,
        "training": {
            "modes": ["direct", "reasoning"],
            "max_seq_length": max_seq_length,
            "use_generation_prompt": False,
        },
    }


def _write_profile(path: Path, payload: dict) -> Path:
    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), "utf-8")
    return path


def _copy_fixture(tmp_path: Path, **template_updates) -> Path:
    target = tmp_path / "fixture"
    shutil.copytree(FIXTURE, target)
    template_path = target / "chat_template.json"
    data = json.loads(template_path.read_text("utf-8"))
    data.update(template_updates)
    template_path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        "utf-8",
    )
    return target


def _pilot_export(
    tmp_path: Path, database: str, run_id: str, *, name: str = "export"
) -> Path:
    out = tmp_path / name
    export_run(run_id, out, database_path=database)
    return out


def test_healthy_fixture_streams_all_pairs_and_records_revisions(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    profile = _write_profile(
        tmp_path / "profile.yaml", _profile_payload(FIXTURE)
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "fixture_ok"
    assert report.publication_allowed is True
    assert report.real_stack_verified is False
    assert report.verification_source == "fixture"
    assert report.missing == []
    assert report.errors == []
    assert report.excluded_case_ids == []
    assert report.pairs_checked == 60
    assert report.rows_checked == 120
    assert report.failed_pairs == 0
    assert report.max_seq_length == 8192
    assert report.max_observed_seq_length > 0
    assert report.max_observed_seq_length <= report.max_seq_length
    assert report.trainable_tokens_total > 0
    assert report.total_tokens > report.trainable_tokens_total
    assert report.labels_boundary_ok is True
    assert report.reasoning_preserved is True
    assert report.json_complete is True
    assert report.response_end_present is True
    assert report.template["training_add_generation_prompt"] is False
    assert report.template["masking"] == "response_only"
    assert report.template_added_empty_think_rows == 0
    assert report.versions["transformers"] == "4.55.0"
    assert report.versions["unsloth"] == "2025.10.0"
    assert report.tokenizer_revision.startswith("sha256:")
    assert len(report.chat_template_sha256) == 64
    assert report.base_model == "Qwen/Qwen3-0.6B-Fixture"
    assert report.seed == 42


def test_template_auto_empty_think_for_direct_is_recorded_separately(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    fixture = _copy_fixture(tmp_path, auto_empty_think_for_direct=True)
    profile = _write_profile(
        tmp_path / "profile.yaml", _profile_payload(fixture)
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "fixture_ok", report.failures[:2]
    assert report.template_added_empty_think_rows == 60
    assert report.publication_allowed is True


@pytest.mark.parametrize(
    ("updates", "expected_code"),
    [
        ({"think_tag_mode": "drop"}, "think_tag_deleted"),
        ({"duplicate_open_tag": True}, "duplicate_think_tag"),
        ({"mask_rationale": True}, "rationale_masked"),
        ({"drop_rationale_text": True}, "rationale_missing"),
        ({"truncate_response_json_chars": 1}, "response_json_truncated"),
        ({"omit_end_token": True}, "response_end_missing"),
    ],
)
def test_template_defects_exclude_pairs_and_never_pass(
    tmp_path: Path,
    pilot_run: tuple[str, str],
    updates: dict,
    expected_code: str,
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    fixture = _copy_fixture(tmp_path, **updates)
    profile = _write_profile(
        tmp_path / "profile.yaml", _profile_payload(fixture)
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "failed"
    assert report.publication_allowed is False
    assert report.excluded_case_ids
    codes = {code for failure in report.failures for code in failure.errors}
    assert expected_code in codes, codes
    if expected_code in {"rationale_masked", "drop_rationale_text"}:
        assert report.labels_boundary_ok is False or report.reasoning_preserved is False
    if expected_code == "response_json_truncated":
        assert report.json_complete is False
    if expected_code == "response_end_missing":
        assert report.response_end_present is False


def test_version_and_local_revision_limits_exclude_all_pairs(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)

    # Installed fixture version exceeds the allowed maximum.
    fixture = _copy_fixture(tmp_path)
    meta_path = fixture / "fixture.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta["versions"]["transformers"] = "9.9.9"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), "utf-8")
    profile = _write_profile(
        tmp_path / "profile-bad-version.yaml",
        _profile_payload(fixture, max_transformers="4.55.0"),
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "failed"
    assert report.publication_allowed is False
    assert "version_exceeded:transformers" in report.errors
    assert len(report.excluded_case_ids) == 60
    assert report.pairs_checked == 0

    # Exact tokenizer revision mismatch and template hash mismatch.
    bad_rev = _write_profile(
        tmp_path / "profile-bad-rev.yaml",
        _profile_payload(
            FIXTURE, tokenizer_revision="sha256:" + "0" * 64
        ),
    )
    report2 = check_training(run_id, bad_rev, export_dir=export_dir)
    assert report2.status == "failed"
    assert "tokenizer_revision_mismatch" in report2.errors
    assert len(report2.excluded_case_ids) == 60

    bad_template = _write_profile(
        tmp_path / "profile-bad-template.yaml",
        _profile_payload(FIXTURE, chat_template_sha256="0" * 64),
    )
    report3 = check_training(run_id, bad_template, export_dir=export_dir)
    assert report3.status == "failed"
    assert "chat_template_hash_mismatch" in report3.errors
    assert len(report3.excluded_case_ids) == 60


def test_max_seq_length_overflow_excludes_pair(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    profile = _write_profile(
        tmp_path / "profile-short.yaml",
        _profile_payload(FIXTURE, max_seq_length=10),
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "failed"
    assert report.publication_allowed is False
    assert "max_seq_length_exceeded" in {
        code for failure in report.failures for code in failure.errors
    }
    assert len(report.excluded_case_ids) == 60
    assert report.max_observed_seq_length > report.max_seq_length


def test_missing_local_stack_is_honest_unverified_not_false(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    assert CONFIG.exists(), "configs/training.yaml must exist"
    report = check_training(run_id, CONFIG, export_dir=export_dir)
    assert report.status == "unverified"
    assert report.publication_allowed is False
    assert report.real_stack_verified is False
    assert report.missing
    assert any(
        "tokenizer" in item or "transformers" in item or "unsloth" in item
        for item in report.missing
    ), report.missing
    assert report.verification_source == "none"


def test_training_check_streams_and_excludes_only_broken_row(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    reasoning = export_dir / "reasoning/test.jsonl"
    lines = reasoning.read_text("utf-8").splitlines()
    broken = json.loads(lines[1])
    content = broken["messages"][2]["content"]
    broken["messages"][2]["content"] = content.replace("\x3cthink\x3e", "\x3cthink\x3e\x3cthink\x3e", 1)
    lines[1] = json.dumps(broken, ensure_ascii=False, separators=(",", ":"))
    reasoning.write_text("\n".join(lines) + "\n", "utf-8")
    profile = _write_profile(
        tmp_path / "profile.yaml", _profile_payload(FIXTURE)
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "failed"
    assert report.pairs_checked == 60
    assert report.excluded_case_ids
    assert len(report.excluded_case_ids) < 60
    codes = {code for failure in report.failures for code in failure.errors}
    assert any(
        code in codes
        for code in ("duplicate_think_tag", "manifest_hash_mismatch", "pair_broken")
    ), codes


def test_cli_check_training_on_fixture_and_unverified_config(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    export_dir = _pilot_export(tmp_path, database, run_id)
    profile = _write_profile(
        tmp_path / "profile.yaml", _profile_payload(FIXTURE)
    )
    ok = runner.invoke(
        app,
        [
            "check-training",
            "--run-id",
            run_id,
            "--profile",
            str(profile),
            "--export-dir",
            str(export_dir),
        ],
    )
    assert ok.exit_code == 0, ok.output
    payload = json.loads(ok.output)
    assert payload["status"] == "fixture_ok"
    assert payload["verification_source"] == "fixture"
    assert payload["pairs_checked"] == 60
    assert payload["publication_allowed"] is True

    unverified = runner.invoke(
        app,
        [
            "check-training",
            "--run-id",
            run_id,
            "--profile",
            str(CONFIG),
            "--export-dir",
            str(export_dir),
        ],
    )
    assert unverified.exit_code == 1
    payload2 = json.loads(unverified.output)
    assert payload2["status"] == "unverified"
    assert payload2["real_stack_verified"] is False
    assert payload2["missing"]
    assert "Traceback" not in unverified.output
