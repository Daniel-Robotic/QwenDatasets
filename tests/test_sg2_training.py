from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qwen_sg.cli import app
from qwen_sg.training_check import check_training
from qwen_sg.variants import THINK_OPEN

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
    contract_version: str | None = "sg-2",
    profile_version: str | None = None,
    profile_hash: str | None = None,
    max_seq_length: int = 8192,
) -> dict:
    versions = _fixture_meta(fixture_dir)["versions"]
    payload = {
        "version": "training-profile-1",
        "backend": "fixture",
        "fixture_dir": str(fixture_dir),
        "tokenizer_path": str(fixture_dir / "tokenizer.json"),
        "tokenizer_revision": "sha256:" + _sha(fixture_dir / "tokenizer.json"),
        "chat_template_sha256": _sha(fixture_dir / "chat_template.json"),
        "max_transformers_version": versions["transformers"],
        "max_unsloth_version": versions["unsloth"],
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
    if contract_version is not None:
        payload["contract_version"] = contract_version
    if profile_version is not None:
        payload["profile_version"] = profile_version
    if profile_hash is not None:
        payload["profile_hash"] = profile_hash
    return payload


def _write_profile(path: Path, payload: dict) -> Path:
    path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _copy_export(export_dir: Path, tmp_path: Path, name: str = "export") -> Path:
    target = tmp_path / name
    shutil.copytree(export_dir, target)
    return target


def _mutate_manifest(
    export_dir: Path, mutate
) -> None:
    path = export_dir / "manifest.json"
    data = json.loads(path.read_text("utf-8"))
    mutate(data)
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def _copy_fixture(tmp_path: Path, **template_updates) -> Path:
    target = tmp_path / "fixture"
    shutil.copytree(FIXTURE, target)
    template_path = target / "chat_template.json"
    data = json.loads(template_path.read_text("utf-8"))
    data.update(template_updates)
    template_path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return target


def test_sg2_training_fixture_ok_unverified_and_manifest_metadata(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    export_dir: Path = sg2_pilot_exported["export_dir"]
    manifest = sg2_pilot_exported["manifest"]
    run_id = sg2_pilot_exported["run_id"]
    profile = _write_profile(
        tmp_path / "profile.yaml",
        _profile_payload(
            FIXTURE,
            profile_version=manifest.profile_version,
            profile_hash=manifest.profile_hash,
        ),
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "fixture_ok", report.failures[:2]
    assert report.publication_allowed is True
    assert report.real_stack_verified is False
    assert report.verification_source == "fixture"
    assert report.contract_version == "sg-2"
    assert report.manifest_version == "manifest-2"
    assert report.profile_version == manifest.profile_version
    assert report.profile_hash == manifest.profile_hash
    assert report.errors == []
    assert report.missing == []
    assert report.pairs_checked == 60
    assert report.rows_checked == 120
    assert report.failed_pairs == 0
    assert report.excluded_case_ids == []
    assert report.labels_boundary_ok is True
    assert report.reasoning_preserved is True
    assert report.json_complete is True
    assert report.response_end_present is True
    assert report.max_seq_length == 8192
    assert 0 < report.max_observed_seq_length <= report.max_seq_length
    assert report.trainable_tokens_total > 0
    assert report.template["training_add_generation_prompt"] is False
    assert report.template["masking"] == "response_only"

    # Without a real local stack the result stays honestly unverified.
    unverified = check_training(run_id, CONFIG, export_dir=export_dir)
    assert unverified.status == "unverified"
    assert unverified.publication_allowed is False
    assert unverified.real_stack_verified is False
    assert unverified.verification_source == "none"
    assert unverified.missing
    assert unverified.errors == []
    assert any(
        "tokenizer" in item or "transformers" in item
        for item in unverified.missing
    ), unverified.missing

    # CLI reports fixture_ok and the unverified config honestly.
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
    assert payload["contract_version"] == "sg-2"
    assert payload["real_stack_verified"] is False
    bad = runner.invoke(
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
    assert bad.exit_code == 1
    payload_bad = json.loads(bad.output)
    assert payload_bad["status"] == "unverified"
    assert payload_bad["real_stack_verified"] is False
    assert payload_bad["publication_allowed"] is False


def test_sg2_training_mixing_versions_profiles_and_manifest_mismatch_fail(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    export_dir: Path = sg2_pilot_exported["export_dir"]
    manifest = sg2_pilot_exported["manifest"]
    run_id = sg2_pilot_exported["run_id"]
    # Profile declares sg-1 for an sg-2 manifest.
    bad_profile = _write_profile(
        tmp_path / "sg1-profile.yaml",
        _profile_payload(FIXTURE, contract_version="sg-1"),
    )
    report = check_training(run_id, bad_profile, export_dir=export_dir)
    assert report.status == "failed"
    assert report.publication_allowed is False
    assert report.real_stack_verified is False
    assert "contract_version_mismatch" in report.errors
    assert report.pairs_checked == 0
    assert len(report.excluded_case_ids) == 60
    # Profile version/hash mismatch.
    bad_version = _write_profile(
        tmp_path / "version-profile.yaml",
        _profile_payload(
            FIXTURE,
            contract_version="sg-2",
            profile_version="other-profile-version",
        ),
    )
    report_v = check_training(run_id, bad_version, export_dir=export_dir)
    assert report_v.status == "failed"
    assert "profile_mismatch" in report_v.errors
    bad_hash = _write_profile(
        tmp_path / "hash-profile.yaml",
        _profile_payload(
            FIXTURE,
            contract_version="sg-2",
            profile_hash="sha256:" + "0" * 64,
        ),
    )
    report_h = check_training(run_id, bad_hash, export_dir=export_dir)
    assert report_h.status == "failed"
    assert "profile_mismatch" in report_h.errors

    good_profile = _write_profile(
        tmp_path / "good.yaml",
        _profile_payload(
            FIXTURE,
            contract_version="sg-2",
            profile_version=manifest.profile_version,
            profile_hash=manifest.profile_hash,
        ),
    )
    cases = (
        ("manifest_contract_mismatch", lambda data: data.update({"contract_version": "sg-1"})),
        ("manifest_dataset_mismatch", lambda data: data["versions"].update({"dataset": "sg-1"})),
        ("manifest_version_bad", lambda data: data.update({"version": "manifest-9"})),
        ("manifest_mixed_contract", lambda data: data["cases"][0].update({"contract_version": "sg-1"})),
        ("manifest_mixed_profile", lambda data: data["cases"][0].update({"profile_hash": "sha256:" + "1" * 64})),
        ("manifest_variants_bad", lambda data: data.update({"variants": ["direct"]})),
    )
    for name, mutate in cases:
        copy = _copy_export(export_dir, tmp_path, name)
        _mutate_manifest(copy, mutate)
        broken = check_training(run_id, good_profile, export_dir=copy)
        assert broken.status == "failed", (name, broken.status)
        assert broken.publication_allowed is False, name
        assert broken.errors, name
        assert broken.pairs_checked == 0, name
        assert len(broken.excluded_case_ids) == 60, name

    # Old sg-1 manifest with explicit sg-2 profile is also a version mismatch.
    # (Constructed via metadata only; no new sg-1 export is needed.)
    sg1_like = _copy_export(export_dir, tmp_path, "sg1_like")
    _mutate_manifest(
        sg1_like,
        lambda data: data.update(
            {
                "contract_version": "sg-1",
                "versions": {
                    "manifest": "manifest-2",
                    "export": "export-2",
                    "dataset": "sg-1",
                },
                "profile_version": None,
                "profile_hash": None,
            }
        ),
    )
    mismatch = check_training(run_id, good_profile, export_dir=sg1_like)
    assert mismatch.status == "failed"
    assert "contract_version_mismatch" in mismatch.errors


@pytest.mark.parametrize(
    ("updates", "expected_code"),
    [
        ({"omit_end_token": True}, "response_end_missing"),
        ({"mask_rationale": True}, "rationale_masked"),
        ({"truncate_response_json_chars": 1}, "response_json_truncated"),
    ],
)
def test_sg2_training_template_defects_exclude_pairs(
    sg2_pilot_exported: dict,
    tmp_path: Path,
    updates: dict,
    expected_code: str,
) -> None:
    export_dir: Path = sg2_pilot_exported["export_dir"]
    manifest = sg2_pilot_exported["manifest"]
    run_id = sg2_pilot_exported["run_id"]
    fixture = _copy_fixture(tmp_path, **updates)
    profile = _write_profile(
        tmp_path / "profile.yaml",
        _profile_payload(
            fixture,
            contract_version="sg-2",
            profile_version=manifest.profile_version,
            profile_hash=manifest.profile_hash,
        ),
    )
    report = check_training(run_id, profile, export_dir=export_dir)
    assert report.status == "failed"
    assert report.publication_allowed is False
    assert report.real_stack_verified is False
    codes = {
        code for failure in report.failures for code in failure.errors
    }
    assert expected_code in codes, codes
    assert len(report.excluded_case_ids) == 60


def test_sg2_training_max_seq_length_and_reasoning_defect_fail(
    sg2_pilot_exported: dict, tmp_path: Path
) -> None:
    export_dir: Path = sg2_pilot_exported["export_dir"]
    manifest = sg2_pilot_exported["manifest"]
    run_id = sg2_pilot_exported["run_id"]
    profile = _write_profile(
        tmp_path / "short.yaml",
        _profile_payload(
            FIXTURE,
            contract_version="sg-2",
            profile_version=manifest.profile_version,
            profile_hash=manifest.profile_hash,
            max_seq_length=10,
        ),
    )
    short = check_training(run_id, profile, export_dir=export_dir)
    assert short.status == "failed"
    assert "max_seq_length_exceeded" in {
        code for failure in short.failures for code in failure.errors
    }
    assert short.max_observed_seq_length > short.max_seq_length
    assert len(short.excluded_case_ids) == 60

    # Broken sg-2 reasoning row (damaged think prefix) is excluded.
    copy = _copy_export(export_dir, tmp_path, "broken")
    reasoning = copy / "reasoning" / "test.jsonl"
    lines = reasoning.read_text("utf-8").splitlines()
    row = json.loads(lines[0])
    row["messages"][2]["content"] = row["messages"][2]["content"].replace(
        THINK_OPEN, "", 1
    )
    lines[0] = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    reasoning.write_text("\n".join(lines) + "\n", encoding="utf-8")
    good = _write_profile(
        tmp_path / "good.yaml",
        _profile_payload(
            FIXTURE,
            contract_version="sg-2",
            profile_version=manifest.profile_version,
            profile_hash=manifest.profile_hash,
        ),
    )
    report = check_training(run_id, good, export_dir=copy)
    assert report.status == "failed"
    assert report.publication_allowed is False
    codes = {
        code for failure in report.failures for code in failure.errors
    }
    assert any(
        code in codes
        for code in (
            "missing_think_prefix",
            "damaged_close_tag",
            "invalid_json",
            "pair_mismatch",
        )
    ), codes
    assert report.excluded_case_ids
    assert len(report.excluded_case_ids) < 60
