from __future__ import annotations

import json
import sqlite3
from decimal import Decimal
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from typer.testing import CliRunner

from qwen_sg.cli import app

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"
PREDICTIONS = ROOT / "tests/fixtures/predictions.jsonl"

runner = CliRunner()


def _json_output(result) -> dict:
    return json.loads(result.output)


def _write_yaml(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _pilot_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        [
            "generate",
            "--config",
            str(PILOT),
            "--offline",
            "--run-id",
            "pilot",
        ],
    )
    assert result.exit_code == 0, result.output
    summary = _json_output(result)
    assert summary["status"] == "completed"
    assert summary["accepted"] == 60
    assert summary["rejected"] == 0
    assert summary["ready"] == 40
    assert summary["blocked"] == 10
    assert summary["clarification_required"] == 10
    assert summary["physical_feasibility"] == "not_evaluated"

    db = tmp_path / "runs/qwen_sg.sqlite3"
    assert db.exists()
    con = sqlite3.connect(db)
    try:
        attempts_before = con.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    finally:
        con.close()

    # Repeating the same run id and config reuses saved answers.
    repeat = runner.invoke(
        app,
        [
            "generate",
            "--config",
            str(PILOT),
            "--offline",
            "--run-id",
            "pilot",
        ],
    )
    assert repeat.exit_code == 0, repeat.output
    con = sqlite3.connect(db)
    try:
        attempts_after = con.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]
    finally:
        con.close()
    assert attempts_after == attempts_before

    exported = runner.invoke(app, ["export", "--run-id", "pilot"])
    assert exported.exit_code == 0, exported.output
    manifest_payload = _json_output(exported)
    assert manifest_payload["unique_cases"] == 60
    assert manifest_payload["splits"] == {
        "train": 36,
        "validation": 12,
        "test": 12,
    }
    export_dir = tmp_path / "runs/pilot/export"
    for relative, expected_lines in (
        ("direct/train.jsonl", 36),
        ("direct/validation.jsonl", 12),
        ("direct/test.jsonl", 12),
    ):
        path = export_dir / relative
        assert path.exists(), path
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected_lines
        first = json.loads(lines[0])
        assert set(first) == {"messages"}
        assert [m["role"] for m in first["messages"]] == ["system", "user", "assistant"]
    assert (export_dir / "records.jsonl").exists()
    assert (export_dir / "report.json").exists()
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["unique_cases"] == 60
    assert manifest["physical_feasibility"] == "not_evaluated"
    assert (export_dir / "report.json").exists()

    # A second export produces identical bytes.
    before = (export_dir / "manifest.json").read_bytes()
    again = runner.invoke(app, ["export", "--run-id", "pilot"])
    assert again.exit_code == 0, again.output
    assert (export_dir / "manifest.json").read_bytes() == before

    validated = runner.invoke(app, ["validate", "--run-id", "pilot"])
    assert validated.exit_code == 0, validated.output
    report = _json_output(validated)
    assert report["passed"] is True
    assert report["unique_cases"] == 60
    assert report["unique_groups"] == 60
    assert report["classes"] == {
        "handover": 20,
        "simple_placement": 8,
        "tool_use": 12,
    }
    for split, total, ready, blocked, clarification in (
        ("train", 36, 24, 6, 6),
        ("validation", 12, 8, 2, 2),
        ("test", 12, 8, 2, 2),
    ):
        assert report["splits"][split]["total"] == total
        assert report["splits"][split]["ready"] == ready
        assert report["splits"][split]["blocked"] == blocked
        assert report["splits"][split]["clarification_required"] == clarification

    evaluated = runner.invoke(
        app,
        [
            "evaluate",
            "--run-id",
            "pilot",
            "--predictions",
            str(PREDICTIONS),
        ],
    )
    assert evaluated.exit_code == 0, evaluated.output
    eval_payload = _json_output(evaluated)
    assert eval_payload["physical_feasibility"] == "not_evaluated"
    assert eval_payload["total_test_cases"] == 12
    assert eval_payload["predictions_received"] == 60
    assert eval_payload["correct"] == 9
    assert eval_payload["missing"] == 0
    assert eval_payload["format_errors"] == 1
    assert eval_payload["accuracy"] == {
        "numerator": 9,
        "denominator": 12,
        "percentage": 75.0,
    }
    assert eval_payload["acceptance_errors"]["evidence_not_justified"] == 1
    assert eval_payload["acceptance_errors"]["missing_mismatch"] == 1
    assert any(
        key.startswith("format")
        for key in eval_payload["acceptance_errors"]
    )
    # The fixture deliberately contains a superficially valid blocked answer
    # with unjustified evidence; the independent oracle must reject it.
    false_accept = next(
        case
        for case in eval_payload["cases"]
        if case["case_id"] == "blocked_case_00"
    )
    assert false_accept["correct"] is False
    assert any("evidence_not_justified" in err for err in false_accept["errors"])
    incorrect = {
        item["case_id"]: item for item in eval_payload["incorrect_cases"]
    }
    assert "blocked_case_00" in incorrect
    assert "tool_use_ready_05" in incorrect
    assert "clarification_case_04" in incorrect
    assert "Qwen" not in json.dumps(eval_payload["accuracy"])


def test_cli_full_offline_pilot_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert PREDICTIONS.exists()
    lines = [
        line
        for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) >= 60
    _pilot_workflow(tmp_path, monkeypatch)


def test_cli_user_errors_return_nonzero_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pilot_run: tuple[str, str]
) -> None:
    monkeypatch.chdir(tmp_path)

    missing_config = runner.invoke(
        app,
        [
            "generate",
            "--config",
            str(tmp_path / "missing.yaml"),
            "--offline",
            "--run-id",
            "ghost",
        ],
    )
    assert missing_config.exit_code != 0
    assert "Traceback" not in missing_config.output
    assert "error" in missing_config.output.lower()

    database, run_id = pilot_run

    missing_run_export = runner.invoke(
        app,
        [
            "export",
            "--run-id",
            "no-such-run",
            "--database",
            database,
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert missing_run_export.exit_code == 1
    assert "Traceback" not in missing_run_export.output
    assert "run_not_found" in missing_run_export.output
    assert not (tmp_path / "out").exists()

    missing_run_validate = runner.invoke(
        app,
        ["validate", "--run-id", "no-such-run", "--database", database],
    )
    assert missing_run_validate.exit_code == 1
    assert "Traceback" not in missing_run_validate.output

    missing_predictions = runner.invoke(
        app,
        [
            "evaluate",
            "--run-id",
            run_id,
            "--predictions",
            str(tmp_path / "missing-predictions.jsonl"),
            "--database",
            database,
        ],
    )
    assert missing_predictions.exit_code == 1
    assert "Traceback" not in missing_predictions.output
    assert "predictions file not found" in missing_predictions.output

    check_missing = runner.invoke(
        app, ["providers", "check", "--config", str(tmp_path / "missing.yaml")]
    )
    assert check_missing.exit_code != 0
    assert "Traceback" not in check_missing.output


def test_cli_small_corpus_export_and_validate_fail_with_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "tiny.sqlite3"
    cfg = _write_yaml(
        tmp_path / "tiny.yaml",
        f"""
seed: 42
target_cases: 2
max_candidates: 2
database_path: {db}
assembly_catalog: assembly.yaml
providers:
  offline:
    driver: offline
    auth: none
    billing: local
    model: offline-fixture
routes:
  task: [offline]
  task_check: [offline]
  program: [offline]
  rationale: [offline]
  rationale_check: [offline]
export:
  variants: [direct]
""",
    )
    generated = runner.invoke(
        app,
        ["generate", "--config", str(cfg), "--offline", "--run-id", "tiny"],
    )
    assert generated.exit_code == 0, generated.output
    assert _json_output(generated)["accepted"] == 2

    validated = runner.invoke(
        app,
        ["validate", "--run-id", "tiny", "--config", str(cfg)],
    )
    assert validated.exit_code == 1, validated.output
    report = _json_output(validated)
    assert report["passed"] is False
    assert report["errors"]

    out = tmp_path / "tiny-export"
    exported = runner.invoke(
        app,
        [
            "export",
            "--run-id",
            "tiny",
            "--config",
            str(cfg),
            "--out",
            str(out),
        ],
    )
    assert exported.exit_code == 1, exported.output
    assert "errors" in _json_output(exported)
    assert not out.exists()


def test_providers_check_reports_active_profiles_without_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "cli-called.log"
    fake_codex = bin_dir / "codex"
    fake_codex.write_text(
        "#!/bin/sh\n"
        f"echo invoked >> {log}\n"
        "echo '{}'\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    async def forbidden(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("providers check must not invoke a provider")

    monkeypatch.setattr(ChatOpenAI, "ainvoke", forbidden)
    monkeypatch.setenv("TEST_READY_KEY", "sk-secret-ready-value")
    monkeypatch.setenv("TEST_GO_KEY", "sk-secret-go-value")
    monkeypatch.setenv("TEST_GO_READY_KEY", "sk-secret-go-ready-value")
    monkeypatch.setenv("TEST_ZEN_KEY", "sk-secret-zen-value")
    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)

    cfg = _write_yaml(
        tmp_path / "providers.yaml",
        f"""
seed: 42
providers:
  api_missing:
    driver: openai
    model: gpt-test
    auth: api_key_env
    api_key_env: TEST_MISSING_KEY
    billing: metered
    usd_per_million: {{input: 1, output: 2}}
  api_ready:
    driver: openai
    model: gpt-test
    auth: api_key_env
    api_key_env: TEST_READY_KEY
    billing: metered
    usd_per_million: {{input: 1, output: 2}}
  go_bad:
    driver: openai_compatible
    model: go-test
    base_url: https://opencode.ai/inference/go/openai/v1
    auth: api_key_env
    api_key_env: TEST_GO_KEY
    billing: subscription
    overage_disabled_confirmed: false
  go_ready:
    driver: openai_compatible
    model: go-test
    base_url: https://opencode.ai/inference/go/openai/v1
    auth: api_key_env
    api_key_env: TEST_GO_READY_KEY
    billing: subscription
    overage_disabled_confirmed: true
  zen_ready:
    driver: openai_compatible
    model: zen-test
    base_url: https://opencode.ai/inference/openai/v1
    auth: api_key_env
    api_key_env: TEST_ZEN_KEY
    billing: metered
    usd_per_million: {{input: 1, output: 2}}
  local_ready:
    driver: openai_compatible
    model: local-test
    base_url: http://127.0.0.1:8000/v1
    auth: none
    billing: local
  cli_ok:
    driver: codex_cli
    model: codex-test
    auth: cli_login
    billing: subscription
    executable: {fake_codex}
  cli_missing:
    driver: claude_cli
    model: claude-test
    auth: cli_login
    billing: subscription
    executable: {tmp_path / "bin" / "missing-claude"}
  cli_bad:
    driver: gemini_cli
    model: gemini-test
    auth: api_key_env
    api_key_env: TEST_READY_KEY
    billing: metered
    usd_per_million: {{input: 1, output: 2}}
  inactive:
    driver: openai
    model: unused
    auth: api_key_env
    api_key_env: TEST_MISSING_KEY
    billing: metered
    usd_per_million: {{input: 1, output: 2}}
routes:
  task: [api_missing, go_bad]
  task_check: [api_ready, cli_ok]
  program: [go_ready, cli_missing]
  rationale: [zen_ready, cli_bad, local_ready]
  rationale_check: [api_missing]
""",
    )
    result = runner.invoke(
        app, ["providers", "check", "--config", str(cfg)]
    )
    assert result.exit_code == 1, result.output
    payload = _json_output(result)
    assert payload["network_requests"] == 0
    assert payload["generation_started"] is False
    assert payload["ok"] is False
    assert set(payload["active_profiles"]) == {
        "api_missing",
        "api_ready",
        "go_bad",
        "go_ready",
        "zen_ready",
        "local_ready",
        "cli_ok",
        "cli_missing",
        "cli_bad",
    }
    assert "inactive" not in payload["active_profiles"]
    profiles = {item["profile"]: item for item in payload["profiles"]}
    assert "inactive" not in profiles
    assert profiles["api_missing"]["status"] == "auth_required"
    assert "TEST_MISSING_KEY" in (profiles["api_missing"]["login_hint"] or "")
    assert profiles["api_ready"]["status"] == "configured"
    assert profiles["go_bad"]["status"] == "unsupported"
    assert profiles["go_bad"]["reason"] == "overage_not_disabled"
    assert profiles["go_ready"]["status"] == "unverified"
    assert profiles["zen_ready"]["status"] == "configured"
    assert profiles["local_ready"]["status"] == "configured"
    assert profiles["cli_ok"]["status"] == "unverified"
    assert "codex login" in (profiles["cli_ok"]["login_hint"] or "")
    assert profiles["cli_missing"]["status"] == "missing_cli"
    assert "claude" in (profiles["cli_missing"]["login_hint"] or "")
    assert profiles["cli_bad"]["status"] == "unsupported"
    assert "cli_profile_requires_subscription_cli_login" in (
        profiles["cli_bad"]["reason"] or ""
    )
    assert not log.exists()
    for secret in (
        "sk-secret-ready-value",
        "sk-secret-go-value",
        "sk-secret-go-ready-value",
        "sk-secret-zen-value",
    ):
        assert secret not in result.output

    # Pilot config is offline: every active profile is configured, exit code 0.
    pilot_check = runner.invoke(
        app, ["providers", "check", "--config", str(PILOT)]
    )
    assert pilot_check.exit_code == 0, pilot_check.output
    pilot_payload = _json_output(pilot_check)
    assert pilot_payload["network_requests"] == 0
    assert pilot_payload["ok"] is True
    assert pilot_payload["active_profiles"] == ["offline"]
    assert pilot_payload["profiles"][0]["status"] == "configured"


def test_providers_probe_single_minimal_call_and_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_yaml(
        tmp_path / "local.yaml",
        """
seed: 42
providers:
  local:
    driver: openai_compatible
    model: teacher-test
    base_url: http://127.0.0.1:8000/v1
    auth: none
    billing: local
    usd_per_million: {input: 1, output: 2}
    timeout_seconds: 2
routes:
  task: [local]
  task_check: [local]
  program: [local]
  rationale: [local]
  rationale_check: [local]
""",
    )
    calls: list[dict] = []

    async def fake_ainvoke(self, messages, config=None, **kwargs):
        calls.append({"messages": messages, "config": config})
        return AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
            },
            response_metadata={"id": "req-probe", "model_name": "teacher-test"},
            id="resp-probe",
        )

    monkeypatch.setattr(ChatOpenAI, "ainvoke", fake_ainvoke)
    result = runner.invoke(
        app,
        ["providers", "probe", "--profile", "local", "--config", str(cfg)],
    )
    assert result.exit_code == 0, result.output
    payload = _json_output(result)
    assert payload["status"] == "ok"
    assert payload["calls"] == 1
    assert payload["dataset_sent"] is False
    assert payload["provider"] == "openai_compatible"
    assert payload["model"] == "teacher-test"
    assert payload["usage"] == {
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
    }
    assert Decimal(payload["cost_usd"]) == Decimal("0.00002")
    assert len(calls) == 1
    joined = "\n".join(str(getattr(m, "content", "")) for m in calls[0]["messages"])
    assert "кубик" not in joined
    assert "pilot" not in joined
    assert len(joined) < 500
    assert calls[0]["config"]["callbacks"] == []

    calls.clear()

    async def failing_ainvoke(self, messages, config=None, **kwargs):
        calls.append({"messages": messages, "config": config})
        raise RuntimeError("simulated failure with sk-secret-value")

    monkeypatch.setattr(ChatOpenAI, "ainvoke", failing_ainvoke)
    failed = runner.invoke(
        app,
        ["providers", "probe", "--profile", "local", "--config", str(cfg)],
    )
    assert failed.exit_code == 1, failed.output
    failed_payload = _json_output(failed)
    assert failed_payload["status"] == "error"
    assert failed_payload["calls"] == 1
    assert failed_payload["error_class"]
    assert len(calls) == 1
    assert "sk-secret-value" not in failed.output
    assert "Traceback" not in failed.output

    calls.clear()
    unknown = runner.invoke(
        app,
        ["providers", "probe", "--profile", "missing", "--config", str(cfg)],
    )
    assert unknown.exit_code == 1
    assert "Traceback" not in unknown.output
    assert calls == []
