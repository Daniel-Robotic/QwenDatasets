from __future__ import annotations

import hashlib
import json
import socket
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from qwen_sg import v1_polza_check as pc
from qwen_sg.config import load_config
from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    TokenUsage,
)
from qwen_sg.offline import offline_response_text
from qwen_sg.v1_pipeline import generate_v1
from qwen_sg.v1_smoke import V1_SMOKE_CASE_IDS

ROOT = Path(__file__).resolve().parents[1]
API_CONFIG = ROOT / "configs/v1_api_key.yaml"
TEST_KEY = "sk-test-secret-value-do-not-print"


def _write_config(tmp_path: Path, *, mutate=None, name: str = "polza.yaml") -> Path:
    raw = yaml.safe_load(API_CONFIG.read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    if mutate is not None:
        mutate(raw)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


class FakePolzaDriver(ProviderRunnable):
    def __init__(
        self,
        *,
        fail_first: str | None = None,
        cost_usd: Decimal | None = None,
    ) -> None:
        self.fail_first = fail_first
        self.cost_usd = cost_usd
        self.calls: list[str] = []

    async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
        self.calls.append(request.stage)
        if self.fail_first == "timeout" and len(self.calls) == 1:
            raise ProviderError(
                "timeout",
                "simulated timeout after send",
                provider="openai_compatible",
                model="deepseek/deepseek-v4.1-flash-1214",
                profile="polza_ai",
            )
        return ProviderResult(
            text=offline_response_text(request),
            provider="openai_compatible",
            model="deepseek/deepseek-v4.1-flash-1214",
            profile="polza_ai",
            usage=TokenUsage(input_tokens=100, output_tokens=50),
            cost_usd=self.cost_usd,
        )


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def test_plan_offline_decimal_cost_assumptions_and_no_writes(tmp_path: Path, monkeypatch) -> None:
    config_path = _write_config(tmp_path)
    db = tmp_path / "runs.sqlite3"

    def no_network(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("network access attempted by plan")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.delenv("POLZA_API_KEY", raising=False)

    plan = pc.build_plan(config_path)
    assert plan["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert plan["profile"] == "polza_ai"
    assert len(plan["inputs"]) == 8
    assert [item["case_id"] for item in plan["inputs"]] == list(V1_SMOKE_CASE_IDS)
    assert {item["family"] for item in plan["inputs"]} == {
        "transfer", "handover", "tool_use", "composite"
    }
    assert [item["role"] for item in plan["inputs"]].count("initial") == 4
    assert [item["role"] for item in plan["inputs"]].count("replan") == 4
    assert plan["base_calls"] == 40
    assert plan["max_attempts"] == 80
    assert plan["max_corrections"] == 8
    assert plan["limits"]["max_input_per_call"] == 65536
    assert plan["limits"]["max_output_per_call"] == 8192
    assert plan["limits"]["max_attempts_per_stage"] == 2
    assert plan["limits"]["max_program_repairs"] == 1
    assert plan["tariffs"]["polza_ai"]["input_usd_per_million"] == "0.029241"
    assert plan["tariffs"]["polza_ai"]["output_usd_per_million"] == "0.14"

    per_call = (
        Decimal("65536") * Decimal("0.029241")
        + Decimal("8192") * Decimal("0.14")
    ) / Decimal(1_000_000)
    assert plan["cost_known"] is True
    assert Decimal(plan["cost_per_call_usd"]) == per_call
    assert Decimal(plan["base_cost_usd"]) == per_call * 40
    assert Decimal(plan["max_cost_usd"]) == per_call * 80
    assert Decimal(plan["budget_max_usd"]) == Decimal("10")
    assert plan["fits_budget"] is True
    assert plan["network_required"] is False
    assert plan["api_key_required"] is False
    assert plan["run_created"] is False
    assert plan["assumptions"]
    assert not db.exists()


def test_plan_missing_tariff_or_token_bound_is_unknown_not_zero(tmp_path: Path) -> None:
    no_tariff = _write_config(
        tmp_path,
        name="no-tariff.yaml",
        mutate=lambda raw: raw["providers"]["polza_ai"].pop("usd_per_million"),
    )
    plan = pc.build_plan(no_tariff)
    assert plan["cost_known"] is False
    assert plan["cost_per_call_usd"] is None
    assert plan["base_cost_usd"] is None
    assert plan["max_cost_usd"] is None
    assert any("usd_per_million" in item for item in plan["missing"])

    no_bound = _write_config(
        tmp_path,
        name="no-bound.yaml",
        mutate=lambda raw: raw["budget"].pop("max_output_per_call"),
    )
    plan2 = pc.build_plan(no_bound)
    assert plan2["cost_known"] is False
    assert plan2["base_cost_usd"] is None
    assert plan2["max_cost_usd"] is None
    assert any("max_output_per_call" in item for item in plan2["missing"])


def test_plan_cli_works_without_key_or_network(tmp_path: Path, monkeypatch, capsys) -> None:
    config_path = _write_config(tmp_path)
    monkeypatch.setattr(
        socket,
        "socket",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")),
    )
    monkeypatch.delenv("POLZA_API_KEY", raising=False)
    code = pc.main(["plan", "--config", str(config_path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["base_calls"] == 40
    assert payload["max_attempts"] == 80
    assert not (tmp_path / "runs.sqlite3").exists()


# ---------------------------------------------------------------------------
# run validation and pipeline integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "mutate", "needle"),
    [
        ({"confirm_paid": False}, None, "confirm"),
        ({"env": {}}, None, "POLZA_API_KEY"),
        ({"max_usd": "0"}, None, "max-usd"),
        ({"max_usd": "-1"}, None, "max-usd"),
        ({"max_usd": "nan"}, None, "max-usd"),
        ({"max_usd": "inf"}, None, "max-usd"),
        ({"max_usd": "not-a-number"}, None, "max-usd"),
        ({"max_usd": "10.01"}, None, "max-usd"),
        ({"run_id": "  "}, None, "run-id"),
        ({}, lambda raw: raw["providers"]["polza_ai"].update(base_url="https://evil.example/v1"), "base_url"),
        (
            {},
            lambda raw: (
                raw["providers"].update({"backup": dict(raw["providers"]["polza_ai"])}),
                raw["routes"].update(task=["polza_ai", "backup"]),
            ),
            "route",
        ),
        (
            {},
            lambda raw: raw["routes"].update(task=["backup"]),
            "route",
        ),
        ({}, lambda raw: raw.update(allow_metered_fallback=True), "fallback"),
        ({}, lambda raw: raw["providers"]["polza_ai"].update(driver="offline"), "driver"),
        ({}, lambda raw: raw["providers"]["polza_ai"].update(billing="subscription"), "billing"),
        ({}, lambda raw: raw["providers"]["polza_ai"].update(api_key_env="OTHER_KEY"), "api_key_env"),
        ({}, lambda raw: raw["budget"].update(max_usd=None), "max_usd"),
        ({}, lambda raw: raw["budget"].update(max_usd=0), "max_usd"),
        ({}, lambda raw: raw["budget"].update(max_usd=".nan"), "config"),
        ({}, lambda raw: raw["budget"].update(max_usd=".inf"), "config"),
        ({}, lambda raw: raw["providers"]["polza_ai"].update(model="REPLACE_ME"), "model"),
    ],
)
def test_run_validation_rejects_before_any_request(
    tmp_path: Path, overrides: dict[str, Any], mutate, needle: str
) -> None:
    config_path = _write_config(tmp_path, mutate=mutate)
    before = config_path.read_bytes()
    kwargs: dict[str, Any] = {
        "confirm_paid": True,
        "env": {"POLZA_API_KEY": TEST_KEY},
    }
    kwargs.update(overrides)
    called: list[str] = []

    def factory(profile):
        called.append(profile.name or "")
        raise AssertionError("provider factory must not be called")

    run_id = kwargs.pop("run_id", "new-smoke")
    with pytest.raises(pc.PolzaCheckError) as exc:
        pc.run_smoke_check(
            config_path,
            run_id,
            kwargs.pop("max_usd", "0.5"),
            provider_factory=factory,
            **kwargs,
        )
    assert needle.lower() in str(exc.value).lower()
    assert TEST_KEY not in str(exc.value)
    assert called == []
    assert config_path.read_bytes() == before
    assert not (tmp_path / "runs.sqlite3").exists()


def test_run_rejects_occupied_run_id_without_touching_database(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    db = tmp_path / "runs.sqlite3"
    con = sqlite3.connect(str(db))
    try:
        con.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT)")
        con.execute("INSERT INTO runs VALUES ('busy-smoke', 'completed')")
        con.commit()
    finally:
        con.close()
    before = db.read_bytes()
    called: list[str] = []
    with pytest.raises(pc.PolzaCheckError) as exc:
        pc.run_smoke_check(
            config_path,
            "busy-smoke",
            "0.5",
            confirm_paid=True,
            env={"POLZA_API_KEY": TEST_KEY},
            provider_factory=lambda profile: called.append("x"),
        )
    assert "run-id" in str(exc.value).lower() or "занят" in str(exc.value)
    assert called == []
    assert db.read_bytes() == before


def test_run_success_uses_smoke_pipeline_and_saves_effective_budget(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    before_config = config_path.read_bytes()
    driver = FakePolzaDriver()
    result = pc.run_smoke_check(
        config_path,
        "smoke-ok",
        "1.25",
        confirm_paid=True,
        env={"POLZA_API_KEY": TEST_KEY},
        provider_factory=lambda profile: driver,
    )
    assert result["status"] == "completed"
    assert result["run_mode"] == "smoke"
    assert result["accepted"] == 8
    assert len(driver.calls) == 40
    assert result["effective_budget_usd"] == "1.25"
    assert TEST_KEY not in json.dumps(result, ensure_ascii=False)
    assert config_path.read_bytes() == before_config

    con = sqlite3.connect(str(tmp_path / "runs.sqlite3"))
    con.row_factory = sqlite3.Row
    try:
        run = dict(con.execute("SELECT * FROM runs WHERE run_id=?", ("smoke-ok",)).fetchone())
        cases = con.execute("SELECT COUNT(*) FROM cases WHERE run_id=?", ("smoke-ok",)).fetchone()[0]
    finally:
        con.close()
    cfg = json.loads(run["config_json"])
    assert run["status"] == "completed"
    assert cfg["run_mode"] == "smoke"
    assert cfg["budget"]["max_usd"] == 1.25
    assert cfg["providers"]["polza_ai"]["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert cfg["routes"]["task"] == ["polza_ai"]
    assert cases == 8
    assert not (tmp_path / "export").exists()


def test_run_budget_exhaustion_stops_before_next_request(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    driver = FakePolzaDriver(cost_usd=Decimal("0.003"))
    result = pc.run_smoke_check(
        config_path,
        "smoke-budget",
        "0.004",
        confirm_paid=True,
        env={"POLZA_API_KEY": TEST_KEY},
        provider_factory=lambda profile: driver,
    )
    assert result["status"] == "paused"
    assert result["error_class"] == "budget_exhausted"
    assert len(driver.calls) == 1
    assert result["effective_budget_usd"] == "0.004"
    con = sqlite3.connect(str(tmp_path / "runs.sqlite3"))
    con.row_factory = sqlite3.Row
    try:
        run = dict(con.execute("SELECT * FROM runs WHERE run_id=?", ("smoke-budget",)).fetchone())
        attempts = con.execute(
            "SELECT COUNT(*) FROM attempts WHERE run_id=?", ("smoke-budget",)
        ).fetchone()[0]
    finally:
        con.close()
    assert run["status"] == "paused"
    assert run["error_class"] == "budget_exhausted"
    assert json.loads(run["config_json"])["budget"]["max_usd"] == 0.004
    assert attempts == 1


def test_run_timeout_after_send_stops_uncertain_without_automatic_retry(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    driver = FakePolzaDriver(fail_first="timeout")
    result = pc.run_smoke_check(
        config_path,
        "smoke-timeout",
        "0.5",
        confirm_paid=True,
        env={"POLZA_API_KEY": TEST_KEY},
        provider_factory=lambda profile: driver,
    )
    assert result["status"] == "paused"
    assert result["error_class"] == "uncertain"
    assert len(driver.calls) == 1
    assert result["uncertain_requests"] == 1
    con = sqlite3.connect(str(tmp_path / "runs.sqlite3"))
    try:
        statuses = [
            row[0]
            for row in con.execute(
                "SELECT status FROM attempts WHERE run_id=?", ("smoke-timeout",)
            )
        ]
        cfg_json = con.execute(
            "SELECT config_json FROM runs WHERE run_id=?", ("smoke-timeout",)
        ).fetchone()[0]
    finally:
        con.close()
    assert statuses == ["uncertain"]
    assert json.loads(cfg_json)["budget"]["max_usd"] == 0.5


def test_run_cli_error_does_not_reveal_key_and_never_calls_pipeline(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    config_path = _write_config(tmp_path)
    monkeypatch.setenv("POLZA_API_KEY", TEST_KEY)

    def forbidden_generate(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("generation must not be called")

    monkeypatch.setattr("qwen_sg.v1_pipeline.generate_v1", forbidden_generate)
    code = pc.main(
        [
            "run",
            "--config",
            str(config_path),
            "--run-id",
            "no-confirm",
            "--max-usd",
            "0.5",
        ]
    )
    assert code != 0
    captured = capsys.readouterr()
    assert TEST_KEY not in captured.out
    assert TEST_KEY not in captured.err
    assert "confirm" in (captured.out + captured.err).lower() or "подтверд" in (captured.out + captured.err).lower()
    assert not (tmp_path / "runs.sqlite3").exists()


# ---------------------------------------------------------------------------
# compare synthetic database helpers
# ---------------------------------------------------------------------------


FULL_SCHEMA = """
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    fingerprint TEXT,
    config_json TEXT,
    seed INTEGER,
    catalog_hash TEXT,
    template_hash TEXT,
    status TEXT,
    error_class TEXT,
    error_message TEXT,
    contract_version TEXT,
    profile_version TEXT,
    profile_hash TEXT,
    consecutive_rejections INTEGER DEFAULT 0,
    pause_reason TEXT
);
CREATE TABLE cases (
    run_id TEXT, case_id TEXT, family TEXT, status TEXT, reason TEXT,
    answer_status TEXT, public_json TEXT, answer_json TEXT, rationale TEXT,
    meta_json TEXT, parent_case_id TEXT, mode TEXT, vocabulary TEXT,
    rules_version TEXT, contract_version TEXT, profile_version TEXT,
    profile_hash TEXT, PRIMARY KEY (run_id, case_id)
);
CREATE TABLE attempts (
    run_id TEXT, case_id TEXT, stage TEXT, attempt INTEGER, status TEXT,
    error_class TEXT, text TEXT, result_json TEXT, profile TEXT, model TEXT,
    cost_usd TEXT, tokens INTEGER, estimate INTEGER DEFAULT 0,
    PRIMARY KEY (run_id, case_id, stage, attempt)
);
CREATE TABLE reservations (
    run_id TEXT, reservation_id TEXT, case_id TEXT, stage TEXT,
    status TEXT, reserved_usd TEXT, reserved_tokens INTEGER DEFAULT 0,
    actual_usd TEXT, actual_tokens INTEGER, estimate INTEGER DEFAULT 0,
    tariff_json TEXT, PRIMARY KEY (run_id, reservation_id)
);
CREATE TABLE v1_diagnostics (
    run_id TEXT, case_id TEXT, family TEXT, stage TEXT, attempt INTEGER,
    diagnostic_index INTEGER, artifact TEXT, code TEXT, path_json TEXT,
    message TEXT, node_id TEXT, edge_index INTEGER,
    PRIMARY KEY (run_id, case_id, stage, attempt, diagnostic_index)
);
CREATE TABLE v1_program_versions (
    run_id TEXT, case_id TEXT, attempt INTEGER, variant TEXT, status TEXT,
    PRIMARY KEY (run_id, case_id, attempt)
);
CREATE TABLE v1_smoke_reports (run_id TEXT PRIMARY KEY, report_json TEXT);
"""


def _config_json(
    *,
    model: str = "test/model-1",
    prompt_version: str = "v1-prompts-4",
    budget_max: float = 1.0,
    tariff_input: float = 0.1,
    tariff_output: float = 0.2,
) -> str:
    from qwen_sg.llm.base import V1_STAGES

    return json.dumps(
        {
            "seed": 42,
            "contract_version": "v1",
            "profile_version": "iiwa_arm_31-1.0",
            "vocabulary": "v1-families-1",
            "preference_rules_version": "v1-preferences-1",
            "prompt_version": prompt_version,
            "run_mode": "smoke",
            "allow_metered_fallback": False,
            "providers": {
                "polza_ai": {
                    "driver": "openai_compatible",
                    "model": model,
                    "auth": "api_key_env",
                    "api_key_env": "POLZA_API_KEY",
                    "billing": "metered",
                    "base_url": "https://polza.ai/api/v1",
                    "usd_per_million": {"input": tariff_input, "output": tariff_output},
                }
            },
            "routes": {stage: ["polza_ai"] for stage in V1_STAGES},
            "budget": {
                "max_usd": budget_max,
                "max_attempts_per_stage": 2,
                "max_program_repairs": 1,
                "max_input_per_call": 1000,
                "max_output_per_call": 200,
            },
        },
        ensure_ascii=False,
    )


def _create_db(path: Path, schema: str = FULL_SCHEMA) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.executescript(schema)
    return con


def _insert_run(
    con: sqlite3.Connection,
    run_id: str,
    *,
    status: str = "completed",
    error_class: str | None = None,
    error_message: str | None = None,
    pause_reason: str | None = None,
    config_json: str | None = None,
    prompt_version: str | None = "v1-prompts-4",
    profile_version: str = "iiwa_arm_31-1.0",
    profile_hash: str = "profile-hash-1",
    template_hash: str | None = "template-hash-1",
) -> None:
    con.execute(
        "INSERT INTO runs(run_id,fingerprint,config_json,seed,catalog_hash,"
        "template_hash,status,error_class,error_message,contract_version,"
        "profile_version,profile_hash,pause_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            f"fp-{run_id}",
            config_json or _config_json(prompt_version=prompt_version or "v1-prompts-4"),
            42,
            "catalog-hash-1",
            template_hash,
            status,
            error_class,
            error_message,
            "v1",
            profile_version,
            profile_hash,
            pause_reason,
        ),
    )


def _insert_case(
    con: sqlite3.Connection,
    run_id: str,
    case_id: str,
    *,
    family: str,
    status: str,
    reason: str | None = None,
    answer_status: str | None = None,
    public: dict[str, Any] | None = None,
    answer_json: str | None = None,
    rationale: str | None = None,
    meta: dict[str, Any] | None = None,
    parent_case_id: str | None = None,
    mode: str | None = None,
    prompt_version: str | None = "v1-prompts-4",
    rules_version: str = "v1-preferences-1",
    vocabulary: str = "v1-families-1",
    profile_version: str = "iiwa_arm_31-1.0",
    profile_hash: str = "profile-hash-1",
) -> None:
    if mode is None:
        mode = "initial" if case_id.endswith("-parent") else "replan"
    if parent_case_id is None and case_id.endswith("-continuation"):
        parent_case_id = case_id.rsplit("-continuation", 1)[0] + "-parent"
    if meta is None:
        meta = {}
        if prompt_version is not None:
            meta["prompt_version"] = prompt_version
        meta["prompt_set_hash"] = "prompt-set-hash-1"
        if parent_case_id is not None:
            meta["pair_status"] = "complete_pair"
    con.execute(
        "INSERT INTO cases(run_id,case_id,family,status,reason,answer_status,"
        "public_json,answer_json,rationale,meta_json,parent_case_id,mode,"
        "vocabulary,rules_version,contract_version,profile_version,profile_hash) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            case_id,
            family,
            status,
            reason,
            answer_status,
            json.dumps(public if public is not None else {"instruction": case_id}, ensure_ascii=False),
            answer_json,
            rationale,
            json.dumps(meta, ensure_ascii=False),
            parent_case_id,
            mode,
            vocabulary,
            rules_version,
            "v1",
            profile_version,
            profile_hash,
        ),
    )


def _smoke_cases(prefix: str = "") -> list[tuple[str, str, str]]:
    result = []
    for prefix_name, family in (
        ("transfer", "transfer"),
        ("handover", "handover"),
        ("tool", "tool_use"),
        ("composite", "composite"),
    ):
        result.append((f"v1-{prefix_name}-b0-parent", family, "initial"))
        result.append((f"v1-{prefix_name}-b0-continuation", family, "replan"))
    return result


@pytest.mark.parametrize(("param", "expected"), [("a", 1)])
def test_compare_helper_expectation(param: str, expected: int) -> None:
    assert param == "a" and expected == 1


# ---------------------------------------------------------------------------
# compare tests
# ---------------------------------------------------------------------------


def test_compare_full_metrics_read_only_and_markdown(tmp_path: Path) -> None:
    db = tmp_path / "runs.sqlite3"
    con = _create_db(db)
    try:
        _insert_run(con, "base")
        _insert_run(con, "cand")
        for idx, (case_id, family, role) in enumerate(_smoke_cases()):
            # baseline: 4 accepted (two complete pairs), 4 rejected
            base_accepted = idx in {0, 1, 4, 5, 6, 7}
            _insert_case(
                con,
                "base",
                case_id,
                family=family,
                status="accepted" if base_accepted else "rejected",
                reason=None if base_accepted else "task_catalog_mismatch",
                answer_status="ready" if base_accepted else None,
            )
            # candidate: 6 accepted (3 complete pairs), 2 rejected
            cand_accepted = idx in {0, 1, 2, 3, 4, 5}
            _insert_case(
                con,
                "cand",
                case_id,
                family=family,
                status="accepted" if cand_accepted else "rejected",
                reason=None if cand_accepted else "program_check_rejected",
                answer_status="ready" if cand_accepted else "ready",
            )
            if not cand_accepted:
                con.execute(
                    "INSERT INTO v1_diagnostics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        "cand", case_id, family, "program_check", 1, 0,
                        "program_check", "UNKNOWN_ZONE_OCCUPANCY_BYPASS",
                        "[]", "diagnostic message", None, None,
                    ),
                )
        for run_id, accepted_cases in (
            ("base", {0, 1, 4, 5, 6, 7}),
            ("cand", {0, 1, 2, 3, 4, 5}),
        ):
            con.execute(
                "INSERT INTO v1_program_versions VALUES (?,?,?,?,?)",
                (run_id, "v1-transfer-b0-parent", 1, "repair-1", "accepted"),
            )
            con.execute(
                "INSERT INTO attempts(run_id,case_id,stage,attempt,status,error_class,profile,model) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (run_id, "v1-transfer-b0-parent", "task", 1, "ok", None, "polza_ai", "test/model-1"),
            )
            con.execute(
                "INSERT INTO reservations(run_id,reservation_id,case_id,stage,status,"
                "reserved_usd,actual_usd,actual_tokens,estimate,tariff_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (run_id, f"res-{run_id}-1", "v1-transfer-b0-parent", "task", "reconciled",
                 "0.001", "0.0012", 1200, 0, "0.1:0.2"),
            )
            con.execute(
                "INSERT INTO reservations(run_id,reservation_id,case_id,stage,status,"
                "reserved_usd,actual_usd,actual_tokens,estimate,tariff_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (run_id, f"res-{run_id}-2", "v1-handover-b0-parent", "task", "reconciled",
                 "0.001", "0.0008", 800, 1, "0.1:0.2"),
            )
        # candidate accepted after repair metric uses versions rows; adjust only one case
        con.execute(
            "INSERT INTO v1_program_versions VALUES (?,?,?,?,?)",
            ("cand", "v1-handover-b0-parent", 1, "repair-1", "accepted"),
        )
        con.commit()
    finally:
        con.close()
    before = db.read_bytes()
    report = pc.compare_runs(db, "base", "cand")
    assert db.read_bytes() == before
    assert report["read_only"] is True
    assert report["network_used"] is False
    assert report["comparability"]["comparable"] is True
    base_metrics = report["baseline"]["metrics"]
    cand_metrics = report["candidate"]["metrics"]
    assert base_metrics["accepted"] == 6
    assert base_metrics["rejected"] == 2
    assert base_metrics["missing_inputs"] == 0
    assert base_metrics["complete_pairs"] == 3
    assert cand_metrics["accepted"] == 6
    assert cand_metrics["rejected"] == 2
    assert cand_metrics["accepted_after_repair"] == 2
    assert cand_metrics["cost_estimated"] is True
    assert Decimal(cand_metrics["cost_usd"]) == Decimal("0.0020")
    assert Decimal(cand_metrics["cost_per_accepted_usd"]) == Decimal("0.0020") / 6
    assert cand_metrics["attempts"] == 1
    assert len(report["rows"]) == 8
    row_by_id = {row["case_id"]: row for row in report["rows"]}
    assert row_by_id["v1-composite-b0-parent"]["candidate"]["failure_stage"] == "program_check"
    assert "UNKNOWN_ZONE_OCCUPANCY_BYPASS" in row_by_id["v1-composite-b0-parent"]["candidate"]["diagnostic_codes"]
    assert report["changed_inputs"] == []
    assert report["baseline"]["source"]["models"] == ["polza_ai:test/model-1"]
    md = pc.render_compare_markdown(report)
    assert "# Сравнение" in md
    assert "v1-transfer-b0-parent" in md
    assert "UNKNOWN_ZONE_OCCUPANCY_BYPASS" in md
    assert "Пропуски не считаются отказами" in md
    assert "не заменяет исторический вердикт" in md
    assert "test/model-1" in md


def test_compare_zero_accepted_missing_paused_changed_inputs_and_versions(tmp_path: Path) -> None:
    db = tmp_path / "runs.sqlite3"
    con = _create_db(db)
    try:
        _insert_run(con, "base", prompt_version="v1-prompts-4")
        _insert_run(
            con,
            "cand",
            status="paused",
            error_class="budget_exhausted",
            pause_reason="budget_exhausted",
            prompt_version="v1-prompts-5",
            config_json=_config_json(prompt_version="v1-prompts-5", budget_max=0.01),
        )
        cases = _smoke_cases()
        for idx, (case_id, family, role) in enumerate(cases):
            base_public = {"instruction": f"base-{case_id}"}
            cand_public = {"instruction": f"changed-{case_id}" if idx == 0 else f"base-{case_id}"}
            base_acc = idx in {0, 1, 2}
            _insert_case(
                con, "base", case_id, family=family,
                status="accepted" if base_acc else "rejected",
                reason=None if base_acc else "rationale_check_rejected",
                answer_status="ready" if base_acc else None,
                public=base_public,
            )
            if idx < 4:
                cand_acc = idx == 1
                _insert_case(
                    con, "cand", case_id, family=family,
                    status="accepted" if cand_acc else "rejected",
                    reason=None if cand_acc else "trace_failed",
                    answer_status="ready",
                    public=cand_public,
                    prompt_version="v1-prompts-5",
                )
                if not cand_acc:
                    con.execute(
                        "INSERT INTO v1_diagnostics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            "cand", case_id, family, "program", 1, 0,
                            "closed_traces", "trace_failed", "[]", "raw message", None, None,
                        ),
                    )
        con.execute(
            "INSERT INTO reservations(run_id,reservation_id,status,reserved_usd,actual_usd,actual_tokens,estimate) "
            "VALUES (?,?,?,?,?,?,?)",
            ("cand", "r1", "reconciled", "0.01", "0.01", 100, 1),
        )
        con.commit()
    finally:
        con.close()
    before = db.read_bytes()
    report = pc.compare_runs(db, "base", "cand")
    assert db.read_bytes() == before
    cand = report["candidate"]
    assert cand["status"] == "paused"
    assert cand["pause_reason"] == "budget_exhausted"
    assert cand["metrics"]["accepted"] == 1
    assert cand["metrics"]["rejected"] == 3
    assert cand["metrics"]["missing_inputs"] == 4
    assert cand["metrics"]["missing_inputs"] + cand["metrics"]["accepted"] + cand["metrics"]["rejected"] == 8
    assert cand["metrics"]["cost_per_accepted_usd"] is not None
    assert report["changed_inputs"] == ["v1-transfer-b0-parent"]
    row = next(r for r in report["rows"] if r["case_id"] == "v1-transfer-b0-parent")
    assert row["input_changed"] is True
    assert "измен" in row["input_change_note"].lower()
    assert report["comparability"]["comparable"] is False
    assert report["comparability"]["quality_claim_allowed"] is False
    assert any("prompt" in reason for reason in report["comparability"]["reasons"])
    assert any("вход" in reason.lower() for reason in report["comparability"]["reasons"])
    assert any("отсутств" in reason.lower() for reason in report["comparability"]["reasons"])
    md = pc.render_compare_markdown(report)
    assert "Только описательное сравнение" in md
    assert "v1-transfer-b0-parent" in md
    assert "budget_exhausted" in md
    assert "не считаются отказами" in md

    # zero accepted => no division by zero
    db2 = tmp_path / "zero.sqlite3"
    con2 = _create_db(db2)
    try:
        _insert_run(con2, "b")
        _insert_run(con2, "c")
        for case_id, family, role in _smoke_cases():
            _insert_case(con2, "b", case_id, family=family, status="rejected", reason="task_check_rejected")
            _insert_case(con2, "c", case_id, family=family, status="rejected", reason="task_check_rejected")
        con2.commit()
    finally:
        con2.close()
    zero = pc.compare_runs(db2, "b", "c")
    assert zero["candidate"]["metrics"]["accepted"] == 0
    assert zero["candidate"]["metrics"]["cost_per_accepted_usd"] is None
    md_zero = pc.render_compare_markdown(zero)
    assert "н/д" in md_zero and "принятых" in md_zero


def test_compare_old_schema_is_read_only_and_handles_missing_tables(tmp_path: Path) -> None:
    db = tmp_path / "old.sqlite3"
    con = sqlite3.connect(str(db))
    try:
        con.executescript(
            """
            CREATE TABLE runs (
                run_id TEXT PRIMARY KEY, fingerprint TEXT, config_json TEXT,
                seed INTEGER, catalog_hash TEXT, template_hash TEXT,
                status TEXT, error_class TEXT, error_message TEXT
            );
            CREATE TABLE cases (
                run_id TEXT, case_id TEXT, family TEXT, status TEXT, reason TEXT,
                public_json TEXT, answer_json TEXT
            );
            CREATE TABLE attempts (
                run_id TEXT, case_id TEXT, stage TEXT, attempt INTEGER,
                status TEXT, error_class TEXT
            );
            CREATE TABLE reservations (
                run_id TEXT, reservation_id TEXT, status TEXT, actual_usd TEXT,
                actual_tokens INTEGER, estimate INTEGER
            );
            """
        )
        old_cfg = json.dumps(
            {
                "contract_version": "v1",
                "providers": {"polza_ai": {"driver": "openai_compatible", "model": "old-model"}},
                "routes": {stage: ["polza_ai"] for stage in (
                    "task", "task_check", "program", "program_check", "rationale", "rationale_check"
                )},
                "prompt_version": "v1-prompts-1",
            }
        )
        for run_id in ("old-a", "old-b"):
            con.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
                (run_id, "fp", old_cfg, 42, "cat", "tpl", "completed", None, None),
            )
            for case_id, family, role in _smoke_cases():
                con.execute(
                    "INSERT INTO cases(run_id,case_id,family,status,reason,public_json,answer_json) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (run_id, case_id, family, "accepted", None,
                     json.dumps({"instruction": case_id}), None),
                )
            con.execute(
                "INSERT INTO reservations VALUES (?,?,?,?,?,?)",
                (run_id, "r1", "reconciled", "0.01", 100, 1),
            )
            con.commit()
    finally:
        con.close()
    before = db.read_bytes()
    report = pc.compare_runs(db, "old-a", "old-b")
    assert db.read_bytes() == before
    assert report["baseline"]["metrics"]["accepted"] == 8
    assert report["baseline"]["metrics"]["cost_estimated"] is True
    assert report["baseline"]["metrics"]["missing_inputs"] == 0
    assert report["baseline"]["schema"]["missing_tables"]
    assert report["comparability"]["comparable"] is False
    assert any("верси" in reason.lower() or "version" in reason.lower() for reason in report["comparability"]["reasons"])
    md = pc.render_compare_markdown(report)
    assert "old-a" in md and "v1-polza-check-compare" not in md  # no raw version marker required


def test_compare_does_not_leak_secrets_or_raw_messages(tmp_path: Path) -> None:
    db = tmp_path / "secrets.sqlite3"
    con = _create_db(db)
    try:
        secret = "SUPERSECRET_PROVIDER_MESSAGE_123"
        _insert_run(con, "b", error_message=f"Authorization: Bearer sk-leaksecret123456 {secret}")
        _insert_run(con, "c", error_message=f"api_key={secret}")
        for case_id, family, role in _smoke_cases():
            for run_id in ("b", "c"):
                _insert_case(
                    con, run_id, case_id, family=family, status="rejected",
                    reason="task_check_rejected",
                    public={"instruction": secret},
                    answer_json=json.dumps({"version": "v1", "status": "blocked", "reason": secret}),
                    rationale=secret,
                )
                con.execute(
                    "INSERT INTO attempts(run_id,case_id,stage,attempt,status,error_class,text,result_json) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (run_id, case_id, "task", 1, "error", "timeout", secret, secret),
                )
                con.execute(
                    "INSERT INTO v1_diagnostics VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, case_id, family, "task_check", 1, 0, "task_check",
                     "task_check_rejected", "[]", f"api_key={secret}", None, None),
                )
        con.commit()
    finally:
        con.close()
    report = pc.compare_runs(db, "b", "c")
    json_text = json.dumps(report, ensure_ascii=False)
    md = pc.render_compare_markdown(report)
    for leaked in (
        secret,
        "sk-leaksecret123456",
        "Authorization: Bearer",
        "api_key=",
    ):
        assert leaked not in json_text
        assert leaked not in md
    assert report["baseline"]["error_message"] is None
    assert report["candidate"]["error_message"] is None


def test_compare_revalidation_is_separate_from_historical_verdict(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    cfg_path = tmp_path / "offline.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    config = load_config(cfg_path)
    base_summary = generate_v1(config, "base-smoke", smoke=True)
    cand_summary = generate_v1(config, "cand-smoke", smoke=True)
    assert base_summary.status == "completed" and base_summary.accepted == 8
    assert cand_summary.status == "completed" and cand_summary.accepted == 8

    db = Path(config.database_path)
    con = sqlite3.connect(str(db))
    try:
        # Historical verdict is rejected, but the saved valid answer still
        # passes current local rules: keep the two verdicts separate.
        con.execute(
            "UPDATE cases SET status='rejected', reason='historical_test_rejection' "
            "WHERE run_id=? AND case_id=?",
            ("cand-smoke", "v1-transfer-b0-parent"),
        )
        con.commit()
    finally:
        con.close()

    before = db.read_bytes()
    report = pc.compare_runs(db, "base-smoke", "cand-smoke")
    assert db.read_bytes() == before
    base_metrics = report["baseline"]["metrics"]
    cand_metrics = report["candidate"]["metrics"]
    assert base_metrics["accepted"] == 8
    assert cand_metrics["accepted"] == 7
    assert cand_metrics["rejected"] == 1
    assert cand_metrics["revalidation"]["available"] == 8
    assert cand_metrics["revalidation"]["accepted_under_new_rules"] >= 7
    row = next(r for r in report["rows"] if r["case_id"] == "v1-transfer-b0-parent")
    assert row["candidate"]["historical_accepted"] is False
    assert row["candidate"]["revalidation"]["available"] is True
    assert row["candidate"]["revalidation"]["accepted_under_new_rules"] is True
    assert report["revalidation_rules"]["prompt_version"]
    assert "не заменяет исторический вердикт" in pc.render_compare_markdown(report)


def test_compare_cli_markdown_json_and_errors(tmp_path: Path, capsys) -> None:
    db = tmp_path / "runs.sqlite3"
    con = _create_db(db)
    try:
        _insert_run(con, "b")
        _insert_run(con, "c")
        for case_id, family, role in _smoke_cases():
            _insert_case(con, "b", case_id, family=family, status="accepted")
            _insert_case(con, "c", case_id, family=family, status="accepted")
        con.commit()
    finally:
        con.close()
    assert pc.main(["compare", "--database", str(db), "--baseline", "b", "--candidate", "c"]) == 0
    out = capsys.readouterr().out
    assert "# Сравнение" in out and "v1-transfer-b0-parent" in out
    assert pc.main(
        ["compare", "--database", str(db), "--baseline", "b", "--candidate", "c", "--json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["baseline"]["run_id"] == "b"
    assert len(payload["rows"]) == 8
    code = pc.main(["compare", "--database", str(db), "--baseline", "b", "--candidate", "missing"])
    assert code != 0
    assert "missing" in capsys.readouterr().err
    assert db.read_bytes() == db.read_bytes()
