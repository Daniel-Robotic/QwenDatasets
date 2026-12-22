from __future__ import annotations

import copy
import json
import os
import sqlite3
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from qwen_sg.budget import estimate_tokens
from qwen_sg.cleanup import (
    CleanupError,
    cleanup_old_runs,
    count_run_rows,
    table_names_with_run_id,
)
from qwen_sg.cli import app
from qwen_sg.config import Config, load_config
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.export import ExportError, export_v1_run
from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    canonical_json,
)
from qwen_sg.offline import offline_response_text
from qwen_sg.pipeline import run_status
from qwen_sg.store import Store
from qwen_sg.v1_catalog import get_vocabulary
from qwen_sg.v1_corpus import load_v1_vocabulary
from qwen_sg.v1_diagnostics import graph_report_diagnostics
from qwen_sg.v1_graph import node_outcomes, validate_graph
from qwen_sg.v1_limits import estimate_v1_request_tokens
from qwen_sg.v1_models import (
    V1ActionNode,
    V1MotionNode,
    V1ObserveNode,
    V1Ready,
    load_cube_example,
    parse_v1_public,
    validate_v1_data,
)
from qwen_sg.v1_pipeline import _v1_fingerprint, generate_v1, resume_v1
from qwen_sg.v1_planner import generate_task_v1, plan_answer_v1
from qwen_sg.v1_prompts import (
    PROGRAM_REPAIR_INSTRUCTION,
    PROMPT_VERSION,
    prompt_set_hash,
    prompt_template_hashes,
    render_program,
    render_program_repair,
    render_task,
    render_task_check,
)
from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
from qwen_sg.v1_smoke import V1_SMOKE_CASE_IDS
from qwen_sg.v1_task_compat import validate_task_compatibility

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures/improve_v1"
runner = CliRunner()


def _temp_config(tmp_path: Path, *, name: str = "config.yaml", **budget_updates) -> Config:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw.setdefault("budget", {}).update(budget_updates)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return load_config(path)


def _config_path(tmp_path: Path, *, name: str = "config.yaml", **updates) -> tuple[Path, Config]:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    for key, value in updates.items():
        if key == "budget":
            raw.setdefault("budget", {}).update(value)
        else:
            raw[key] = value
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path, load_config(path)


def _invalid_cube_answer() -> dict:
    answer = copy.deepcopy(load_cube_example().initial.answer.model_dump(mode="json"))
    answer["edges"].append(
        {"from": "approach", "on": "exploded", "priority": 50, "to": "help"}
    )
    return answer


class _HookedOfflineDriver(ProviderRunnable):
    def __init__(
        self,
        *,
        target: str | None = None,
        bad_program_count: int = 0,
        bad_program_answer: dict | None = None,
        timeout_program: bool = False,
        fail_smoke_tool_program: bool = False,
    ) -> None:
        self.target = target
        self.bad_program_count = bad_program_count
        self.bad_program_answer = bad_program_answer or _invalid_cube_answer()
        self.timeout_program = timeout_program
        self.fail_smoke_tool_program = fail_smoke_tool_program
        self.current_case: str | None = None
        self.calls: list[tuple[str | None, str]] = []
        self.program_counts: dict[str, int] = {}

    async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
        self.calls.append((self.current_case, request.stage))
        if request.stage == "program":
            case_id = self.current_case or ""
            count = self.program_counts.get(case_id, 0) + 1
            self.program_counts[case_id] = count
            if self.target is not None and case_id == self.target:
                if self.timeout_program:
                    raise ProviderError(
                        "timeout",
                        "simulated timeout after send",
                        provider="offline",
                        model="fake",
                        profile="offline",
                    )
                if count <= self.bad_program_count:
                    return ProviderResult(
                        text=canonical_json(self.bad_program_answer),
                        provider="offline",
                        model="fake",
                        profile="offline",
                    )
            if self.fail_smoke_tool_program and case_id.startswith("v1-tool-b0"):
                return ProviderResult(
                    text=canonical_json(self.bad_program_answer),
                    provider="offline",
                    model="fake",
                    profile="offline",
                )
        return ProviderResult(
            text=offline_response_text(request),
            provider="offline",
            model="offline-fixture",
            profile="offline",
        )


def _hook_driver(driver: _HookedOfflineDriver):
    def before_send(case_id: str, stage: str, attempt: int) -> None:
        driver.current_case = case_id

    return DispatchHooks(before_send=before_send)


# ---------------------------------------------------------------------------
# 1.1/1.2 fixtures, vocabulary and timeout checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("invalid_outcome.json", "INVALID_OUTCOME"),
        ("uncovered_outcome.json", "UNCOVERED_OUTCOME"),
        ("invalid_exhausted_target.json", "INVALID_EXHAUSTED_TARGET"),
        ("action_not_in_catalog.json", "ACTION_NOT_IN_CATALOG"),
        ("goal_mismatch.json", "GOAL_OWNER_MISMATCH"),
    ],
)
def test_graph_violation_fixtures_are_independent_and_detectable(
    filename: str, expected: str
) -> None:
    data = json.loads((FIX / "graph" / filename).read_text(encoding="utf-8"))
    public = parse_v1_public(data["public"])
    answer = validate_v1_data(data["answer"])
    assert isinstance(answer, V1Ready)
    report = validate_graph(answer, public)
    assert not report.valid
    assert report.has(expected)
    records = graph_report_diagnostics(
        case_id="fixture",
        family="transfer",
        stage="program",
        attempt=1,
        report=report,
    )
    assert records and records[0].code in expected
    assert "case_id" not in data["public"]


def test_tool_use_fixtures_and_manual_swap_contract() -> None:
    mismatch = json.loads(
        (FIX / "tool_use/marker_task_mismatch.json").read_text(encoding="utf-8")
    )
    public_bad = parse_v1_public(mismatch["public"])
    report_bad = validate_task_compatibility(public_bad, allowed_family="tool_use")
    assert not report_bad.ok
    assert any(i.code == "task_catalog_mismatch" for i in report_bad.issues)
    continuation = json.loads(
        (FIX / "tool_use/continuation_manual_swap.json").read_text(encoding="utf-8")
    )
    public_cont = parse_v1_public(continuation["public"])
    report_cont = validate_task_compatibility(public_cont, allowed_family="tool_use")
    assert report_cont.ok, report_cont.issues
    assert report_cont.continuation_checked is True
    assert "confirmed_replacement" in report_cont.confirmed_changes
    assert report_cont.required_tool_changes
    assert all(report_cont.change_permitted.values())
    answer = plan_answer_v1(public_cont)
    assert isinstance(answer, V1Ready)
    assert validate_graph(answer, public_cont).valid
    actions = {(n.action, getattr(n, "target", None)) for n in answer.nodes if hasattr(n, "action")}
    assert ("change_tool", report_cont.required_tool_changes[0]) in actions
    assert any(n.type == "operator" for n in answer.nodes)
    # Confirmation/selection is not installation: without a permitted change
    # path the planner returns blocked instead of assuming the swap.
    raw_no_swap = copy.deepcopy(continuation["public"])
    target_tool = report_cont.required_tool_changes[0]
    for tool in raw_no_swap["tools"]:
        if tool["id"] == target_tool:
            tool.pop("change_method", None)
    no_swap = parse_v1_public(raw_no_swap)
    blocked = plan_answer_v1(no_swap)
    assert blocked.status == "blocked"


def test_timeout_inheritance_tool_linear_and_outcome_vocabulary() -> None:
    cfg = _temp_config(tmp_path=Path("/tmp"), name="timeout.yaml", request_timeout_seconds=300)
    assert cfg.providers["offline"].timeout_seconds == 300
    raw = yaml.safe_load((ROOT / "configs/v1_api_key.yaml").read_text(encoding="utf-8"))
    raw["providers"]["polza_ai"].pop("timeout_seconds", None)
    raw["budget"]["request_timeout_seconds"] = 300
    path = Path("/tmp") / "polza-timeout-check.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    api_cfg = load_config(path)
    assert api_cfg.providers["polza_ai"].timeout_seconds == 300
    path.unlink(missing_ok=True)

    tool = next(
        s for s in build_v1_pilot_scenarios() if s.id == "v1-tool-b0-parent"
    )
    assert tool.public.requirements.linear == []

    vocab = get_vocabulary("v1-families-1")
    payload = vocab.public_payload()
    assert node_outcomes(
        V1MotionNode.model_validate(
            {
                "id": "m", "type": "motion", "action": "approach",
                "target": "cube_1", "goal_type": "pose",
                "goal_ref": "cube_1.above",
                "pipeline": "pilz_industrial_motion_planner", "planner": "PTP",
            }
        ),
        None,
        vocab,
    ) == tuple(payload["operations"]["approach"]["outcomes"])
    for op_id, spec in vocab.operations.items():
        if spec.kind == "motion":
            node = V1MotionNode.model_validate(
                {
                    "id": "m", "type": "motion", "action": op_id,
                    "target": "cube_1", "goal_type": "pose",
                    "goal_ref": "cube_1.above",
                    "pipeline": "pilz_industrial_motion_planner", "planner": "PTP",
                }
            )
        elif spec.kind == "observe":
            node = V1ObserveNode.model_validate(
                {"id": "o", "type": "observe", "action": op_id}
            )
        else:
            node = V1ActionNode.model_validate(
                {"id": "a", "type": "action", "action": op_id, "target": "cube_1"}
            )
        assert node_outcomes(node, None, vocab) == tuple(payload["operations"][op_id]["outcomes"])


# ---------------------------------------------------------------------------
# 1.3 diagnostics and status aggregation
# ---------------------------------------------------------------------------


def test_diagnostics_repeated_codes_full_details_versions_and_redaction(tmp_path: Path) -> None:
    config = _temp_config(tmp_path)
    store = Store(config.database_path)
    try:
        store.create_or_verify_run(
            "diag-run",
            fingerprint="fp",
            config_json=config.config_json(),
            seed=42,
            catalog_hash="cat",
            template_hash="tpl",
            contract_version="v1",
            profile_version="iiwa_arm_31-1.0",
            profile_hash="ph",
        )
        bad_issue = {
            "case_id": "diag-case",
            "family": "transfer",
            "stage": "program",
            "attempt": 1,
            "artifact": "graph_static",
            "code": "INVALID_OUTCOME",
            "path": ["edges", 0, "on"],
            "message": "sk-secret-leak token=abc123 Bearer sk-bearer-xyz",
        }
        records = []
        for i in range(6):
            item = copy.deepcopy(bad_issue)
            item["path"] = ["edges", i, "on"]
            records.append(item)
        other = copy.deepcopy(bad_issue)
        other.update({"code": "UNCOVERED_OUTCOME", "path": ["nodes", 1], "message": "missing outcome"})
        records.append(other)
        store.save_v1_diagnostics("diag-run", "diag-case", "program", 1, records)
        store.save_v1_diagnostics(
            "diag-run",
            "diag-case",
            "program",
            2,
            [
                {
                    "case_id": "diag-case",
                    "family": "transfer",
                    "stage": "program",
                    "attempt": 2,
                    "artifact": "graph_static",
                    "code": "UNREACHABLE_NODE",
                    "path": ["nodes", 9],
                    "message": "final failure",
                }
            ],
        )
    finally:
        store.close()
    report = run_status("diag-run", database_path=config.database_path)
    summary = report.diagnostic_summary
    assert summary["by_code"] == {
        "INVALID_OUTCOME": 1,
        "UNCOVERED_OUTCOME": 1,
        "UNREACHABLE_NODE": 1,
    }
    assert summary["by_stage"]["program"]["INVALID_OUTCOME"] == 1
    assert summary["by_family"]["transfer"]["UNCOVERED_OUTCOME"] == 1
    assert summary["initial_by_code"]["INVALID_OUTCOME"] == 1
    assert "INVALID_OUTCOME" not in summary["final_by_code"]
    assert summary["final_by_code"]["UNREACHABLE_NODE"] == 1
    details = report.diagnostic_details
    assert len(details) == 8
    first_version = [d for d in details if d["attempt"] == 1]
    assert len(first_version) == 7
    assert sum(1 for d in first_version if d["code"] == "INVALID_OUTCOME") == 6
    assert all(d["version_role"] == "initial" and not d["is_final"] for d in first_version)
    final = [d for d in details if d["attempt"] == 2]
    assert final and final[0]["version_role"] == "final" and final[0]["is_final"]
    dumped = report.model_dump_json()
    assert "sk-secret-leak" not in dumped
    assert "sk-bearer-xyz" not in dumped
    assert "token=abc123" not in dumped
    assert "[REDACTED]" in dumped
    assert first_version[0]["path"] == ["edges", 0, "on"]


# ---------------------------------------------------------------------------
# 2. Task compatibility, examples and prompt version
# ---------------------------------------------------------------------------


def test_task_compatibility_allows_blocked_clarification_and_continuation() -> None:
    scenarios = {s.id: s for s in build_v1_pilot_scenarios()}
    for case_id in (
        "v1-blocked-b0",
        "v1-blocked-b4",
        "v1-clarification-b0",
        "v1-tool-b0-continuation",
        "v1-transfer-b0-continuation",
    ):
        scenario = scenarios[case_id]
        report = validate_task_compatibility(
            scenario.public, allowed_family=scenario.family
        )
        assert report.ok, (case_id, report.issues)
    tool_cont = validate_task_compatibility(
        scenarios["v1-tool-b0-continuation"].public,
        allowed_family="tool_use",
    )
    assert tool_cont.continuation_checked and tool_cont.required_tool_changes
    for scenario in scenarios.values():
        assert validate_task_compatibility(
            scenario.public, allowed_family=scenario.family
        ).ok, scenario.id


def test_program_prompt_examples_validated_and_new_version() -> None:
    assert PROMPT_VERSION == "v1-prompts-7"
    assert "program:repair-direct" in prompt_template_hashes()
    assert prompt_set_hash() == prompt_set_hash()
    from qwen_sg.llm.base import canonical_json
    from qwen_sg.v1_examples import (
        EXAMPLE_FAMILIES,
        example_payload_for_family,
        load_verified_examples,
    )
    example = load_cube_example()
    for scenario in build_v1_pilot_scenarios():
        if scenario.family == "tool_use" and scenario.mode == "initial":
            tool_public = scenario.public
            break
    messages = render_program(tool_public)
    system = messages[0].content
    payload = example_payload_for_family("tool_use")
    assert payload["family"] == "tool_use"
    assert canonical_json(payload) in system
    answer = validate_v1_data(payload["answer"])
    assert isinstance(answer, V1Ready)
    assert validate_graph(answer, parse_v1_public(payload["public"])).valid
    assert "expected_terminal" not in system
    assert "group_id" not in system
    assert "hidden_checks" not in system

    verified = load_verified_examples()
    assert set(verified) == set(EXAMPLE_FAMILIES)
    for family in EXAMPLE_FAMILIES:
        item = verified[family]
        assert validate_graph(item["answer"], item["public"]).valid
        # Every example passes the same structural checks as a model answer;
        # mutating action/outcome/cycle/exhausted_to must fail validation.
        raw = copy.deepcopy(item["answer_dict"])
        raw["edges"].append(
            {"from": raw["nodes"][0]["id"], "on": "exploded", "priority": 1, "to": raw["nodes"][-1]["id"]}
        )
        bad = validate_v1_data(raw)
        assert isinstance(bad, V1Ready)
        assert not validate_graph(bad, item["public"]).valid

    transfer = verified["transfer"]
    transfer_raw = copy.deepcopy(transfer["answer_dict"])

    def graph_codes(raw_mutated: dict) -> list[str]:
        report = validate_graph(
            validate_v1_data(raw_mutated), transfer["public"]
        )
        return [issue.code for issue in report.issues]

    action_node = next(n for n in transfer_raw["nodes"] if n["type"] == "action")
    raw_action = copy.deepcopy(transfer_raw)
    {n["id"]: n for n in raw_action["nodes"]}[action_node["id"]]["action"] = "unknown_operation"
    assert any(
        code in {"ACTION_NOT_IN_CATALOG", "UNKNOWN_ACTION"}
        for code in graph_codes(raw_action)
    )
    raw_uncovered = copy.deepcopy(transfer_raw)
    del raw_uncovered["edges"][0]
    assert "UNCOVERED_OUTCOME" in graph_codes(raw_uncovered)
    raw_exhausted = copy.deepcopy(transfer_raw)
    next(e for e in raw_exhausted["edges"] if "exhausted_to" in e)["exhausted_to"] = "ok"
    assert "INVALID_EXHAUSTED_TARGET" in graph_codes(raw_exhausted)
    raw_owner = copy.deepcopy(transfer_raw)
    carry = next(n for n in raw_owner["nodes"] if n.get("action") == "transfer")
    other_id = next(
        z.id for z in transfer["public"].scene.zones if z.id != carry["target"]
    )
    carry["target"] = other_id
    assert "GOAL_OWNER_MISMATCH" in graph_codes(raw_owner)
    raw_purpose = copy.deepcopy(transfer_raw)
    approach = next(n for n in raw_purpose["nodes"] if n.get("action") == "approach")
    approach["action"] = "descend" if approach["action"] != "descend" else "approach"
    assert "GOAL_PURPOSE_MISMATCH" in graph_codes(raw_purpose)
    raw_cycle = copy.deepcopy(transfer_raw)
    for cycle_edge in raw_cycle["edges"]:
        if (cycle_edge.get("from") == "again" and cycle_edge.get("to") == "approach") or (
            cycle_edge.get("from") == "up" and cycle_edge.get("to") == "again"
        ):
            cycle_edge.pop("max_visits", None)
            cycle_edge.pop("exhausted_to", None)
    assert "UNBOUNDED_CYCLE" in graph_codes(raw_cycle)
    # Repair prompt contains only public input, previous answer and diagnostics.
    invalid = _invalid_cube_answer()
    diag = [{"code": "INVALID_OUTCOME", "path": ["edges", 0, "on"], "message": "bad"}]
    repair_messages = render_program_repair(
        example.initial.public, invalid, diag, vocabulary=get_vocabulary("v1-families-1")
    )
    assert PROGRAM_REPAIR_INSTRUCTION in repair_messages[0].content
    user = json.loads(repair_messages[1].content)
    assert set(user) == {"public_input", "previous_answer", "diagnostics"}
    assert user["diagnostics"] == diag
    assert "expected_terminal" not in repair_messages[1].content
    assert "hidden_checks" not in repair_messages[1].content


def test_task_catalog_mismatch_rejected_before_program(tmp_path: Path) -> None:
    config = _temp_config(tmp_path, max_attempts_per_stage=2, max_program_repairs=1)
    target = "v1-tool-b0-parent"
    driver = _HookedOfflineDriver(target=target)
    original = driver.ainvoke

    async def wrong_task(request: StageRequest, config=None, **kwargs):
        if self_case["current"] == target and request.stage == "task":
            return ProviderResult(
                text=json.dumps({"instruction": "Перенеси деталь в зону T1."}, ensure_ascii=False),
                provider="offline",
                model="fake",
                profile="offline",
            )
        return await original(request, config=config, **kwargs)

    self_case = {"current": None}

    def hook(case_id: str, stage: str, attempt: int) -> None:
        self_case["current"] = case_id
        driver.current_case = case_id

    driver.ainvoke = wrong_task  # type: ignore[method-assign]
    summary = generate_v1(
        config,
        "task-mismatch",
        provider_factory=lambda profile: driver,
        hooks=DispatchHooks(before_send=hook),
    )
    assert summary.status == "completed"
    assert summary.accepted == 59 and summary.rejected == 1
    assert driver.program_counts.get(target, 0) == 0
    store = Store(config.database_path)
    try:
        row = store.get_case("task-mismatch", target)
        assert row is not None and row["reason"] == "task_catalog_mismatch"
        diags = store.v1_diagnostics_for_case("task-mismatch", target)
        assert diags and diags[0]["code"] == "task_catalog_mismatch"
        assert diags[0]["stage"] == "task_check"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Limits, repair, pause, interruption
# ---------------------------------------------------------------------------


def test_repair_config_validation_and_fingerprint(tmp_path: Path) -> None:
    config = _temp_config(tmp_path)
    assert config.budget.max_program_repairs == 0
    assert config.budget.pause_after_rejections == 0
    with pytest.raises(ValueError):
        Config.model_validate(
            {
                **config.model_dump(mode="python"),
                "budget": {**config.budget.model_dump(mode="python"), "max_attempts_per_stage": 1, "max_program_repairs": 1},
            }
        )
    quiet = config.model_copy(
        update={"budget": config.budget.model_copy(update={"max_attempts_per_stage": 2, "max_program_repairs": 1})}
    )
    quotas = __import__("qwen_sg.v1_corpus", fromlist=["v1_pilot_quotas"]).v1_pilot_quotas(60, config=quiet)
    vocab, _ = __import__("qwen_sg.v1_corpus", fromlist=["load_v1_vocabulary"]).load_v1_vocabulary(quiet)
    catalog = __import__("qwen_sg.v1_pipeline", fromlist=["_catalog_hash"])._catalog_hash(vocab.public_payload(), quiet)
    fp_repair = _v1_fingerprint(quiet, catalog_hash=catalog, quotas=quotas)
    fp_zero = _v1_fingerprint(config, catalog_hash=catalog, quotas=quotas)
    assert fp_repair != fp_zero
    smoke_cfg = config.model_copy(update={"run_mode": "smoke"})
    fp_smoke = _v1_fingerprint(
        smoke_cfg, catalog_hash=catalog, quotas=quotas, sample_ids=list(V1_SMOKE_CASE_IDS)
    )
    assert fp_smoke != fp_zero
    raw = config.model_dump(mode="python")
    raw["contract_version"] = "sg-1"
    raw["routes"] = {k: v for k, v in raw["routes"].items() if k in {"task", "task_check", "program", "rationale", "rationale_check"}}
    raw["providers"] = {"offline": {"driver": "offline", "auth": "none", "billing": "local", "model": "x"}}
    raw["routes"] = {k: ["offline"] for k in raw["routes"]}
    raw["budget"]["max_program_repairs"] = 1
    with pytest.raises(ValueError):
        Config.model_validate(raw)


def test_successful_repair_saves_versions_diagnostics_and_exports_only_accepted(
    tmp_path: Path,
) -> None:
    config = _temp_config(
        tmp_path, max_attempts_per_stage=2, max_program_repairs=1
    )
    target = "v1-transfer-b0-parent"
    driver = _HookedOfflineDriver(target=target, bad_program_count=1)
    summary = generate_v1(
        config,
        "repair-ok",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.status == "completed"
    assert summary.accepted == 60 and summary.rejected == 0
    assert summary.first_attempt_accepted == 59
    assert summary.accepted_after_repair == 1
    assert summary.repair_count == 1
    assert driver.program_counts[target] == 2
    calls = [(c, s) for c, s in driver.calls if c == target]
    assert sum(1 for _, s in calls if s == "task") == 1
    assert sum(1 for _, s in calls if s == "task_check") == 1
    store = Store(config.database_path)
    try:
        versions = store.v1_program_versions_for_case("repair-ok", target)
        assert [v["variant"] for v in versions] == ["direct", "repair-1"]
        assert versions[0]["status"] == "graph_invalid"
        assert versions[1]["status"] == "accepted"
        assert versions[1]["verification"]["selected"] is True
        assert versions[0]["cost_usd"] is not None and versions[1]["cost_usd"] is not None
        diags = store.v1_diagnostics_for_case("repair-ok", target)
        assert diags and all(d["attempt"] == 1 for d in diags)
        assert any(d["code"] == "INVALID_OUTCOME" for d in diags)
        snapshots = store.v1_prompt_snapshots_for_case("repair-ok", target)
        program_variants = {s["variant"] for s in snapshots if s["role"] == "program"}
        assert {"direct", "repair-1"} <= program_variants
        repair_snapshot = next(
            s for s in snapshots if s["role"] == "program" and s["variant"] == "repair-1"
        )
        assert "expected_terminal" not in repair_snapshot["payload_json"]
        assert "cube-fixture" not in repair_snapshot["payload_json"]
    finally:
        store.close()
    detail = [d for d in summary.diagnostic_details if d["case_id"] == target and d["stage"] == "program"]
    assert detail and detail[0]["is_initial"] and not detail[0]["is_final"]
    out = tmp_path / "export"
    manifest = export_v1_run("repair-ok", out, database_path=config.database_path)
    assert manifest.unique_cases == 60
    exported_text = ""
    for path in out.rglob("*.jsonl"):
        exported_text += path.read_text(encoding="utf-8")
    assert "exploded" not in exported_text


def test_failed_repair_stops_after_limit_and_keeps_both_diagnostics(tmp_path: Path) -> None:
    config = _temp_config(
        tmp_path,
        max_attempts_per_stage=2,
        max_program_repairs=1,
        pause_after_rejections=2,
    )
    target = "v1-transfer-b0-parent"
    driver = _HookedOfflineDriver(target=target, bad_program_count=5)
    summary = generate_v1(
        config,
        "repair-fail",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.status == "completed"
    assert summary.accepted == 59 and summary.rejected == 1
    assert driver.program_counts[target] == 2
    assert summary.repair_count == 1
    assert summary.accepted_after_repair == 0
    store = Store(config.database_path)
    try:
        row = store.get_case("repair-fail", target)
        assert row is not None and row["reason"].startswith("graph_invalid_after_repair:")
        versions = store.v1_program_versions_for_case("repair-fail", target)
        assert [v["status"] for v in versions] == ["graph_invalid", "graph_invalid"]
        diags = store.v1_diagnostics_for_case("repair-fail", target)
        assert {d["attempt"] for d in diags} == {1, 2}
    finally:
        store.close()
    summary_diag = summary.diagnostic_summary
    assert summary_diag["initial_by_code"]["INVALID_OUTCOME"] == 1
    assert summary_diag["final_by_code"]["INVALID_OUTCOME"] == 1


def test_repair_disabled_by_default_and_hidden_causes_never_repair(tmp_path: Path) -> None:
    config = _temp_config(tmp_path, max_attempts_per_stage=3, max_program_repairs=0)
    target = "v1-transfer-b0-parent"
    driver = _HookedOfflineDriver(target=target, bad_program_count=5)
    summary = generate_v1(
        config,
        "no-repair",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.accepted == 59 and summary.rejected == 1
    assert driver.program_counts[target] == 1
    assert summary.repair_count == 0
    store = Store(config.database_path)
    try:
        assert len(store.v1_program_versions_for_case("no-repair", target)) == 1
        assert store.get_case("no-repair", target)["reason"].startswith("graph_invalid:")
    finally:
        store.close()

    for name, answer in (
        ("status-mismatch", {"version": "v1", "status": "blocked", "reason": "wrong"}),
        ("trace-failed", None),
    ):
        sub = tmp_path / name
        sub.mkdir()
        cfg = _temp_config(sub, max_attempts_per_stage=2, max_program_repairs=1)
        if answer is None:
            driver = _HookedOfflineDriver(target=target, bad_program_count=1)
            driver.bad_program_answer = {
                "version": "v1",
                "status": "ready",
                "entry": "help",
                "nodes": [{"id": "help", "type": "operator", "reason": "forced"}],
                "edges": [],
            }
        else:
            driver = _HookedOfflineDriver(target=target, bad_program_count=1)
            driver.bad_program_answer = answer
        scenarios = build_v1_pilot_scenarios(cfg.seed)
        if answer is None:
            for idx, item in enumerate(scenarios):
                if item.id == target:
                    scenarios[idx] = item.model_copy(update={"open_events": []})
        summary = generate_v1(
            cfg,
            f"hidden-{name}",
            scenarios=scenarios,
            provider_factory=lambda profile, active=driver: active,
            hooks=_hook_driver(driver),
        )
        assert driver.program_counts[target] == 1
        assert summary.repair_count == 0
        store = Store(cfg.database_path)
        try:
            row = store.get_case(f"hidden-{name}", target)
            assert row is not None
            if name == "status-mismatch":
                assert row["reason"] == "answer_status_mismatch"
            else:
                assert row["reason"].startswith("trace_failed:")
        finally:
            store.close()


def test_repair_context_overflow_rejected_without_second_request(tmp_path: Path) -> None:
    target = "v1-transfer-b0-parent"
    base_config = _temp_config(tmp_path)
    scenario = next(
        s for s in build_v1_pilot_scenarios() if s.id == target
    )
    public = scenario.public
    fields = {
        "scene": public.public_dict()["scene"],
        "robot": public.public_dict()["robot"],
        "tools": public.public_dict()["tools"],
        "requirements": public.public_dict()["requirements"],
        "catalog": public.public_dict()["catalog"],
        "goal": {
            "family": "transfer",
            "goals": public.public_dict()["catalog"]["goals"],
            "mark_points": [],
            "requirements": public.public_dict()["requirements"],
        },
        "allowed_goal_family": "transfer",
        "language": "ru",
        "style": "natural",
    }
    instruction = generate_task_v1(fields)["instruction"]
    case_public = parse_v1_public({**public.public_dict(), "instruction": instruction})
    vocab, _ = load_v1_vocabulary(base_config)
    reqs = [
        StageRequest(stage="task", messages=render_task(fields)),
        StageRequest(
            stage="task_check",
            messages=render_task_check(
                fields, instruction, catalog=case_public.catalog.model_dump(mode="json")
            ),
        ),
        StageRequest(
            stage="program",
            messages=render_program(case_public, vocabulary=vocab),
        ),
    ]
    pre_max = max(estimate_v1_request_tokens(r.messages) for r in reqs)
    bad = _invalid_cube_answer()
    repair_req = StageRequest(
        stage="program",
        messages=render_program_repair(
            case_public,
            bad,
            [{"code": "INVALID_OUTCOME", "path": ["edges", 0, "on"], "message": "bad"}],
            vocabulary=vocab,
        ),
    )
    repair_est = estimate_v1_request_tokens(repair_req.messages)
    max_regular = pre_max
    for pilot_scenario in build_v1_pilot_scenarios():
        max_regular = max(
            max_regular,
            estimate_v1_request_tokens(
                render_program(pilot_scenario.public, vocabulary=vocab)
            ),
        )
    reserve = 8192
    assert repair_est > max_regular
    config = _temp_config(
        tmp_path,
        max_attempts_per_stage=2,
        max_program_repairs=1,
        max_input_per_call=max_regular + reserve + 1,
    )
    driver = _HookedOfflineDriver(target=target, bad_program_count=5)
    summary = generate_v1(
        config,
        "repair-overflow",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.status == "completed"
    assert driver.program_counts[target] == 1
    assert summary.accepted == 59 and summary.rejected == 1
    store = Store(config.database_path)
    try:
        row = store.get_case("repair-overflow", target)
        assert row is not None and row["reason"] == "repair_context_overflow"
        diags = store.v1_diagnostics_for_case("repair-overflow", target)
        assert any(d["code"] == "repair_context_overflow" for d in diags)
    finally:
        store.close()


def test_repair_budget_unavailable_pauses_before_send(tmp_path: Path) -> None:
    target = "v1-transfer-b0-parent"
    scenario = next(s for s in build_v1_pilot_scenarios() if s.id == target)
    public = scenario.public
    fields = {
        "scene": public.public_dict()["scene"],
        "robot": public.public_dict()["robot"],
        "tools": public.public_dict()["tools"],
        "requirements": public.public_dict()["requirements"],
        "catalog": public.public_dict()["catalog"],
        "goal": {
            "family": "transfer",
            "goals": public.public_dict()["catalog"]["goals"],
            "mark_points": public.public_dict()["catalog"].get("mark_points") or [],
            "requirements": public.public_dict()["requirements"],
        },
        "allowed_goal_family": "transfer",
        "language": "ru",
        "style": "natural_operator_request",
    }
    instruction = generate_task_v1(fields)["instruction"]
    case_public = parse_v1_public({**public.public_dict(), "instruction": instruction})
    base = _temp_config(tmp_path, max_attempts_per_stage=2, max_program_repairs=1)
    vocab, _ = load_v1_vocabulary(base)
    profile = base.providers["offline"]
    reqs = [
        StageRequest(stage="task", messages=render_task(fields)),
        StageRequest(
            stage="task_check",
            messages=render_task_check(
                fields, instruction, catalog=case_public.catalog.model_dump(mode="json")
            ),
        ),
        StageRequest(
            stage="program", messages=render_program(case_public, vocabulary=vocab)
        ),
    ]
    total = sum(
        estimate_tokens(req, profile, base.budget).total_tokens for req in reqs
    )
    config = _temp_config(
        tmp_path,
        max_attempts_per_stage=2,
        max_program_repairs=1,
        max_total_tokens=total + 50,
    )
    driver = _HookedOfflineDriver(target=target, bad_program_count=5)
    summary = generate_v1(
        config,
        "repair-budget",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.status == "paused"
    assert summary.error_class == "budget_exhausted"
    assert summary.pause_reason == "budget_exhausted"
    assert driver.program_counts[target] == 1


def test_consecutive_rejections_pause_and_explicit_resume_resets_counter(
    tmp_path: Path,
) -> None:
    config = _temp_config(
        tmp_path,
        max_attempts_per_stage=2,
        max_program_repairs=0,
        pause_after_rejections=5,
    )
    driver = _HookedOfflineDriver(target="__none__", bad_program_count=5)
    original = driver.ainvoke

    async def fail_first_five(request: StageRequest, config=None, **kwargs):
        if request.stage == "program":
            case_id = driver.current_case or ""
            count = driver.program_counts.get(case_id, 0) + 1
            driver.program_counts[case_id] = count
            if case_id in first_ids:
                return ProviderResult(
                    text=canonical_json(_invalid_cube_answer()),
                    provider="offline",
                    model="fake",
                    profile="offline",
                )
        return await original(request, config=config, **kwargs)

    first_ids = {
        "v1-transfer-b0-parent",
        "v1-transfer-b0-continuation",
        "v1-handover-b0-parent",
        "v1-handover-b0-continuation",
        "v1-tool-b0-parent",
    }
    driver.ainvoke = fail_first_five  # type: ignore[method-assign]
    summary = generate_v1(
        config,
        "pause-run",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.status == "paused"
    assert summary.error_class == "consecutive_rejections"
    assert summary.pause_reason == "consecutive_rejections"
    assert summary.accepted == 0 and summary.rejected == 5
    assert summary.consecutive_rejections == 5
    assert not any(case_id == "v1-tool-b0-continuation" for case_id, _ in driver.calls)
    store = Store(config.database_path)
    try:
        events = store.v1_events_for_run("pause-run")
        assert any(e["kind"] == "paused_consecutive_rejections" for e in events)
        assert store.get_run("pause-run")["status"] == "paused"
    finally:
        store.close()

    resume_driver = _HookedOfflineDriver()
    resumed = resume_v1(
        config,
        "pause-run",
        database_path=config.database_path,
        provider_factory=lambda profile: resume_driver,
        hooks=_hook_driver(resume_driver),
    )
    assert resumed.status == "completed"
    assert resumed.rejected == 5 and resumed.accepted == 55
    touched = {case_id for case_id, _ in resume_driver.calls if case_id}
    assert not (touched & first_ids)
    store = Store(config.database_path)
    try:
        events = store.v1_events_for_run("pause-run")
        assert any(e["kind"] == "resume_after_consecutive_rejections" for e in events)
        assert store.get_consecutive_rejections("pause-run") < 5
    finally:
        store.close()


def test_v1_interrupt_before_and_after_send_uncertain_and_no_duplicate(
    tmp_path: Path,
) -> None:
    config = _temp_config(tmp_path, max_attempts_per_stage=2, max_program_repairs=0)
    target = "v1-transfer-b0-parent"
    before_calls = {"hit": False}

    def before_send(case_id: str, stage: str, attempt: int) -> None:
        if case_id == target and stage == "program" and not before_calls["hit"]:
            before_calls["hit"] = True
            raise KeyboardInterrupt

    driver = _HookedOfflineDriver()
    with pytest.raises(KeyboardInterrupt):
        generate_v1(
            config,
            "interrupt-before",
            provider_factory=lambda profile: driver,
            hooks=DispatchHooks(before_send=before_send),
        )
    store = Store(config.database_path)
    try:
        assert store.get_run("interrupt-before")["status"] == "interrupted"
        assert store.uncertain_attempts("interrupt-before") == []
        aborted = [
            a for a in store.attempts_for_case("interrupt-before", target)
            if a["stage"] == "program"
        ]
        assert len(aborted) == 1 and aborted[0]["status"] == "aborted"
    finally:
        store.close()
    resume_driver = _HookedOfflineDriver()
    resumed = resume_v1(
        config,
        "interrupt-before",
        database_path=config.database_path,
        provider_factory=lambda profile: resume_driver,
        hooks=_hook_driver(resume_driver),
    )
    assert resumed.status == "completed"
    assert resumed.accepted == 60
    assert not any(c == target and s == "program" for c, s in driver.calls)

    sub = tmp_path / "uncertain"
    sub.mkdir()
    cfg2 = _temp_config(sub, max_attempts_per_stage=2, max_program_repairs=0)
    timeout_driver = _HookedOfflineDriver(target=target, timeout_program=True)
    summary = generate_v1(
        cfg2,
        "uncertain-run",
        provider_factory=lambda profile: timeout_driver,
        hooks=_hook_driver(timeout_driver),
    )
    assert summary.status == "paused"
    assert summary.error_class == "uncertain"
    assert summary.uncertain_requests == 1
    store = Store(cfg2.database_path)
    try:
        uncertain = store.uncertain_attempts("uncertain-run")
        assert len(uncertain) == 1 and uncertain[0]["stage"] == "program"
        tasks_before = [
            a for a in store.attempts_for_case("uncertain-run", target)
            if a["stage"] in {"task", "task_check"}
        ]
        assert all(a["status"] == "ok" for a in tasks_before)
    finally:
        store.close()
    paused_driver = _HookedOfflineDriver()
    paused = resume_v1(
        cfg2,
        "uncertain-run",
        database_path=cfg2.database_path,
        provider_factory=lambda profile: paused_driver,
        hooks=_hook_driver(paused_driver),
    )
    assert paused.status == "paused"
    assert paused.error_class == "uncertain_attempts"
    assert paused_driver.calls == []
    resumed_driver = _HookedOfflineDriver()
    resumed2 = resume_v1(
        cfg2,
        "uncertain-run",
        database_path=cfg2.database_path,
        provider_factory=lambda profile: resumed_driver,
        hooks=_hook_driver(resumed_driver),
        abandon_uncertain=True,
    )
    assert resumed2.status == "completed"
    assert resumed2.accepted == 60
    # task/task_check saved responses were reused, not repeated.
    touched = [(c, s) for c, s in resumed_driver.calls if c == target]
    assert not any(s in {"task", "task_check"} for _, s in touched)
    store = Store(cfg2.database_path)
    try:
        assert store.uncertain_attempts("uncertain-run") == []
        uncertain_resolved = [
            a for a in store.attempts_for_case("uncertain-run", target)
            if a["stage"] == "program"
        ]
        assert any(a["status"] == "uncertain_resolved" for a in uncertain_resolved)
        assert any(a["status"] == "ok" for a in uncertain_resolved)
        decisions = store.budget_decisions("uncertain-run")
        assert any(d["kind"] == "abandon_uncertain" for d in decisions)
    finally:
        store.close()


def test_v1_interrupt_after_send_marks_uncertain_and_resume_reuses_saved_roles(
    tmp_path: Path,
) -> None:
    config = _temp_config(tmp_path, max_attempts_per_stage=2, max_program_repairs=0)
    target = "v1-transfer-b0-parent"
    driver = _HookedOfflineDriver()
    fired = {"once": False}

    def before_send(case_id: str, stage: str, attempt: int) -> None:
        driver.current_case = case_id

    def after_send(case_id: str, stage: str, attempt: int) -> None:
        if case_id == target and stage == "program" and not fired["once"]:
            fired["once"] = True
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        generate_v1(
            config,
            "after-send-run",
            provider_factory=lambda profile: driver,
            hooks=DispatchHooks(before_send=before_send, after_send=after_send),
        )
    store = Store(config.database_path)
    try:
        assert store.get_run("after-send-run")["status"] == "interrupted"
        uncertain = store.uncertain_attempts("after-send-run")
        assert len(uncertain) == 1 and uncertain[0]["stage"] == "program"
        reservations = store.reservations_for_run("after-send-run")
        assert any(r["status"] == "uncertain" for r in reservations)
    finally:
        store.close()
    paused = resume_v1(
        config,
        "after-send-run",
        database_path=config.database_path,
        provider_factory=lambda profile: _HookedOfflineDriver(),
    )
    assert paused.status == "paused"
    assert paused.error_class == "uncertain_attempts"
    resumed_driver = _HookedOfflineDriver()
    resumed = resume_v1(
        config,
        "after-send-run",
        database_path=config.database_path,
        provider_factory=lambda profile: resumed_driver,
        hooks=_hook_driver(resumed_driver),
        abandon_uncertain=True,
    )
    assert resumed.status == "completed"
    assert resumed.accepted == 60
    touched = [(c, s) for c, s in resumed_driver.calls if c == target]
    assert not any(s in {"task", "task_check"} for _, s in touched)
    assert any(s == "program" for _, s in touched)


# ---------------------------------------------------------------------------
# 4.1 smoke mode and 4.3 cleanup
# ---------------------------------------------------------------------------


def test_smoke_offline_fixed_sample_report_and_export_release_forbidden(
    tmp_path: Path,
) -> None:
    config_path, config = _config_path(tmp_path)
    result = runner.invoke(
        app,
        [
            "generate", "--config", str(config_path), "--offline",
            "--smoke", "--run-id", "smoke-offline",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "completed"
    assert payload["accepted"] == 8 and payload["rejected"] == 0
    assert payload["deficits"] == {}
    smoke = payload["smoke_report"]
    assert smoke["version"] == "v1-smoke-1"
    assert smoke["passed"] is True
    assert smoke["sample_case_ids"] == list(V1_SMOKE_CASE_IDS)
    assert len(smoke["pairs"]) == 4
    assert all(p["initial_accepted"] and p["replan_accepted"] for p in smoke["pairs"])
    assert smoke["not_full_pilot"] is True
    assert smoke["training_export_allowed"] is False
    assert smoke["full_release_allowed"] is False
    store = Store(config.database_path)
    try:
        cases = store.list_v1_cases("smoke-offline")
        assert len(cases) == 8
        assert {c["case_id"] for c in cases} == set(V1_SMOKE_CASE_IDS)
        assert store.get_run("smoke-offline")["status"] == "completed"
    finally:
        store.close()
    with pytest.raises(ExportError) as exc:
        export_v1_run("smoke-offline", tmp_path / "export", database_path=config.database_path)
    assert "smoke_export_forbidden" in str(exc.value)
    exported = runner.invoke(
        app,
        [
            "export", "--run-id", "smoke-offline",
            "--database", config.database_path,
            "--out", str(tmp_path / "cli-export"),
        ],
    )
    assert exported.exit_code == 1
    validated = runner.invoke(
        app,
        ["validate", "--run-id", "smoke-offline", "--database", str(config.database_path)],
    )
    assert validated.exit_code == 0, validated.output
    validated_payload = json.loads(validated.output)
    assert validated_payload["ok"] is True and validated_payload["run_mode"] == "smoke"
    released = runner.invoke(
        app,
        [
            "release-check", "--config", str(config_path),
            "--run-id", "smoke-offline", "--database", str(config.database_path),
        ],
    )
    assert released.exit_code == 1
    status_report = runner.invoke(
        app,
        ["status", "--run-id", "smoke-offline", "--database", str(config.database_path)],
    )
    assert status_report.exit_code == 0, status_report.output
    status_payload = json.loads(status_report.output)
    assert status_payload["smoke_report"]["passed"] is True
    assert status_payload["first_attempt_accepted"] == 8


def test_smoke_zero_family_and_uncertain_mark_failed(tmp_path: Path) -> None:
    _, config = _config_path(tmp_path, run_mode="smoke")
    driver = _HookedOfflineDriver(fail_smoke_tool_program=True)
    summary = generate_v1(
        config,
        "smoke-zero-family",
        provider_factory=lambda profile: driver,
        hooks=_hook_driver(driver),
    )
    assert summary.status == "failed"
    assert summary.error_class == "smoke_failed"
    assert summary.accepted == 6 and summary.rejected == 2
    assert summary.smoke_report is not None
    assert summary.smoke_report["passed"] is False
    assert "zero_accepted:tool_use" in summary.smoke_report["reasons"]

    sub = tmp_path / "uncertain-smoke"
    sub.mkdir()
    _, cfg2 = _config_path(sub, run_mode="smoke")
    uncertain_driver = _HookedOfflineDriver(
        target="v1-transfer-b0-parent", timeout_program=True
    )
    summary2 = generate_v1(
        cfg2,
        "smoke-uncertain",
        provider_factory=lambda profile: uncertain_driver,
        hooks=_hook_driver(uncertain_driver),
    )
    assert summary2.status == "paused"
    assert summary2.error_class == "uncertain"
    assert summary2.smoke_report is not None
    assert summary2.smoke_report["passed"] is False
    assert "unresolved_uncertain" in summary2.smoke_report["reasons"]


def _insert_run_rows(db: Path, run_id: str) -> None:
    con = sqlite3.connect(str(db))
    try:
        con.execute(
            "INSERT INTO runs(run_id, fingerprint, config_json, seed, catalog_hash, template_hash, status) "
            "VALUES (?,?,?,?,?,?,?)",
            (run_id, "fp", "{}", 42, "cat", "tpl", "paused"),
        )
        con.execute(
            "INSERT INTO cases(run_id, case_id, group_id, family, status, public_json) VALUES (?,?,?,?,?,?)",
            (run_id, f"{run_id}-c", "g", "transfer", "rejected", "{}"),
        )
        con.execute(
            "INSERT INTO attempts(run_id, case_id, stage, attempt, request_hash, status) VALUES (?,?,?,?,?,?)",
            (run_id, f"{run_id}-c", "program", 1, "h", "uncertain"),
        )
        con.execute(
            "INSERT INTO reservations(run_id, reservation_id, status) VALUES (?,?,?)",
            (run_id, f"{run_id}-r", "uncertain"),
        )
        con.execute(
            "INSERT INTO traces(run_id, case_id, trace_id, passed, payload_json) VALUES (?,?,?,?,?)",
            (run_id, f"{run_id}-c", "trace", 1, "{}"),
        )
        con.execute(
            "INSERT INTO assembly_checks(run_id, case_id, check_id, passed, payload_json) VALUES (?,?,?,?,?)",
            (run_id, f"{run_id}-c", "graph_static", 0, "{}"),
        )
        con.execute(
            "INSERT INTO budget_decisions(run_id, kind, reason) VALUES (?,?,?)",
            (run_id, "test", "reason"),
        )
        con.execute(
            "INSERT INTO dedup_vectors(run_id, case_id, request_hash, structure_hash, vector_json, vector_source) "
            "VALUES (?,?,?,?,?,?)",
            (run_id, f"{run_id}-c", "h", "s", "[]", "fixture"),
        )
        con.execute(
            "INSERT INTO candidates(run_id, ordinal, scenario_id, status) VALUES (?,?,?,?)",
            (run_id, 1, "scenario", "rejected"),
        )
        con.execute(
            "INSERT INTO sg2_reports(run_id, report_json) VALUES (?,?)",
            (run_id, "{}"),
        )
        con.execute(
            "INSERT INTO v1_reports(run_id, report_json) VALUES (?,?)",
            (run_id, "{}"),
        )
        con.execute(
            "INSERT INTO v1_smoke_reports(run_id, report_json) VALUES (?,?)",
            (run_id, "{}"),
        )
        con.execute(
            "INSERT INTO v1_prompt_snapshots(run_id, case_id, role, variant, sha256, payload_json) "
            "VALUES (?,?,?,?,?,?)",
            (run_id, f"{run_id}-c", "program", "direct", "sha", "{}"),
        )
        con.execute(
            "INSERT INTO v1_diagnostics(run_id, case_id, family, stage, attempt, diagnostic_index, "
            "artifact, code, path_json, message) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, f"{run_id}-c", "transfer", "program", 1, 0, "graph_static", "X", "[]", "m"),
        )
        con.execute(
            "INSERT INTO v1_program_versions(run_id, case_id, attempt, request_hash, variant, status) "
            "VALUES (?,?,?,?,?,?)",
            (run_id, f"{run_id}-c", 1, "h", "direct", "graph_invalid"),
        )
        con.execute(
            "INSERT INTO v1_run_events(run_id, kind, reason) VALUES (?,?,?)",
            (run_id, "test", "reason"),
        )
        con.commit()
    finally:
        con.close()


def test_cleanup_old_runs_transactional_idempotent_and_preserves_others(
    tmp_path: Path,
) -> None:
    db = tmp_path / "runs.sqlite3"
    Store(db).close()
    for run_id in ("polza", "polza2", "other"):
        _insert_run_rows(db, run_id)
    roots = tmp_path / "runs"
    for run_id in ("polza", "polza2", "other"):
        directory = roots / run_id
        directory.mkdir(parents=True)
        (directory / "result.json").write_text("{}", encoding="utf-8")
    other_before = count_run_rows(db, ["other"])
    assert other_before
    report = cleanup_old_runs(db, ["polza", "polza2"], runs_root=roots)
    assert report.ok and report.verified_zero_rows
    assert report.removed_run_rows == {"polza": 1, "polza2": 1}
    assert report.remaining_rows == {}
    assert all(not (roots / run_id).exists() for run_id in ("polza", "polza2"))
    assert (roots / "other/result.json").exists()
    assert count_run_rows(db, ["other"]) == other_before
    for table in table_names_with_run_id(db):
        con = sqlite3.connect(str(db))
        try:
            count = con.execute(
                f'SELECT COUNT(*) FROM "{table}" WHERE run_id IN (?,?)',
                ("polza", "polza2"),
            ).fetchone()[0]
        finally:
            con.close()
        assert count == 0, table
    assert db.exists()
    # Idempotent repeat.
    again = cleanup_old_runs(db, ["polza", "polza2"], runs_root=roots)
    assert again.ok and again.removed_run_rows == {}
    assert again.remaining_rows == {}
    assert len(again.absent_dirs) == 2

    # Active lock blocks the whole cleanup before any deletion.
    active_db = tmp_path / "active.sqlite3"
    Store(active_db).close()
    for run_id in ("polza", "polza2"):
        _insert_run_rows(active_db, run_id)
    con = sqlite3.connect(str(active_db))
    try:
        con.execute(
            "INSERT INTO run_locks(run_id, owner_id, pid, acquired_at) VALUES (?,?,?,?)",
            ("polza", "owner", os.getpid(), 1.0),
        )
        con.commit()
    finally:
        con.close()
    active_roots = tmp_path / "active_runs"
    for run_id in ("polza", "polza2"):
        (active_roots / run_id).mkdir(parents=True)
        (active_roots / run_id / "f").write_text("1", encoding="utf-8")
    with pytest.raises(CleanupError) as exc:
        cleanup_old_runs(active_db, ["polza", "polza2"], runs_root=active_roots)
    assert exc.value.code == "run_locked"
    assert exc.value.run_id == "polza"
    assert count_run_rows(active_db, ["polza", "polza2"])
    assert (active_roots / "polza").exists() and (active_roots / "polza2").exists()

    # Error mid-transaction rolls back every table and keeps directories.
    rollback_db = tmp_path / "rollback.sqlite3"
    Store(rollback_db).close()
    for run_id in ("polza", "polza2"):
        _insert_run_rows(rollback_db, run_id)
    rollback_roots = tmp_path / "rollback_runs"
    for run_id in ("polza", "polza2"):
        (rollback_roots / run_id).mkdir(parents=True)
    before = count_run_rows(rollback_db, ["polza", "polza2"])
    con = sqlite3.connect(str(rollback_db))
    try:
        con.execute(
            "CREATE TRIGGER fail_cleanup BEFORE DELETE ON runs "
            "WHEN old.run_id='polza' BEGIN SELECT RAISE(ABORT,'forced failure'); END;"
        )
        con.commit()
    finally:
        con.close()
    with pytest.raises(sqlite3.DatabaseError):
        cleanup_old_runs(rollback_db, ["polza", "polza2"], runs_root=rollback_roots)
    assert count_run_rows(rollback_db, ["polza", "polza2"]) == before
    assert (rollback_roots / "polza").exists()
    assert (rollback_roots / "polza2").exists()
    con = sqlite3.connect(str(rollback_db))
    try:
        con.execute("DROP TRIGGER fail_cleanup")
        con.commit()
    finally:
        con.close()
    assert cleanup_old_runs(rollback_db, ["polza", "polza2"], runs_root=rollback_roots).verified_zero_rows

    # CLI command wrapper.
    cli_db = tmp_path / "cli.sqlite3"
    Store(cli_db).close()
    _insert_run_rows(cli_db, "polza")
    cli_roots = tmp_path / "cli_runs"
    (cli_roots / "polza").mkdir(parents=True)
    cli_result = runner.invoke(
        app,
        [
            "cleanup-runs", "--run-id", "polza", "--database", str(cli_db),
            "--runs-dir", str(cli_roots),
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    assert json.loads(cli_result.output)["ok"] is True
    assert count_run_rows(cli_db, ["polza"]) == {}
    assert not (cli_roots / "polza").exists()


def test_paid_api_missing_key_refuses_before_any_provider_request(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "configs/v1_api_key.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "api.sqlite3")
    path = tmp_path / "api.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    config = load_config(path)
    summary = generate_v1(config, "api-missing-key", env={})
    assert summary.status == "failed"
    assert summary.error_class == "auth_required"
    assert summary.accepted == 0 and summary.rejected == 0
    store = Store(config.database_path)
    try:
        attempts = store.attempts_for_run("api-missing-key")
        assert len(attempts) == 1
        assert attempts[0]["status"] == "error"
        assert attempts[0]["error_class"] == "auth_required"
        assert store.uncertain_attempts("api-missing-key") == []
        reservations = store.reservations_for_run("api-missing-key")
        assert reservations and all(r["status"] == "released" for r in reservations)
    finally:
        store.close()
