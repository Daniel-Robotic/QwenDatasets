from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from qwen_sg.config import Config, load_config
from qwen_sg.llm.base import ProviderError, ProviderResult, ProviderRunnable, StageRequest, canonical_json
from qwen_sg.offline import offline_response_text
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.store import Store
from qwen_sg.v1_assurance import (
    OPEN_SIMULATION_EVENTS,
    assert_no_closed_leak,
    build_open_simulations,
    open_events_for_scenario,
    run_open_simulations,
    sanitize_public_diagnostics,
)
from qwen_sg.v1_corpus import (
    V1CorpusAccumulator,
    V1DedupIndex,
    V1CorpusReport,
    check_v1_accumulation_feasible,
    deduplicate_v1_cases,
    group_v1_cases,
    v1_base_scene_fingerprint,
    v1_pilot_quotas,
    v1_public_fingerprint,
    v1_semantic_fingerprint,
    validate_v1_corpus,
)
from qwen_sg.v1_examples import (
    DEMONSTRATION_KINDS,
    assert_demonstrations_isolated,
    is_isolated_demonstration_group,
    load_v1_demonstrations,
)
from qwen_sg.v1_models import V1ClarificationRequired, V1PublicCase, V1Ready, parse_v1_public
from qwen_sg.v1_pipeline import generate_v1, resume_v1
from qwen_sg.v1_planner import plan_answer_v1
from qwen_sg.v1_planner_guide import load_control_scenes
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    RATIONALE_REPAIR_INSTRUCTION,
    prompt_template_hashes,
    render_rationale_repair,
)
from qwen_sg.v1_reporting import v1_run_metrics
from qwen_sg.v1_scenarios import (
    V1ClosedEvent,
    V1Scenario,
    build_v1_block,
    build_v1_pilot_scenarios,
    build_v1_accumulation_scenarios,
)

ROOT = Path(__file__).resolve().parents[1]


def _config(tmp_path: Path, **budget_updates) -> Config:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw.setdefault("budget", {}).update(budget_updates)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return load_config(path)


def _tiny_config(tmp_path: Path, **budget_updates) -> Config:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw.update(
        {
            "target_cases": 1,
            "max_candidates": 1,
            "splits": {"train": 1, "validation": 0, "test": 0},
            "status_counts": {
                "ready": 1,
                "blocked": 0,
                "clarification_required": 0,
            },
            "ready_family_counts": {
                "transfer": 1,
                "handover": 0,
                "tool_use": 0,
                "composite": 0,
            },
        }
    )
    raw.setdefault("budget", {}).update(budget_updates)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return load_config(path)


def _custom_config(
    tmp_path: Path,
    *,
    name: str = "custom.yaml",
    target_cases: int = 1,
    max_candidates: int | None = None,
    splits: dict[str, int] | None = None,
    status_counts: dict[str, int] | None = None,
    ready_family_counts: dict[str, int] | None = None,
    run_mode: str = "pilot",
    **budget_updates,
) -> tuple[Path, Config]:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw["target_cases"] = target_cases
    raw["max_candidates"] = max_candidates if max_candidates is not None else target_cases
    raw["run_mode"] = run_mode
    if splits is not None:
        raw["splits"] = splits
    if status_counts is not None:
        raw["status_counts"] = status_counts
    if ready_family_counts is not None:
        raw["ready_family_counts"] = ready_family_counts
    raw.setdefault("budget", {}).update(budget_updates)
    path = tmp_path / name
    path.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return path, load_config(path)


def _ready_pair_config(tmp_path: Path, name: str = "pair.yaml") -> tuple[Path, Config]:
    return _custom_config(
        tmp_path,
        name=name,
        target_cases=2,
        max_candidates=2,
        splits={"train": 2, "validation": 0, "test": 0},
        status_counts={"ready": 2, "blocked": 0, "clarification_required": 0},
        ready_family_counts={
            "transfer": 2, "handover": 0, "tool_use": 0, "composite": 0,
        },
    )


def test_budget_repair_limits_validation_and_legacy_compatibility(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert config.budget.max_program_repairs == 0
    assert config.budget.max_rationale_repairs == 0
    for field, bad_values in (
        ("max_program_repairs", (6, -1)),
        ("max_rationale_repairs", (3, -1)),
    ):
        for bad in bad_values:
            with pytest.raises(ValueError):
                Config.model_validate(
                    {
                        **config.model_dump(mode="python"),
                        "budget": {
                            **config.budget.model_dump(mode="python"),
                            "max_attempts_per_stage": 7,
                            field: bad,
                        },
                    }
                )
        with pytest.raises(ValueError):
            Config.model_validate(
                {
                    **config.model_dump(mode="python"),
                    "budget": {
                        **config.budget.model_dump(mode="python"),
                        "max_attempts_per_stage": 2,
                        field: 2,
                    },
                }
            )
    five = Config.model_validate(
        {
            **config.model_dump(mode="python"),
            "budget": {
                **config.budget.model_dump(mode="python"),
                "max_attempts_per_stage": 6,
                "max_program_repairs": 5,
                "max_rationale_repairs": 2,
            },
        }
    )
    assert five.budget.max_program_repairs == 5
    with pytest.raises(ValueError):
        Config.model_validate(
            {
                **config.model_dump(mode="python"),
                "budget": {
                    **config.budget.model_dump(mode="python"),
                    "max_attempts_per_stage": 5,
                    "max_program_repairs": 5,
                },
            }
        )
    ok = Config.model_validate(
        {
            **config.model_dump(mode="python"),
            "budget": {
                **config.budget.model_dump(mode="python"),
                "max_attempts_per_stage": 3,
                "max_program_repairs": 2,
                "max_rationale_repairs": 2,
            },
        }
    )
    assert ok.budget.max_program_repairs == 2
    assert ok.budget.max_rationale_repairs == 2
    legacy = config.model_dump(mode="python")
    legacy.update(
        {
            "contract_version": "sg-1",
            "routes": {
                key: ["offline"]
                for key in ("task", "task_check", "program", "rationale", "rationale_check")
            },
            "providers": {
                "offline": {
                    "driver": "offline",
                    "auth": "none",
                    "billing": "local",
                    "model": "x",
                }
            },
        }
    )
    legacy["budget"]["max_rationale_repairs"] = 1
    with pytest.raises(ValueError):
        Config.model_validate(legacy)


def test_open_and_closed_event_sets_are_separate_and_serialized_diag_is_public() -> None:
    scenarios = {item.id: item for item in build_v1_pilot_scenarios()}
    transfer = scenarios["v1-transfer-b0-parent"]
    open_events = open_events_for_scenario(transfer)
    assert {event.event for event in open_events} <= set(OPEN_SIMULATION_EVENTS)
    assert {event.event for event in open_events} & {
        event.event for event in transfer.closed_events
    } == set()
    # Independent public-only derivation: mutating all hidden closed fields
    # does not change the open specs or open report.
    mutated_raw = transfer.model_dump(mode="python")
    if mutated_raw.get("public", {}).get("progress") is None:
        mutated_raw["public"].pop("progress", None)
    mutated_raw["closed_events"] = [
        {
            **event.model_dump(mode="python"),
            "event": "hidden_mutated_event",
            "id": "HIDDEN_CLOSED_ID",
            "expected_terminal": "HIDDEN_EXPECTED_TERMINAL",
            "anchor_action": "hidden_action",
            "overrides": {"secret": "HIDDEN_OVERRIDE"},
            "description": "HIDDEN_CLOSED_DESCRIPTION",
        }
        for event in transfer.closed_events
    ]
    mutated_raw["open_events"] = None
    mutated_raw["expected_reason"] = "HIDDEN_EXPECTED_REASON"
    mutated_raw["expected_question"] = "HIDDEN_EXPECTED_QUESTION"
    mutated_raw["meta"] = {"hidden_checks": {"secret": "HIDDEN_HIDDEN_CHECKS"}}
    mutated = V1Scenario.model_validate(mutated_raw)
    mutated_open = open_events_for_scenario(mutated)
    assert [event.model_dump(mode="json") for event in mutated_open] == [
        event.model_dump(mode="json") for event in open_events
    ]
    # Different moments/conditions/parameters from the closed exam.
    open_by_kind = {event.kind: event for event in open_events}
    closed_by_event = {event.event: event for event in transfer.closed_events}
    assert open_by_kind["open_grasp_loss"].anchor_action == "lift"
    assert closed_by_event["lost_and_located"].anchor_action == "transfer"
    assert open_by_kind["open_zone_occupied"].anchor_action == "lower"
    assert closed_by_event["destination_occupied_then_clear"].anchor_action == "transfer"
    assert open_by_kind["open_zone_occupied"].overrides["clear_after_ticks"] == 3
    assert open_by_kind["open_route_blocked"].overrides["restore_after_ticks"] == 4
    tool_scenario = scenarios["v1-tool-b0-parent"]
    tool_open = {
        event.kind: event
        for event in open_events_for_scenario(tool_scenario)
    }
    tool_closed = {event.event: event for event in tool_scenario.closed_events}
    assert tool_open["open_tool_install_unconfirmed"].moment == (
        "after_tool_mark_before_confirmation"
    )
    assert tool_closed["tool_change_unconfirmed"].anchor_action == "change_tool"
    answer = plan_answer_v1(transfer.public)
    records, failures, report = run_open_simulations(transfer, answer, transfer.public)
    mutated_records, mutated_failures, mutated_report = run_open_simulations(
        mutated, answer, transfer.public
    )
    assert records == mutated_records and report == mutated_report
    assert failures == mutated_failures == []
    assert report["passed"] is True
    assert all(item["fired"] for item in report["checks"] if item["applicable"])
    serialized_open = canonical_json({"records": records, "report": report})
    for secret in (
        "HIDDEN_EXPECTED_TERMINAL",
        "HIDDEN_CLOSED_ID",
        "HIDDEN_EXPECTED_REASON",
        "hidden_checks",
        "expected_terminal",
        "event_not_triggered",
        "V1RuntimeError",
    ):
        assert secret not in serialized_open
    assert all(
        event.get("expected_terminal") is None
        for event in report["checks"]
    )
    public = sanitize_public_diagnostics(report["diagnostics"])
    for item in public:
        assert set(item) == {"code", "path", "message"}
    with pytest.raises(ValueError):
        assert_no_closed_leak(
            {"hidden_checks": {}, "expected_terminal": "success"}
        )
    # A non-ready answer needs an explicit public obstacle/question.
    from qwen_sg.v1_models import V1Blocked

    blocked = V1Blocked.model_validate({"version": "v1", "status": "blocked", "reason": "нет инструмента"})
    scen = transfer.model_copy(update={"open_events": []})
    _, failures_b, report_b = run_open_simulations(scen, blocked, transfer.public)
    assert failures_b == [] and report_b["passed"] is True


class _SwitchDriver(ProviderRunnable):
    """Returns an invalid-but-static graph first, then offline valid output."""

    def __init__(self, *, kind: str, bad_calls: int = 1, target: str = "v1-transfer-b0-parent") -> None:
        self.kind = kind
        self.bad_calls = bad_calls
        self.target = target
        self.current: str | None = None
        self.calls: list[tuple[str | None, str]] = []
        self.counts: dict[tuple[str, str], int] = {}

    async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
        case = self.current or ""
        self.calls.append((case, request.stage))
        key = (case, request.stage)
        self.counts[key] = self.counts.get(key, 0) + 1
        if case == self.target:
            if self.kind == "open_graph" and request.stage == "program" and self.counts[key] <= self.bad_calls:
                bad = {
                    "version": "v1",
                    "status": "ready",
                    "entry": "help",
                    "nodes": [{"id": "help", "type": "operator", "reason": "forced"}],
                    "edges": [],
                }
                return ProviderResult(text=canonical_json(bad), provider="offline", model="fake", profile="offline")
            if self.kind == "bad_rationale" and request.stage == "rationale" and self.counts[key] <= self.bad_calls:
                bad_r = {"rationale": "Робот выполнил перенос; гарантированно быстрее всех."}
                return ProviderResult(text=canonical_json(bad_r), provider="offline", model="fake", profile="offline")
        return ProviderResult(
            text=offline_response_text(request),
            provider="offline",
            model="offline-fixture",
            profile="offline",
        )


def _hooks(driver: _SwitchDriver) -> DispatchHooks:
    def before(case_id: str, stage: str, attempt: int) -> None:
        driver.current = case_id

    return DispatchHooks(before_send=before)


def test_open_failure_repairs_graph_and_saves_versions(tmp_path: Path) -> None:
    config = _config(tmp_path, max_attempts_per_stage=3, max_program_repairs=2)
    driver = _SwitchDriver(kind="open_graph", bad_calls=1)
    summary = generate_v1(
        config,
        "open-repair",
        provider_factory=lambda profile: driver,
        hooks=_hooks(driver),
    )
    assert summary.status == "completed"
    assert summary.accepted == 60 and summary.rejected == 0
    assert driver.counts[("v1-transfer-b0-parent", "program")] == 2
    store = Store(config.database_path)
    try:
        versions = store.v1_program_versions_for_case("open-repair", "v1-transfer-b0-parent")
        assert [v["variant"] for v in versions] == ["direct", "repair-1"]
        assert versions[0]["status"] == "open_checks_failed"
        assert versions[1]["status"] == "accepted"
        row = store.get_case("open-repair", "v1-transfer-b0-parent")
        meta = json.loads(row["meta_json"])
        assert meta["open_checks"]["passed"] is True
        snapshot = next(
            s for s in store.v1_prompt_snapshots_for_case("open-repair", "v1-transfer-b0-parent")
            if s["role"] == "program" and s["variant"] == "repair-1"
        )
        assert "closed_events" not in snapshot["payload_json"]
        assert "hidden_checks" not in snapshot["payload_json"]
        assert "expected_terminal" not in snapshot["payload_json"]
    finally:
        store.close()


def test_open_repairs_exhaust_without_fourth_request(tmp_path: Path) -> None:
    config = _config(tmp_path, max_attempts_per_stage=3, max_program_repairs=2)
    driver = _SwitchDriver(kind="open_graph", bad_calls=99)
    summary = generate_v1(
        config,
        "open-exhaust",
        provider_factory=lambda profile: driver,
        hooks=_hooks(driver),
    )
    assert summary.status == "completed"
    assert summary.accepted == 59 and summary.rejected == 1
    assert driver.counts[("v1-transfer-b0-parent", "program")] == 3
    store = Store(config.database_path)
    try:
        row = store.get_case("open-exhaust", "v1-transfer-b0-parent")
        assert row["reason"].startswith("open_checks_failed_after_repair:")
        editions = store.v1_program_versions_for_case("open-exhaust", "v1-transfer-b0-parent")
        assert [v["variant"] for v in editions] == ["direct", "repair-1", "repair-2"]
        assert all(v["status"] == "open_checks_failed" for v in editions)
    finally:
        store.close()


def test_closed_exam_failure_never_repairs_or_leaks_hidden_event(tmp_path: Path) -> None:
    config = _config(tmp_path, max_attempts_per_stage=3, max_program_repairs=2)
    scenarios = build_v1_pilot_scenarios()
    target_id = "v1-transfer-b0-parent"
    for index, scenario in enumerate(scenarios):
        if scenario.id == target_id:
            raw = scenario.model_dump(mode="python")
            if raw.get("public", {}).get("progress") is None:
                raw["public"].pop("progress", None)
            raw["closed_events"] = [
                *raw["closed_events"],
                V1ClosedEvent(
                    id="hidden_fail",
                    event="observation_unavailable",
                    anchor_action="release_to_human",
                    expected_terminal="operator",
                ).model_dump(mode="python"),
            ]
            raw["open_events"] = None
            scenarios[index] = V1Scenario.model_validate(raw)
    driver = _SwitchDriver(kind="none")
    summary = generate_v1(
        config,
        "closed-no-repair",
        scenarios=scenarios,
        provider_factory=lambda profile: driver,
        hooks=_hooks(driver),
    )
    assert summary.accepted == 59 and summary.rejected == 1
    assert driver.counts[(target_id, "program")] == 1
    store = Store(config.database_path)
    try:
        row = store.get_case("closed-no-repair", target_id)
        assert row["reason"].startswith("trace_failed:")
        assert "hidden_fail" in row["reason"]
        versions = store.v1_program_versions_for_case("closed-no-repair", target_id)
        assert len(versions) == 1
        assert versions[0]["verification"].get("repair_forbidden") == "hidden_closed_trace"
        # No repair request was serialized with closed trace data.
        snaps = store.v1_prompt_snapshots_for_case("closed-no-repair", target_id)
        assert not any(s["variant"].startswith("repair") for s in snaps if s["role"] == "program")
        # Open checks stayed enabled and passed; closed failure did not repeat.
        meta = json.loads(row["meta_json"])
        assert meta["hidden_checks"]
        assert meta["open_checks"]["passed"] is True
        assert driver.counts[(target_id, "program")] == 1
    finally:
        store.close()


def test_rationale_repair_is_separate_keeps_graph_and_retries_text(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        max_attempts_per_stage=3,
        max_program_repairs=0,
        max_rationale_repairs=2,
    )
    driver = _SwitchDriver(kind="bad_rationale", bad_calls=1)
    summary = generate_v1(
        config,
        "rationale-repair",
        provider_factory=lambda profile: driver,
        hooks=_hooks(driver),
    )
    assert summary.status == "completed"
    assert summary.accepted == 60
    assert driver.counts[("v1-transfer-b0-parent", "rationale")] == 2
    assert driver.counts[("v1-transfer-b0-parent", "program")] == 1
    store = Store(config.database_path)
    try:
        row = store.get_case("rationale-repair", "v1-transfer-b0-parent")
        assert row["status"] == "accepted"
        meta = json.loads(row["meta_json"])
        assert meta["rationale_repairs"] == 1
        assert meta["graph_sha256"]
        editions = store.v1_program_versions_for_case("rationale-repair", "v1-transfer-b0-parent")
        assert len(editions) == 1
        assert editions[0]["answer_json"] == row["answer_json"]
        snaps = store.v1_prompt_snapshots_for_case("rationale-repair", "v1-transfer-b0-parent")
        rationale_variants = {
            s["variant"] for s in snaps if s["role"] == "rationale"
        }
        assert {"direct", "rationale-repair-1"} <= rationale_variants
        repair_snap = next(
            s for s in snaps if s["role"] == "rationale" and s["variant"] == "rationale-repair-1"
        )
        assert RATIONALE_REPAIR_INSTRUCTION in json.loads(
            repair_snap["payload_json"]
        )["messages"][0]["content"] or RATIONALE_REPAIR_INSTRUCTION in repair_snap["payload_json"]
        assert "expected_terminal" not in repair_snap["payload_json"]
        assert "hidden_checks" not in repair_snap["payload_json"]
    finally:
        store.close()
    assert "rationale:repair-direct" in prompt_template_hashes()
    assert PROMPT_VERSION == "v1-prompts-7"


def test_rationale_repair_exhaustion_rejects_and_blocks_pair_export(tmp_path: Path) -> None:
    from qwen_sg.export import ExportError, export_v1_run

    config = _config(
        tmp_path,
        max_attempts_per_stage=3,
        max_program_repairs=0,
        max_rationale_repairs=2,
    )
    driver = _SwitchDriver(kind="bad_rationale", bad_calls=99)
    summary = generate_v1(
        config,
        "rationale-exhaust",
        provider_factory=lambda profile: driver,
        hooks=_hooks(driver),
    )
    assert summary.accepted == 59 and summary.rejected == 1
    assert driver.counts[("v1-transfer-b0-parent", "rationale")] == 3
    store = Store(config.database_path)
    try:
        row = store.get_case("rationale-exhaust", "v1-transfer-b0-parent")
        assert row["status"] == "rejected"
        assert row["reason"].startswith("rationale_repair_exhausted:")
        assert row["rationale"] is None
    finally:
        store.close()
    with pytest.raises(ExportError) as exc:
        export_v1_run("rationale-exhaust", tmp_path / "export", database_path=config.database_path)
    assert "rejected" in str(exc.value) or "failed" in str(exc.value)


def test_verified_demonstrations_cover_required_kinds_and_are_isolated() -> None:
    demos = load_v1_demonstrations()
    assert set(demos) == set(DEMONSTRATION_KINDS)
    assert len(DEMONSTRATION_KINDS) == 8
    assert_demonstrations_isolated()
    control_groups = {scene.group_id for scene in load_control_scenes().scenes}
    for kind, demo in demos.items():
        assert is_isolated_demonstration_group(demo.group_id)
        assert demo.group_id not in control_groups
        assert "group_id" not in json.dumps(demo.public.public_dict())
        if kind in {"blocked"}:
            assert demo.answer.status == "blocked"
        elif kind == "clarification":
            assert isinstance(demo.answer, V1ClarificationRequired)
        else:
            assert isinstance(demo.answer, V1Ready)


def test_semantic_dedup_renaming_paraphrase_contrast_and_base_split_leak() -> None:
    scenarios = {s.id: s for s in build_v1_pilot_scenarios()}
    base = scenarios["v1-transfer-b0-parent"].public
    renamed_raw = copy.deepcopy(base.public_dict())
    # Consistently rename all object/zone/tool ids.
    mapping = {
        "cube_1": "widget", "A": "src", "B": "dst", "C": "worker_zone",
        "worker": "person", "patron": "gripper", "H1": "drop",
        "B.above": "dst.above", "cube_1.above": "widget.above",
    }
    def rename_value(value):
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                new_key = key
                for old, new in sorted(mapping.items(), key=lambda x: -len(x[0])):
                    if new_key == old:
                        new_key = new
                    elif new_key.startswith(old + "."):
                        new_key = new + new_key[len(old):]
                out[new_key] = rename_value(item)
            return out
        if isinstance(value, list):
            return [rename_value(item) for item in value]
        if isinstance(value, str):
            text = value
            for old, new in sorted(mapping.items(), key=lambda x: -len(x[0])):
                if text == old:
                    text = new
                elif old in {"A", "B", "C"}:
                    text = text.replace(f"зону {old}", f"зону {new}")
                elif old == "cube_1":
                    text = text.replace(old, new)
            return text
        return value

    renamed_raw = rename_value(renamed_raw)
    renamed = parse_v1_public(renamed_raw)
    assert v1_public_fingerprint(base) != v1_public_fingerprint(renamed)
    assert v1_semantic_fingerprint(base) == v1_semantic_fingerprint(renamed)

    index = V1DedupIndex()
    first = index.decide("c1", base, group_id="g1")
    assert first.status == "new"
    dup = index.decide("c2", renamed, group_id="g2")
    assert dup.status == "duplicate"
    assert dup.exact is False and dup.semantic is True

    # Paraphrase with the same semantic tokens is duplicate.
    para_raw = copy.deepcopy(base.public_dict())
    para_raw["instruction"] = "Перенеси красный кубик в зону B."
    para = parse_v1_public(para_raw)
    assert v1_semantic_fingerprint(para) == v1_semantic_fingerprint(base)

    # A meaningful constraint contrast stays a distinct task linked to the base scene.
    contrast = scenarios["v1-standalone-detour-b0"].public
    assert v1_semantic_fingerprint(contrast) != v1_semantic_fingerprint(base)
    assert v1_base_scene_fingerprint(contrast) != v1_base_scene_fingerprint(base)


def test_corpus_blocks_duplicate_tasks_exported_demos_and_cross_split_base() -> None:
    scenarios = {s.id: s for s in build_v1_pilot_scenarios()}
    accepted = []
    from qwen_sg.v1_corpus import V1Case, assign_v1_groups

    pilot = build_v1_pilot_scenarios()
    assignment = assign_v1_groups(pilot, seed=42, quotas=v1_pilot_quotas(60))
    for scenario in pilot:
        answer = plan_answer_v1(scenario.public)
        accepted.append(
            V1Case(
                case_id=scenario.id,
                group_id=scenario.group_id,
                episode_id=scenario.episode_id,
                parent_case_id=scenario.parent_case_id,
                family=scenario.family,
                status=scenario.status,
                public=scenario.public,
                answer_json=canonical_json(answer.model_dump(mode="json")),
                split=assignment[scenario.id],
                mode=scenario.public.mode,
            )
        )
    report = validate_v1_corpus(accepted, assignment, config=_config(Path("/tmp"), ))
    assert report.unique_tasks == 60
    assert report.duplicate_tasks == 0
    # Duplicate semantic task blocks.
    dup = accepted[0].model_copy(update={"case_id": "duplicate-extra"})
    dup_public = copy.deepcopy(accepted[0].public.public_dict())
    dup_public["instruction"] = "Перенеси красный кубик в зону B."
    dup_case = accepted[1].model_copy(
        update={"case_id": "dup2", "public": parse_v1_public(dup_public)}
    )
    report2 = validate_v1_corpus([*accepted, dup_case], None, config=_config(Path("/tmp")))
    assert any("duplicate_task" in error for error in report2.errors)
    # Demo case in corpus is rejected from export.
    demo_case = accepted[0].model_copy(
        update={"case_id": "demo-export", "meta": {"is_demo": True}}
    )
    report3 = validate_v1_corpus([*accepted, demo_case], None, config=_config(Path("/tmp")))
    assert any("demonstration_case_exported" in e for e in report3.errors)
    # Same base scene across splits is a leak even with renamed group ids.
    move_case = accepted[0].model_copy(
        update={
            "case_id": "moved-base",
            "group_id": "new-group",
            "split": "test" if accepted[0].split != "test" else "train",
        }
    )
    report4 = validate_v1_corpus([*accepted, move_case], None, config=_config(Path("/tmp")))
    assert any("base_scene_split_intersection" in e for e in report4.errors)


def _accumulate_real_stream(
    target_cases: int,
    *,
    duplicate_after: int | None = 1000,
    duplicate_at_end: bool = True,
    max_candidates: int | None = None,
) -> dict:
    from qwen_sg.v1_corpus import SPLITS, V1CorpusAccumulator, v1_pilot_quotas
    from qwen_sg.v1_pipeline import _accumulation_split_for
    from qwen_sg.v1_scenarios import iter_v1_accumulation_scenarios

    quotas = v1_pilot_quotas(target_cases)
    acc = V1CorpusAccumulator(
        target_cases=target_cases,
        max_candidates=max_candidates or target_cases + 10,
        quotas=quotas,
    )
    group_splits: dict[str, str] = {}
    stream = iter_v1_accumulation_scenarios()
    first_scenario = None
    first_real_public = None
    real_considered = 0
    real_blocks: set[int] = set()
    duplicate_events: list[tuple[str, str, object, object]] = []
    injected_after = duplicate_after is None
    injected_end = not duplicate_at_end

    def process_candidate(scenario, *, is_real: bool):
        decision = acc.index.decide(
            scenario.id,
            scenario.public,
            group_id=scenario.group_id,
            register=False,
        )
        family = scenario.family if scenario.status == "ready" else None
        if decision.status in {"duplicate", "suspect"}:
            acc.consider_accepted(
                scenario.id,
                scenario.public,
                split=SPLITS[0],
                status=scenario.status,
                family=family,
                group_id=scenario.group_id,
                prechecked_decision=decision,
            )
            return decision
        split = group_splits.get(scenario.group_id)
        if split is None:
            preset = scenario.meta.get("split")
            if preset in SPLITS:
                split = str(preset)
            else:
                split = _accumulation_split_for(
                    acc, scenario, group_splits, quotas
                )
            group_splits[scenario.group_id] = split
        acc.consider_accepted(
            scenario.id,
            scenario.public,
            split=split,
            status=scenario.status,
            family=family,
            group_id=scenario.group_id,
            prechecked_decision=decision,
        )
        if is_real:
            block = scenario.meta.get("accumulation_block")
            if block is not None:
                real_blocks.add(int(block))
        return decision

    while acc.accepted_unique < target_cases:
        if not injected_after and real_considered >= int(duplicate_after):
            injected_after = True
            dup = first_scenario.model_copy(
                deep=True,
                update={
                    "id": f"{first_scenario.id}-dup-after",
                    "group_id": f"{first_scenario.group_id}-dup-after",
                },
            )
            decision = process_candidate(dup, is_real=False)
            duplicate_events.append(
                ("after", f"{first_scenario.id}-dup-after", first_scenario.public, decision)
            )
        if (
            not injected_end
            and acc.accepted_unique == target_cases - 1
        ):
            injected_end = True
            raw = first_real_public.public_dict()
            instruction = str(raw.get("instruction") or "")
            if "Перенеси" in instruction:
                raw["instruction"] = instruction.replace("Перенеси", "Перемести", 1)
            else:
                raw["instruction"] = instruction + "."
            paraphrase_public = parse_v1_public(raw)
            assert v1_semantic_fingerprint(paraphrase_public) == v1_semantic_fingerprint(
                first_real_public
            )
            assert v1_public_fingerprint(paraphrase_public) != v1_public_fingerprint(
                first_real_public
            )
            dup = first_scenario.model_copy(
                deep=True,
                update={
                    "id": f"{first_scenario.id}-dup-end",
                    "group_id": f"{first_scenario.group_id}-dup-end",
                    "public": paraphrase_public,
                },
            )
            decision = process_candidate(dup, is_real=False)
            duplicate_events.append(
                ("end", f"{first_scenario.id}-dup-end", paraphrase_public, decision)
            )
            assert acc.accepted_unique == target_cases - 1
        scenario = next(stream)
        if first_scenario is None:
            first_scenario = scenario
            first_real_public = scenario.public
        real_considered += 1
        process_candidate(scenario, is_real=True)

    snapshot = acc.snapshot()
    return {
        "acc": acc,
        "snapshot": snapshot,
        "quotas": quotas,
        "duplicate_events": duplicate_events,
        "group_splits": group_splits,
        "real_blocks": real_blocks,
        "real_considered": real_considered,
    }


def test_accumulation_real_stream_dedup_quotas_min_40_real_blocks() -> None:
    result = _accumulate_real_stream(480, duplicate_after=120)
    acc = result["acc"]
    snapshot = result["snapshot"]
    quotas = result["quotas"]
    assert len(result["real_blocks"]) >= 40
    assert result["real_considered"] == 480
    assert snapshot.accepted_unique == 480
    assert snapshot.considered == 482
    assert snapshot.duplicate_candidates == 2
    assert snapshot.rejected_candidates == 0
    assert snapshot.status == "reached"
    assert snapshot.stop_reason == "target_cases_reached"
    assert snapshot.deficits == {}
    assert len(acc.index.semantic) == 480
    decisions = result["duplicate_events"]
    assert len(decisions) == 2
    assert all(decision.status in {"duplicate", "suspect"} for _, _, _, decision in decisions)
    assert {decision.reason for _, _, _, decision in decisions} == {
        "exact_public_duplicate",
        "semantic_duplicate",
    }
    assert all(split in {"train", "validation", "test"} for split in result["group_splits"].values())
    for split in ("train", "validation", "test"):
        assert acc.counts.get(f"total::{split}", 0) == quotas.split_sizes[split]
        for status in ("ready", "blocked", "clarification_required"):
            assert acc.counts.get(
                f"status::{split}.status.{status}", 0
            ) == quotas.status[split][status]
        for family in ("transfer", "handover", "tool_use", "composite"):
            assert acc.counts.get(
                f"family::{split}.ready_family.{family}", 0
            ) == quotas.families_ready[split][family]


def test_reporting_separates_unique_tasks_pairs_cost_and_sources() -> None:
    cases = [
        {
            "case_id": "a", "status": "accepted", "family": "transfer",
            "answer_status": "ready", "mode": "initial", "operation": "pick_place",
            "public_json": json.dumps(build_v1_pilot_scenarios()[0].public.public_dict()),
            "meta_json": json.dumps({"rationale_repairs": 1}),
            "patterns_json": "[]",
        },
        {
            "case_id": "b", "status": "accepted", "family": "transfer",
            "answer_status": "ready", "mode": "replan", "parent_case_id": "a",
            "operation": "pick_place",
            "public_json": json.dumps(build_v1_pilot_scenarios()[2].public.public_dict()),
            "meta_json": json.dumps({"pair_status": "complete_pair"}),
            "patterns_json": "[]",
        },
    ]
    metrics = v1_run_metrics(
        cases=cases,
        attempts=[
            {"case_id": "a", "stage": "program", "status": "ok", "attempt": 1, "provider": "offline"},
        ],
        reservations=[
            {"status": "reconciled", "actual_usd": "0.002", "actual_tokens": 10},
        ],
        diagnostics=[],
        versions=[],
        run_row={"status": "completed"},
    )
    assert metrics["unique_tasks"] == 2
    assert metrics["complete_pairs"] == 1
    assert metrics["rationale_repair_count"] == 1
    assert metrics["cost_per_accepted_case"] == "0.001"
    assert metrics["results_separation"]["fixture_only"] is True
    assert metrics["results_separation"]["qwen_evaluation"] == "not_evaluated"


def test_astra_rejection_fixtures_are_anonymized_and_classified() -> None:
    data = json.loads(
        (ROOT / "tests/fixtures/improve_v1/astra_rejections.json").read_text(encoding="utf-8")
    )
    fixtures = data["fixtures"]
    assert len(fixtures) == 8
    kinds = {item["classification"] for item in fixtures}
    assert {"simulator_defect", "model_error", "input_defect"} <= kinds
    for item in fixtures:
        assert item["fixture_id"].startswith("astra-rejection-")
        assert "astra-rejection-" in item["fixture_id"]
        public_text = json.dumps(item["public"], ensure_ascii=False)
        for forbidden in (
            "group_id", "expected_terminal", "hidden_checks", "codex-astra-ten",
            "POLZA_API_KEY", "api_key", "run_id",
        ):
            assert forbidden not in public_text
        assert public_text
        assert item["notes"]


def test_simulator_predicates_destination_and_occupancy_regressions() -> None:
    from qwen_sg.v1_runtime import SymbolicExecutor, evaluate_predicate
    from qwen_sg.v1_models import parse_v1_answer

    scenarios = {s.id: s for s in build_v1_pilot_scenarios()}
    transfer = scenarios["v1-transfer-b0-parent"]
    answer = plan_answer_v1(transfer.public)
    trace = SymbolicExecutor(answer, transfer.public).run()
    assert trace.terminal == "success"
    assert trace.final_state["fresh"] is True
    assert evaluate_predicate("scene_fresh()", trace.final_state) is True
    # Picking the cube releases its source zone occupancy.
    grasp_record = next(r for r in trace.records if r.action == "grasp")
    assert grasp_record.state_after["zones"]["A"]["occupied"] is False
    # Release-failed event with an object anchor must still resolve the target zone.
    data = json.loads(
        (ROOT / "tests/fixtures/improve_v1/astra_rejections.json").read_text(encoding="utf-8")
    )
    fixed = [
        item for item in data["fixtures"]
        if item["classification"] == "simulator_defect"
        and item["family"] == "transfer"
    ]
    assert fixed
    from qwen_sg.v1_assurance import run_closed_traces

    for item in fixed:
        result = run_closed_traces(
            transfer,
            parse_v1_answer(canonical_json(item["answer"])),
            parse_v1_public(item["public"]),
        )
        assert result[1] == []


def test_planner_missing_prerequisites_and_invalid_lin_replacement() -> None:
    from qwen_sg.v1_graph import validate_graph
    from qwen_sg.v1_models import V1Ready
    from qwen_sg.v1_registry import select_planners

    scenario = next(
        s for s in build_v1_pilot_scenarios() if s.id == "v1-transfer-b0-parent"
    )
    raw = scenario.public.public_dict()
    raw["catalog"]["planning_capabilities"]["projection_available"] = False
    raw["catalog"]["planning_capabilities"]["initial_trajectory_available"] = False
    public = parse_v1_public(raw)
    from qwen_sg.v1_registry import selection_kwargs_from_public

    kwargs = selection_kwargs_from_public(public)
    selection = select_planners(
        action="transfer",
        goal_type="pose",
        available_pairs=public.catalog.pairs,
        **{**kwargs, "detour_required": True},
    )
    assert "ompl/ProjEST" not in selection.admissible_pairs
    assert "ompl/SBL" not in selection.admissible_pairs
    assert "chomp/CHOMP" not in selection.admissible_pairs
    assert "stomp/STOMP" not in selection.admissible_pairs
    assert "projection_unavailable" in selection.rejected_pairs["ompl/ProjEST"]
    assert "initial_trajectory_required" in selection.rejected_pairs["chomp/CHOMP"]

    # Gross missing prerequisites: removing configured Pilz makes mandatory
    # linear descent impossible rather than silently selecting another planner.
    raw_missing = scenario.public.public_dict()
    raw_missing["catalog"]["planning_capabilities"].pop("configured_pilz_pipeline", None)
    missing_public = parse_v1_public(raw_missing)
    blocked = plan_answer_v1(missing_public)
    assert blocked.status == "blocked"

    # Mandatory linear pair cannot be substituted by PTP/RRTConnect.
    raw_lin = scenario.public.public_dict()
    raw_lin["catalog"]["pairs"] = [
        pair for pair in raw_lin["catalog"]["pairs"]
        if pair != "pilz_industrial_motion_planner/LIN"
    ]
    no_lin = parse_v1_public(raw_lin)
    result = plan_answer_v1(no_lin)
    assert result.status == "blocked"
    forced = select_planners(
        action="descend",
        goal_type="pose",
        available_pairs=no_lin.catalog.pairs,
        mandatory_linear=True,
    )
    assert forced.admissible_pairs == []
    assert "no_admissible_pairs" in forced.notes

    # An explicit invalid replacement in a graph is rejected statically.
    raw_graph = scenario.public.public_dict()
    raw_graph["catalog"]["pairs"] = [
        pair for pair in raw_graph["catalog"]["pairs"]
        if pair != "pilz_industrial_motion_planner/LIN"
    ]
    graph_public = parse_v1_public(raw_graph)
    answer_raw = plan_answer_v1(scenario.public).model_dump(mode="json")
    for node in answer_raw["nodes"]:
        if node.get("action") == "descend":
            node["pipeline"] = "pilz_industrial_motion_planner"
            node["planner"] = "PTP"
    graph = V1Ready.model_validate(answer_raw)
    report = validate_graph(graph, graph_public)
    assert not report.valid
    assert {"DIRECT_PROPERTY_CHANGED", "PAIR_UNAVAILABLE", "UNCONFIRMED_PLANNER_REQUIREMENTS"} & {
        issue.code for issue in report.issues
    }


class _ScriptedProgramDriver(ProviderRunnable):
    def __init__(self, texts: list[str], *, target: str = "v1-transfer-b0-parent") -> None:
        self.texts = list(texts)
        self.target = target
        self.current: str | None = None
        self.calls: list[tuple[str | None, str]] = []
        self.program_calls = 0

    async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
        self.calls.append((self.current, request.stage))
        if self.current == self.target and request.stage == "program":
            index = self.program_calls
            self.program_calls += 1
            text = (
                self.texts[index]
                if index < len(self.texts)
                else offline_response_text(request)
            )
            return ProviderResult(
                text=text,
                provider="offline",
                model="scripted",
                profile="offline",
            )
        return ProviderResult(
            text=offline_response_text(request),
            provider="offline",
            model="offline-fixture",
            profile="offline",
        )


def _hooks_for(driver: object) -> DispatchHooks:
    def before(case_id: str, stage: str, attempt: int) -> None:
        setattr(driver, "current", case_id)

    return DispatchHooks(before_send=before)


def test_open_repair_request_unchanged_by_hidden_mutation_and_closed_fail_no_repeat(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "base"
    mut_dir = tmp_path / "mut"
    base_dir.mkdir()
    mut_dir.mkdir()
    base_cfg = _tiny_config(
        base_dir, max_attempts_per_stage=3, max_program_repairs=1
    )
    mut_cfg = _tiny_config(
        mut_dir, max_attempts_per_stage=3, max_program_repairs=1
    )
    base_driver = _SwitchDriver(kind="open_graph", bad_calls=1)
    base_summary = generate_v1(
        base_cfg,
        "open-mut-base",
        provider_factory=lambda profile: base_driver,
        hooks=_hooks_for(base_driver),
    )
    assert base_summary.status == "completed" and base_summary.accepted == 1

    scenarios = build_v1_pilot_scenarios()
    target_id = "v1-transfer-b0-parent"
    for index, scenario in enumerate(scenarios):
        if scenario.id != target_id:
            continue
        raw = scenario.model_dump(mode="python")
        if raw.get("public", {}).get("progress") is None:
            raw["public"].pop("progress", None)
        raw["closed_events"] = [
            {
                **event.model_dump(mode="python"),
                "id": "HIDDEN_CLOSED_EVENT_ID",
                "event": "observation_unavailable",
                "anchor_action": "release_to_human",
                "anchor_target": "HIDDEN_TARGET",
                "expected_terminal": "HIDDEN_SECRET_TERMINAL",
                "overrides": {"secret": "HIDDEN_SECRET_OVERRIDE"},
                "description": "HIDDEN_SECRET_DESCRIPTION",
            }
            for event in scenario.closed_events
        ]
        raw["open_events"] = None
        raw["expected_reason"] = "HIDDEN_SECRET_REASON"
        raw["expected_question"] = "HIDDEN_SECRET_QUESTION"
        raw["meta"] = {
            **dict(raw.get("meta") or {}),
            "hidden_checks": {"secret": "HIDDEN_SECRET_CHECKS"},
        }
        scenarios[index] = V1Scenario.model_validate(raw)
    mut_driver = _SwitchDriver(kind="open_graph", bad_calls=1)
    mut_summary = generate_v1(
        mut_cfg,
        "open-mut-hidden",
        scenarios=scenarios,
        provider_factory=lambda profile: mut_driver,
        hooks=_hooks_for(mut_driver),
    )
    # Closed exam now fails on mutated hidden fields, but this must not trigger
    # another program call or alter the public open repair request.
    assert mut_summary.status in {"completed", "paused"}
    assert mut_summary.accepted == 0 and mut_summary.rejected == 1
    assert mut_driver.counts[(target_id, "program")] == 2

    def repair_snapshot(config: Config, run_id: str) -> dict:
        store = Store(config.database_path)
        try:
            snaps = store.v1_prompt_snapshots_for_case(run_id, target_id)
            snapshot = next(
                s
                for s in snaps
                if s["role"] == "program" and s["variant"] == "repair-1"
            )
            return json.loads(snapshot["payload_json"])
        finally:
            store.close()

    base_snap = repair_snapshot(base_cfg, "open-mut-base")
    mut_snap = repair_snapshot(mut_cfg, "open-mut-hidden")
    assert canonical_json(base_snap) == canonical_json(mut_snap)
    serialized = canonical_json(mut_snap)
    for secret in (
        "HIDDEN_SECRET_TERMINAL",
        "HIDDEN_CLOSED_EVENT_ID",
        "HIDDEN_SECRET_OVERRIDE",
        "HIDDEN_SECRET_DESCRIPTION",
        "HIDDEN_SECRET_REASON",
        "HIDDEN_SECRET_QUESTION",
        "HIDDEN_SECRET_CHECKS",
        "expected_terminal",
        "event_not_triggered",
        "V1RuntimeError",
    ):
        assert secret not in serialized
    user = json.loads(mut_snap["messages"][1]["content"])
    assert set(user) == {"public_input", "previous_answer", "diagnostics"}
    assert user["diagnostics"]
    assert all(set(item) == {"code", "path", "message"} for item in user["diagnostics"])
    assert "expected" not in serialized.lower()

    store = Store(mut_cfg.database_path)
    try:
        row = store.get_case("open-mut-hidden", target_id)
        assert row["reason"].startswith("trace_failed:")
        versions = store.v1_program_versions_for_case("open-mut-hidden", target_id)
        assert [v["variant"] for v in versions] == ["direct", "repair-1"]
        assert versions[-1]["verification"].get("repair_forbidden") == "hidden_closed_trace"
    finally:
        store.close()


def test_invalid_initial_program_json_uses_parse_diag_and_latest_attempt_as_data(
    tmp_path: Path,
) -> None:
    cfg = _tiny_config(
        tmp_path, max_attempts_per_stage=3, max_program_repairs=2
    )
    driver = _ScriptedProgramDriver(["not-json-first", "not-json-second"])
    summary = generate_v1(
        cfg,
        "invalid-json-sequence",
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert summary.status == "completed" and summary.accepted == 1
    assert driver.program_calls == 3
    store = Store(cfg.database_path)
    try:
        versions = store.v1_program_versions_for_case(
            "invalid-json-sequence", "v1-transfer-b0-parent"
        )
        assert [v["variant"] for v in versions] == ["direct", "repair-1", "repair-2"]
        assert [v["status"] for v in versions[:2]] == [
            "invalid_program",
            "invalid_program",
        ]
        snaps = {
            s["variant"]: json.loads(s["payload_json"])
            for s in store.v1_prompt_snapshots_for_case(
                "invalid-json-sequence", "v1-transfer-b0-parent"
            )
            if s["role"] == "program"
        }
        assert set(snaps) == {"direct", "repair-1", "repair-2"}
        user1 = json.loads(snaps["repair-1"]["messages"][1]["content"])
        user2 = json.loads(snaps["repair-2"]["messages"][1]["content"])
        assert user1["previous_answer"] == "not-json-first"
        assert user2["previous_answer"] == "not-json-second"
        assert user1["diagnostics"][0]["code"] == "INVALID_PROGRAM_JSON"
        assert user2["diagnostics"][0]["code"] == "INVALID_PROGRAM_JSON"
        # Raw model output is data in the user message, never system text.
        assert "not-json-first" not in snaps["repair-1"]["messages"][0]["content"]
        assert "not-json-second" not in snaps["repair-2"]["messages"][0]["content"]
        assert snaps["repair-1"]["sha256"] != snaps["direct"]["sha256"]
    finally:
        store.close()


def test_invalid_program_json_respects_zero_and_exhausted_repairs(
    tmp_path: Path,
) -> None:
    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    cfg0 = _tiny_config(
        zero_dir, max_attempts_per_stage=3, max_program_repairs=0
    )
    driver0 = _ScriptedProgramDriver(["bad-json"])
    summary0 = generate_v1(
        cfg0,
        "invalid-json-no-repair",
        provider_factory=lambda profile: driver0,
        hooks=_hooks_for(driver0),
    )
    assert summary0.accepted == 0 and summary0.rejected == 1
    assert driver0.program_calls == 1  # no identical initial retry
    store0 = Store(cfg0.database_path)
    try:
        row0 = store0.get_case("invalid-json-no-repair", "v1-transfer-b0-parent")
        assert row0["reason"] == "invalid_program"
        assert len(
            store0.v1_program_versions_for_case(
                "invalid-json-no-repair", "v1-transfer-b0-parent"
            )
        ) == 1
    finally:
        store0.close()

    one_dir = tmp_path / "one"
    one_dir.mkdir()
    cfg1 = _tiny_config(
        one_dir, max_attempts_per_stage=3, max_program_repairs=1
    )
    driver1 = _ScriptedProgramDriver(["bad-json-1", "bad-json-2"])
    summary1 = generate_v1(
        cfg1,
        "invalid-json-repair-exhausted",
        provider_factory=lambda profile: driver1,
        hooks=_hooks_for(driver1),
    )
    assert summary1.accepted == 0 and summary1.rejected == 1
    assert driver1.program_calls == 2  # max_repairs=1 respected
    store1 = Store(cfg1.database_path)
    try:
        row1 = store1.get_case(
            "invalid-json-repair-exhausted", "v1-transfer-b0-parent"
        )
        assert row1["reason"] == "invalid_program_after_repair"
        versions1 = store1.v1_program_versions_for_case(
            "invalid-json-repair-exhausted", "v1-transfer-b0-parent"
        )
        assert [v["variant"] for v in versions1] == ["direct", "repair-1"]
        assert all(v["status"] == "invalid_program" for v in versions1)
    finally:
        store1.close()


def test_stale_previous_answer_after_repair_is_replaced_by_latest_attempt(
    tmp_path: Path,
) -> None:
    cfg = _tiny_config(
        tmp_path, max_attempts_per_stage=3, max_program_repairs=2
    )
    invalid_graph = canonical_json(
        {
            "version": "v1",
            "status": "ready",
            "entry": "help",
            "nodes": [{"id": "help", "type": "operator", "reason": "forced"}],
            "edges": [],
        }
    )
    driver = _ScriptedProgramDriver([invalid_graph, "not-json-latest"])
    generate_v1(
        cfg,
        "stale-previous",
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert driver.program_calls == 3
    store = Store(cfg.database_path)
    try:
        snaps = {
            s["variant"]: json.loads(s["payload_json"])
            for s in store.v1_prompt_snapshots_for_case(
                "stale-previous", "v1-transfer-b0-parent"
            )
            if s["role"] == "program"
        }
        user1 = json.loads(snaps["repair-1"]["messages"][1]["content"])
        user2 = json.loads(snaps["repair-2"]["messages"][1]["content"])
        assert isinstance(user1["previous_answer"], dict)
        assert user1["diagnostics"][0]["code"] != "INVALID_PROGRAM_JSON"
        # Repair-2 must use repair-1 raw output and parse diagnostics, not the
        # stale first graph/diagnostics.
        assert user2["previous_answer"] == "not-json-latest"
        assert user2["diagnostics"][0]["code"] == "INVALID_PROGRAM_JSON"
    finally:
        store.close()


class _TimeoutTargetProgramDriver(ProviderRunnable):
    def __init__(self, target: str = "v1-transfer-b0-parent") -> None:
        self.target = target
        self.current: str | None = None
        self.calls: list[tuple[str | None, str]] = []

    async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
        self.calls.append((self.current, request.stage))
        if self.current == self.target and request.stage == "program":
            raise ProviderError(
                "timeout",
                "simulated timeout after send",
                provider="offline",
                model="scripted",
                profile="offline",
            )
        return ProviderResult(
            text=offline_response_text(request),
            provider="offline",
            model="offline-fixture",
            profile="offline",
        )


def test_uncertain_resolved_consumes_attempt_limit_and_budget_on_resume(
    tmp_path: Path,
) -> None:
    from qwen_sg.budget import BudgetManager
    from qwen_sg.v1_pipeline import _program_attempt_count, resume_v1

    cfg = _tiny_config(
        tmp_path, max_attempts_per_stage=1, max_program_repairs=0
    )
    timeout_driver = _TimeoutTargetProgramDriver()
    first = generate_v1(
        cfg,
        "uncertain-resolved-1",
        provider_factory=lambda profile: timeout_driver,
        hooks=_hooks_for(timeout_driver),
    )
    assert first.status == "paused" and first.error_class == "uncertain"
    assert first.uncertain_requests == 1
    assert sum(1 for _c, st in timeout_driver.calls if st == "program") == 1
    store = Store(cfg.database_path)
    try:
        uncertain = store.uncertain_attempts("uncertain-resolved-1")
        assert len(uncertain) == 1 and uncertain[0]["status"] == "uncertain"
        uncertain_reservation = next(
            r
            for r in store.reservations_for_run("uncertain-resolved-1")
            if r["status"] == "uncertain"
        )
        reserved_tokens = int(uncertain_reservation["reserved_tokens"] or 0)
        assert reserved_tokens > 0
    finally:
        store.close()

    # Automatic resumption without explicit decision must not send anything.
    auto_driver = _ScriptedProgramDriver([])
    paused = resume_v1(
        cfg,
        "uncertain-resolved-1",
        database_path=cfg.database_path,
        provider_factory=lambda profile: auto_driver,
        hooks=_hooks_for(auto_driver),
    )
    assert paused.status == "paused" and paused.error_class == "uncertain_attempts"
    assert auto_driver.calls == []

    # Explicit abandonment resolves the attempt, but it still consumes the
    # single allowed stage attempt and the already reserved budget/tokens.
    valid_driver = _ScriptedProgramDriver([])
    resumed = resume_v1(
        cfg,
        "uncertain-resolved-1",
        database_path=cfg.database_path,
        provider_factory=lambda profile: valid_driver,
        hooks=_hooks_for(valid_driver),
        abandon_uncertain=True,
    )
    assert resumed.status == "paused"
    assert resumed.accepted == 0 and resumed.rejected == 1
    assert resumed.error_class == "max_candidates_exhausted"
    assert valid_driver.program_calls == 0
    store = Store(cfg.database_path)
    try:
        attempts = store.attempts_for_case(
            "uncertain-resolved-1", "v1-transfer-b0-parent"
        )
        program_attempts = [a for a in attempts if a["stage"] == "program"]
        assert [a["status"] for a in program_attempts] == ["uncertain_resolved"]
        assert _program_attempt_count(
            store, "uncertain-resolved-1", "v1-transfer-b0-parent"
        ) == 1
        reservation = next(
            r
            for r in store.reservations_for_run("uncertain-resolved-1")
            if r["stage"] == "program"
        )
        assert reservation["status"] == "reconciled"
        assert reservation["reason"] == "abandon_uncertain"
        assert int(reservation["actual_tokens"]) == reserved_tokens
        manager = BudgetManager(cfg)
        manager.restore_from_store(store, "uncertain-resolved-1")
        assert manager.spent_tokens >= reserved_tokens
        metrics = v1_run_metrics(
            cases=store.list_v1_cases("uncertain-resolved-1"),
            attempts=store.attempts_for_run("uncertain-resolved-1"),
            reservations=store.reservations_for_run("uncertain-resolved-1"),
            diagnostics=store.v1_diagnostics_for_run("uncertain-resolved-1"),
            versions=store.v1_program_versions_for_run("uncertain-resolved-1"),
            run_row=store.get_run("uncertain-resolved-1"),
            traces=store.traces_for_run("uncertain-resolved-1"),
        )
        assert metrics["tokens"] >= reserved_tokens
        assert metrics["uncertain_requests"] == 0
        assert metrics["uncertain_resolved_requests"] == 1
    finally:
        store.close()


def test_uncertain_resolved_limit_three_allows_retry_but_never_exceeds_total(
    tmp_path: Path,
) -> None:
    from qwen_sg.v1_pipeline import _program_attempt_count, resume_v1

    class SequencedTimeoutDriver(ProviderRunnable):
        def __init__(self, timeouts: int) -> None:
            self.timeouts = timeouts
            self.program_calls = 0
            self.calls: list[tuple[str | None, str]] = []
            self.current: str | None = None

        async def ainvoke(self, request: StageRequest, config=None, **kwargs):
            self.calls.append((self.current, request.stage))
            if (
                self.current == "v1-transfer-b0-parent"
                and request.stage == "program"
            ):
                self.program_calls += 1
                if self.program_calls <= self.timeouts:
                    raise ProviderError(
                        "timeout",
                        "simulated timeout after send",
                        provider="offline",
                        model="scripted",
                        profile="offline",
                    )
            return ProviderResult(
                text=offline_response_text(request),
                provider="offline",
                model="scripted",
                profile="offline",
            )

    cfg = _tiny_config(
        tmp_path, max_attempts_per_stage=3, max_program_repairs=2
    )
    # Two ambiguous sends consume two of three attempts; the third succeeds.
    driver1 = SequencedTimeoutDriver(timeouts=1)
    first = generate_v1(
        cfg,
        "uncertain-limit-3",
        provider_factory=lambda profile: driver1,
        hooks=_hooks_for(driver1),
    )
    assert first.status == "paused" and first.error_class == "uncertain"

    driver2 = SequencedTimeoutDriver(timeouts=1)
    second = resume_v1(
        cfg,
        "uncertain-limit-3",
        database_path=cfg.database_path,
        provider_factory=lambda profile: driver2,
        hooks=_hooks_for(driver2),
        abandon_uncertain=True,
    )
    assert second.status == "paused" and second.error_class == "uncertain"
    assert driver2.program_calls == 1

    driver3 = SequencedTimeoutDriver(timeouts=0)
    third = resume_v1(
        cfg,
        "uncertain-limit-3",
        database_path=cfg.database_path,
        provider_factory=lambda profile: driver3,
        hooks=_hooks_for(driver3),
        abandon_uncertain=True,
    )
    assert third.status == "completed"
    assert third.accepted == 1 and third.rejected == 0
    assert driver3.program_calls == 1
    store = Store(cfg.database_path)
    try:
        program_attempts = [
            a
            for a in store.attempts_for_case(
                "uncertain-limit-3", "v1-transfer-b0-parent"
            )
            if a["stage"] == "program"
        ]
        assert [a["status"] for a in program_attempts] == [
            "uncertain_resolved",
            "uncertain_resolved",
            "ok",
        ]
        assert _program_attempt_count(
            store, "uncertain-limit-3", "v1-transfer-b0-parent"
        ) == 3
    finally:
        store.close()


def test_uncertain_resolved_repair_counts_persist_across_resume(
    tmp_path: Path,
) -> None:
    from qwen_sg.v1_pipeline import _program_attempt_count, resume_v1

    class RepairTimeoutDriver(ProviderRunnable):
        def __init__(self, *, mode: str) -> None:
            self.mode = mode
            self.program_calls = 0
            self.calls: list[tuple[str | None, str]] = []
            self.current: str | None = None

        async def ainvoke(self, request: StageRequest, config=None, **kwargs):
            self.calls.append((self.current, request.stage))
            if (
                self.current == "v1-transfer-b0-parent"
                and request.stage == "program"
            ):
                self.program_calls += 1
                if self.mode == "invalid-then-timeout":
                    if self.program_calls == 1:
                        return ProviderResult(
                            text="not valid json",
                            provider="offline",
                            model="scripted",
                            profile="offline",
                        )
                    if self.program_calls == 2:
                        raise ProviderError(
                            "timeout",
                            "simulated timeout on repair",
                            provider="offline",
                            model="scripted",
                            profile="offline",
                        )
                if self.mode == "invalid":
                    return ProviderResult(
                        text="not valid json",
                        provider="offline",
                        model="scripted",
                        profile="offline",
                    )
            return ProviderResult(
                text=offline_response_text(request),
                provider="offline",
                model="scripted",
                profile="offline",
            )

    cfg = _tiny_config(
        tmp_path,
        max_attempts_per_stage=4,
        max_program_repairs=1,
    )
    first_driver = RepairTimeoutDriver(mode="invalid-then-timeout")
    first = generate_v1(
        cfg,
        "repair-timeout-resume",
        provider_factory=lambda profile: first_driver,
        hooks=_hooks_for(first_driver),
    )
    assert first.status == "paused" and first.error_class == "uncertain"
    assert first_driver.program_calls == 2

    # The abandoned repair attempt still counts as a repair.  After resume one
    # more direct attempt is allowed by max_attempts, but no second repair.
    resumed_driver = RepairTimeoutDriver(mode="invalid")
    resumed = resume_v1(
        cfg,
        "repair-timeout-resume",
        database_path=cfg.database_path,
        provider_factory=lambda profile: resumed_driver,
        hooks=_hooks_for(resumed_driver),
        abandon_uncertain=True,
    )
    assert resumed.status == "paused"
    assert resumed.accepted == 0 and resumed.rejected == 1
    assert resumed_driver.program_calls == 1
    store = Store(cfg.database_path)
    try:
        attempts = [
            a
            for a in store.attempts_for_case(
                "repair-timeout-resume", "v1-transfer-b0-parent"
            )
            if a["stage"] == "program"
        ]
        assert [a["status"] for a in attempts] == [
            "rejected",
            "uncertain_resolved",
            "rejected",
        ]
        assert _program_attempt_count(
            store, "repair-timeout-resume", "v1-transfer-b0-parent"
        ) == 3
        snapshots = store.v1_prompt_snapshots_for_case(
            "repair-timeout-resume", "v1-transfer-b0-parent"
        )
        program_repairs = [
            row for row in snapshots
            if row["role"] == "program"
            and str(row["variant"]).startswith("repair-")
        ]
        assert len(program_repairs) == 1
        assert program_repairs[0]["variant"] == "repair-1"
    finally:
        store.close()


def test_blocked_and_clarification_public_basis_accept_paraphrases_and_reject_bad(
    tmp_path: Path,
) -> None:
    from qwen_sg.llm.base import canonical_json
    from qwen_sg.v1_models import V1Blocked

    scenarios = {item.id: item for item in build_v1_pilot_scenarios()}
    blocked_public = scenarios["v1-blocked-b3"].public
    clarification_public = scenarios["v1-clarification-b0"].public
    from qwen_sg.v1_task_compat import (
        validate_blocked_reason_public,
        validate_clarification_question_public,
    )

    good_blocked = validate_blocked_reason_public(
        blocked_public,
        "Задача невыполнима: нет совместимого прямолинейного планировщика LIN.",
    )
    assert good_blocked.ok is True
    assert "missing_linear" in good_blocked.matched_categories
    assert not validate_blocked_reason_public(
        blocked_public, "Нет свободного времени на выполнение."
    ).ok
    assert not validate_blocked_reason_public(
        blocked_public, "Цель уже достигнута, инструмент доступен."
    ).ok
    assert not validate_blocked_reason_public(
        blocked_public, "Уточните, какой кубик использовать."
    ).ok

    good_clarification = validate_clarification_question_public(
        clarification_public,
        "Какой из красных кубиков — из A или C — нужно перенести?",
    )
    assert good_clarification.ok is True
    assert "object_choice" in good_clarification.matched_categories
    assert not validate_clarification_question_public(
        clarification_public, "В какую зону положить кубик?"
    ).ok
    assert not validate_clarification_question_public(
        clarification_public, "Какой маркер использовать для отметки?"
    ).ok
    assert not validate_clarification_question_public(
        clarification_public, "Уточните, какого человека позвать?"
    ).ok

    # Broader paraphrases and public-fact contradictions for both answer kinds.
    blocked_b2 = scenarios["v1-blocked-b2"].public
    assert validate_blocked_reason_public(
        blocked_b2, "Установка захвата запрещена: разрешения нет."
    ).ok
    assert validate_blocked_reason_public(
        blocked_public,
        "Инструмент доступен, но нет прямолинейного планировщика.",
    ).ok
    assert validate_blocked_reason_public(
        blocked_b2,
        "Инструмент доступен, но нет разрешённого способа установить захват.",
    ).ok
    assert not validate_blocked_reason_public(
        blocked_b2,
        "Разрешение на установку захвата есть, но нет времени.",
    ).ok
    assert not validate_blocked_reason_public(
        blocked_b2, "Задача уже выполнена, захват установлен."
    ).ok
    assert not validate_blocked_reason_public(
        blocked_public, "Прямолинейный LIN-планировщик доступен и разрешён."
    ).ok
    assert validate_blocked_reason_public(
        blocked_public, "LIN-планировщик недоступен."
    ).ok
    assert validate_clarification_question_public(
        clarification_public, "Кубик из зоны A или из зоны C?"
    ).ok
    assert validate_clarification_question_public(
        clarification_public, "Какой кубик?"
    ).ok
    assert validate_clarification_question_public(
        clarification_public, "Уточните, кубик из A или C?"
    ).ok
    assert not validate_clarification_question_public(
        clarification_public, "Какой кубик из зоны B?"
    ).ok
    assert not validate_clarification_question_public(
        clarification_public, "Какой кубик перенести: красный или синий?"
    ).ok
    assert validate_clarification_question_public(
        clarification_public, "Какой из красных кубиков перенести?"
    ).ok
    assert not validate_clarification_question_public(
        clarification_public, "Какой из зелёных кубиков перенести?"
    ).ok

    # Pipeline accepts a grounded paraphrase and rejects an irrelevant reason
    # without repeating the call.
    blocked_scenarios = [
        item for item in build_v1_block(3) if item.status == "blocked"
    ]
    blocked_scenario = blocked_scenarios[0]
    _, cfg_ok = _custom_config(
        tmp_path / "blocked_ok",
        max_attempts_per_stage=2,
        max_program_repairs=1,
        splits={"train": 1, "validation": 0, "test": 0},
        status_counts={"ready": 0, "blocked": 1, "clarification_required": 0},
        ready_family_counts={
            "transfer": 0, "handover": 0, "tool_use": 0, "composite": 0,
        },
    ) if (tmp_path / "blocked_ok").mkdir(exist_ok=True) is None else (None, None)
    good_driver = _ScriptedProgramDriver(
        [
            canonical_json(
                V1Blocked(
                    version="v1",
                    status="blocked",
                    reason=(
                        "Выполнение невозможно: в каталоге нет совместимого "
                        "прямолинейного LIN-планировщика."
                    ),
                ).model_dump(mode="json")
            )
        ],
        target=blocked_scenario.id,
    )
    summary = generate_v1(
        cfg_ok,
        "blocked-paraphrase",
        scenarios=[blocked_scenario],
        provider_factory=lambda profile: good_driver,
        hooks=_hooks_for(good_driver),
    )
    assert summary.status == "completed" and summary.accepted == 1
    assert summary.rejected == 0

    bad_dir = tmp_path / "blocked_bad"
    bad_dir.mkdir()
    _, cfg_bad = _custom_config(
        bad_dir,
        max_attempts_per_stage=2,
        max_program_repairs=1,
        splits={"train": 1, "validation": 0, "test": 0},
        status_counts={"ready": 0, "blocked": 1, "clarification_required": 0},
        ready_family_counts={
            "transfer": 0, "handover": 0, "tool_use": 0, "composite": 0,
        },
    )
    bad_driver = _ScriptedProgramDriver(
        [
            canonical_json(
                V1Blocked(
                    version="v1",
                    status="blocked",
                    reason="Нет свободного времени на выполнение.",
                ).model_dump(mode="json")
            )
        ],
        target=blocked_scenario.id,
    )
    bad_summary = generate_v1(
        cfg_bad,
        "blocked-irrelevant",
        scenarios=[blocked_scenario],
        provider_factory=lambda profile: bad_driver,
        hooks=_hooks_for(bad_driver),
    )
    assert bad_summary.status == "paused"
    assert bad_summary.accepted == 0 and bad_summary.rejected == 1
    assert bad_driver.program_calls == 1
    store = Store(cfg_bad.database_path)
    try:
        row = store.get_case("blocked-irrelevant", blocked_scenario.id)
        assert row["reason"].startswith("blocked_reason_mismatch:")
    finally:
        store.close()

    # Clarification paraphrase accepted in corpus validation, contradictory
    # question rejected.
    from qwen_sg.v1_corpus import V1Case, validate_v1_corpus

    clarify_scenario = scenarios["v1-clarification-b0"]
    base_case = V1Case(
        case_id=clarify_scenario.id,
        group_id=clarify_scenario.group_id,
        episode_id=clarify_scenario.episode_id,
        family=clarify_scenario.family,
        status=clarify_scenario.status,
        public=clarify_scenario.public,
        answer_json=canonical_json(
            {
                "version": "v1",
                "status": "clarification_required",
                "question": "Какой из красных кубиков — из A или C — нужно перенести?",
            }
        ),
        split="train",
        mode=clarify_scenario.public.mode,
    )
    _, check_cfg = _custom_config(
        bad_dir,
        name="clarify-check.yaml",
        splits={"train": 1, "validation": 0, "test": 0},
        status_counts={"ready": 0, "blocked": 0, "clarification_required": 1},
        ready_family_counts={
            "transfer": 0, "handover": 0, "tool_use": 0, "composite": 0,
        },
    )
    report_good = validate_v1_corpus(
        [base_case], None, config=check_cfg
    )
    assert not any(
        "clarification_question_mismatch" in error for error in report_good.errors
    )
    bad_case = base_case.model_copy(
        update={
            "answer_json": canonical_json(
                {
                    "version": "v1",
                    "status": "clarification_required",
                    "question": "В какую зону положить кубик?",
                }
            )
        }
    )
    report_bad = validate_v1_corpus([bad_case], None, config=check_cfg)
    assert any(
        "clarification_question_mismatch" in error for error in report_bad.errors
    )


def test_blocked_basis_negation_scope_and_tool_referents_without_ids() -> None:
    from qwen_sg.v1_task_compat import validate_blocked_reason_public

    def blocked_public(block: int):
        blocked = [
            scenario for scenario in build_v1_block(block)
            if scenario.status == "blocked"
        ]
        assert len(blocked) == 1
        return blocked[0].public

    grasp_blocked = blocked_public(0)
    mark_blocked = blocked_public(4)

    # Same-tool pronoun under a concessive clause contradicts a missing tool.
    rejected = validate_blocked_reason_public(
        grasp_blocked, "Нет инструмента, хотя он доступен и установлен."
    )
    assert rejected.ok is False
    assert rejected.code == "blocked_reason_contradicts_public_facts"
    assert not validate_blocked_reason_public(
        grasp_blocked, "Нет инструмента, хотя он установлен."
    ).ok
    assert not validate_blocked_reason_public(
        grasp_blocked, "Инструмент доступен без ограничений."
    ).ok
    assert not validate_blocked_reason_public(
        grasp_blocked, "Нет времени на инструмент."
    ).ok

    # Marker vs grasp vs other referents are distinct public causes.
    for reason in (
        "Нет маркера для отметки.",
        "Маркер недоступен.",
        "Инструмент для маркировки отсутствует.",
    ):
        assert validate_blocked_reason_public(mark_blocked, reason).ok, reason
    for reason in (
        "Нет захвата.",
        "Захват недоступен.",
        "Нет детали.",
        "Нет инструмента для захвата.",
        "Нет маркера, хотя он доступен и установлен.",
    ):
        assert not validate_blocked_reason_public(mark_blocked, reason).ok, reason

    for reason in (
        "Нет захвата.",
        "Захват недоступен.",
        "Нет подходящего инструмента.",
        "Нет инструмента, который доступен.",
    ):
        assert validate_blocked_reason_public(grasp_blocked, reason).ok, reason
    for reason in (
        "Нет маркера для отметки.",
        "Маркер недоступен.",
        "Нет детали.",
        "Нет инструмента для маркировки.",
    ):
        assert not validate_blocked_reason_public(grasp_blocked, reason).ok, reason

    # An unrelated available tool does not contradict a missing specific marker.
    assert validate_blocked_reason_public(
        mark_blocked, "Инструмент доступен, но нет маркера для отметки."
    ).ok
    assert not validate_blocked_reason_public(
        grasp_blocked, "Инструмент доступен, но нет захвата."
    ).ok


def test_accumulation_recovers_finalized_case_without_processing_or_overwrite(
    tmp_path: Path,
) -> None:
    cfg = _tiny_config(tmp_path)
    driver = _ScriptedProgramDriver([])
    first = generate_v1(
        cfg,
        "recover-finalized",
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert first.status == "completed" and first.accepted == 1
    store = Store(cfg.database_path)
    try:
        case_before = store.get_case("recover-finalized", "v1-transfer-b0-parent")
        attempts_before = store.attempts_for_case(
            "recover-finalized", "v1-transfer-b0-parent"
        )
        candidate = store.candidates_for_run("recover-finalized")[0]
        assert candidate["status"] == "accepted"
        # Simulate crash after finalize_v1_case and before final candidate row.
        store.record_candidate(
            "recover-finalized",
            1,
            "v1-transfer-b0-parent",
            "processing",
            group_id=candidate["group_id"],
            meta={"split": "train"},
        )
        store.update_run_status(
            "recover-finalized",
            "paused",
            error_class="interrupted",
            error_message="simulated crash window",
            pause_reason="interrupted",
        )
    finally:
        store.close()
    recovery_driver = _ScriptedProgramDriver([])
    resumed = resume_v1(
        cfg,
        "recover-finalized",
        database_path=cfg.database_path,
        scenarios=build_v1_accumulation_scenarios(1),
        provider_factory=lambda profile: recovery_driver,
        hooks=_hooks_for(recovery_driver),
    )
    assert resumed.status == "completed" and resumed.accepted == 1
    assert recovery_driver.calls == []  # no provider/model repeat
    store = Store(cfg.database_path)
    try:
        case_after = store.get_case("recover-finalized", "v1-transfer-b0-parent")
        assert case_after == case_before
        assert (
            store.attempts_for_case("recover-finalized", "v1-transfer-b0-parent")
            == attempts_before
        )
        candidate_after = store.candidates_for_run("recover-finalized")[0]
        assert candidate_after["status"] == "accepted"
        meta = json.loads(candidate_after["meta_json"])
        assert meta["recovered_after_finalize"] is True
    finally:
        store.close()


def test_accumulation_recovers_finalized_rejected_case_after_record_window(
    tmp_path: Path,
) -> None:
    pair = build_v1_block(5)[:2]
    _, cfg = _custom_config(
        tmp_path,
        name="recover-rejected.yaml",
        target_cases=2,
        max_candidates=2,
        splits={"train": 2, "validation": 0, "test": 0},
        status_counts={"ready": 2, "blocked": 0, "clarification_required": 0},
        ready_family_counts={
            "transfer": 2, "handover": 0, "tool_use": 0, "composite": 0,
        },
        max_program_repairs=0,
    )
    driver = _ScriptedProgramDriver(["not valid json"], target=pair[0].id)
    first = generate_v1(
        cfg,
        "recover-rejected",
        scenarios=pair,
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert first.status == "paused"
    assert first.accepted == 1 and first.rejected == 1
    store = Store(cfg.database_path)
    try:
        rejected_before = store.get_case("recover-rejected", pair[0].id)
        attempts_before = store.attempts_for_case(
            "recover-rejected", pair[0].id
        )
        rows = store.candidates_for_run("recover-rejected")
        rejected_row = next(
            row for row in rows if row["scenario_id"] == pair[0].id
        )
        assert rejected_row["status"] == "rejected"
        store.record_candidate(
            "recover-rejected",
            int(rejected_row["ordinal"]),
            pair[0].id,
            "processing",
            group_id=pair[0].group_id,
            meta={"split": "train"},
        )
        store.update_run_status(
            "recover-rejected",
            "paused",
            error_class="interrupted",
            error_message="simulated crash window",
            pause_reason="interrupted",
        )
    finally:
        store.close()
    resumed_driver = _ScriptedProgramDriver([])
    resumed = resume_v1(
        cfg,
        "recover-rejected",
        database_path=cfg.database_path,
        scenarios=pair,
        provider_factory=lambda profile: resumed_driver,
        hooks=_hooks_for(resumed_driver),
    )
    assert resumed.status == "paused"
    assert resumed.accepted == 1 and resumed.rejected == 1
    assert resumed_driver.calls == []
    store = Store(cfg.database_path)
    try:
        assert store.get_case("recover-rejected", pair[0].id) == rejected_before
        assert (
            store.attempts_for_case("recover-rejected", pair[0].id)
            == attempts_before
        )
        rows = store.candidates_for_run("recover-rejected")
        restored = next(
            row for row in rows if row["scenario_id"] == pair[0].id
        )
        assert restored["status"] == "rejected"
        assert restored["reason"] == rejected_before["reason"]
        assert json.loads(restored["meta_json"])["recovered_after_finalize"] is True
        report = store.load_v1_report("recover-rejected")
        assert report is not None and report.passed is False
        assert report.accumulation["accepted_unique"] == 1
        assert report.accumulation["rejected_candidates"] == 1
        assert report.accumulation["considered"] == 2
    finally:
        store.close()


def test_accumulation_short_stream_stopiteration_and_pause_report_for_rejections(
    tmp_path: Path,
) -> None:
    sample = build_v1_block(5)
    pair = sample[:2]
    short_dir = tmp_path / "short"
    short_dir.mkdir()
    _, short_cfg = _ready_pair_config(short_dir, "short.yaml")
    short_driver = _ScriptedProgramDriver([])
    summary = generate_v1(
        short_cfg,
        "short-stream",
        scenarios=[pair[0]],
        provider_factory=lambda profile: short_driver,
        hooks=_hooks_for(short_driver),
    )
    assert summary.status == "paused"
    assert summary.error_class == "candidate_stream_exhausted"
    assert summary.accepted == 1 and summary.rejected == 0
    store = Store(short_cfg.database_path)
    try:
        report = store.load_v1_report("short-stream")
        assert report is not None and report.passed is False
        assert report.accumulation["stop_reason"] == "candidate_stream_exhausted"
        assert any(
            "candidate_stream_exhausted" in error for error in report.errors
        )
    finally:
        store.close()

    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()
    _, pause_cfg = _custom_config(
        pause_dir,
        name="pause.yaml",
        target_cases=2,
        max_candidates=2,
        splits={"train": 2, "validation": 0, "test": 0},
        status_counts={"ready": 2, "blocked": 0, "clarification_required": 0},
        ready_family_counts={
            "transfer": 2, "handover": 0, "tool_use": 0, "composite": 0,
        },
        pause_after_rejections=1,
        max_program_repairs=0,
    )
    reject_driver = _ScriptedProgramDriver(
        ["not valid json"], target=pair[0].id
    )
    paused = generate_v1(
        pause_cfg,
        "consecutive-pause",
        scenarios=pair,
        provider_factory=lambda profile: reject_driver,
        hooks=_hooks_for(reject_driver),
    )
    assert paused.status == "paused"
    assert paused.error_class == "consecutive_rejections"
    assert reject_driver.program_calls == 1
    store = Store(pause_cfg.database_path)
    try:
        report = store.load_v1_report("consecutive-pause")
        assert report is not None and report.passed is False
        assert report.accumulation["stop_reason"] == "consecutive_rejections"
        assert any(
            "consecutive_rejections" in error for error in report.errors
        )
    finally:
        store.close()


def test_new_metrics_flow_through_summary_status_generate_and_review(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from qwen_sg.cli import app
    from qwen_sg.export import export_v1_run
    from qwen_sg.pipeline import run_status
    from qwen_sg.v1_review import build_review_report

    cfg_path, cfg = _ready_pair_config(tmp_path, "metrics.yaml")
    pair = build_v1_block(5)[:2]
    driver = _ScriptedProgramDriver([])
    summary = generate_v1(
        cfg,
        "metrics-run",
        scenarios=pair,
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert summary.status == "completed" and summary.accepted == 2
    assert summary.unique_tasks == 2
    assert summary.complete_pairs == 1
    assert summary.prepared_continuations == 0
    assert summary.uncertain_resolved_requests == 0
    assert summary.cost_per_accepted_case is not None
    assert summary.cost_per_unique_task is not None
    assert summary.results_separation["fixture_results"] == "present"
    assert summary.results_separation["external_generation"] == "not_run"
    assert summary.results_separation["qwen_evaluation"] == "not_evaluated"
    assert summary.executed_coverage["available"] is True
    assert summary.executed_coverage["executed_pair_count"] >= 1
    assert summary.executed_coverage["executed_pairs_by_split"]["train"]

    status = run_status("metrics-run", database_path=cfg.database_path)
    status_payload = status.model_dump(mode="json")
    assert status.unique_tasks == 2
    assert status.complete_pairs == 1
    assert status.cost_per_unique_task == summary.cost_per_unique_task
    assert status.results_separation == summary.results_separation
    assert status.executed_coverage["available"] is True
    assert status.uncertain_resolved_requests == 0
    for key in (
        "unique_tasks", "complete_pairs", "cost_per_unique_task",
        "results_separation", "executed_coverage",
        "uncertain_resolved_requests",
    ):
        assert key in status_payload

    review_root = tmp_path / "reviews"
    review = build_review_report(
        "metrics-run", cfg.database_path, runs_root=review_root
    )
    assert review["unique_tasks"] == 2
    assert review["complete_pairs"] == 1
    assert review["cost_per_unique_task"] == summary.cost_per_unique_task
    assert review["results_separation"]["qwen_evaluation"] == "not_evaluated"
    assert review["executed_coverage"]["available"] is True
    assert review["uncertain_resolved_requests"] == 0
    markdown = (
        review_root / "metrics-run" / "review.md"
    ).read_text(encoding="utf-8")
    assert "Уникальных задач" in markdown
    assert "Исполненное покрытие" in markdown
    assert "разрешённых неопределённых" in markdown

    # CLI generate/status serialization includes the same fields.
    cli_dir = tmp_path / "cli"
    cli_dir.mkdir()
    cli_cfg_path, cli_cfg = _ready_pair_config(cli_dir, "cli.yaml")
    runner = CliRunner()
    generated = runner.invoke(
        app,
        [
            "generate", "--config", str(cli_cfg_path), "--offline",
            "--run-id", "cli-metrics",
        ],
    )
    assert generated.exit_code == 0, generated.output
    gen_payload = json.loads(generated.output)
    assert gen_payload["unique_tasks"] == 2
    assert gen_payload["complete_pairs"] == 1
    assert gen_payload["executed_coverage"]["available"] is True
    assert gen_payload["results_separation"]["fixture_results"] == "present"
    cli_status = runner.invoke(
        app,
        [
            "status", "--run-id", "cli-metrics",
            "--database", str(cli_cfg.database_path),
        ],
    )
    assert cli_status.exit_code == 0, cli_status.output
    status_cli = json.loads(cli_status.output)
    assert status_cli["unique_tasks"] == 2
    assert status_cli["complete_pairs"] == 1
    assert status_cli["cost_per_unique_task"] == gen_payload["cost_per_unique_task"]
    assert status_cli["uncertain_resolved_requests"] == 0


def test_real_blocks_ge5_are_meaningful_unique_and_respect_quotas() -> None:
    from qwen_sg.v1_corpus import v1_pilot_quotas
    from qwen_sg.v1_planner import plan_answer_v1
    from qwen_sg.v1_graph import validate_graph

    scenarios = build_v1_block(5)
    assert len(scenarios) == 12
    for scenario in scenarios:
        public = scenario.public
        for obj in public.scene.objects:
            assert "variant" not in (obj.properties or {})
            assert not (obj.color or "").startswith("color")
        assert any(
            str(obj.id).startswith("decoy_5_") for obj in public.scene.objects
        )
        if scenario.status == "ready":
            answer = plan_answer_v1(public)
            assert answer.status == "ready"
            assert validate_graph(answer, public).valid
        else:
            assert plan_answer_v1(public).status == scenario.status

    # Colour + meaningful route topology/decoy variation gives distinct tasks
    # even for blocks with the same palette colour.
    block5 = build_v1_block(5)
    block17 = build_v1_block(17)
    assert block5[0].public.scene.objects[0].color == block17[0].public.scene.objects[0].color
    rel5 = block5[0].public.scene.relations[0]
    rel17 = block17[0].public.scene.relations[0]
    assert (rel5.direct, rel5.detour) != (rel17.direct, rel17.detour)
    assert any(o.id.startswith("decoy_5_") for o in block5[0].public.scene.objects)
    assert any(o.id.startswith("decoy_17_") for o in block17[0].public.scene.objects)
    semantics = [v1_semantic_fingerprint(item.public) for item in [*block5, *block17]]
    assert len(set(semantics)) == 24

    # Quotas and dedup on the real sample block.
    import tempfile

    quota_dir = Path(tempfile.mkdtemp(prefix="qwen-block-quota-"))
    _, cfg = _custom_config(
        quota_dir,
        target_cases=12,
        max_candidates=12,
        splits={"train": 12, "validation": 0, "test": 0},
        status_counts={"ready": 10, "blocked": 1, "clarification_required": 1},
        ready_family_counts={
            "transfer": 4, "handover": 2, "tool_use": 2, "composite": 2,
        },
    )
    quotas = v1_pilot_quotas(12, config=cfg)
    acc = V1CorpusAccumulator(
        target_cases=12, max_candidates=12, quotas=quotas, config=cfg
    )
    for scenario in block5:
        decision = acc.index.decide(
            scenario.id, scenario.public, group_id=scenario.group_id
        )
        assert decision.status in {"new", "contrast"}
        acc.record_accepted(
            scenario.id,
            scenario.public,
            split="train",
            status=scenario.status,
            family=scenario.family if scenario.status == "ready" else None,
            group_id=scenario.group_id,
        )
    snapshot = acc.snapshot()
    assert snapshot.accepted_unique == 12
    assert snapshot.status == "reached"
    assert snapshot.deficits == {}
    assert snapshot.duplicate_candidates == 0
    duplicate_decision = acc.index.decide("duplicate-real-b5", block5[0].public)
    assert duplicate_decision.status in {"duplicate", "suspect"}
    acc.record_duplicate("duplicate-real-b5", block5[0].public)
    after_dup = acc.snapshot()
    assert after_dup.accepted_unique == 12
    assert after_dup.duplicate_candidates == 1
    assert after_dup.considered == 13
    assert after_dup.deficits == {}


def test_real_block_sample_resume_and_export(tmp_path: Path) -> None:
    from qwen_sg.export import export_v1_run

    scenarios = build_v1_block(5)
    _, cfg = _custom_config(
        tmp_path,
        name="block12.yaml",
        target_cases=12,
        max_candidates=12,
        splits={"train": 12, "validation": 0, "test": 0},
        status_counts={"ready": 10, "blocked": 1, "clarification_required": 1},
        ready_family_counts={
            "transfer": 4, "handover": 2, "tool_use": 2, "composite": 2,
        },
    )
    first_driver = _ScriptedProgramDriver([])
    first = generate_v1(
        cfg,
        "block-sample",
        scenarios=scenarios[:1],
        provider_factory=lambda profile: first_driver,
        hooks=_hooks_for(first_driver),
    )
    assert first.status == "paused"
    assert first.error_class == "candidate_stream_exhausted"
    assert first.accepted == 1
    first_id = scenarios[0].id
    first_calls = list(first_driver.calls)

    resume_driver = _ScriptedProgramDriver([])
    resumed = resume_v1(
        cfg,
        "block-sample",
        database_path=cfg.database_path,
        scenarios=scenarios,
        provider_factory=lambda profile: resume_driver,
        hooks=_hooks_for(resume_driver),
    )
    assert resumed.status == "completed"
    assert resumed.accepted == 12 and resumed.rejected == 0
    assert not any(case_id == first_id for case_id, _stage in resume_driver.calls)
    assert first_calls  # first run really paid for the first case

    out_a = tmp_path / "export-a"
    out_b = tmp_path / "export-b"
    manifest = export_v1_run(
        "block-sample", out_a, database_path=cfg.database_path
    )
    export_v1_run("block-sample", out_b, database_path=cfg.database_path)
    assert manifest.unique_cases == 12
    assert manifest.unique_tasks == 12
    assert manifest.splits == {"train": 12, "validation": 0, "test": 0}
    assert manifest.unique_groups == len({item.group_id for item in scenarios})
    for path in out_a.rglob("*"):
        if path.is_file():
            rel = path.relative_to(out_a)
            assert path.read_bytes() == (out_b / rel).read_bytes(), rel


def test_pilot_quotas_respect_custom_splits_and_validate_per_split_sums(
    tmp_path: Path,
) -> None:
    from qwen_sg.v1_corpus import SPLITS, preflight_v1

    default = v1_pilot_quotas(60)
    assert default.split_sizes == {"train": 36, "validation": 12, "test": 12}
    assert default.status == {
        "train": {"ready": 30, "blocked": 3, "clarification_required": 3},
        "validation": {"ready": 10, "blocked": 1, "clarification_required": 1},
        "test": {"ready": 10, "blocked": 1, "clarification_required": 1},
    }
    assert default.families_ready == {
        "train": {"transfer": 12, "handover": 6, "tool_use": 6, "composite": 6},
        "validation": {"transfer": 4, "handover": 2, "tool_use": 2, "composite": 2},
        "test": {"transfer": 4, "handover": 2, "tool_use": 2, "composite": 2},
    }

    custom_dir = tmp_path / "custom40"
    custom_dir.mkdir()
    _, cfg = _custom_config(
        custom_dir,
        name="splits40.yaml",
        target_cases=60,
        max_candidates=60,
        splits={"train": 40, "validation": 10, "test": 10},
    )
    quotas = v1_pilot_quotas(60, config=cfg)
    assert quotas.split_sizes == {"train": 40, "validation": 10, "test": 10}
    for split in SPLITS:
        assert set(quotas.status[split]) == {
            "ready", "blocked", "clarification_required",
        }
        assert sum(quotas.status[split].values()) == quotas.split_sizes[split]
        assert set(quotas.families_ready[split]) == {
            "transfer", "handover", "tool_use", "composite",
        }
        assert sum(quotas.families_ready[split].values()) == quotas.status[split]["ready"]
    assert sum(quotas.status[split]["ready"] for split in SPLITS) == 50
    assert sum(quotas.status[split]["blocked"] for split in SPLITS) == 5
    assert sum(
        quotas.status[split]["clarification_required"] for split in SPLITS
    ) == 5

    # Either the custom quota is feasible and assigned, or preflight rejects it
    # before any network/provider call with a clear quota reason.
    report = preflight_v1(cfg)
    assert report.network_requests == 0
    assert report.split_quotas == {"train": 40, "validation": 10, "test": 10}
    if not report.ok:
        assert any(
            "quota" in error or "split" in error or "deficit" in error
            for error in report.errors
        ), report.errors
    for split in SPLITS:
        assert sum(report.status_quotas[split].values()) == report.split_quotas[split]
        assert sum(report.family_quotas[split].values()) == report.status_quotas[split]["ready"]

    # Explicitly inconsistent global quotas are reported per field and before network.
    bad_dir = tmp_path / "bad_quota"
    bad_dir.mkdir()
    _, bad_status = _custom_config(
        bad_dir,
        name="bad_status.yaml",
        target_cases=60,
        max_candidates=60,
        status_counts={"ready": 50, "blocked": 5, "clarification_required": 4},
    )
    assert "status_counts_sum_mismatch" in check_v1_accumulation_feasible(bad_status)
    bad_report = preflight_v1(bad_status)
    assert bad_report.ok is False and bad_report.network_requests == 0
    assert "status_counts_sum_mismatch" in bad_report.errors

    bad_dir2 = tmp_path / "bad_family"
    bad_dir2.mkdir()
    _, bad_family = _custom_config(
        bad_dir2,
        name="bad_family.yaml",
        target_cases=60,
        max_candidates=60,
        ready_family_counts={
            "transfer": 20, "handover": 10, "tool_use": 10, "composite": 9,
        },
    )
    assert "ready_family_counts_sum_mismatch" in check_v1_accumulation_feasible(bad_family)
    bad_report2 = preflight_v1(bad_family)
    assert bad_report2.ok is False and bad_report2.network_requests == 0
    assert "ready_family_counts_sum_mismatch" in bad_report2.errors


def test_preflight_auto_status_ready_quota_matches_family_sum(tmp_path: Path) -> None:
    from qwen_sg.v1_corpus import SPLITS, preflight_v1

    auto_dir = tmp_path / "auto120"
    auto_dir.mkdir()
    _, auto_base = _custom_config(
        auto_dir,
        name="auto120.yaml",
        target_cases=120,
        max_candidates=240,
        ready_family_counts={
            "transfer": 40, "handover": 20, "tool_use": 20, "composite": 20,
        },
    )
    auto = Config.model_validate(
        {
            **auto_base.model_dump(mode="python"),
            "accumulation": True,
            "splits": None,
            "status_counts": None,
        }
    )
    explicit = Config.model_validate(
        {
            **auto_base.model_dump(mode="python"),
            "accumulation": True,
            "splits": None,
            "status_counts": {
                "ready": 100, "blocked": 10, "clarification_required": 10,
            },
        }
    )
    for cfg in (auto, explicit):
        assert check_v1_accumulation_feasible(cfg) == []
    auto_report = preflight_v1(auto)
    explicit_report = preflight_v1(explicit)
    assert auto_report.ok is True and auto_report.errors == []
    assert explicit_report.ok is True and explicit_report.errors == []
    assert auto_report.split_quotas == explicit_report.split_quotas
    assert auto_report.status_quotas == explicit_report.status_quotas
    assert auto_report.family_quotas == explicit_report.family_quotas
    assert sum(auto_report.status_quotas[s]["ready"] for s in SPLITS) == 100
    assert sum(
        sum(auto_report.family_quotas[s].values()) for s in SPLITS
    ) == 100

    wrong_dir = tmp_path / "wrong120"
    wrong_dir.mkdir()
    _, wrong = _custom_config(
        wrong_dir,
        name="wrong120.yaml",
        target_cases=120,
        max_candidates=240,
        ready_family_counts={
            "transfer": 40, "handover": 20, "tool_use": 20, "composite": 19,
        },
    )
    wrong = Config.model_validate(
        {
            **wrong.model_dump(mode="python"),
            "accumulation": True,
            "splits": None,
            "status_counts": None,
        }
    )
    assert "ready_family_counts_sum_mismatch" in check_v1_accumulation_feasible(wrong)
    wrong_report = preflight_v1(wrong)
    assert wrong_report.ok is False and wrong_report.network_requests == 0
    assert "ready_family_counts_sum_mismatch" in wrong_report.errors

    default = _config(tmp_path)
    assert default.status_counts == {
        "ready": 50, "blocked": 5, "clarification_required": 5,
    }
    default_report = preflight_v1(default)
    assert default_report.ok is True and default_report.errors == []


def test_dedup_similarity_bucket_over_256_never_skips_paraphrase_or_suspect() -> None:
    from qwen_sg.v1_corpus import v1_structure_fingerprint

    base = build_v1_block(5)[0].public

    def public_with_tokens(tokens: list[str]):
        return base.model_copy(
            deep=True, update={"instruction": " ".join(tokens)}
        )

    index = V1DedupIndex()
    for i in range(300):
        decision = index.decide(
            f"filler-{i}", public_with_tokens([f"f{i:04d}"])
        )
        assert decision.status in {"new", "contrast"}
    stored_tokens = ["kaa01", "kbb01", "kcc01", "kdd01", "kee01", "kff01", "kgg01"]
    assert index.decide(
        "candidate-1", public_with_tokens(stored_tokens)
    ).status in {"new", "contrast"}
    stored_suspect = [
        "saa01", "sbb01", "scc01", "sdd01", "see01", "sff01", "sgg01",
    ]
    assert index.decide(
        "candidate-2", public_with_tokens(stored_suspect)
    ).status in {"new", "contrast"}
    structure = v1_structure_fingerprint(public_with_tokens(stored_tokens))
    assert len(index.structures[structure]) > 256

    duplicate_tokens = [
        "kaa01", "kbb01", "kcc01", "kdd01", "kee01", "kff01", "khh01",
    ]
    duplicate_public = public_with_tokens(duplicate_tokens)
    assert v1_semantic_fingerprint(duplicate_public) != v1_semantic_fingerprint(
        public_with_tokens(stored_tokens)
    )
    duplicate = index.decide("query-duplicate", duplicate_public)
    assert duplicate.status == "duplicate"
    assert duplicate.reason == "paraphrase_duplicate"
    assert duplicate.duplicate_of == "candidate-1"
    assert duplicate.similarity == 0.75

    suspect_tokens = [
        "saa01", "sbb01", "scc01", "sdd01", "see01", "shh01", "sii01",
    ]
    suspect_public = public_with_tokens(suspect_tokens)
    assert v1_semantic_fingerprint(suspect_public) != v1_semantic_fingerprint(
        public_with_tokens(stored_suspect)
    )
    suspect = index.decide("query-suspect", suspect_public)
    assert suspect.status == "suspect"
    assert suspect.reason == "semantic_overlap_requires_review"
    assert suspect.duplicate_of == "candidate-2"
    assert suspect.similarity == round(5 / 9, 4)


def test_demonstration_protection_uses_public_fingerprints_not_only_labels() -> None:
    from qwen_sg.v1_corpus import V1Case, assign_v1_groups
    from qwen_sg.v1_examples import load_verified_examples

    pilot_scenarios = build_v1_pilot_scenarios()
    assignment = assign_v1_groups(
        pilot_scenarios, seed=42, quotas=v1_pilot_quotas(60)
    )
    accepted = []
    for scenario in pilot_scenarios:
        answer = plan_answer_v1(scenario.public)
        accepted.append(
            V1Case(
                case_id=scenario.id,
                group_id=scenario.group_id,
                episode_id=scenario.episode_id,
                parent_case_id=scenario.parent_case_id,
                family=scenario.family,
                status=scenario.status,
                public=scenario.public,
                answer_json=canonical_json(answer.model_dump(mode="json")),
                split=assignment[scenario.id],
                mode=scenario.public.mode,
            )
        )
    baseline = validate_v1_corpus([*accepted], assignment, config=_config(Path("/tmp")))
    assert not any("demonstration_case_exported" in e for e in baseline.errors)

    def stripped_demo_public(kind: str):
        demo = load_v1_demonstrations()[kind]
        raw = copy.deepcopy(demo.public.public_dict())
        raw["instruction"] = raw["instruction"].split(": ", 1)[1]
        for obj in raw.get("scene", {}).get("objects", []):
            props = obj.get("properties")
            if isinstance(props, dict):
                props.pop("demo_kind", None)
                if not props:
                    obj.pop("properties", None)
        return parse_v1_public(raw)

    for kind in DEMONSTRATION_KINDS:
        stripped = stripped_demo_public(kind)
        # Actual demos are substantively separated from pilot inputs, so
        # protecting stripped derivatives cannot block legitimate pilots.
        assert all(
            v1_semantic_fingerprint(stripped)
            != v1_semantic_fingerprint(scenario.public)
            for scenario in pilot_scenarios
        )
        clean_case = V1Case(
            case_id=f"clean-demo-{kind}",
            group_id=f"clean-demo-group-{kind}",
            family="transfer",
            status="ready" if kind not in {"blocked", "clarification"} else (
                "blocked" if kind == "blocked" else "clarification_required"
            ),
            public=stripped,
            answer_json=canonical_json(
                plan_answer_v1(stripped).model_dump(mode="json")
            ),
            split="validation",
            mode=stripped.mode,
        )
        report = validate_v1_corpus(
            [*accepted, clean_case], None, config=_config(Path("/tmp"))
        )
        assert any(
            f"demonstration_case_exported:clean-demo-{kind}" in error
            for error in report.errors
        ), kind

    verified = load_verified_examples()["transfer"]["public"]
    verified_case = V1Case(
        case_id="clean-verified-example",
        group_id="clean-verified-group",
        family="transfer",
        status="ready",
        public=verified,
        answer_json=canonical_json(
            plan_answer_v1(verified).model_dump(mode="json")
        ),
        split="validation",
        mode=verified.mode,
    )
    report = validate_v1_corpus(
        [*accepted, verified_case], None, config=_config(Path("/tmp"))
    )
    assert any(
        "demonstration_case_exported:clean-verified-example" in error
        for error in report.errors
    )
    from qwen_sg.v1_planner_guide import (
        load_control_scenes,
        validate_control_scene_set,
    )

    control = load_control_scenes()
    demo = load_v1_demonstrations()["nominal"]
    leaked_scene = control.scenes[0].model_copy(
        update={"id": demo.id, "group_id": demo.group_id}
    )
    leaked_control = control.model_copy(
        update={
            "scenes": [leaked_scene, *control.scenes[1:]],
            "split_plan": {
                **control.split_plan,
                "train": [
                    demo.id if item == control.scenes[0].id else item
                    for item in control.split_plan["train"]
                ],
            },
        }
    )
    control_report = validate_control_scene_set(leaked_control)
    assert control_report.valid is False
    assert any(
        issue.code == "SCENE_DEMONSTRATION_LEAK"
        for issue in control_report.issues
    )


def test_generation_rejects_public_demo_derivative_before_provider(
    tmp_path: Path,
) -> None:
    kind = "nominal"
    demo = load_v1_demonstrations()[kind]
    raw = copy.deepcopy(demo.public.public_dict())
    raw["instruction"] = raw["instruction"].split(": ", 1)[1]
    for obj in raw.get("scene", {}).get("objects", []):
        props = obj.get("properties")
        if isinstance(props, dict):
            props.pop("demo_kind", None)
            if not props:
                obj.pop("properties", None)
    clean_public = parse_v1_public(raw)
    scenario = V1Scenario(
        id="clean-demo-generation",
        group_id="clean-demo-generation-group",
        episode_id="clean-demo-generation-episode",
        family="transfer",
        operation="pick_place",
        status="ready",
        mode="initial",
        public=clean_public,
    )
    _, cfg = _custom_config(
        tmp_path,
        name="clean-demo.yaml",
        target_cases=1,
        max_candidates=1,
        splits={"train": 1, "validation": 0, "test": 0},
        status_counts={"ready": 1, "blocked": 0, "clarification_required": 0},
        ready_family_counts={
            "transfer": 1, "handover": 0, "tool_use": 0, "composite": 0,
        },
    )
    driver = _ScriptedProgramDriver([])
    summary = generate_v1(
        cfg,
        "clean-demo-generation-run",
        scenarios=[scenario],
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert summary.accepted == 0 and summary.rejected == 1
    assert driver.calls == []
    store = Store(cfg.database_path)
    try:
        row = store.get_case(
            "clean-demo-generation-run", "clean-demo-generation"
        )
        assert row["reason"].startswith("protected_sample_leak:")
    finally:
        store.close()


def test_uncertain_resolved_rationale_repair_counts_persist_across_resume(
    tmp_path: Path,
) -> None:
    from qwen_sg.v1_pipeline import _rationale_attempt_count, resume_v1

    class RationaleRepairTimeoutDriver(ProviderRunnable):
        def __init__(self, *, mode: str) -> None:
            self.mode = mode
            self.rationale_calls = 0
            self.calls: list[tuple[str | None, str]] = []
            self.current: str | None = None

        async def ainvoke(self, request: StageRequest, config=None, **kwargs):
            self.calls.append((self.current, request.stage))
            if (
                self.current == "v1-transfer-b0-parent"
                and request.stage == "rationale"
            ):
                self.rationale_calls += 1
                if self.mode == "invalid-then-timeout":
                    if self.rationale_calls == 1:
                        return ProviderResult(
                            text="not valid json",
                            provider="offline",
                            model="scripted",
                            profile="offline",
                        )
                    if self.rationale_calls == 2:
                        raise ProviderError(
                            "timeout",
                            "simulated timeout on rationale repair",
                            provider="offline",
                            model="scripted",
                            profile="offline",
                        )
                if self.mode == "invalid":
                    return ProviderResult(
                        text="not valid json",
                        provider="offline",
                        model="scripted",
                        profile="offline",
                    )
            return ProviderResult(
                text=offline_response_text(request),
                provider="offline",
                model="scripted",
                profile="offline",
            )

    cfg = _tiny_config(
        tmp_path,
        max_attempts_per_stage=4,
        max_program_repairs=0,
        max_rationale_repairs=1,
    )
    first_driver = RationaleRepairTimeoutDriver(mode="invalid-then-timeout")
    first = generate_v1(
        cfg,
        "rationale-repair-resume",
        provider_factory=lambda profile: first_driver,
        hooks=_hooks_for(first_driver),
    )
    assert first.status == "paused" and first.error_class == "uncertain"
    assert first_driver.rationale_calls == 2

    resumed_driver = RationaleRepairTimeoutDriver(mode="invalid")
    resumed = resume_v1(
        cfg,
        "rationale-repair-resume",
        database_path=cfg.database_path,
        provider_factory=lambda profile: resumed_driver,
        hooks=_hooks_for(resumed_driver),
        abandon_uncertain=True,
    )
    assert resumed.accepted == 0 and resumed.rejected == 1
    assert resumed_driver.rationale_calls == 1
    store = Store(cfg.database_path)
    try:
        attempts = [
            a
            for a in store.attempts_for_case(
                "rationale-repair-resume", "v1-transfer-b0-parent"
            )
            if a["stage"] == "rationale"
        ]
        assert [a["status"] for a in attempts] == [
            "rejected",
            "uncertain_resolved",
            "rejected",
        ]
        assert _rationale_attempt_count(
            store, "rationale-repair-resume", "v1-transfer-b0-parent"
        ) == 3
        snapshots = store.v1_prompt_snapshots_for_case(
            "rationale-repair-resume", "v1-transfer-b0-parent"
        )
        repairs = [
            row for row in snapshots
            if row["role"] == "rationale"
            and str(row["variant"]).startswith("rationale-repair-")
        ]
        assert len(repairs) == 1
    finally:
        store.close()


def test_export_rejects_label_stripped_demo_derivative(tmp_path: Path) -> None:
    import sqlite3

    from qwen_sg.v1_export import ExportError, export_v1_run

    scenario = build_v1_block(5)[0]
    _, cfg = _custom_config(
        tmp_path,
        name="export-demo.yaml",
        target_cases=1,
        max_candidates=1,
        splits={"train": 1, "validation": 0, "test": 0},
        status_counts={"ready": 1, "blocked": 0, "clarification_required": 0},
        ready_family_counts={
            "transfer": 1, "handover": 0, "tool_use": 0, "composite": 0,
        },
    )
    driver = _ScriptedProgramDriver([])
    summary = generate_v1(
        cfg,
        "export-demo-run",
        scenarios=[scenario],
        provider_factory=lambda profile: driver,
        hooks=_hooks_for(driver),
    )
    assert summary.status == "completed" and summary.accepted == 1

    demo = load_v1_demonstrations()["nominal"]
    raw = copy.deepcopy(demo.public.public_dict())
    raw["instruction"] = raw["instruction"].split(": ", 1)[1]
    for obj in raw.get("scene", {}).get("objects", []):
        props = obj.get("properties")
        if isinstance(props, dict):
            props.pop("demo_kind", None)
            if not props:
                obj.pop("properties", None)
    db = Path(cfg.database_path)
    conn = sqlite3.connect(db)
    try:
        conn.execute(
            "UPDATE cases SET public_json=? WHERE run_id=? AND case_id=?",
            (json.dumps(raw, ensure_ascii=False), "export-demo-run", scenario.id),
        )
        conn.commit()
    finally:
        conn.close()
    with pytest.raises(ExportError) as exc:
        export_v1_run(
            "export-demo-run", tmp_path / "export", database_path=db
        )
    assert "demonstration_case_exported" in str(exc.value)
