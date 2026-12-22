from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from qwen_sg.config import Config, load_config
from qwen_sg.v1_corpus import V1CoverageReport
from qwen_sg.v1_evaluate import compare_graphs
from qwen_sg.v1_models import V1Ready, load_cube_example, parse_v1_public
from qwen_sg.v1_registry import (
    GOAL_TYPES,
    PAIR_RECORDS,
    V1_PAIR_IDS,
    compare_v1_pair_set,
    select_planners,
)
from qwen_sg.v1_release import (
    full_release_check,
    run_goal_negative_tests,
    run_negative_validator_tests,
    run_operation_matrix,
)

ROOT = Path(__file__).resolve().parents[1]


def _full_config(tmp_path: Path) -> Config:
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw.update(
        {
            "coverage": "full",
            "target_cases": 60,
            "database_path": str(tmp_path / "full.sqlite3"),
            "providers": {
                "local": {
                    "driver": "openai_compatible",
                    "auth": "none",
                    "billing": "local",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "model": "local-teacher",
                    "usd_per_million": {"input": 0, "output": 0},
                }
            },
            "routes": {
                stage: ["local"]
                for stage in (
                    "task", "task_check", "program", "program_check",
                    "rationale", "rationale_check",
                )
            },
        }
    )
    return Config.model_validate(raw)


def _full_coverage(*, replace_pair: tuple[str, str] | None = None) -> V1CoverageReport:
    pairs = list(V1_PAIR_IDS)
    if replace_pair is not None:
        old, new = replace_pair
        pairs = [new if p == old else p for p in pairs]
    selected = {pair: 1 for pair in pairs}
    goal_types = {
        record.pair_id: sorted(record.supported_goals)
        for record in PAIR_RECORDS
    }
    executed = {pair: 1 for pair in V1_PAIR_IDS}
    pair_stages = {
        pair: {"pair_id": pair, "executed_trace_cases": 1}
        for pair in V1_PAIR_IDS
    }
    from qwen_sg.v1_corpus import V1_MANDATORY_EVENTS, evaluate_guide_knowledge

    mandatory = {
        event: {"passed": 1, "failed": 0, "inapplicable": 0}
        for event in V1_MANDATORY_EVENTS
    }
    knowledge = evaluate_guide_knowledge()
    knowledge["corpus_base_scene_split_leaks"] = {}
    knowledge["coverage_pairs_without_executed_choice"] = []
    knowledge["coverage_pair_stages_evaluated"] = len(V1_PAIR_IDS)
    return V1CoverageReport(
        profile_hash="x",
        selected_pairs=selected,
        selected_pairs_by_split={
            "train": dict(selected),
            "test": dict(selected),
            "validation": dict(selected),
        },
        executed_pairs=dict(executed),
        executed_pairs_by_split={
            "train": dict(executed),
            "test": dict(executed),
            "validation": dict(executed),
        },
        pair_stages=pair_stages,
        goal_types_by_pair=goal_types,
        branch_coverage={
            "numerator": 1000,
            "denominator": 1000,
            "visited": 1000,
            "total": 1000,
            "percentage": 100.0,
            "uncovered": [],
            "uncovered_count": 0,
        },
        mandatory_traces=mandatory,
        knowledge=knowledge,
        paired_families_by_split={
            "train": {"transfer": 1, "handover": 1, "tool_use": 1, "composite": 1},
            "test": {"transfer": 1, "handover": 1, "tool_use": 1, "composite": 1},
        },
        unnecessary_replans=0,
        state_violations_total=0,
    )


def _acceptance_gate(
    accepted_unique: int = 60,
    evaluated_unique: int = 60,
    **updates,
):
    from qwen_sg.v1_corpus import V1AcceptanceGate

    meets = bool(
        evaluated_unique > 0
        and accepted_unique * 100 >= 98 * evaluated_unique
    )
    sufficient = evaluated_unique > 0 and accepted_unique > 0
    data = {
        "accepted_unique": accepted_unique,
        "evaluated_unique": evaluated_unique,
        "rejected_unique": max(0, evaluated_unique - accepted_unique),
        "fraction": f"{accepted_unique}/{evaluated_unique}",
        "meets_threshold": meets,
        "sufficient_data": sufficient,
        "allowed": bool(meets and sufficient),
        "reasons": [],
    }
    data.update(updates)
    return V1AcceptanceGate(**data)


def test_negative_validator_goal_matrix_and_operation_matrix() -> None:
    negatives = run_negative_validator_tests()
    assert negatives.passed, negatives.failed
    assert negatives.total >= 15
    names = {r["name"] for r in negatives.results}
    assert {
        "duplicate_key", "unknown_attribute", "undeclared_goal_ref",
        "coordinates_in_node", "unavailable_pair", "arbitrary_predicate",
        "unbounded_cycle", "reference_to_removed_node", "equal_priority_conflict",
        "uncovered_outcome", "success_without_effect", "unreachable_node",
        "invalid_exhausted_target", "external_operation_rejected",
        "blocked_with_movements",
    } <= names
    goal_neg = run_goal_negative_tests()
    assert goal_neg.passed, goal_neg.failed
    assert goal_neg.total == 31 * len(GOAL_TYPES)
    matrix = run_operation_matrix()
    assert matrix.passed, matrix.failed_operations
    assert matrix.low_level_excluded is True
    assert matrix.total_operations == len(matrix.entries)
    by_name = {entry.operation: entry for entry in matrix.entries}
    for name in ("approach", "grasp", "transfer", "servo_start", "trajectory_execute", "cancel_task", "stop_and_lock", "mark_point", "handover", "place_part"):
        assert by_name[name].passed, (name, by_name[name].details)
        assert by_name[name].success_trace is True
        assert by_name[name].failure_check is True
    for name in ("configure_controller", "direct_stream_command", "request_operator_approval"):
        entry = by_name[name]
        assert entry.passed is True
        assert entry.autonomous_execution_allowed is False
        assert entry.negative_autonomous_rejected is True


def test_full_release_positive_synthetic_and_algorithm_substitution(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    coverage = _full_coverage()
    report = full_release_check(
        config, coverage=coverage, acceptance=_acceptance_gate()
    )
    assert report.allowed, (report.reasons, report.deficits)
    assert report.full_release_allowed is True
    assert report.pair_set["exact"] is True
    assert report.negative_validator_tests.passed
    assert report.goal_negative_tests.passed
    assert report.operation_matrix.passed
    assert report.training_ready == "unverified"  # no real tokenizer used
    # Replacing ompl/TRRT with ompl/Thunder while keeping 31 entries must
    # report both the missing and the extra name and forbid release.
    substituted = _full_coverage(replace_pair=("ompl/TRRT", "ompl/Thunder"))
    bad = full_release_check(
        config, coverage=substituted, acceptance=_acceptance_gate()
    )
    assert bad.allowed is False
    assert "ompl/TRRT" in bad.selected_pairs_missing_train
    assert "ompl/TRRT" in bad.selected_pairs_missing_test
    assert "ompl/Thunder" in bad.selected_pairs_unexpected_train
    assert "ompl/Thunder" in bad.selected_pairs_unexpected_test
    joined = " ".join(bad.reasons)
    assert "ompl/TRRT" in joined and "ompl/Thunder" in joined
    assert bad.deficits.get("algorithm_missing_train") == 1
    assert bad.deficits.get("algorithm_unexpected_train") == 1
    # Offline fixture provider forbids full release even with full coverage.
    pilot = load_config(ROOT / "configs/v1_pilot.yaml")
    fixture = full_release_check(
        pilot, coverage=_full_coverage(), acceptance=_acceptance_gate()
    )
    assert fixture.allowed is False
    assert fixture.fixtures_present is True
    assert "fixtures_present" in fixture.reasons
    # Missing coverage is explicit.
    missing = full_release_check(
        config, coverage=None, acceptance=_acceptance_gate()
    )
    assert missing.allowed is False
    assert missing.coverage_absent is True
    assert "missing_coverage" in missing.reasons


def test_equivalent_graphs_by_effects_and_traces_not_node_names() -> None:
    example = load_cube_example()
    reference = example.initial.answer
    raw = reference.model_dump(mode="json")
    mapping = {node["id"]: f"node_{i}" for i, node in enumerate(raw["nodes"])}
    for node in raw["nodes"]:
        node["id"] = mapping[node["id"]]
    for edge in raw["edges"]:
        edge["from"] = mapping.get(edge["from"], edge["from"])
        edge["to"] = mapping[edge["to"]]
        if "exhausted_to" in edge:
            edge["exhausted_to"] = mapping[edge["exhausted_to"]]
    raw["entry"] = mapping[raw["entry"]]
    renamed = V1Ready.model_validate(raw)
    events = [
        {"event": "nominal", "anchor_action": "transfer", "anchor_target": "B", "expected_terminal": "success"},
        {"event": "human_blocks_direct_only", "anchor_action": "transfer", "anchor_target": "B", "expected_terminal": "success"},
        {"event": "destination_occupied_then_clear", "anchor_action": "transfer", "anchor_target": "B", "expected_terminal": "success"},
        {"event": "no_stop_confirmation", "anchor_action": "transfer", "anchor_target": "B", "expected_terminal": "operator"},
        {"event": "confirmed_replacement", "anchor_action": "transfer", "anchor_target": "B", "overrides": {"new_zone": "B2"}, "expected_terminal": "replan"},
    ]
    comparison = compare_graphs(
        reference, renamed, example.initial.public, closed_events=events
    )
    assert comparison["equivalent"] is True
    assert comparison["status_match"] is True
    assert comparison["preference_scored_separately"] is True
    # Alternative admissible planner pair for detour is behaviorally equivalent
    # but not preferred by the versioned heuristic.
    alt_public = example.initial.public.public_dict()
    alt_public["catalog"]["pairs"].append("ompl/RRT")
    alt_public_obj = parse_v1_public(alt_public)
    alt_raw = reference.model_dump(mode="json")
    for node in alt_raw["nodes"]:
        if node["id"] == "around":
            node["planner"] = "RRT"
    alt = V1Ready.model_validate(alt_raw)
    alt_cmp = compare_graphs(
        reference, alt, alt_public_obj, closed_events=events[1:3]
    )
    assert alt_cmp["equivalent"] is True
    selection = select_planners(
        action="transfer",
        goal_type="pose",
        available_pairs=alt_public_obj.catalog.pairs,
        detour_required=True,
        preference="fast_feasible_detour",
    )
    assert "ompl/RRT" in selection.admissible_pairs
    assert "ompl/RRT" not in selection.preferred_pairs
    assert selection.preferred_pairs == ["ompl/RRTConnect"]
    # Renamed graph with missing required branch must fail traces, not pass by
    # textual similarity.
    broken_raw = copy.deepcopy(renamed.model_dump(mode="json"))
    broken_raw["edges"] = [
        edge for edge in broken_raw["edges"]
        if edge["on"] != "interrupted"
    ]
    broken = V1Ready.model_validate(broken_raw)
    assert compare_graphs(
        reference, broken, example.initial.public, closed_events=events[:2]
    )["equivalent"] is False

def test_full_release_requires_executed_evidence(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    coverage = _full_coverage()
    missing_executed = coverage.model_copy(
        update={"executed_pairs_by_split": {}}
    )
    report = full_release_check(config, coverage=missing_executed)
    assert report.allowed is False
    assert "executed_coverage_missing" in report.reasons
    assert report.deficits.get("executed_coverage_missing") == 1

    partially_executed = coverage.model_copy(
        update={
            "executed_pairs_by_split": {
                "train": dict(coverage.executed_pairs_by_split["train"]),
            }
        }
    )
    report2 = full_release_check(config, coverage=partially_executed)
    assert report2.allowed is False
    assert any(
        reason.startswith("algorithm_not_executed_in_test:")
        for reason in report2.reasons
    )
    assert report2.deficits.get("algorithm_not_executed_test") == 31

    missing_stages = coverage.model_copy(update={"pair_stages": {}})
    report3 = full_release_check(config, coverage=missing_stages)
    assert report3.allowed is False
    assert "pair_stages_missing" in report3.reasons
    assert report3.deficits.get("pair_stages_missing") == 1

    zero_stage = {
        pair: (
            {"pair_id": pair, "executed_trace_cases": 0}
            if index == 0
            else {"pair_id": pair, "executed_trace_cases": 1}
        )
        for index, pair in enumerate(V1_PAIR_IDS)
    }
    no_execution = coverage.model_copy(update={"pair_stages": zero_stage})
    report4 = full_release_check(config, coverage=no_execution)
    assert report4.allowed is False
    assert any(
        reason.startswith("pairs_without_executed_trace:")
        for reason in report4.reasons
    )
    assert report4.deficits.get("pairs_without_executed_trace") == 1


def test_full_release_requires_positive_consistent_branch_mandatory_and_knowledge(
    tmp_path: Path,
) -> None:
    from qwen_sg.v1_corpus import V1_MANDATORY_EVENTS

    config = _full_config(tmp_path)
    coverage = _full_coverage()
    assert full_release_check(
        config, coverage=coverage, acceptance=_acceptance_gate()
    ).allowed

    missing_branch = coverage.model_copy(update={"branch_coverage": {}})
    report = full_release_check(config, coverage=missing_branch)
    assert report.allowed is False
    assert "branch_coverage_missing" in report.reasons

    inconsistent_branch = coverage.model_copy(
        update={
            "branch_coverage": {
                "numerator": 3,
                "denominator": 3,
                "visited": 3,
                "total": 3,
                "percentage": 50.0,
                "uncovered": [],
                "uncovered_count": 0,
            }
        }
    )
    report = full_release_check(config, coverage=inconsistent_branch)
    assert report.allowed is False
    assert "branch_coverage_invalid" in report.reasons

    incomplete_branch = coverage.model_copy(
        update={
            "branch_coverage": {
                "numerator": 2,
                "denominator": 3,
                "visited": 2,
                "total": 3,
                "percentage": 66.6667,
                "uncovered": ["edge"],
                "uncovered_count": 1,
            }
        }
    )
    report = full_release_check(config, coverage=incomplete_branch)
    assert report.allowed is False
    assert "branch_coverage_incomplete" in report.reasons

    missing_mandatory = coverage.model_copy(update={"mandatory_traces": {}})
    report = full_release_check(config, coverage=missing_mandatory)
    assert report.allowed is False
    assert "mandatory_traces_missing" in report.reasons

    partial_mandatory = dict(coverage.mandatory_traces)
    partial_mandatory.pop(V1_MANDATORY_EVENTS[-1])
    report = full_release_check(
        config,
        coverage=coverage.model_copy(
            update={"mandatory_traces": partial_mandatory}
        ),
    )
    assert report.allowed is False
    assert "mandatory_traces_incomplete" in report.reasons

    zero_mandatory = {
        event: {"passed": 0, "failed": 0, "inapplicable": 2}
        for event in V1_MANDATORY_EVENTS
    }
    report = full_release_check(
        config,
        coverage=coverage.model_copy(
            update={"mandatory_traces": zero_mandatory}
        ),
    )
    assert report.allowed is False
    assert any(
        reason.startswith("mandatory_event_uncovered:")
        for reason in report.reasons
    )

    missing_knowledge = coverage.model_copy(update={"knowledge": {}})
    report = full_release_check(config, coverage=missing_knowledge)
    assert report.allowed is False
    assert "knowledge_missing" in report.reasons

    partial_knowledge = coverage.model_copy(
        update={"knowledge": {"version": "v1-knowledge-1", "guide_valid": True}}
    )
    report = full_release_check(config, coverage=partial_knowledge)
    assert report.allowed is False
    assert "knowledge_invalid" in report.reasons


def test_full_release_requires_verified_acceptance_gate_and_rejects_contradictions(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path)
    coverage = _full_coverage()

    missing = full_release_check(config, coverage=coverage)
    assert missing.allowed is False
    assert missing.full_release_allowed is False
    assert "missing_acceptance_gate" in missing.reasons
    assert missing.deficits.get("acceptance_missing") == 1
    assert missing.acceptance_gate is None
    assert missing.acceptance_fraction is None

    # Claiming allowed/meets_threshold for 97/100 must not be trusted.
    contradictory = {
        "allowed": True,
        "meets_threshold": True,
        "sufficient_data": True,
        "accepted_unique": 97,
        "evaluated_unique": 100,
        "rejected_unique": 3,
        "fraction": "97/100",
        "threshold_percent": 98,
        "threshold_fraction": "98/100",
        "reasons": [],
    }
    report = full_release_check(
        config, coverage=coverage, acceptance=contradictory
    )
    assert report.allowed is False
    assert report.full_release_allowed is False
    assert any("acceptance" in reason for reason in report.reasons)
    assert report.acceptance_threshold_met is False

    # Contradictory numbers/flags, impossible 0/0 "allowed", fraction mismatch
    # and missing core fields must all fail closed without exceptions.
    contradictory_cases = [
        {
            "allowed": True,
            "meets_threshold": True,
            "sufficient_data": True,
            "accepted_unique": 0,
            "evaluated_unique": 0,
            "rejected_unique": 0,
            "fraction": "0/0",
            "reasons": [],
        },
        {
            "allowed": True,
            "meets_threshold": True,
            "sufficient_data": True,
            "accepted_unique": 60,
            "evaluated_unique": 60,
            "rejected_unique": 5,
            "fraction": "60/60",
            "reasons": [],
        },
        {
            "allowed": True,
            "meets_threshold": True,
            "sufficient_data": True,
            "accepted_unique": 60,
            "evaluated_unique": 60,
            "rejected_unique": 0,
            "fraction": "59/60",
            "reasons": [],
        },
        {
            "allowed": True,
            "meets_threshold": True,
            "sufficient_data": True,
            "accepted_unique": 60,
            "evaluated_unique": 60,
            "rejected_unique": 0,
            "fraction": "60/60",
            "threshold_percent": 90,
            "threshold_fraction": "90/100",
            "reasons": [],
        },
        {"allowed": True},
        {"accepted_unique": 60, "evaluated_unique": 60},
        {"allowed": True, "accepted_unique": "60", "evaluated_unique": 60},
    ]
    for bad in contradictory_cases:
        bad_report = full_release_check(
            config, coverage=coverage, acceptance=bad
        )
        assert bad_report.allowed is False, bad
        assert bad_report.full_release_allowed is False, bad
        assert bad_report.acceptance_threshold_met is not True, bad
        assert any("acceptance" in reason for reason in bad_report.reasons), bad

    # Exact 98/100 with consistent numbers and flags is accepted.
    good = {
        "allowed": True,
        "meets_threshold": True,
        "sufficient_data": True,
        "accepted_unique": 98,
        "evaluated_unique": 100,
        "rejected_unique": 2,
        "fraction": "98/100",
        "threshold_percent": 98,
        "threshold_fraction": "98/100",
        "reasons": [],
    }
    ok = full_release_check(config, coverage=coverage, acceptance=good)
    assert ok.allowed is True, (ok.reasons, ok.deficits)
    assert ok.acceptance_fraction == "98/100"
    assert ok.acceptance_threshold_met is True


def _gate_from_rows(accepted: int, rejected: int, **kwargs):
    import json as _json

    from qwen_sg.v1_corpus import evaluate_v1_acceptance
    from qwen_sg.v1_scenarios import build_v1_accumulation_scenarios

    scenarios = build_v1_accumulation_scenarios(accepted + rejected)
    rows = []
    for index, scenario in enumerate(scenarios):
        rows.append(
            {
                "case_id": scenario.id,
                "group_id": scenario.group_id,
                "status": "accepted" if index < accepted else "rejected",
                "public_json": _json.dumps(
                    scenario.public.public_dict(), ensure_ascii=False
                ),
                "meta_json": "{}",
            }
        )
    return evaluate_v1_acceptance(rows, **kwargs)


def test_full_release_check_accumulation_informational_and_pilot_strict(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path).model_copy(update={"target_cases": 120})
    gate = _gate_from_rows(120, 3, accumulation=True, target_cases=120)
    assert gate.fraction == "120/123"
    assert gate.meets_threshold is False
    assert gate.threshold_informational is True
    report = full_release_check(
        config, coverage=_full_coverage(), acceptance=gate
    )
    assert report.allowed is True, (report.reasons, report.deficits)
    assert report.acceptance_fraction == "120/123"
    assert report.acceptance_threshold_met is False
    assert report.acceptance_reasons == []
    assert any(
        warning.startswith("acceptance_below_threshold_informational:120/123")
        for warning in report.acceptance_warnings
    )
    assert "acceptance_below_threshold" not in " ".join(report.reasons)
    assert not any(
        key.startswith("acceptance.") for key in report.deficits
    )

    # The fixed pilot keeps the strict threshold.
    pilot_cfg = _full_config(tmp_path)
    pilot_gate = _gate_from_rows(
        60, 3, accumulation=False, target_cases=60
    )
    pilot_report = full_release_check(
        pilot_cfg, coverage=_full_coverage(), acceptance=pilot_gate
    )
    assert pilot_report.allowed is False
    assert pilot_report.acceptance_threshold_met is False
    assert any(
        "acceptance_below_threshold:60/63<98/100" in reason
        for reason in pilot_report.reasons
    )
    assert pilot_report.acceptance_warnings == []

    # Forging accumulation metadata on a fixed pilot gate fails closed.
    forged = gate.model_dump(mode="json")
    forged["accumulation"] = True
    forged["target_cases"] = 60
    forged["target_reached"] = True
    forged["threshold_informational"] = True
    forged["accepted_unique"] = 60
    forged["evaluated_unique"] = 63
    forged["rejected_unique"] = 3
    forged["fraction"] = "60/63"
    forged["meets_threshold"] = False
    forged["allowed"] = True
    forged["reasons"] = []
    forged["warnings"] = [
        "acceptance_below_threshold_informational:60/63<98/100"
    ]
    forged_report = full_release_check(
        pilot_cfg, coverage=_full_coverage(), acceptance=forged
    )
    assert forged_report.allowed is False
    assert any("acceptance" in reason for reason in forged_report.reasons)


def test_cli_release_check_coverage_only_without_acceptance_data_is_forbidden(
    tmp_path: Path,
) -> None:
    from typer.testing import CliRunner

    from qwen_sg.cli import app

    config = _full_config(tmp_path)
    config_path = tmp_path / "full.yaml"
    raw_config = config.model_dump(mode="python")
    config_path.write_text(
        yaml.safe_dump(raw_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    coverage = _full_coverage().model_dump(mode="json")
    cov_path = tmp_path / "coverage.json"
    cov_path.write_text(
        json.dumps({"coverage": coverage}, ensure_ascii=False), encoding="utf-8"
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(config_path),
            "--coverage-json",
            str(cov_path),
        ],
    )
    assert result.exit_code == 1, result.output
    payload = json.loads(result.output)
    assert payload["ok"] is False
    assert payload["full_release_allowed"] is False
    assert "missing_acceptance_gate" in payload["reasons"]
    assert payload["coverage_source"].startswith("coverage_json:")
    # Coverage itself is still reported for diagnosis.
    assert payload["pair_set"]["exact"] is True
    assert payload["selected_pairs_train"]
    assert payload["acceptance_fraction"] is None

    # A crafted allowed=true without numbers cannot enable release.
    crafted_path = tmp_path / "coverage-crafted.json"
    crafted_path.write_text(
        json.dumps(
            {
                "coverage": coverage,
                "full_release_allowed": True,
                "allowed": True,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    crafted = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(config_path),
            "--coverage-json",
            str(crafted_path),
        ],
    )
    assert crafted.exit_code == 1, crafted.output
    crafted_payload = json.loads(crafted.output)
    assert crafted_payload["ok"] is False
    assert crafted_payload["full_release_allowed"] is False
    assert "missing_acceptance_gate" in crafted_payload["reasons"]

    # With explicit verified 98/100 data in the coverage report, release is
    # allowed; contradictory allowed=true with 97/100 is still rejected.
    good_gate = {
        "allowed": True,
        "meets_threshold": True,
        "sufficient_data": True,
        "accepted_unique": 98,
        "evaluated_unique": 100,
        "rejected_unique": 2,
        "fraction": "98/100",
        "threshold_percent": 98,
        "threshold_fraction": "98/100",
        "reasons": [],
    }
    good_path = tmp_path / "coverage-good.json"
    good_path.write_text(
        json.dumps(
            {"coverage": coverage, "acceptance_gate": good_gate},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    allowed = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(config_path),
            "--coverage-json",
            str(good_path),
        ],
    )
    assert allowed.exit_code == 0, allowed.output
    allowed_payload = json.loads(allowed.output)
    assert allowed_payload["ok"] is True
    assert allowed_payload["full_release_allowed"] is True
    assert allowed_payload["acceptance_fraction"] == "98/100"

    bad_gate = {**good_gate, "accepted_unique": 97, "rejected_unique": 3, "fraction": "97/100"}
    bad_path = tmp_path / "coverage-bad.json"
    bad_path.write_text(
        json.dumps(
            {"coverage": coverage, "acceptance_gate": bad_gate},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    refused = runner.invoke(
        app,
        [
            "release-check",
            "--config",
            str(config_path),
            "--coverage-json",
            str(bad_path),
        ],
    )
    assert refused.exit_code == 1, refused.output
    refused_payload = json.loads(refused.output)
    assert refused_payload["ok"] is False
    assert refused_payload["full_release_allowed"] is False
    assert any("acceptance" in reason for reason in refused_payload["reasons"])
