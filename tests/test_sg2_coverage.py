from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from sg2_corpus_support import catalog, pilot_config_raw, registry
from sg2_phase3b_support import synthetic_snapshot
from typer.testing import CliRunner

from qwen_sg.cli import app
from qwen_sg.config import Config
from qwen_sg.quotas import preflight
from qwen_sg.registry import load_registry
from qwen_sg.sg2_corpus import (
    assign_sg2_groups,
    compute_sg2_coverage,
    load_sg2_cases,
    sg2_pilot_quotas,
)
from qwen_sg.sg2_release import full_release_check, run_negative_validator_tests
from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios
from qwen_sg.store import Store

ROOT = Path(__file__).resolve().parents[1]
runner = CliRunner()


def test_sg2_coverage_report_partial_factual_and_registry_gaps(
    sg2_pilot_session: dict, tmp_path: Path
) -> None:
    db = sg2_pilot_session["db"]
    run_id = sg2_pilot_session["run_id"]
    cfg = sg2_pilot_session["config"]
    store = Store(db)
    try:
        cases = load_sg2_cases(store, run_id)
    finally:
        store.close()
    assignment = assign_sg2_groups(
        build_sg2_pilot_scenarios(),
        seed=cfg.seed,
        quotas=sg2_pilot_quotas(60, config=cfg),
    )
    coverage = compute_sg2_coverage(
        cases,
        registry=registry(),
        catalog=catalog(),
        assignment=assignment,
    )
    assert coverage.version == "sg2-coverage-1"
    assert coverage.contract_version == "sg-2"
    assert coverage.profile_version == registry().profile_version
    assert coverage.profile_hash == registry().hash
    assert coverage.binding_status == "binding_unverified"
    assert coverage.coverage == "partial"
    assert coverage.gaps == sorted(registry().gaps)
    assert coverage.gaps_count == 26
    assert coverage.physical_feasibility == "not_evaluated"
    # Same order/selected/rejected counters are kept separate and disjoint.
    variants = coverage.variants
    assert set(variants) == {"proposed", "selected", "checked", "rejected"}
    assert variants["proposed"] > 0
    assert variants["checked"] == variants["proposed"]
    assert variants["selected"] > 0
    assert variants["rejected"] > 0
    assert variants["selected"] + variants["rejected"] == variants["proposed"]
    # Factual branch selection by split.
    for split in ("train", "validation", "test"):
        for planner in ("PTP", "LIN", "RRTConnect"):
            assert coverage.planners_by_split[split][planner] > 0
        for pair in ("pilz/PTP", "pilz/LIN", "ompl/RRTConnect"):
            assert coverage.selected_pairs_by_split[split][pair] > 0
        assert coverage.status_by_split[split]["ready"] > 0
        assert coverage.families_by_split[split]["handover"] > 0
    assert set(coverage.goal_types) >= {
        "joints",
        "named",
        "pose",
        "relative",
        "cartesian",
        "circular",
        "sequence",
    }
    assert coverage.selected_goal_types_by_pair["pilz/CIRC"] == ["circular"]
    assert "sequence" in coverage.selected_goal_types_by_pair["pilz/SEQUENCE"]
    # Special modes, traces and corpus metadata.
    for mode in (
        "parallel",
        "trajectory",
        "servo",
        "cancel",
        "stop",
        "stop_and_lock",
        "reset",
        "feedback_loss",
    ):
        assert coverage.special_modes.get(mode, 0) > 0, (mode, coverage.special_modes)
    # Mandatory trace coverage and inapplicability reasons.
    assert coverage.mandatory_traces["nominal"]["passed"] == 40
    assert coverage.mandatory_traces["feedback_loss"]["passed"] == 40
    assert coverage.mandatory_traces["stop_and_lock_late_result"]["passed"] == 40
    assert coverage.mandatory_traces["tool_change_saved_path"]["applicable"] == 3
    assert coverage.mandatory_traces["tool_change_saved_path"]["inapplicable"] == 37
    assert coverage.mandatory_traces["servo_ttl_expiry"]["passed"] == 1
    assert coverage.mandatory_traces["servo_ttl_expiry"]["inapplicable"] == 39
    assert coverage.mandatory_traces["receiver_not_ready"]["passed"] == 20
    assert coverage.mandatory_traces["receiver_not_ready"]["inapplicable"] == 20
    assert coverage.mandatory_traces["grasp_confirmation_missing"]["passed"] == 28
    assert coverage.mandatory_traces["grasp_confirmation_missing"]["inapplicable"] == 12
    assert coverage.mandatory_traces["release_confirmation_missing"]["passed"] == 28
    assert coverage.mandatory_traces["comparison_candidate_failure"]["passed"] == 2
    assert coverage.mandatory_traces["comparison_candidate_failure"]["inapplicable"] == 38
    assert coverage.mandatory_trace_inapplicable_reasons[
        "servo_ttl_expiry:no_servo_stage"
    ] == 39
    assert coverage.mandatory_trace_inapplicable_reasons[
        "receiver_not_ready:no_transfer_stage"
    ] == 20
    assert coverage.mandatory_traces_by_split["train"]["nominal"]["passed"] == 24
    assert coverage.mandatory_traces_by_split["test"]["nominal"]["passed"] == 8
    assert coverage.tags["sequence"] > 0
    assert coverage.operations["mark_point"] > 0
    assert coverage.test_only_by_split["test"] == 2
    # Full release is explicitly forbidden with reasons and deficits.
    assert coverage.full_release_allowed is False
    assert "partial_snapshot" in coverage.full_release_reasons
    assert "registry_incomplete" in coverage.full_release_reasons
    assert "full_release_forbidden:partial_or_incomplete_snapshot" in (
        coverage.full_release_reasons
    )
    assert coverage.full_release_deficits["registry.partial"] == 1
    assert coverage.full_release_deficits["registry.gaps"] == 26
    assert coverage.full_release_deficits["registry.missing_benchmark"] == 26
    assert coverage.full_release_deficits["pair_goal.missing"] > 0
    full = coverage.full_release
    assert full is not None and full.allowed is False
    assert full.registry_gaps_count == 26
    assert full.forbidden_pair_goals
    assert full.forbidden_total == full.forbidden_passed > 0
    assert full.goal_negative_total == 7
    assert full.goal_negative_passed == 7
    assert full.missing_algorithms_test

    # CLI coverage and validate both expose sg-2 reports.
    cli_cov = runner.invoke(
        app,
        ["coverage", "--run-id", run_id, "--database", db],
    )
    assert cli_cov.exit_code == 0, cli_cov.output
    payload = json.loads(cli_cov.output)
    assert payload["coverage"] == "partial"
    assert payload["gaps_count"] == 26
    assert payload["full_release_allowed"] is False
    assert payload["run_status"] == "completed"
    assert payload["variants"]["checked"] == payload["variants"]["proposed"]
    assert payload["mandatory_traces"]["receiver_not_ready"]["passed"] == 20
    assert payload["physical_feasibility"] == "not_evaluated"
    cli_val = runner.invoke(
        app,
        ["validate", "--run-id", run_id, "--database", db],
    )
    assert cli_val.exit_code == 0, cli_val.output
    valid = json.loads(cli_val.output)
    assert valid["passed"] is True
    assert valid["contract_version"] == "sg-2"
    assert valid["coverage"]["coverage"] == "partial"
    assert valid["coverage"]["full_release_allowed"] is False


def test_sg2_full_release_synthetic_full_and_incomplete_snapshot(
    tmp_path: Path,
) -> None:
    cat = catalog()
    full_path, full_snapshot = synthetic_snapshot(tmp_path)
    loaded_full = load_registry(full_path)
    assert loaded_full.hash == full_snapshot.hash
    assert loaded_full.coverage == "full"
    assert loaded_full.gaps == []
    negative = run_negative_validator_tests(loaded_full, cat)
    assert negative.goal_total == 7
    assert negative.goal_passed == 7
    assert negative.forbidden_total == negative.forbidden_passed

    all_pairs = sorted(loaded_full.pairs)
    all_goals = {
        pair_id: list(pair.supported_goals)
        for pair_id, pair in loaded_full.pairs.items()
    }
    full_coverage_summary = SimpleNamespace(
        selected_pairs_by_split={
            "train": {pair_id: 1 for pair_id in all_pairs},
            "validation": {pair_id: 1 for pair_id in all_pairs},
            "test": {pair_id: 1 for pair_id in all_pairs},
        },
        selected_goal_types_by_pair=all_goals,
    )
    allowed = full_release_check(
        loaded_full,
        cat,
        coverage=full_coverage_summary,
        require_coverage=True,
    )
    assert allowed.allowed is True, allowed.model_dump()
    assert allowed.reasons == []
    assert allowed.deficits == {}
    assert allowed.missing_pair_goals == {}
    assert allowed.missing_algorithms_train == []
    assert allowed.missing_algorithms_test == []
    assert allowed.registry_complete is True
    assert allowed.registry_gaps_count == 0

    # Missing one coverage cell or test/train algorithm refuses release.
    partial_summary = SimpleNamespace(
        selected_pairs_by_split={
            "train": {pair_id: 1 for pair_id in all_pairs},
            "test": {pair_id: 1 for pair_id in all_pairs[:-1]},
        },
        selected_goal_types_by_pair={
            pair_id: goals[:1]
            for pair_id, goals in all_goals.items()
            if goals
        },
    )
    refused_cov = full_release_check(
        loaded_full,
        cat,
        coverage=partial_summary,
        require_coverage=True,
    )
    assert refused_cov.allowed is False
    assert "pair_goal_uncovered" in refused_cov.reasons
    assert "algorithm_missing_in_test" in refused_cov.reasons
    assert refused_cov.deficits["pair_goal.missing"] > 0
    assert refused_cov.deficits["algorithms.missing_test"] == 1
    assert refused_cov.missing_algorithms_test == [all_pairs[-1]]

    # Incomplete synthetic full snapshot (benchmark pair omitted) is refused.
    incomplete_path, _incomplete_snapshot = synthetic_snapshot(
        tmp_path,
        omit_pair="ompl/RRT",
        profile_version="cobot-test-incomplete-1",
    )
    loaded_incomplete = load_registry(incomplete_path)
    assert loaded_incomplete.coverage == "full"
    refused_snapshot = full_release_check(
        loaded_incomplete,
        cat,
        coverage=full_coverage_summary,
        require_coverage=True,
    )
    assert refused_snapshot.allowed is False
    assert refused_snapshot.registry_complete is False
    assert "registry_incomplete" in refused_snapshot.reasons
    assert "full_release_forbidden:partial_or_incomplete_snapshot" in (
        refused_snapshot.reasons
    )
    assert refused_snapshot.deficits["registry.missing_benchmark"] == 1
    assert "ompl/RRT" in refused_snapshot.registry_missing

    # Preflight on complete synthetic full snapshot lets a full profile pass;
    # the incomplete snapshot is refused with reason and deficit.
    raw = pilot_config_raw(tmp_path)
    raw.update(
        {
            "registry_snapshot": str(full_path),
            "registry_hash": loaded_full.hash,
            "profile_version": loaded_full.profile_version,
            "coverage": "full",
        }
    )
    full_cfg = Config.model_validate(raw)
    report_full = preflight(full_cfg)
    assert report_full.ok is True, report_full.errors
    assert report_full.coverage == "full"
    assert report_full.full_release_allowed is True
    assert report_full.registry_gaps_count == 0
    assert report_full.network_requests == 0

    raw_incomplete = dict(raw)
    raw_incomplete.update(
        {
            "registry_snapshot": str(incomplete_path),
            "registry_hash": loaded_incomplete.hash,
            "profile_version": loaded_incomplete.profile_version,
        }
    )
    incomplete_cfg = Config.model_validate(raw_incomplete)
    report_incomplete = preflight(incomplete_cfg)
    assert report_incomplete.ok is False
    assert report_incomplete.full_release_allowed is False
    assert any(
        "full_release_forbidden" in error
        and ("registry_incomplete" in error or "full_release" in error)
        for error in report_incomplete.errors
    ), report_incomplete.errors
    assert report_incomplete.full_release_deficits["registry.missing_benchmark"] == 1
    assert report_incomplete.deficits["full_release.registry.missing_benchmark"] == 1

    # Partial real snapshot remains allowed only as a partial pilot; full
    # release is refused with explicit 26 gaps.
    partial_cfg = Config.model_validate(pilot_config_raw(tmp_path))
    report_partial = preflight(partial_cfg)
    assert report_partial.ok is True
    assert report_partial.coverage == "partial"
    assert report_partial.full_release_allowed is False
    assert report_partial.registry_gaps_count == 26
    assert "partial_snapshot" in report_partial.full_release_reasons
