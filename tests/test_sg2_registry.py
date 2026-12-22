from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg2_support import REGISTRY_PATH, registry

from qwen_sg.registry import (
    MOVIT_BENCHMARK_IDS,
    CapabilitySnapshot,
    CoverageError,
    RecipeMotionRequirement,
    RegistryError,
    RegistryVersionError,
    assert_full_release_allowed,
    assert_pilot_allowed,
    audit_recipe_compatibility,
    canonical_pipeline_id,
    check_pair_for_recipe,
    compare_registry_coverage,
    frame_connected,
    frame_kind,
    load_registry,
    normalize_pair_id,
    pair_supports_goal,
    snapshot_digest,
    validate_registry_change,
    verify_snapshot_hash,
)


def _raw_snapshot() -> dict:
    return yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))


def test_partial_registry_load_normalises_pilz_preserves_original_ids() -> None:
    snap = registry()
    assert isinstance(snap, CapabilitySnapshot)
    assert snap.profile_version == "cobot-dev-0a8ab33a-partial-1"
    assert snap.code_version == "0a8ab33a340810f5fb217b9dcfcbe73d69f31b52"
    assert snap.source.startswith("local-fixture:")
    assert snap.hash == snapshot_digest(snap)
    assert verify_snapshot_hash(snap)
    assert set(snap.pairs) == {
        "pilz/PTP",
        "pilz/LIN",
        "pilz/CIRC",
        "pilz/SEQUENCE",
        "ompl/RRTConnect",
    }
    for name in ("PTP", "LIN", "CIRC", "SEQUENCE"):
        pair = snap.pairs[f"pilz/{name}"]
        assert pair.pipeline == "pilz"
        assert pair.planner == name
        assert pair.original_pipeline_id == "pilz_industrial_motion_planner"
        assert pair.original_pair_id == f"pilz_industrial_motion_planner/{name}"
    assert snap.pairs["ompl/RRTConnect"].original_pipeline_id == "ompl"
    assert snap.pairs["ompl/RRTConnect"].original_pair_id == "ompl/RRTConnect"
    assert set(snap.supported_goals) == {
        "joints",
        "named",
        "pose",
        "relative",
        "cartesian",
        "circular",
        "sequence",
    }
    assert {"world", "base_link", "tcp"} <= set(snap.frames)
    assert {"gripper", "dispenser"} <= set(snap.tools)
    assert "approach_bracket" in snap.named_targets
    assert {"normal", "slow", "compare"} <= set(snap.profiles)

    assert canonical_pipeline_id("pilz_industrial_motion_planner") == "pilz"
    assert canonical_pipeline_id("other_pipeline") == "other_pipeline"
    assert normalize_pair_id("pilz_industrial_motion_planner/CIRC") == (
        "pilz/CIRC",
        "pilz",
        "CIRC",
    )


def test_registry_validation_rejects_duplicate_alias_and_unknown_names() -> None:
    raw = _raw_snapshot()
    raw["pairs"]["pilz/PTP"] = copy.deepcopy(raw["pairs"]["pilz_industrial_motion_planner/PTP"])
    with pytest.raises(Exception, match="duplicate"):
        CapabilitySnapshot.model_validate(raw)

    with pytest.raises(RegistryError):
        normalize_pair_id("pilz_industrial_motion_planner")
    with pytest.raises(RegistryError):
        normalize_pair_id("pilz/a/b")

    snap = registry()
    assert "ompl/RRTConnectkConfigDefault" not in snap.pairs
    assert "pilz/auto" not in snap.pairs
    assert "ompl/SEQUENCE_MOVE_GROUP" not in snap.pairs
    # No guessing: lookup is exact after documented normalisation.
    ok, code = pair_supports_goal(snap, "ompl/RRTConnectkConfigDefault", "pose")
    assert (ok, code) == (False, "UNKNOWN_PAIR")
    ok, code = pair_supports_goal(snap, "pilz/LIN", "joints")
    assert (ok, code) == (False, "PAIR_GOAL_UNSUPPORTED")
    ok, code = pair_supports_goal(snap, "pilz_industrial_motion_planner/LIN", "pose")
    assert ok and code == "OK"


def test_partial_coverage_lists_gaps_and_forbids_full_corpus_release() -> None:
    snap = registry()
    assert snap.coverage == "partial"
    report = compare_registry_coverage(snap)
    assert report.coverage == "partial"
    assert report.full_release_allowed is False
    assert set(report.benchmark) == set(MOVIT_BENCHMARK_IDS)
    assert len(report.benchmark) == 31
    assert len(report.matching) == 5
    assert "ompl/RRTConnect" in report.matching
    assert "pilz/PTP" in report.matching
    assert len(snap.gaps) == 26
    assert "chomp/CHOMP" in snap.gaps
    assert "stomp/STOMP" in snap.gaps
    assert "ompl/RRT" in snap.gaps
    assert "ompl/RRTConnect" not in snap.gaps
    assert report.gaps == sorted(snap.gaps)
    assert assert_pilot_allowed(snap).full_release_allowed is False

    with pytest.raises(CoverageError) as err:
        assert_full_release_allowed(snap)
    assert err.value.code == "FULL_CORPUS_RELEASE_FORBIDDEN"
    assert "ompl/RRT" in err.value.message


def test_coverage_discrepancies_are_by_identifier_not_count() -> None:
    raw = _raw_snapshot()
    pair = raw["pairs"].pop("pilz_industrial_motion_planner/LIN")
    raw["pairs"]["ompl/Phantom"] = {
        **pair,
        "pipeline": "ompl",
        "planner": "Phantom",
        "original_pipeline_id": "ompl",
        "original_pair_id": "ompl/Phantom",
        "supported_goals": ["pose"],
    }
    snap = CapabilitySnapshot.model_validate(raw)
    report = compare_registry_coverage(snap)
    # Same registry size, but identifiers differ.
    assert len(report.registry_ids) == 5
    baseline_missing = set(compare_registry_coverage(registry()).missing)
    assert set(report.missing) == baseline_missing | {"pilz/LIN"}
    assert report.unexpected == ["ompl/Phantom"]
    assert "ompl/Phantom" in report.unexpected
    assert "pilz/LIN" in report.missing


def test_registry_composition_change_requires_new_profile_and_hash_version() -> None:
    snap = registry()
    validate_registry_change(snap, snap.model_copy())

    raw = _raw_snapshot()
    raw["pairs"].pop("pilz_industrial_motion_planner/LIN")
    changed = CapabilitySnapshot.model_validate(raw).with_computed_hash()
    with pytest.raises(RegistryVersionError) as err:
        validate_registry_change(snap, changed)
    assert err.value.code == "PROFILE_VERSION_REQUIRED"

    # New profile version but stale identical hash is also rejected.
    changed_same_hash = changed.model_copy(
        update={"profile_version": "cobot-dev-0a8ab33a-partial-2", "hash": snap.hash}
    )
    with pytest.raises(RegistryVersionError) as err2:
        validate_registry_change(snap, changed_same_hash)
    assert err2.value.code == "SNAPSHOT_HASH_REQUIRED"

    changed_ok = changed_same_hash.model_copy(update={"hash": changed.computed_hash()})
    validate_registry_change(snap, changed_ok)


def test_registry_recipe_goal_compatibility_and_frame_distinctions() -> None:
    snap = registry()
    assert check_pair_for_recipe(
        snap, "ompl/RRTConnect", RecipeMotionRequirement(goal_type="cartesian", required_capabilities=["cartesian_path"])
    ) == (True, "OK")
    assert check_pair_for_recipe(
        snap, "pilz/LIN", RecipeMotionRequirement(goal_type="cartesian")
    ) == (False, "PAIR_GOAL_UNSUPPORTED")
    assert check_pair_for_recipe(
        snap, "pilz/PTP", RecipeMotionRequirement(goal_type="pose", pipeline="ompl")
    ) == (False, "PAIR_PIPELINE_MISMATCH")
    issues = audit_recipe_compatibility(
        snap,
        [
            RecipeMotionRequirement(goal_type="pose", pipeline="pilz", planner="PTP"),
            RecipeMotionRequirement(goal_type="cartesian", pipeline="pilz", planner="LIN"),
            RecipeMotionRequirement(goal_type="circular", pipeline="ompl", planner="RRTConnect"),
        ],
    )
    assert len(issues) == 2
    assert issues[0]["goal_type"] == "cartesian"
    assert issues[0]["reason"] == "PAIR_GOAL_UNSUPPORTED"
    assert issues[1]["goal_type"] == "circular"
    assert issues[1]["reason"] == "PAIR_GOAL_UNSUPPORTED"
    # pilz/CIRC alone does support circular goals.
    assert check_pair_for_recipe(
        snap, "pilz/CIRC", RecipeMotionRequirement(goal_type="circular")
    ) == (True, "OK")

    assert frame_kind(snap, "world") == "world"
    assert frame_kind(snap, "base_link") == "base_link"
    assert frame_kind(snap, "tcp") == "tcp"
    assert frame_connected(snap, "world", "base_link")
    assert frame_connected(snap, "base_link", "tcp")
    assert frame_connected(snap, "tcp", "world")
    assert not frame_connected(snap, "camera", "base_link")
    assert not frame_connected(snap, "tcp", "camera")
    assert not frame_connected(snap, "missing", "tcp")


def test_registry_hash_and_direct_validation() -> None:
    snap = registry()
    assert snap.verify_hash()
    tampered = snap.model_copy(update={"hash": "sha256:deadbeef"})
    assert not tampered.verify_hash()
    # Directly built snapshots with an empty hash are allowed; loader fills it.
    raw = _raw_snapshot()
    raw.pop("hash", None)
    raw["coverage"] = "partial"
    raw["gaps"] = []
    loaded = load_registry(REGISTRY_PATH)
    assert loaded.hash.startswith("sha256:")
    direct = CapabilitySnapshot.model_validate(raw)
    assert direct.hash == ""
    assert len(loaded.gaps) == 26
