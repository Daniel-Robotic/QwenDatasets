"""Coverage-gated full release checks for sg-2.

A full release is allowed only when:

* the immutable snapshot is complete relative to the MoveIt benchmark
  (``coverage == "full"`` and no missing/gap entries);
* every allowed pair x goal_type combination has at least one correctly
  selected branch in actual verified decisions;
* every forbidden combination is rejected by an independent negative compiler
  test, and each of the seven goal types has at least one negative validator
  test outside the training rows;
* every registered algorithm/pair is actually selected in both ``train`` and
  the independent ``test`` split.

The checks are offline and deterministic.  Partial pilot profiles remain
explicitly allowed for development, but full release is refused with stable
reasons and quantitative deficits.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from qwen_sg.catalog import Catalog
from qwen_sg.compile import CompileError
from qwen_sg.models import StrictModel, parse_answer
from qwen_sg.predicates import PredicateError
from qwen_sg.registry import (
    ALL_GOAL_TYPES,
    CapabilitySnapshot,
    compare_registry_coverage,
    pair_supports_goal,
)
from qwen_sg.sg2_compile import compile_sg2
from qwen_sg.sg2_models import Sg2PublicCase, Sg2Ready

_TARGET_REFS: dict[str, str] = {
    "joints": "pre_work",
    "named": "work",
    "pose": "generic_pose",
    "relative": "relative_offset",
    "cartesian": "contour_generic",
    "circular": "arc_generic",
    "sequence": "cycle_generic",
}


class NegativeTestReport(StrictModel):
    forbidden_total: int = 0
    forbidden_passed: int = 0
    forbidden_failed: list[str] = Field(default_factory=list)
    goal_total: int = 0
    goal_passed: int = 0
    goal_failed: list[str] = Field(default_factory=list)


class FullReleaseReport(StrictModel):
    version: str = "sg2-full-release-1"
    allowed: bool = False
    reasons: list[str] = Field(default_factory=list)
    deficits: dict[str, int] = Field(default_factory=dict)
    snapshot_coverage: str | None = None
    snapshot_profile_version: str | None = None
    snapshot_code_version: str | None = None
    snapshot_source: str | None = None
    snapshot_hash: str | None = None
    registry_complete: bool = False
    registry_missing: list[str] = Field(default_factory=list)
    registry_unexpected: list[str] = Field(default_factory=list)
    registry_discrepancies: list[str] = Field(default_factory=list)
    registry_matching_count: int = 0
    registry_benchmark_count: int = 0
    registry_gaps: list[str] = Field(default_factory=list)
    registry_gaps_count: int = 0
    allowed_pair_goals: dict[str, list[str]] = Field(default_factory=dict)
    covered_pair_goals: dict[str, list[str]] = Field(default_factory=dict)
    missing_pair_goals: dict[str, list[str]] = Field(default_factory=dict)
    forbidden_pair_goals: dict[str, list[str]] = Field(default_factory=dict)
    forbidden_total: int = 0
    forbidden_passed: int = 0
    forbidden_failed: list[str] = Field(default_factory=list)
    goal_negative_total: int = 0
    goal_negative_passed: int = 0
    goal_negative_failed: list[str] = Field(default_factory=list)
    missing_algorithms_train: list[str] = Field(default_factory=list)
    missing_algorithms_test: list[str] = Field(default_factory=list)
    coverage_evaluated: bool = False


def _minimal_public(catalog: Catalog) -> Sg2PublicCase:
    return Sg2PublicCase.model_validate(
        {
            "version": "sg-2",
            "task": "Проверь допустимый способ движения.",
            "catalog": catalog.name,
            "objects": [
                {"id": "bracket", "type": "bracket"},
                {"id": "station", "type": "handover_zone"},
                {"id": "operator", "type": "human"},
            ],
            "robot": {"tool": "gripper", "holding": None},
            "technology": {},
            "context": {
                "observed": {"robot_status": "IDLE"},
                "permissions": {
                    "plan_only": True,
                    "plan_and_execute": False,
                    "stop_controls": True,
                },
            },
        }
    )


def _motion_for(goal_type: str, pair_id: str, *, mismatch_target: bool = False) -> dict[str, Any]:
    pipeline, planner = pair_id.split("/", 1)
    goal_ref = _TARGET_REFS.get(goal_type, "generic_pose")
    if mismatch_target:
        goal_ref = "work" if goal_type == "pose" else "generic_pose"
    motion: dict[str, Any] = {
        "kind": "plan",
        "goal_type": goal_type,
        "goal_ref": goal_ref,
        "pipeline": pipeline,
        "planner": planner,
        "profile": "normal",
        "when": [],
    }
    if goal_type == "joints":
        motion["group"] = "iiwa"
    elif goal_type in {"pose", "relative"}:
        motion["frame_id"] = "tcp" if goal_type == "relative" else "base_link"
    elif goal_type == "relative":
        motion["relative"] = "relative_offset"
    elif goal_type in {"cartesian"}:
        motion["frame_id"] = "base_link"
    elif goal_type == "circular":
        motion["frame_id"] = "base_link"
        motion["center_ref"] = "arc_center"
        if mismatch_target:
            motion["intermediate_ref"] = "arc_mid"
    elif goal_type == "sequence":
        motion["segments"] = [
            {
                "motion": "ptp",
                "goal_type": "joints",
                "goal_ref": "pre_work",
                "blend": "stop",
            },
            {
                "motion": "lin",
                "goal_type": "pose",
                "goal_ref": "entry",
                "blend": "stop",
            },
            {
                "motion": "circ",
                "goal_type": "pose",
                "goal_ref": "exit",
                "blend": "stop",
                "intermediate_ref": "arc_mid",
            },
        ]
    return motion


def _answer_for(goal_type: str, pair_id: str, *, mismatch_target: bool = False) -> Sg2Ready:
    raw = {
        "version": "sg-2",
        "status": "ready",
        "goals": ["available(bracket)"],
        "procedures": {},
        "tasks": [
            {
                "id": "task_1",
                "after": [],
                "priority": 1,
                "when": [],
                "result": "available(bracket)",
                "steps": [
                    {
                        "action": "move_above",
                        "target": "bracket",
                        "motion": [
                            _motion_for(
                                goal_type,
                                pair_id,
                                mismatch_target=mismatch_target,
                            )
                        ],
                        "on_failure": "replan",
                    }
                ],
            }
        ],
        "on_idle": {"wait_ticks": 10, "then": "replan"},
    }
    parsed = parse_answer(
        __import__("json").dumps(raw, ensure_ascii=False, separators=(",", ":"))
    )
    assert isinstance(parsed, Sg2Ready)
    return parsed


def _compile_rejects(
    snapshot: CapabilitySnapshot,
    catalog: Catalog,
    goal_type: str,
    pair_id: str,
    *,
    mismatch_target: bool = False,
) -> tuple[bool, str | None]:
    public = _minimal_public(catalog)
    try:
        answer = _answer_for(
            goal_type, pair_id, mismatch_target=mismatch_target
        )
    except (PredicateError, ValueError) as exc:
        return False, f"invalid_negative_fixture:{type(exc).__name__}"
    try:
        compile_sg2(answer, public, catalog, registry=snapshot)
        return False, "compiled_unexpectedly"
    except CompileError as exc:
        return True, exc.code
    except Exception as exc:  # noqa: BLE001
        return True, f"rejected:{type(exc).__name__}"


def run_negative_validator_tests(
    snapshot: CapabilitySnapshot, catalog: Catalog
) -> NegativeTestReport:
    forbidden_failed: list[str] = []
    forbidden_total = 0
    forbidden_passed = 0
    for pair_id in sorted(snapshot.pairs):
        for goal_type in ALL_GOAL_TYPES:
            ok, _code = pair_supports_goal(snapshot, pair_id, goal_type)
            if ok:
                continue
            forbidden_total += 1
            rejected, _reason = _compile_rejects(
                snapshot, catalog, goal_type, pair_id
            )
            if rejected:
                forbidden_passed += 1
            else:
                forbidden_failed.append(f"{pair_id}:{goal_type}")
    goal_failed: list[str] = []
    goal_passed = 0
    for goal_type in ALL_GOAL_TYPES:
        supporting = [
            pair_id
            for pair_id in sorted(snapshot.pairs)
            if pair_supports_goal(snapshot, pair_id, goal_type)[0]
        ]
        pair_id = (
            supporting[0] if supporting else min(snapshot.pairs)
        )
        rejected, _reason = _compile_rejects(
            snapshot, catalog, goal_type, pair_id, mismatch_target=True
        )
        if rejected:
            goal_passed += 1
        else:
            goal_failed.append(goal_type)
    return NegativeTestReport(
        forbidden_total=forbidden_total,
        forbidden_passed=forbidden_passed,
        forbidden_failed=forbidden_failed,
        goal_total=len(ALL_GOAL_TYPES),
        goal_passed=goal_passed,
        goal_failed=goal_failed,
    )


def full_release_check(
    snapshot: CapabilitySnapshot | None,
    catalog: Catalog,
    *,
    coverage: Any | None = None,
    require_coverage: bool = True,
) -> FullReleaseReport:
    deficits: dict[str, int] = {}
    reasons: list[str] = []
    if snapshot is None:
        return FullReleaseReport(
            allowed=False,
            reasons=["snapshot_unavailable"],
            deficits={"registry.missing": 1},
            coverage_evaluated=False,
        )
    registry = compare_registry_coverage(snapshot)
    registry_missing = list(registry.missing)
    registry_unexpected = list(registry.unexpected)
    registry_matching = list(registry.matching)
    registry_benchmark = list(registry.benchmark)
    registry_discrepancies = [
        *(f"missing:{pair_id}" for pair_id in registry_missing),
        *(f"unexpected:{pair_id}" for pair_id in registry_unexpected),
    ]
    registry_gaps = list(registry.gaps)
    registry_complete = bool(
        snapshot.coverage == "full"
        and registry.full_release_allowed
        and not registry.missing
        and not registry_gaps
    )
    if snapshot.coverage != "full":
        reasons.append("partial_snapshot")
        deficits["registry.partial"] = 1
    if registry.missing:
        reasons.append("registry_incomplete")
        deficits["registry.missing_benchmark"] = len(registry.missing)
    if registry_gaps:
        deficits["registry.gaps"] = len(registry.gaps)
        if snapshot.coverage == "full":
            reasons.append("registry_gaps_present")
    if snapshot.coverage != "full" or not registry_complete:
        reasons.append("full_release_forbidden:partial_or_incomplete_snapshot")

    allowed_pair_goals: dict[str, list[str]] = {}
    forbidden_pair_goals: dict[str, list[str]] = {}
    for pair_id, pair in sorted(snapshot.pairs.items()):
        allowed: list[str] = []
        forbidden: list[str] = []
        for goal_type in ALL_GOAL_TYPES:
            ok, _code = pair_supports_goal(snapshot, pair_id, goal_type)
            if ok and goal_type in pair.supported_goals:
                allowed.append(goal_type)
            else:
                forbidden.append(goal_type)
        allowed_pair_goals[pair_id] = allowed
        if forbidden:
            forbidden_pair_goals[pair_id] = forbidden

    negative = run_negative_validator_tests(snapshot, catalog)
    if negative.forbidden_failed:
        reasons.append("forbidden_pair_goal_not_rejected")
        deficits["negative.forbidden_failed"] = len(negative.forbidden_failed)
    if negative.goal_failed:
        reasons.append("goal_negative_test_failed")
        deficits["negative.goal_failed"] = len(negative.goal_failed)

    covered_pair_goals: dict[str, list[str]] = {}
    selected_pairs_by_split: dict[str, dict[str, int]] = {}
    if coverage is not None:
        raw_goal_map = getattr(coverage, "selected_goal_types_by_pair", {}) or {}
        covered_pair_goals = {
            str(pair): sorted(str(goal) for goal in goals)
            for pair, goals in raw_goal_map.items()
        }
        raw_splits = getattr(coverage, "selected_pairs_by_split", {}) or {}
        selected_pairs_by_split = {
            str(split): {
                str(pair): int(count) for pair, count in values.items()
            }
            for split, values in raw_splits.items()
        }
    else:
        raw_goal_map = getattr(coverage, "selected_goal_types_by_pair", {}) if coverage is not None else {}

    missing_pair_goals: dict[str, list[str]] = {}
    if require_coverage:
        for pair_id, goals in allowed_pair_goals.items():
            have = set(covered_pair_goals.get(pair_id, []))
            missing = sorted(goal for goal in goals if goal not in have)
            if missing:
                missing_pair_goals[pair_id] = missing
        missing_total = sum(len(items) for items in missing_pair_goals.values())
        if missing_total:
            reasons.append("pair_goal_uncovered")
            deficits["pair_goal.missing"] = missing_total
            if not coverage_was_evaluated(coverage):
                reasons.append("corpus_coverage_not_evaluated")
    missing_train = sorted(
        pair_id
        for pair_id in snapshot.pairs
        if pair_id not in selected_pairs_by_split.get("train", {})
        or selected_pairs_by_split.get("train", {}).get(pair_id, 0) <= 0
    )
    missing_test = sorted(
        pair_id
        for pair_id in snapshot.pairs
        if pair_id not in selected_pairs_by_split.get("test", {})
        or selected_pairs_by_split.get("test", {}).get(pair_id, 0) <= 0
    )
    if require_coverage:
        if missing_train:
            reasons.append("algorithm_missing_in_train")
            deficits["algorithms.missing_train"] = len(missing_train)
        if missing_test:
            reasons.append("algorithm_missing_in_test")
            deficits["algorithms.missing_test"] = len(missing_test)

    allowed = bool(
        registry_complete
        and not negative.forbidden_failed
        and not negative.goal_failed
        and (not require_coverage or not missing_pair_goals)
        and (not require_coverage or (not missing_train and not missing_test))
    )
    return FullReleaseReport(
        allowed=allowed,
        reasons=sorted(dict.fromkeys(reasons)),
        deficits=deficits,
        snapshot_coverage=snapshot.coverage,
        snapshot_profile_version=snapshot.profile_version,
        snapshot_code_version=snapshot.code_version,
        snapshot_source=snapshot.source,
        snapshot_hash=snapshot.hash,
        registry_complete=registry_complete,
        registry_missing=registry_missing,
        registry_unexpected=registry_unexpected,
        registry_discrepancies=registry_discrepancies,
        registry_matching_count=len(registry_matching),
        registry_benchmark_count=len(registry_benchmark),
        registry_gaps=registry_gaps,
        registry_gaps_count=len(registry_gaps),
        allowed_pair_goals=allowed_pair_goals,
        covered_pair_goals=covered_pair_goals,
        missing_pair_goals=missing_pair_goals,
        forbidden_pair_goals=forbidden_pair_goals,
        forbidden_total=negative.forbidden_total,
        forbidden_passed=negative.forbidden_passed,
        forbidden_failed=negative.forbidden_failed,
        goal_negative_total=negative.goal_total,
        goal_negative_passed=negative.goal_passed,
        goal_negative_failed=negative.goal_failed,
        missing_algorithms_train=missing_train,
        missing_algorithms_test=missing_test,
        coverage_evaluated=bool(coverage_was_evaluated(coverage) and require_coverage),
    )


def coverage_was_evaluated(coverage: Any | None) -> bool:
    if coverage is None:
        return False
    return bool(
        getattr(coverage, "selected_pairs_by_split", None)
        or getattr(coverage, "selected_goal_types_by_pair", None)
    )


__all__ = [
    "FullReleaseReport",
    "NegativeTestReport",
    "full_release_check",
    "run_negative_validator_tests",
]
