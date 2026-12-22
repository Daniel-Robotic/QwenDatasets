from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

import qwen_sg
from qwen_sg.v1_planner_guide import (
    ALLOWED_BASIS,
    CONSTRAINT_SELECT_FACTS,
    DEFAULT_CONTROL_SCENES_PATH,
    FACT_DESCRIPTIONS,
    GUIDE_BY_ID,
    GUIDE_ENTRIES,
    GUIDE_PAIR_IDS,
    GUIDE_SOURCES,
    HEURISTIC_RULE_PREREQUISITES,
    KNOWN_BENCHMARK_EVIDENCE,
    REQUIREMENT_DESCRIPTIONS,
    SELECTION_DEPENDENCY_DESCRIPTIONS,
    V1_CONTROL_SCENES_VERSION,
    V1_PLANNER_GUIDE_PROFILE_VERSION,
    V1_PLANNER_GUIDE_VERSION,
    V1_TEACHING_CASES,
    CatalogRestriction,
    V1CatalogValidationError,
    V1PlannerGuideError,
    canonical_base_scene,
    canonical_base_scene_key,
    canonical_guide_json,
    compact_guide_payload,
    derive_requirement_facts,
    fact_requirement_conflicts,
    find_group_split_leaks,
    full_guide_payload,
    hard_violations_for,
    load_control_scenes,
    missing_guide_requirements,
    preference_absence_facts,
    require_valid_catalog,
    v1_planner_guide_hash,
    validate_catalog_pairs,
    validate_control_scene_set,
    validate_guide,
    validate_guide_entries,
    validate_public_catalog,
    validate_serialized_catalog,
    validate_teaching_cases,
)
from qwen_sg.v1_registry import (
    EXPECTED_V1_PAIR_SET,
    PAIR_REGISTRY,
    PREFERENCE_RULES,
    V1_PAIR_IDS,
    select_planners,
)

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "fixtures" / "v1_planner_guide"
GUIDE_MD = ROOT / "openspec/changes/teach-v1-planner-selection/planner-guide.md"
PROFILE_MD = ROOT / "openspec/changes/generate-v1-graphs/planners.md"

_FORBIDDEN_RANKING_KEYS = {
    "rank",
    "ranking",
    "score",
    "scores",
    "winner",
    "rating",
    "preferred_pair",
    "best",
}
_FORBIDDEN_CLAIMS = (
    "самый быстрый",
    "самая быстрая",
    "самое быстрое",
    "быстрее всех",
    "лучший выбор",
    "лучший алгоритм",
    "самый лучший",
    "наиболее безопасный",
    "безопаснее всех",
    "оптимальнее всех",
    "гарантированно оптимален",
    "гарантированно быстрее",
)


def _catalog_fixture() -> dict:
    return json.loads((FIX / "restricted_catalogs.json").read_text(encoding="utf-8"))


def _catalog_pairs(case: dict, full: list[str]) -> list[str]:
    if "pairs" in case:
        return list(case["pairs"])
    pairs = list(full)
    for old, new in case.get("replace", {}).items():
        assert old in pairs, old
        pairs[pairs.index(old)] = new
    for removed in case.get("remove", []):
        assert removed in pairs, removed
        pairs = [pair for pair in pairs if pair != removed]
    pairs.extend(case.get("append", []))
    return pairs


def _matrix_rows(path: Path) -> dict[str, tuple[str, str]]:
    rows: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3:
            continue
        pair = cells[0].strip("`")
        rows[pair] = (cells[1], cells[2])
    return rows


def _profile_rows() -> list[str]:
    rows: list[str] = []
    for line in PROFILE_MD.read_text(encoding="utf-8").splitlines():
        match = re.match(
            r"^\|\s*(pilz_industrial_motion_planner|ompl|chomp|stomp)\s*\|\s*([A-Za-z0-9_]+)\s*\|",
            line,
        )
        if match:
            rows.append(f"{match.group(1)}/{match.group(2)}")
    return rows


def _contains_forbidden_claims(text: str) -> bool:
    low = text.casefold()
    return any(claim in low for claim in _FORBIDDEN_CLAIMS)


# ---------------------------------------------------------------------------
# 1.1 Catalog validator: shortened catalogs, substitutions, duplicates and
# unjustified restrictions.
# ---------------------------------------------------------------------------


def test_catalog_validator_regression_fixture_cases() -> None:
    data = _catalog_fixture()
    full = data["full_profile"]
    assert set(full) == set(EXPECTED_V1_PAIR_SET)
    assert len(full) == 31
    for case in data["cases"]:
        pairs = _catalog_pairs(case, full)
        report = validate_catalog_pairs(
            pairs,
            case_id=case["case_id"],
            restriction=case["restriction"],
        )
        expected = case["expected"]
        assert report.ok is expected["valid"], (case["name"], report.issues)
        assert report.valid is expected["valid"]
        assert set(report.missing) == set(expected["missing"]), case["name"]
        assert set(report.unexpected) == set(expected["unexpected"]), case["name"]
        assert set(report.duplicates) == set(expected["duplicates"]), case["name"]
        assert report.case_id == case["case_id"]
        assert set(report.codes) == set(expected["codes"]), (case["name"], report.codes)
        if expected["valid"]:
            assert report.issues == []
        else:
            with pytest.raises(V1CatalogValidationError) as exc:
                report.raise_for_errors()
            message = str(exc.value)
            assert case["case_id"] in message
            for pair in expected["missing"] + expected["unexpected"] + expected["duplicates"]:
                assert pair in message
            assert exc.value.case_id == case["case_id"]
            assert set(exc.value.missing) == set(expected["missing"])
            assert set(exc.value.unexpected) == set(expected["unexpected"])
            assert set(exc.value.duplicates) == set(expected["duplicates"])


def test_catalog_validator_regressions_specific_to_substitution_shortening_duplicates() -> None:
    full = list(V1_PAIR_IDS)
    # Same size 31, one pair substituted: count alone must not pass.
    substituted = list(full)
    substituted[substituted.index("ompl/TRRT")] = "ompl/Thunder"
    report = validate_catalog_pairs(substituted, case_id="subst-31")
    assert not report.ok
    assert report.actual_count == 31
    assert report.unique_count == 31
    assert report.missing == ["ompl/TRRT"]
    assert report.unexpected == ["ompl/Thunder"]
    assert "CATALOG_PAIR_MISSING" in report.codes
    assert "CATALOG_PAIR_UNEXPECTED" in report.codes
    assert "subst-31" in str(report.issues[0].message) or any(
        "subst-31" in issue.message for issue in report.issues
    )
    with pytest.raises(V1CatalogValidationError) as exc:
        report.raise_for_errors()
    assert "subst-31" in str(exc.value)
    assert "ompl/TRRT" in str(exc.value)
    assert "ompl/Thunder" in str(exc.value)

    # Returning to three legacy pairs is an unjustified reduction.
    short = validate_catalog_pairs(
        ["pilz_industrial_motion_planner/PTP", "pilz_industrial_motion_planner/LIN", "ompl/RRTConnect"],
        case_id="legacy-3",
    )
    assert not short.ok
    assert len(short.missing) == 28
    assert "CATALOG_RESTRICTION_REQUIRED" in short.codes

    # Duplicate pair at otherwise full set is rejected.
    dup = validate_catalog_pairs(full + ["ompl/RRT"], case_id="dup-rrt")
    assert not dup.ok
    assert dup.duplicates == ["ompl/RRT"]
    assert dup.missing == [] and dup.unexpected == []
    assert "CATALOG_PAIR_DUPLICATE" in dup.codes

    # Ordering is not significant: all 31 in any order are accepted.
    shuffled = list(reversed(full))
    assert validate_catalog_pairs(shuffled, case_id="full-shuffled").ok


def test_catalog_validator_requires_explicit_verifiable_restriction_and_mapping() -> None:
    full = list(V1_PAIR_IDS)
    restricted = [pair for pair in full if pair != "pilz_industrial_motion_planner/LIN"]
    good_restriction = {
        "id": "control-lin-missing",
        "reason": "required_planner_unavailable",
        "reason_text": "Обязательный прямой спуск без LIN.",
        "evidence": "Контрольный вход явно ограничен; LIN отсутствует в catalog.pairs.",
        "removed_pairs": ["pilz_industrial_motion_planner/LIN"],
        "required_pair": "pilz_industrial_motion_planner/LIN",
    }
    model = CatalogRestriction.model_validate(good_restriction)
    report_model = validate_catalog_pairs(restricted, case_id="r1", restriction=model)
    report_mapping = validate_catalog_pairs(restricted, case_id="r1", restriction=good_restriction)
    assert report_model.ok and report_mapping.ok
    assert report_model.mode == "restricted"
    assert report_mapping.mode == "restricted"
    assert report_model.missing == ["pilz_industrial_motion_planner/LIN"]
    assert require_valid_catalog(restricted, case_id="r1", restriction=model).ok

    without_marker = validate_catalog_pairs(restricted, case_id="r2")
    assert not without_marker.ok
    assert without_marker.mode == "ordinary"
    assert "CATALOG_RESTRICTION_REQUIRED" in without_marker.codes
    with pytest.raises(V1CatalogValidationError):
        require_valid_catalog(restricted, case_id="r2")

    # Restriction cannot justify a non-profile pair or wrong removed set.
    extra = restricted + ["ompl/Thunder"]
    bad_extra = validate_catalog_pairs(extra, case_id="r3", restriction=model)
    assert not bad_extra.ok
    assert bad_extra.unexpected == ["ompl/Thunder"]

    bad_removed = dict(good_restriction, removed_pairs=["ompl/RRTConnect"], required_pair=None)
    bad_removed.pop("required_pair")
    report_bad_removed = validate_catalog_pairs(restricted, case_id="r4", restriction=bad_removed)
    assert not report_bad_removed.ok
    assert "RESTRICTION_REMOVED_PAIRS_MISMATCH" in report_bad_removed.codes

    # Malformed declaration is rejected by the model itself.
    with pytest.raises(ValidationError):
        CatalogRestriction.model_validate(
            {
                "id": "x",
                "reason": "unknown_reason",
                "reason_text": "x",
                "evidence": "x",
                "removed_pairs": ["ompl/RRT"],
            }
        )
    with pytest.raises(ValidationError):
        CatalogRestriction.model_validate(
            {
                "id": "x",
                "reason": "explicit_control_counterexample",
                "reason_text": "x",
                "evidence": "x",
                "removed_pairs": [],
            }
        )


def test_catalog_validator_accepts_public_case_dict_and_serialized_json() -> None:
    full = list(V1_PAIR_IDS)
    payload = {"catalog": {"pairs": full}}
    assert validate_public_catalog(payload, case_id="public-full").ok
    text = json.dumps(payload, ensure_ascii=False)
    assert validate_serialized_catalog(text, case_id="json-full").ok

    short_payload = {"catalog": {"pairs": full[:3]}}
    report = validate_public_catalog(short_payload, case_id="public-short")
    assert not report.ok
    assert len(report.missing) == 28
    serialized = validate_serialized_catalog(
        json.dumps(short_payload, ensure_ascii=False), case_id="json-short"
    )
    assert not serialized.ok
    assert set(serialized.missing) == set(report.missing)

    missing_field = validate_public_catalog({"catalog": {}}, case_id="no-pairs")
    assert not missing_field.ok
    assert "CATALOG_FIELD_MISSING" in missing_field.codes


# ---------------------------------------------------------------------------
# 1.2/1.3 Versioned guide: all 31 pairs, verified sources/versions,
# compatibility, full and compact forms, mutation detection.
# ---------------------------------------------------------------------------


def test_guide_matches_profile_registry_and_planner_guide_matrix() -> None:
    assert V1_PLANNER_GUIDE_PROFILE_VERSION == "iiwa_arm_31-1.0"
    assert V1_PLANNER_GUIDE_VERSION == "v1-planner-guide-2"
    assert len(GUIDE_ENTRIES) == 31
    assert GUIDE_PAIR_IDS == tuple(entry.pair_id for entry in GUIDE_ENTRIES)
    assert set(GUIDE_PAIR_IDS) == set(V1_PAIR_IDS) == set(EXPECTED_V1_PAIR_SET)
    assert len(GUIDE_BY_ID) == 31

    matrix = _matrix_rows(GUIDE_MD)
    assert len(matrix) == 31
    assert list(matrix) == list(GUIDE_PAIR_IDS)
    for pair_id, (task, limit) in matrix.items():
        entry = GUIDE_BY_ID[pair_id]
        assert entry.positive_example == task
        assert entry.negative_example == limit
        assert entry.distinguishing_feature.strip()
        assert _contains_forbidden_claims(entry.positive_example) is False
        assert _contains_forbidden_claims(entry.negative_example) is False

    profile_rows = _profile_rows()
    assert len(profile_rows) == 31
    assert profile_rows == list(V1_PAIR_IDS)
    assert set(profile_rows) == set(EXPECTED_V1_PAIR_SET)

    for entry in GUIDE_ENTRIES:
        registry = PAIR_REGISTRY[entry.pair_id]
        assert entry.pipeline == registry.pipeline
        assert entry.planner == registry.planner
        assert entry.compatible_goals == list(registry.supported_goals)
        assert entry.allowed_profiles == list(registry.allowed_profiles)
        assert entry.goal_notes
        assert entry.limitations
        assert entry.requirements
        assert entry.selection_dependencies
        assert entry.integration_notes
        assert entry.sources

    report = validate_guide()
    assert report.valid, report.issues
    assert report.pair_count == 31
    assert validate_guide_entries(GUIDE_ENTRIES).valid
    assert report.codes == []


def test_guide_sources_are_verifiable_versioned_and_pipeline_specific() -> None:
    required_base = {"profile-iiwa-arm-31", "task-matrix"}
    for entry in GUIDE_ENTRIES:
        source_ids = {source.id for source in entry.sources}
        assert len(source_ids) == len(entry.sources)
        assert required_base.issubset(source_ids)
        if entry.pipeline == "pilz_industrial_motion_planner":
            assert "moveit-pilz" in source_ids
        elif entry.pipeline == "ompl":
            assert "ompl-planners" in source_ids
            assert "moveit-ompl" in source_ids
            assert f"ompl-class-{entry.planner}" in source_ids
        elif entry.pipeline == "chomp":
            assert "moveit-chomp" in source_ids
        elif entry.pipeline == "stomp":
            assert "moveit-stomp" in source_ids
        else:  # pragma: no cover - profile is closed
            pytest.fail(f"unexpected pipeline {entry.pipeline!r}")
        for source in entry.sources:
            assert source.id and source.title and source.url and source.version
            assert source.retrieved == "2026-12-21"
            assert source.kind in {
                "profile",
                "matrix",
                "official_docs",
                "official_source",
            }
            if source.url.startswith("http"):
                assert source.url.startswith(
                    ("https://moveit.picknik.ai/", "https://ompl.kavrakilab.org/", "https://github.com/ompl/ompl/")
                )
            else:
                assert (ROOT / source.url).exists(), source.url
            if entry.pipeline == "ompl" and source.id == f"ompl-class-{entry.planner}":
                expected_class = {
                    "LBKPIECE": "LBKPIECE1",
                    "BKPIECE": "BKPIECE1",
                    "KPIECE": "KPIECE1",
                }.get(entry.planner, entry.planner)
                assert source.url.endswith(
                    f"classompl_1_1geometric_1_1{expected_class}.html"
                )
        # Required requirement tokens have documented meanings.
        for token in entry.requirements:
            assert token in REQUIREMENT_DESCRIPTIONS, (entry.pair_id, token)
            assert REQUIREMENT_DESCRIPTIONS[token].strip()

    for entry in GUIDE_ENTRIES:
        assert len(entry.selection_dependencies) == len(
            set(entry.selection_dependencies)
        )
        assert all(
            dependency in SELECTION_DEPENDENCY_DESCRIPTIONS
            for dependency in entry.selection_dependencies
        )
        assert all(
            REQUIREMENT_DESCRIPTIONS[requirement].strip()
            for requirement in entry.requirements
        )
    assert set(CONSTRAINT_SELECT_FACTS) == {
        "pilz_industrial_motion_planner/LIN",
        "pilz_industrial_motion_planner/CIRC",
        "pilz_industrial_motion_planner/SEQUENCE",
    }
    for section in (
        FACT_DESCRIPTIONS,
        REQUIREMENT_DESCRIPTIONS,
        SELECTION_DEPENDENCY_DESCRIPTIONS,
    ):
        assert section
        assert all(key.strip() and value.strip() for key, value in section.items())
    # Verified documentation facts reflected in the guide.
    assert "projection_or_default_projection" in GUIDE_BY_ID["ompl/ProjEST"].requirements
    assert "projection_or_default_projection" not in GUIDE_BY_ID["ompl/EST"].requirements
    assert "projection_or_default_projection" not in GUIDE_BY_ID["ompl/BiEST"].requirements
    assert "projection_or_default_projection" not in GUIDE_BY_ID["ompl/STRIDE"].requirements
    assert "state_space_metric" in GUIDE_BY_ID["ompl/STRIDE"].requirements
    assert "projection_or_default_projection" in GUIDE_BY_ID["ompl/SBL"].requirements
    assert "projection_or_default_projection" in GUIDE_BY_ID["ompl/LBKPIECE"].requirements
    assert "initial_trajectory" in GUIDE_BY_ID["chomp/CHOMP"].requirements
    assert "initial_trajectory" in GUIDE_BY_ID["stomp/STOMP"].requirements
    for entry in GUIDE_ENTRIES:
        text = " ".join(
            [
                entry.title,
                entry.purpose,
                entry.suitable_task,
                entry.distinguishing_feature,
                *entry.goal_notes,
                *entry.limitations,
                *entry.integration_notes,
                entry.positive_example,
                entry.negative_example,
            ]
        )
        assert not _contains_forbidden_claims(text), entry.pair_id


def test_guide_validator_rejects_shortened_substituted_duplicate_and_malformed_entries() -> None:
    base = GUIDE_ENTRIES
    cases = [
        ("short", base[:-1], {"GUIDE_PAIR_MISSING"}),
        (
            "duplicate",
            base + (base[0],),
            {"GUIDE_PAIR_DUPLICATE"},
        ),
        (
            "substitution",
            tuple(
                entry.model_copy(update={"pair_id": "ompl/Thunder", "planner": "Thunder"})
                if entry.pair_id == "ompl/TRRT"
                else entry
                for entry in base
            ),
            {
                "GUIDE_PAIR_MISSING",
                "GUIDE_PAIR_UNEXPECTED",
                "GUIDE_SOURCE_MISSING",
                "GUIDE_SOURCE_TOPIC_MISMATCH",
            },
        ),
        (
            "empty-field",
            tuple(
                entry.model_copy(update={"purpose": "   "}) if entry.pair_id == "ompl/RRT" else entry
                for entry in base
            ),
            {"GUIDE_EMPTY_FIELD"},
        ),
        (
            "duplicate-description",
            tuple(
                entry.model_copy(update={"purpose": base[0].purpose})
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_DUPLICATE_DESCRIPTION"},
        ),
        (
            "goal-mismatch",
            tuple(
                entry.model_copy(update={"compatible_goals": ["joints"]})
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_GOAL_MISMATCH"},
        ),
        (
            "profile-mismatch",
            tuple(
                entry.model_copy(update={"allowed_profiles": ["normal", "custom"]})
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_PROFILE_MISMATCH"},
        ),
        (
            "missing-source",
            tuple(
                entry.model_copy(update={"sources": []})
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_MISSING"},
        ),
        (
            "missing-source-version",
            tuple(
                entry.model_copy(
                    update={
                        "sources": [
                            source.model_copy(update={"version": ""})
                            if index == 0
                            else source
                            for index, source in enumerate(entry.sources)
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_VERSION_MISSING"},
        ),
        (
            "missing-source-url",
            tuple(
                entry.model_copy(
                    update={
                        "sources": [
                            source.model_copy(update={"url": ""})
                            if index == 0
                            else source
                            for index, source in enumerate(entry.sources)
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_URL_MISSING"},
        ),
        (
            "unknown-requirement",
            tuple(
                entry.model_copy(update={"requirements": [*entry.requirements, "telepathy_module"]})
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_UNKNOWN_REQUIREMENT"},
        ),
        (
            "ranking-claim",
            tuple(
                entry.model_copy(
                    update={"limitations": [*entry.limitations, "Это самый быстрый планировщик."]}
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_RANKING_CLAIM"},
        ),
        (
            "unknown-dependency",
            tuple(
                entry.model_copy(
                    update={
                        "selection_dependencies": [
                            *entry.selection_dependencies,
                            "telepathy_dependency",
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_UNKNOWN_DEPENDENCY"},
        ),
        (
            "duplicate-requirement",
            tuple(
                entry.model_copy(
                    update={"requirements": [*entry.requirements, entry.requirements[0]]}
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_DUPLICATE_REQUIREMENT"},
        ),
        (
            "duplicate-dependency",
            tuple(
                entry.model_copy(
                    update={
                        "selection_dependencies": [
                            *entry.selection_dependencies,
                            entry.selection_dependencies[0],
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_DUPLICATE_DEPENDENCY"},
        ),
        (
            "duplicate-item",
            tuple(
                entry.model_copy(
                    update={"goal_notes": [*entry.goal_notes, entry.goal_notes[0]]}
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_DUPLICATE_ITEM"},
        ),
        (
            "invalid-source-url",
            tuple(
                entry.model_copy(
                    update={
                        "sources": [
                            source.model_copy(update={"url": "http://example.com/x.html"})
                            if index == 0
                            else source
                            for index, source in enumerate(entry.sources)
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_URL_INVALID"},
        ),
        (
            "invalid-source-date",
            tuple(
                entry.model_copy(
                    update={
                        "sources": [
                            source.model_copy(update={"retrieved": "2026-02-30"})
                            if index == 0
                            else source
                            for index, source in enumerate(entry.sources)
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_DATE_INVALID"},
        ),
        (
            "thematic-source-mismatch",
            tuple(
                entry.model_copy(
                    update={"sources": [*entry.sources, GUIDE_SOURCES["moveit-chomp"]]}
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_TOPIC_MISMATCH"},
        ),
        (
            "wrong-ompl-class-source",
            tuple(
                entry.model_copy(
                    update={
                        "sources": [
                            *entry.sources,
                            GUIDE_SOURCES["ompl-class-RRTConnect"],
                        ]
                    }
                )
                if entry.pair_id == "ompl/RRT"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_TOPIC_MISMATCH"},
        ),
        (
            "missing-thematic-projection-source",
            tuple(
                entry.model_copy(
                    update={
                        "sources": [
                            source
                            for source in entry.sources
                            if source.id != "ompl-projections"
                        ]
                    }
                )
                if entry.pair_id == "ompl/ProjEST"
                else entry
                for entry in base
            ),
            {"GUIDE_SOURCE_TOPIC_MISMATCH"},
        ),
    ]
    for name, entries, expected_codes in cases:
        report = validate_guide_entries(entries)
        assert not report.valid, name
        assert set(report.codes) == expected_codes, (name, report.codes)
        with pytest.raises(V1PlannerGuideError):
            report.raise_for_errors()


def test_guide_full_and_compact_representations_are_versioned_complete_and_permutation_safe() -> None:
    full = full_guide_payload()
    compact = compact_guide_payload()
    assert full["version"] == V1_PLANNER_GUIDE_VERSION
    assert full["profile_version"] == V1_PLANNER_GUIDE_PROFILE_VERSION
    assert full["pair_count"] == 31
    assert full["not_measured_on_installation"] is True
    assert full["availability"] == "available_by_experimental_condition"
    assert "не измеренная доступность" in full["availability_caveat"]
    assert "отсутствие основания для предпочтения" in full["availability_caveat"]
    assert "переполнении контекста" in full["context_policy"]
    assert "только при явном подтверждении true" in full["fact_requirement_note"]
    assert full["requirement_definitions"] == REQUIREMENT_DESCRIPTIONS
    assert len(full["entries"]) == 31
    assert compact["version"] == V1_PLANNER_GUIDE_VERSION
    assert compact["profile_version"] == V1_PLANNER_GUIDE_PROFILE_VERSION
    assert compact["pair_count"] == 31
    assert compact["not_measured_on_installation"] is True
    assert compact["availability_caveat"] == full["availability_caveat"]
    assert compact["context_policy"] == full["context_policy"]
    assert compact["fact_requirement_note"] == full["fact_requirement_note"]
    assert set(compact["requirement_definitions"]) == {
        requirement
        for entry in GUIDE_ENTRIES
        for requirement in entry.requirements
    }
    for token, description in compact["requirement_definitions"].items():
        assert description == REQUIREMENT_DESCRIPTIONS[token]
        assert description.strip()
    assert len(compact["entries"]) == 31

    compact_keys = {
        "pair_id",
        "purpose",
        "suitable_task",
        "compatible_goals",
        "requirements",
        "limitations",
    }
    full_required_keys = {
        "pair_id",
        "pipeline",
        "planner",
        "purpose",
        "suitable_task",
        "distinguishing_feature",
        "compatible_goals",
        "goal_notes",
        "allowed_profiles",
        "requirements",
        "selection_dependencies",
        "limitations",
        "integration_notes",
        "positive_example",
        "negative_example",
        "sources",
    }
    for item in compact["entries"]:
        assert set(item) == compact_keys
        assert item["pair_id"] in EXPECTED_V1_PAIR_SET
        assert item["purpose"].strip() and item["suitable_task"].strip()
        assert item["limitations"] and all(limit.strip() for limit in item["limitations"])
    for item in full["entries"]:
        assert full_required_keys.issubset(set(item))
        assert item["sources"] and all(
            source["url"] and source["version"] for source in item["sources"]
        )

    def walk_keys(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                assert key not in _FORBIDDEN_RANKING_KEYS
                walk_keys(nested)
        elif isinstance(value, list):
            for nested in value:
                walk_keys(nested)

    walk_keys(full)
    walk_keys(compact)

    full_chars = len(canonical_guide_json(full))
    compact_chars = len(canonical_guide_json(compact))
    assert full_chars > compact_chars
    assert compact_chars < full_chars * 0.35

    def token_upper_bound(text: str) -> int:
        return max((len(text) + 2) // 3, (len(text.encode("utf-8")) + 3) // 4)

    assert token_upper_bound(canonical_guide_json(compact)) < (
        token_upper_bound(canonical_guide_json(full)) * 0.35
    )
    subset_payload = compact_guide_payload(GUIDE_PAIR_IDS[:5])
    assert set(subset_payload["requirement_definitions"]) == {
        requirement
        for entry in GUIDE_ENTRIES[:5]
        for requirement in entry.requirements
    }
    assert len(canonical_guide_json(subset_payload)) < compact_chars
    assert v1_planner_guide_hash() == v1_planner_guide_hash()
    assert len(v1_planner_guide_hash()) == 64
    assert json.loads(canonical_guide_json(compact)) == compact

    # Permuting the available pair list does not change the compact prompt
    # representation or the full semantic guide.
    all_pairs = list(GUIDE_PAIR_IDS)
    permuted = list(reversed(all_pairs))
    rotated = all_pairs[7:] + all_pairs[:7]
    assert compact_guide_payload(permuted) == compact_guide_payload(all_pairs)
    assert canonical_guide_json(compact_guide_payload(rotated)) == canonical_guide_json(compact)
    assert full_guide_payload() == full
    subset = all_pairs[:5]
    assert compact_guide_payload(list(reversed(subset))) == compact_guide_payload(subset)
    assert compact_guide_payload(subset)["pair_count"] == 5
    with pytest.raises(ValueError):
        compact_guide_payload([*all_pairs[:3], "ompl/Thunder"])
    with pytest.raises(KeyError):
        GUIDE_BY_ID["ompl/Thunder"]


def test_guide_requirement_checks_reflect_documented_capabilities() -> None:
    assert missing_guide_requirements(
        "ompl/ProjEST",
        {"configured_ompl_pipeline": True, "projection_or_default_projection": False},
    ) == ["projection_or_default_projection"]
    assert missing_guide_requirements(
        "ompl/ProjEST",
        {"configured_ompl_pipeline": True, "projection_or_default_projection": True},
    ) == []
    assert missing_guide_requirements(
        "ompl/STRIDE",
        {"configured_ompl_pipeline": True, "state_space_metric": True},
    ) == []
    assert missing_guide_requirements(
        "ompl/STRIDE",
        {"configured_ompl_pipeline": True, "state_space_metric": False},
    ) == ["state_space_metric"]
    assert missing_guide_requirements(
        "ompl/STRIDE",
        {"configured_ompl_pipeline": True},
    ) == ["state_space_metric"]
    assert missing_guide_requirements(
        "chomp/CHOMP",
        {"configured_chomp_pipeline": True, "initial_trajectory": False, "cost_function": True},
    ) == ["initial_trajectory"]
    assert missing_guide_requirements(
        "pilz_industrial_motion_planner/LIN",
        {
            "configured_pilz_pipeline": True,
            "pose_goal": True,
            "cartesian_limits": True,
            "zero_start_velocity": True,
        },
    ) == []


# ---------------------------------------------------------------------------
# 3.1 At least 31 positive examples and 31 counterexamples; mandatory
# constraints, no preference basis and equal alternatives.
# ---------------------------------------------------------------------------


def test_teaching_examples_cover_every_pair_with_substantive_positive_and_counterexample() -> None:
    assert len(V1_TEACHING_CASES) >= 62
    positives = [case for case in V1_TEACHING_CASES if case.kind == "positive"]
    negatives = [case for case in V1_TEACHING_CASES if case.kind == "counterexample"]
    assert len(positives) >= 31
    assert len(negatives) >= 31
    assert {case.pair_id for case in positives} == set(EXPECTED_V1_PAIR_SET)
    assert {case.pair_id for case in negatives} == set(EXPECTED_V1_PAIR_SET)
    assert len({case.id for case in V1_TEACHING_CASES}) == len(V1_TEACHING_CASES)
    assert len({case.task for case in V1_TEACHING_CASES}) == len(V1_TEACHING_CASES)
    assert len({case.rationale for case in V1_TEACHING_CASES}) == len(V1_TEACHING_CASES)
    for case in V1_TEACHING_CASES:
        entry = GUIDE_BY_ID[case.pair_id]
        assert case.task.strip()
        assert case.rationale.strip()
        assert case.facts
        assert len(case.facts) == len(set(case.facts))
        assert all(fact.strip() for fact in case.facts)
        assert all(fact in FACT_DESCRIPTIONS for fact in case.facts)
        assert case.goal_type in entry.compatible_goals
        assert case.group_id.strip() and case.scene_id.strip()
        assert case.basis is None or case.basis in ALLOWED_BASIS
        assert case.basis != "capability"
        assert case.basis != "benchmark"
        assert case.benchmark_ref is None
        if case.kind == "positive":
            assert case.expected == "select"
            assert case.expected_pairs == [case.pair_id]
        else:
            assert case.expected in {"prohibited", "blocked", "no_preference"}
            assert case.expected_pairs == []
            assert case.pair_id not in case.expected_pairs
            for alternative in case.alternative_pairs:
                assert alternative in EXPECTED_V1_PAIR_SET
                assert alternative != case.pair_id
                assert case.goal_type in GUIDE_BY_ID[alternative].compatible_goals
                assert (
                    missing_guide_requirements(
                        alternative, derive_requirement_facts(case.facts)
                    )
                    == []
                ), (case.id, alternative)
                assert hard_violations_for(alternative, case.facts) == [], (
                    case.id,
                    alternative,
                )
                if "strict_linear_required" in case.facts:
                    assert alternative == "pilz_industrial_motion_planner/LIN"
                if {"direct_path_blocked", "detour_substitution_forbidden"} & set(
                    case.facts
                ):
                    pytest.fail("blocked/no-detour case must not have alternatives")
        assert not _contains_forbidden_claims(case.rationale)
    # Goal types are exercised beyond pose.
    goal_types = {case.goal_type for case in V1_TEACHING_CASES}
    assert goal_types == {
        "pose",
        "joints",
        "named",
        "cartesian",
        "circular",
        "sequence",
    }
    negatives_by_pair = {case.pair_id: case for case in negatives}
    assert negatives_by_pair["pilz_industrial_motion_planner/LIN"].expected == "blocked"
    assert negatives_by_pair["pilz_industrial_motion_planner/LIN"].alternative_pairs == []
    assert negatives_by_pair["ompl/PRM"].expected == "no_preference"
    assert negatives_by_pair["ompl/SPARStwo"].expected == "no_preference"
    assert "no_preference" in {case.expected for case in negatives}
    assert "prohibited" in {case.expected for case in negatives}
    report = validate_teaching_cases()
    assert report.valid, report.issues
    assert report.codes == []
    assert report.positive_count == 31
    assert report.counterexample_count == 31


def test_mandatory_linear_constraint_and_missing_lin_block_without_detour_substitution() -> None:
    full = list(V1_PAIR_IDS)
    forced = select_planners(
        action="descend",
        goal_type="pose",
        available_pairs=full,
        mandatory_linear=True,
    )
    assert forced.admissible_pairs == ["pilz_industrial_motion_planner/LIN"]
    assert forced.preferred_pairs == []
    assert not forced.preference_determined

    restricted_pairs = [
        pair for pair in full if pair != "pilz_industrial_motion_planner/LIN"
    ]
    restriction = CatalogRestriction.model_validate(
        {
            "id": "control-lin-missing",
            "reason": "required_planner_unavailable",
            "reason_text": "Обязательный прямой спуск без LIN.",
            "evidence": "Явно ограниченный контрольный вход: LIN удалён из catalog.pairs.",
            "removed_pairs": ["pilz_industrial_motion_planner/LIN"],
            "required_pair": "pilz_industrial_motion_planner/LIN",
        }
    )
    assert validate_catalog_pairs(
        restricted_pairs, case_id="mandatory-lin-missing", restriction=restriction
    ).ok
    blocked = select_planners(
        action="descend",
        goal_type="pose",
        available_pairs=restricted_pairs,
        mandatory_linear=True,
    )
    assert blocked.admissible_pairs == []
    assert blocked.preferred_pairs == []
    assert not blocked.preference_determined
    assert "no_admissible_pairs" in blocked.notes
    # RRTConnect/PTP may not replace the mandatory LIN.
    assert "ompl/RRTConnect" in blocked.rejected_pairs
    assert "mandatory_linear_requires_pilz_lin" in blocked.rejected_pairs["ompl/RRTConnect"]
    assert "pilz_industrial_motion_planner/PTP" in blocked.rejected_pairs
    assert "mandatory_linear_requires_pilz_lin" in blocked.rejected_pairs[
        "pilz_industrial_motion_planner/PTP"
    ]


def test_no_preference_basis_and_equivalent_variants_are_not_given_fake_winner() -> None:
    full = list(V1_PAIR_IDS)
    repeated_kwargs = {
        "action": "transfer",
        "goal_type": "pose",
        "available_pairs": full,
        "preference": "cost_improvement",
        "sufficient_time": True,
        "single_query": False,
        "repeated_queries": True,
    }
    for extra in (
        {"same_scene": True, "map_persistence": False},
        {"same_scene": False, "map_persistence": True},
        {"same_scene": False, "map_persistence": False},
    ):
        selection = select_planners(**repeated_kwargs, **extra)
        assert selection.preference_determined is False
        assert selection.preferred_pairs == []
        assert "preference_undetermined" in selection.notes
        for pair in (
            "ompl/PRM",
            "ompl/PRMstar",
            "ompl/LazyPRM",
            "ompl/LazyPRMstar",
        ):
            assert pair in selection.admissible_pairs

    map_ready = select_planners(
        **repeated_kwargs, same_scene=True, map_persistence=True
    )
    assert map_ready.preference_determined is True
    assert map_ready.preferred_pairs == [
        "ompl/LazyPRM",
        "ompl/LazyPRMstar",
        "ompl/PRM",
        "ompl/PRMstar",
    ]
    expensive = select_planners(
        **repeated_kwargs,
        same_scene=True,
        map_persistence=True,
        expensive_validation_checks=True,
    )
    assert expensive.lazy_planners_highlighted == ["ompl/LazyPRM", "ompl/LazyPRMstar"]
    assert set(expensive.preferred_pairs) == set(map_ready.preferred_pairs)

    equal = select_planners(
        action="transfer",
        goal_type="pose",
        available_pairs=full,
        detour_required=True,
        preference=None,
        repeated_queries=True,
        same_scene=True,
        map_persistence=False,
    )
    assert equal.preference_determined is False
    assert equal.preferred_pairs == []
    for pair in ("ompl/SPARS", "ompl/SPARStwo"):
        assert pair in equal.admissible_pairs
    assert "ompl/SPARS" not in equal.preferred_pairs
    assert "ompl/SPARStwo" not in equal.preferred_pairs


# ---------------------------------------------------------------------------
# 3.2 Independent control scenes, condition changes, pair-list permutation
# and no linked variant leakage across splits.
# ---------------------------------------------------------------------------


def _scene_pairs(scene, full):  # type: ignore[no-untyped-def]
    if scene.catalog_restriction is None:
        return list(full)
    restriction = CatalogRestriction.model_validate(scene.catalog_restriction)
    pairs = [pair for pair in full if pair not in restriction.removed_pairs]
    report = validate_catalog_pairs(
        pairs, case_id=scene.id, restriction=restriction
    )
    assert report.ok, report.issues
    return pairs


def _assert_scene_expected(scene, selection, full, *, mode: str = "canonical"):  # type: ignore[no-untyped-def]
    expected = scene.expected
    admissible = list(selection.admissible_pairs)
    if "admissible_exact" in expected:
        assert admissible == expected["admissible_exact"], scene.id
    if expected.get("admissible_empty"):
        assert admissible == [], scene.id
    for pair in expected.get("admissible_includes", []):
        assert pair in admissible, (scene.id, pair)
    for pair in expected.get("admissible_excludes", []):
        assert pair not in admissible, (scene.id, pair)
    assert selection.preferred_pairs == expected.get("preferred_pairs", []), scene.id
    assert selection.preference_determined is expected["preference_determined"], scene.id
    assert selection.matched_rules == expected.get("matched_rules", []), scene.id
    if "lazy_planners_highlighted" in expected:
        assert selection.lazy_planners_highlighted == expected[
            "lazy_planners_highlighted"
        ], scene.id
    if "notes" in expected:
        assert selection.notes == expected["notes"], scene.id
    for pair, reasons in expected.get("rejected_reasons", {}).items():
        assert set(selection.rejected_pairs.get(pair, [])) == set(reasons), (
            scene.id,
            pair,
            selection.rejected_pairs.get(pair),
        )
    for pair in expected.get("equal_admissible_pairs", []):
        assert pair in admissible, (scene.id, pair)
        assert pair not in selection.preferred_pairs, (scene.id, pair)
    if expected.get("forced_by_constraint"):
        assert len(admissible) == 1 and not selection.preference_determined
    if expected.get("blocked"):
        assert admissible == []
        assert "no_admissible_pairs" in selection.notes
    for pair_id, expected_missing in expected.get("guide_missing_requirements", {}).items():
        assert pair_id in admissible or pair_id in full
        assert missing_guide_requirements(pair_id, scene.guide_facts[pair_id]) == expected_missing


def test_control_scenes_are_independent_versioned_and_validated() -> None:
    control = load_control_scenes()
    assert control.version == V1_CONTROL_SCENES_VERSION
    assert len(control.scenes) >= 10
    assert len({scene.id for scene in control.scenes}) == len(control.scenes)
    assert all(scene.base_scene_id.strip() for scene in control.scenes)
    control_report = validate_control_scene_set(control)
    assert control_report.valid, control_report.issues
    assert control_report.codes == []
    assert control_report.scene_count == len(control.scenes)
    full = list(V1_PAIR_IDS)

    teaching_ids = {case.id for case in V1_TEACHING_CASES}
    teaching_scene_ids = {case.scene_id for case in V1_TEACHING_CASES}
    teaching_groups = {case.group_id for case in V1_TEACHING_CASES}
    teaching_tasks = {case.task for case in V1_TEACHING_CASES}
    for scene in control.scenes:
        assert scene.id not in teaching_ids
        assert scene.id not in teaching_scene_ids
        assert scene.group_id not in teaching_groups
        assert scene.description not in teaching_tasks
        assert scene.rationale.strip()
        pairs = _scene_pairs(scene, full)
        selection = select_planners(
            action=scene.action,
            goal_type=scene.goal_type,
            available_pairs=pairs,
            **scene.conditions,
        )
        _assert_scene_expected(scene, selection, full)
        # Catalog validator accepts ordinary or explicitly restricted inputs.
        restriction = scene.catalog_restriction
        report = validate_catalog_pairs(
            pairs, case_id=scene.id, restriction=restriction
        )
        assert report.ok, (scene.id, report.issues)


def test_control_scenes_condition_changes_flip_only_the_intended_decision() -> None:
    control = load_control_scenes()
    by_id = {scene.id: scene for scene in control.scenes}
    full = list(V1_PAIR_IDS)

    def select(scene_id: str):
        scene = by_id[scene_id]
        return select_planners(
            action=scene.action,
            goal_type=scene.goal_type,
            available_pairs=_scene_pairs(scene, full),
            **scene.conditions,
        )

    fast = select("control-detour-fast")
    cost = select("control-detour-cost")
    fast_conditions = by_id["control-detour-fast"].conditions
    cost_conditions = by_id["control-detour-cost"].conditions
    assert {k for k in fast_conditions if fast_conditions[k] != cost_conditions[k]} == {
        "preference",
        "sufficient_time",
    }
    assert set(fast.admissible_pairs) == set(cost.admissible_pairs)
    assert fast.preferred_pairs == ["ompl/RRTConnect"]
    assert cost.preferred_pairs == ["ompl/RRTstar"]

    forced = select("control-mandatory-descend")
    missing_lin = select("control-mandatory-descend-lin-unavailable")
    assert forced.admissible_pairs == ["pilz_industrial_motion_planner/LIN"]
    assert missing_lin.admissible_pairs == []
    assert "no_admissible_pairs" in missing_lin.notes

    persistent = select("control-repeat-map-persistent")
    nonpersistent = select("control-repeat-map-nonpersistent")
    scene_changed = select("control-repeat-map-scene-changed")
    expensive = select("control-repeat-map-expensive-validation")
    for selection in (persistent, nonpersistent, scene_changed, expensive):
        for pair in ("ompl/PRM", "ompl/PRMstar", "ompl/LazyPRM", "ompl/LazyPRMstar"):
            assert pair in selection.admissible_pairs
    assert persistent.preference_determined and persistent.preferred_pairs
    assert not nonpersistent.preference_determined and nonpersistent.preferred_pairs == []
    assert not scene_changed.preference_determined and scene_changed.preferred_pairs == []
    assert persistent.preferred_pairs == expensive.preferred_pairs
    assert persistent.lazy_planners_highlighted == []
    assert expensive.lazy_planners_highlighted == ["ompl/LazyPRM", "ompl/LazyPRMstar"]

    initial_missing = select("control-chomp-stomp-initial-missing")
    initial_present = select("control-chomp-stomp-initial-present")
    assert "chomp/CHOMP" not in initial_missing.admissible_pairs
    assert "stomp/STOMP" not in initial_missing.admissible_pairs
    assert "chomp/CHOMP" in initial_present.admissible_pairs
    assert "stomp/STOMP" in initial_present.admissible_pairs
    assert initial_missing.rejected_pairs["chomp/CHOMP"] == ["initial_trajectory_required"]
    assert initial_missing.rejected_pairs["stomp/STOMP"] == ["initial_trajectory_required"]

    projection_missing = by_id["control-projection-unavailable"]
    metric_missing = by_id["control-metric-missing"]
    assert missing_guide_requirements(
        "ompl/ProjEST", projection_missing.guide_facts["ompl/ProjEST"]
    ) == ["projection_or_default_projection"]
    assert missing_guide_requirements(
        "ompl/ProjEST", metric_missing.guide_facts["ompl/ProjEST"]
    ) == []
    assert missing_guide_requirements(
        "ompl/STRIDE", projection_missing.guide_facts["ompl/STRIDE"]
    ) == []
    assert missing_guide_requirements(
        "ompl/STRIDE", metric_missing.guide_facts["ompl/STRIDE"]
    ) == ["state_space_metric"]


def test_control_scenes_and_pair_list_permutations_are_invariant() -> None:
    control = load_control_scenes()
    full = list(V1_PAIR_IDS)
    permutations = [list(reversed(full)), full[11:] + full[:11]]
    for offset in (1, 7, 13):
        permutations.append(full[offset:] + full[:offset])
    for scene in control.scenes:
        pairs = _scene_pairs(scene, full)
        baseline = select_planners(
            action=scene.action,
            goal_type=scene.goal_type,
            available_pairs=pairs,
            **scene.conditions,
        )
        baseline_report = validate_catalog_pairs(
            pairs, case_id=scene.id, restriction=scene.catalog_restriction
        )
        baseline_compact = compact_guide_payload(pairs)
        for permuted_base in permutations:
            if scene.catalog_restriction is None:
                permuted = list(permuted_base)
            else:
                restriction = CatalogRestriction.model_validate(scene.catalog_restriction)
                permuted = [
                    pair
                    for pair in permuted_base
                    if pair not in restriction.removed_pairs
                ]
            assert validate_catalog_pairs(
                permuted, case_id=scene.id, restriction=scene.catalog_restriction
            ) == baseline_report.model_copy(update={"issues": baseline_report.issues})
            selection = select_planners(
                action=scene.action,
                goal_type=scene.goal_type,
                available_pairs=permuted,
                **scene.conditions,
            )
            assert selection.admissible_pairs == baseline.admissible_pairs
            assert selection.preferred_pairs == baseline.preferred_pairs
            assert selection.preference_determined == baseline.preference_determined
            assert selection.matched_rules == baseline.matched_rules
            assert selection.notes == baseline.notes
            assert selection.rejected_pairs == baseline.rejected_pairs
            assert selection.lazy_planners_highlighted == baseline.lazy_planners_highlighted
            assert compact_guide_payload(permuted) == baseline_compact
            assert canonical_guide_json(compact_guide_payload(permuted)) == canonical_guide_json(
                baseline_compact
            )


def test_linked_variants_stay_in_one_split_and_split_plan_is_isolated() -> None:
    control = load_control_scenes()
    group_of_scene = {scene.id: scene.group_id for scene in control.scenes}
    split_items = control.split_plan
    assert set(split_items) == {"train", "validation", "test"}
    all_ids = [item for items in split_items.values() for item in items]
    assert len(all_ids) == len(set(all_ids)) == len(control.scenes)
    assert set(all_ids) == set(group_of_scene)

    # All linked condition-change variants must be confined to one split.
    assert find_group_split_leaks(group_of_scene, split_items) == {}
    # Each changed-condition group stays together.
    for group_id in set(group_of_scene.values()):
        splits = [name for name, items in split_items.items() if any(group_of_scene[i] == group_id for i in items)]
        assert len(splits) == 1, (group_id, splits)

    # A leak is detected when a linked variant crosses splits.
    leaky_split = {
        "train": [scene.id for scene in control.scenes[: len(control.scenes) // 2]],
        "test": [scene.id for scene in control.scenes[len(control.scenes) // 2 :]],
    }
    leaks = find_group_split_leaks(group_of_scene, leaky_split)
    assert leaks
    assert any(len(splits) > 1 for splits in leaks.values())

    # Teaching positive/counterexample pairs of one pair are also linked.
    group_of_case = {case.id: case.group_id for case in V1_TEACHING_CASES}
    positive = next(case for case in V1_TEACHING_CASES if case.kind == "positive")
    partner = next(
        case
        for case in V1_TEACHING_CASES
        if case.kind == "counterexample" and case.pair_id == positive.pair_id
    )
    assert group_of_case[positive.id] == group_of_case[partner.id]
    assert find_group_split_leaks(
        group_of_case, {"train": [positive.id], "test": [partner.id]}
    ) == {positive.group_id: ["test", "train"]}
    grouped_train = [positive.id, partner.id]
    assert find_group_split_leaks(
        group_of_case, {"train": grouped_train, "test": []}
    ) == {}

    # Canonical control scenes are split by declared base_scene_id and by the
    # canonical source-scene content (not only by group_id); every base variant
    # stays wholly in one split. base_scene_id is not a duplicate of group_id.
    base_of_scene = {scene.id: scene.base_scene_id for scene in control.scenes}
    canonical_of_scene = {
        scene.id: canonical_base_scene_key(scene) for scene in control.scenes
    }
    assert find_group_split_leaks(base_of_scene, split_items) == {}
    assert find_group_split_leaks(canonical_of_scene, split_items) == {}
    assert len(set(base_of_scene.values())) == 5
    assert len(set(canonical_of_scene.values())) == 5
    assert len(set(group_of_scene.values())) == 7
    assert set(base_of_scene.values()) != set(group_of_scene.values())
    for base_id in set(base_of_scene.values()):
        base_splits = [
            name
            for name, items in split_items.items()
            if any(base_of_scene[item] == base_id for item in items)
        ]
        assert len(base_splits) == 1, (base_id, base_splits)
    # The six transfer/pose/detour scenes share one canonical base context
    # despite preference/capability variations and different group labels.
    detour_base_ids = {
        "control-detour-fast",
        "control-detour-cost",
        "control-chomp-stomp-initial-missing",
        "control-chomp-stomp-initial-present",
        "control-projection-unavailable",
        "control-metric-missing",
    }
    assert len({canonical_of_scene[scene_id] for scene_id in detour_base_ids}) == 1
    assert {
        base_of_scene[scene_id] for scene_id in detour_base_ids
    } == {"control-base-transfer-detour-obstacle"}
    assert canonical_base_scene(
        next(scene for scene in control.scenes if scene.id == "control-detour-fast")
    ) == {
        "action": "transfer",
        "goal_type": "pose",
        "mandatory_linear": False,
        "detour_required": True,
        "repeated_queries": False,
    }


def _replace_case(
    cases: tuple, updated
):  # type: ignore[no-untyped-def]
    return tuple(updated if case.id == updated.id else case for case in cases)


def test_fact_requirement_mapping_and_teaching_validation_mutations() -> None:
    # Machine fact -> requirement mapping covers positive capability cases.
    for case in V1_TEACHING_CASES:
        if case.kind != "positive":
            continue
        derived = derive_requirement_facts(case.facts)
        assert missing_guide_requirements(case.pair_id, derived) == [], case.id
        assert hard_violations_for(case.pair_id, case.facts) == [], case.id
    chomp = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "chomp/CHOMP" and case.kind == "positive"
    )
    chomp_derived = derive_requirement_facts(chomp.facts)
    assert chomp_derived["configured_chomp_pipeline"] is True
    assert chomp_derived["initial_trajectory"] is True
    assert chomp_derived["cost_function"] is True
    sbl = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/SBL" and case.kind == "positive"
    )
    sbl_derived = derive_requirement_facts(sbl.facts)
    assert sbl_derived["configured_ompl_pipeline"] is True
    assert sbl_derived["projection_or_default_projection"] is True
    stride = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/STRIDE" and case.kind == "positive"
    )
    stride_derived = derive_requirement_facts(stride.facts)
    assert stride_derived["configured_ompl_pipeline"] is True
    assert stride_derived["state_space_metric"] is True
    assert "projection_or_default_projection" not in stride_derived
    chomp_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "chomp/CHOMP" and case.kind == "counterexample"
    )
    chomp_negative_derived = derive_requirement_facts(chomp_negative.facts)
    assert chomp_negative_derived["initial_trajectory"] is False
    assert chomp_negative_derived["cost_function"] is False

    # Distinguish prohibition from absence of preference.
    no_preference = [
        case for case in V1_TEACHING_CASES if case.expected == "no_preference"
    ]
    assert {case.pair_id for case in no_preference} == {"ompl/PRM", "ompl/SPARStwo"}
    for case in no_preference:
        derived = derive_requirement_facts(case.facts)
        assert missing_guide_requirements(case.pair_id, derived) == []
        assert hard_violations_for(case.pair_id, case.facts) == []
        assert preference_absence_facts(case.facts)
        assert fact_requirement_conflicts(case.facts) == []
    prohibited = [
        case
        for case in V1_TEACHING_CASES
        if case.kind == "counterexample" and case.expected == "prohibited"
    ]
    for case in prohibited:
        derived = derive_requirement_facts(case.facts)
        missing = missing_guide_requirements(case.pair_id, derived)
        violations = hard_violations_for(case.pair_id, case.facts)
        assert missing or violations, case.id

    # No invented preferences and no fake benchmark evidence.
    rule_pairs = {
        pair
        for rule in PREFERENCE_RULES
        for pair in rule["recommended"]
    }
    assert set(HEURISTIC_RULE_PREREQUISITES) == rule_pairs
    assert KNOWN_BENCHMARK_EVIDENCE == frozenset()
    for case in V1_TEACHING_CASES:
        if case.basis == "heuristic":
            assert case.expected == "select"
            assert set(HEURISTIC_RULE_PREREQUISITES[case.pair_id]) <= set(case.facts)
        assert case.basis != "benchmark"
        assert case.benchmark_ref is None
    base_report = validate_teaching_cases()
    assert base_report.valid

    rrt_positive = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/RRT" and case.kind == "positive"
    )
    rrtstar_positive = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/RRTstar" and case.kind == "positive"
    )
    est_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/EST" and case.kind == "counterexample"
    )
    rrt_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/RRT" and case.kind == "counterexample"
    )
    ptp_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "pilz_industrial_motion_planner/PTP"
        and case.kind == "counterexample"
    )
    rrtconnect_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/RRTConnect"
        and case.kind == "counterexample"
    )
    assert est_negative.alternative_pairs == []
    assert rrt_negative.alternative_pairs == []
    assert ptp_negative.alternative_pairs == ["pilz_industrial_motion_planner/LIN"]
    assert rrtconnect_negative.alternative_pairs == [
        "pilz_industrial_motion_planner/LIN"
    ]
    prm_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/PRM" and case.kind == "counterexample"
    )
    lin_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "pilz_industrial_motion_planner/LIN"
        and case.kind == "counterexample"
    )
    mutation_cases = [
        (
            "select-missing-requirement",
            _replace_case(
                V1_TEACHING_CASES,
                chomp.model_copy(
                    update={
                        "facts": [
                            fact
                            for fact in chomp.facts
                            if fact != "initial_trajectory_available"
                        ]
                    }
                ),
            ),
            {"CASE_SELECT_NOT_SUPPORTED"},
        ),
        (
            "no-preference-with-hard-violation",
            _replace_case(
                V1_TEACHING_CASES,
                prm_negative.model_copy(
                    update={
                        "facts": [*prm_negative.facts, "exact_minimum_required"]
                    }
                ),
            ),
            {"CASE_NO_PREFERENCE_UNSUPPORTED"},
        ),
        (
            "prohibited-without-violation",
            _replace_case(
                V1_TEACHING_CASES,
                est_negative.model_copy(
                    update={
                        "facts": [
                            "ompl_pipeline_configured",
                            "strict_time_limit",
                        ],
                        "basis": None,
                    }
                ),
            ),
            {"CASE_PROHIBITION_UNSUPPORTED"},
        ),
        (
            "heuristic-for-non-rule-pair",
            _replace_case(
                V1_TEACHING_CASES,
                next(
                    case
                    for case in V1_TEACHING_CASES
                    if case.pair_id == "ompl/EST" and case.kind == "positive"
                ).model_copy(update={"basis": "heuristic"}),
            ),
            {"CASE_HEURISTIC_NO_RULE"},
        ),
        (
            "heuristic-without-rule-facts",
            _replace_case(
                V1_TEACHING_CASES,
                rrtstar_positive.model_copy(
                    update={
                        "facts": [
                            fact
                            for fact in rrtstar_positive.facts
                            if fact != "sufficient_time"
                        ]
                    }
                ),
            ),
            {"CASE_HEURISTIC_NO_RULE"},
        ),
        (
            "fake-benchmark",
            _replace_case(
                V1_TEACHING_CASES,
                rrt_positive.model_copy(
                    update={
                        "basis": "benchmark",
                        "benchmark_ref": "fake-benchmark-1",
                    }
                ),
            ),
            {"CASE_BENCHMARK_UNSUPPORTED"},
        ),
        (
            "invalid-basis",
            _replace_case(
                V1_TEACHING_CASES,
                rrt_positive.model_copy(update={"basis": "capability"}),
            ),
            {"CASE_BASIS_INVALID"},
        ),
        (
            "unknown-fact",
            _replace_case(
                V1_TEACHING_CASES,
                rrt_positive.model_copy(
                    update={"facts": [*rrt_positive.facts, "mystery_fact"]}
                ),
            ),
            {"CASE_UNKNOWN_FACT"},
        ),
        (
            "contradictory-facts",
            _replace_case(
                V1_TEACHING_CASES,
                rrtstar_positive.model_copy(
                    update={
                        "facts": [
                            *rrtstar_positive.facts,
                            "cost_function_absent",
                        ]
                    }
                ),
            ),
            {"CASE_CONTRADICTORY_FACTS", "CASE_SELECT_NOT_SUPPORTED"},
        ),
        (
            "duplicate-fact",
            _replace_case(
                V1_TEACHING_CASES,
                rrt_positive.model_copy(
                    update={
                        "facts": [
                            *rrt_positive.facts,
                            "single_query",
                        ]
                    }
                ),
            ),
            {"CASE_DUPLICATE_FACT"},
        ),
        (
            "constraint-basis-not-forced",
            _replace_case(
                V1_TEACHING_CASES,
                rrt_positive.model_copy(update={"basis": "constraint"}),
            ),
            {"CASE_CONSTRAINT_BASIS_MISMATCH"},
        ),
        (
            "lin-blocked-alternative",
            _replace_case(
                V1_TEACHING_CASES,
                lin_negative.model_copy(
                    update={"alternative_pairs": ["ompl/RRTConnect"]}
                ),
            ),
            {
                "CASE_BLOCKED_HAS_ALTERNATIVE",
                "CASE_ALTERNATIVE_INCOMPATIBLE",
                "CASE_ALTERNATIVE_MISSING_REQUIREMENT",
                "CASE_ALTERNATIVE_HARD_VIOLATION",
            },
        ),
        (
            "ptp-lin-alternative-missing-conditions",
            _replace_case(
                V1_TEACHING_CASES,
                ptp_negative.model_copy(
                    update={
                        "facts": [
                            fact
                            for fact in ptp_negative.facts
                            if fact
                            not in {
                                "cartesian_limits_configured",
                                "zero_start_velocity",
                            }
                        ]
                    }
                ),
            ),
            {"CASE_ALTERNATIVE_MISSING_REQUIREMENT"},
        ),
        (
            "rrtconnect-lin-alternative-missing-conditions",
            _replace_case(
                V1_TEACHING_CASES,
                rrtconnect_negative.model_copy(
                    update={
                        "facts": [
                            fact
                            for fact in rrtconnect_negative.facts
                            if fact
                            not in {
                                "pilz_pipeline_configured",
                                "pose_goal",
                                "cartesian_limits_configured",
                                "zero_start_velocity",
                            }
                        ]
                    }
                ),
            ),
            {"CASE_ALTERNATIVE_MISSING_REQUIREMENT"},
        ),
        (
            "est-rrtstar-alternative-with-guaranteed-optimum",
            _replace_case(
                V1_TEACHING_CASES,
                est_negative.model_copy(
                    update={"alternative_pairs": ["ompl/RRTstar"]}
                ),
            ),
            {
                "CASE_ALTERNATIVE_MISSING_REQUIREMENT",
                "CASE_ALTERNATIVE_HARD_VIOLATION",
            },
        ),
        (
            "rrt-rrtstar-alternative-with-shortest-path",
            _replace_case(
                V1_TEACHING_CASES,
                rrt_negative.model_copy(
                    update={"alternative_pairs": ["ompl/RRTstar"]}
                ),
            ),
            {
                "CASE_ALTERNATIVE_MISSING_REQUIREMENT",
                "CASE_ALTERNATIVE_HARD_VIOLATION",
            },
        ),
    ]
    for name, cases, expected_codes in mutation_cases:
        report = validate_teaching_cases(cases)
        assert not report.valid, name
        assert set(report.codes) == expected_codes, (name, report.codes)


def test_control_scenes_packaged_and_validator_rejects_structural_errors() -> None:
    assert DEFAULT_CONTROL_SCENES_PATH == (
        Path(qwen_sg.__file__).resolve().parent / "v1_planner_guide_scenes.json"
    )
    assert DEFAULT_CONTROL_SCENES_PATH.is_file()
    assert "tests" not in DEFAULT_CONTROL_SCENES_PATH.parts
    control = load_control_scenes()
    base_report = validate_control_scene_set(control)
    assert base_report.valid
    assert base_report.base_scene_count == 5
    assert base_report.canonical_base_count == 5

    # Load from a copy of the package outside the repository without tests.
    package_dir = Path(qwen_sg.__file__).resolve().parent
    import tempfile

    with tempfile.TemporaryDirectory(prefix="qwen-guide-pkg-") as temp_dir:
        isolated_root = Path(temp_dir)
        isolated_site = isolated_root / "site"
        copied_package = isolated_site / "qwen_sg"
        shutil.copytree(
            package_dir,
            copied_package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        assert not (isolated_root / "tests").exists()
        script = (
            "from qwen_sg.v1_planner_guide import ("
            "DEFAULT_CONTROL_SCENES_PATH, load_control_scenes, validate_control_scene_set);"
            "p = DEFAULT_CONTROL_SCENES_PATH;"
            "c = load_control_scenes();"
            "r = validate_control_scene_set(c);"
            "assert p.is_file(), p;"
            "assert 'tests' not in p.parts, p;"
            "assert r.valid, r.issues;"
            "assert len(c.scenes) == 14;"
            "print(p, len(c.scenes), len(r.issues))"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(isolated_site)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=isolated_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert str(copied_package) in result.stdout

    scenes = control.scenes
    first = scenes[0]

    def mutated(
        *, version=control.version, scene_list=None, split_plan=None
    ):  # type: ignore[no-untyped-def]
        return control.model_copy(
            update={
                "version": version,
                "scenes": control.scenes if scene_list is None else scene_list,
                "split_plan": control.split_plan if split_plan is None else split_plan,
            }
        )

    split = {key: list(value) for key, value in control.split_plan.items()}
    split_no_test = {key: list(value) for key, value in split.items() if key != "test"}
    split_unknown_key = {**{key: list(value) for key, value in split.items()}, "holdout": []}
    split_duplicate = {key: list(value) for key, value in split.items()}
    split_duplicate["train"] = [*split_duplicate["train"], split_duplicate["train"][0]]
    split_unknown_scene = {key: list(value) for key, value in split.items()}
    split_unknown_scene["train"] = [*split_unknown_scene["train"], "ghost-scene"]
    split_missing_scene = {
        key: [item for item in value if item != "control-free-pose"]
        for key, value in split.items()
    }
    split_base_leak = {key: list(value) for key, value in split.items()}
    split_base_leak["validation"] = [
        item for item in split_base_leak["validation"] if item != "control-detour-cost"
    ]
    split_base_leak["train"] = [*split_base_leak["train"], "control-detour-cost"]

    mutation_cases = [
        ("version", mutated(version="bad-version"), {"SCENE_VERSION_INVALID"}),
        (
            "duplicate-id",
            mutated(scene_list=[*scenes, first.model_copy()]),
            {"SCENE_ID_DUPLICATE"},
        ),
        (
            "empty-field",
            mutated(
                scene_list=[
                    first.model_copy(update={"description": ""}),
                    *scenes[1:],
                ]
            ),
            {"SCENE_EMPTY_FIELD"},
        ),
        (
            "base-id-mismatch",
            mutated(
                scene_list=[
                    first.model_copy(
                        update={
                            "base_scene_id": "other-base",
                            "group_id": "other-group",
                        }
                    ),
                    *scenes[1:],
                ]
            ),
            {"SCENE_BASE_ID_MISMATCH"},
        ),
        (
            "group-spans-bases",
            mutated(
                scene_list=[
                    first.model_copy(
                        update={"group_id": "control-group-free-transition"}
                    ),
                    *scenes[1:],
                ]
            ),
            {"SCENE_BASE_GROUP_MISMATCH"},
        ),
        (
            "split-missing-key",
            mutated(split_plan=split_no_test),
            {"SCENE_SPLIT_KEY_MISSING", "SCENE_SPLIT_MISSING"},
        ),
        (
            "split-unknown-key",
            mutated(split_plan=split_unknown_key),
            {"SCENE_SPLIT_KEY_UNKNOWN"},
        ),
        (
            "split-duplicate",
            mutated(split_plan=split_duplicate),
            {"SCENE_SPLIT_DUPLICATE"},
        ),
        (
            "split-unknown-scene",
            mutated(split_plan=split_unknown_scene),
            {"SCENE_SPLIT_UNKNOWN"},
        ),
        (
            "split-missing-scene",
            mutated(split_plan=split_missing_scene),
            {"SCENE_SPLIT_MISSING"},
        ),
        (
            "base-scene-leak",
            mutated(split_plan=split_base_leak),
            {"SCENE_BASE_SCENE_SPLIT_LEAK", "SCENE_CANONICAL_BASE_SPLIT_LEAK"},
        ),
    ]
    for name, model, expected_codes in mutation_cases:
        report = validate_control_scene_set(model)
        assert not report.valid, name
        assert set(report.codes) == expected_codes, (name, report.codes)

    # Consistently renaming all ids, base ids and group labels keeps the valid
    # dataset valid.
    old_ids = {scene.id for scene in control.scenes}
    id_map = {scene_id: f"renamed-{scene_id}" for scene_id in old_ids}
    base_ids = sorted({scene.base_scene_id for scene in control.scenes})
    base_map = {base_id: f"renamed-base-{i}" for i, base_id in enumerate(base_ids)}
    group_ids = sorted({scene.group_id for scene in control.scenes})
    group_map = {group_id: f"renamed-group-{i}" for i, group_id in enumerate(group_ids)}
    renamed_scenes = [
        scene.model_copy(
            update={
                "id": id_map[scene.id],
                "base_scene_id": base_map[scene.base_scene_id],
                "group_id": group_map[scene.group_id],
            }
        )
        for scene in control.scenes
    ]
    renamed_split = {
        split_name: [id_map[item] for item in items]
        for split_name, items in control.split_plan.items()
    }
    valid_renamed = mutated(scene_list=renamed_scenes, split_plan=renamed_split)
    assert validate_control_scene_set(valid_renamed).valid

    # Renaming ids/base/group and varying only preference cannot hide a split
    # leak: the canonical source scene still matches across splits.
    canonical_scenes = []
    for scene in control.scenes:
        conditions = dict(scene.conditions)
        if scene.id == "control-detour-cost":
            conditions["preference"] = "fast_feasible_detour"
        canonical_scenes.append(
            scene.model_copy(
                update={
                    "id": f"alias-{scene.id}",
                    "base_scene_id": f"alias-base-{scene.id}",
                    "group_id": f"alias-group-{scene.id}",
                    "conditions": conditions,
                }
            )
        )
    canonical_leak_split = {
        split_name: [f"alias-{item}" for item in items]
        for split_name, items in split_base_leak.items()
    }
    leaky_renamed = mutated(
        scene_list=canonical_scenes, split_plan=canonical_leak_split
    )
    leaky_report = validate_control_scene_set(leaky_renamed)
    assert not leaky_report.valid
    assert set(leaky_report.codes) == {
        "SCENE_BASE_ID_MISMATCH",
        "SCENE_CANONICAL_BASE_SPLIT_LEAK",
    }


def test_alternatives_require_satisfied_requirements_and_no_hard_violations() -> None:
    alternatives_by_target = {
        case.pair_id: case.alternative_pairs
        for case in V1_TEACHING_CASES
        if case.kind == "counterexample" and case.alternative_pairs
    }
    assert alternatives_by_target == {
        "pilz_industrial_motion_planner/PTP": [
            "pilz_industrial_motion_planner/LIN"
        ],
        "ompl/RRTConnect": ["pilz_industrial_motion_planner/LIN"],
        "ompl/SPARStwo": ["ompl/SPARS"],
    }
    for case in V1_TEACHING_CASES:
        derived = derive_requirement_facts(case.facts)
        for alternative in case.alternative_pairs:
            assert missing_guide_requirements(alternative, derived) == [], (
                case.id,
                alternative,
            )
            assert hard_violations_for(alternative, case.facts) == [], (
                case.id,
                alternative,
            )

    ptp_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "pilz_industrial_motion_planner/PTP"
        and case.kind == "counterexample"
    )
    est_negative = next(
        case
        for case in V1_TEACHING_CASES
        if case.pair_id == "ompl/EST" and case.kind == "counterexample"
    )
    missing_lin_conditions = _replace_case(
        V1_TEACHING_CASES,
        ptp_negative.model_copy(
            update={
                "facts": [
                    fact
                    for fact in ptp_negative.facts
                    if fact != "cartesian_limits_configured"
                ]
            }
        ),
    )
    assert set(validate_teaching_cases(missing_lin_conditions).codes) == {
        "CASE_ALTERNATIVE_MISSING_REQUIREMENT"
    }
    forbidden_optimum_alternative = _replace_case(
        V1_TEACHING_CASES,
        est_negative.model_copy(update={"alternative_pairs": ["ompl/RRTstar"]}),
    )
    assert set(validate_teaching_cases(forbidden_optimum_alternative).codes) == {
        "CASE_ALTERNATIVE_MISSING_REQUIREMENT",
        "CASE_ALTERNATIVE_HARD_VIOLATION",
    }


def test_canonical_base_leak_ignores_renamed_ids_and_one_factor_variation() -> None:
    control = load_control_scenes()
    by_id = {scene.id: scene for scene in control.scenes}
    detour_ids = [
        "control-detour-fast",
        "control-detour-cost",
        "control-chomp-stomp-initial-present",
        "control-projection-unavailable",
    ]
    assert len({canonical_base_scene_key(by_id[item]) for item in detour_ids}) == 1
    # Change only preference on one derivative: canonical base is unchanged.
    varied = by_id["control-detour-cost"].model_copy(
        update={
            "conditions": {
                **by_id["control-detour-cost"].conditions,
                "preference": "fast_feasible_detour",
            }
        }
    )
    assert canonical_base_scene_key(varied) == canonical_base_scene_key(
        by_id["control-detour-fast"]
    )

    # Put two derivatives into different splits and rename every id/base/group
    # label uniquely; leak detection still uses canonical content.
    split = {key: list(value) for key, value in control.split_plan.items()}
    split["validation"] = [
        item for item in split["validation"] if item != "control-detour-cost"
    ]
    split["test"] = [*split["test"], "control-detour-cost"]
    scenes = []
    for scene in control.scenes:
        conditions = dict(scene.conditions)
        if scene.id == "control-detour-cost":
            conditions["preference"] = "fast_feasible_detour"
        scenes.append(
            scene.model_copy(
                update={
                    "id": f"renamed-{scene.id}",
                    "base_scene_id": f"alias-base-{scene.id}",
                    "group_id": f"alias-group-{scene.id}",
                    "conditions": conditions,
                }
            )
        )
    renamed_split = {
        name: [f"renamed-{item}" for item in items]
        for name, items in split.items()
    }
    report = validate_control_scene_set(
        control.model_copy(
            update={"scenes": scenes, "split_plan": renamed_split}
        )
    )
    assert not report.valid
    assert set(report.codes) == {
        "SCENE_BASE_ID_MISMATCH",
        "SCENE_CANONICAL_BASE_SPLIT_LEAK",
    }

