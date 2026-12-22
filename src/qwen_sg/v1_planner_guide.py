"""Versioned v1 planner guide, catalog validator and offline teaching cases.

This module is the independent, self-contained part of
``openspec/changes/teach-v1-planner-selection``.  It does not call any model,
provider, ROS process or network and does not mutate shared v1 modules.  Later
integration can import the guide payloads, catalog validation and examples
from here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator

from qwen_sg.models import StrictModel
from qwen_sg.v1_planner_guide_data import (
    ALLOWED_BASIS,
    ENTRY_DEFS,
    FACT_DESCRIPTIONS,
    FACT_REQUIREMENT_FALSE,
    FACT_REQUIREMENT_TRUE,
    GUIDE_RETRIEVED,
    GUIDE_VERSION,
    MATRIX_SOURCE_ID,
    PREFERENCE_ABSENCE_FACTS,
    PROFILE_SOURCE_ID,
    REQUIREMENT_DESCRIPTIONS,
    SELECTION_DEPENDENCY_DESCRIPTIONS,
    TEACHING_CASE_DEFS,
)
from qwen_sg.v1_planner_guide_data import GUIDE_PROFILE_VERSION as _DATA_PROFILE_VERSION
from qwen_sg.v1_planner_guide_data import GUIDE_SOURCES as _DATA_SOURCES
from qwen_sg.v1_registry import (
    CHOMP,
    EXPECTED_V1_PAIR_IDS,
    EXPECTED_V1_PAIR_SET,
    GOAL_TYPES,
    OMPL,
    PAIR_REGISTRY,
    PILZ,
    STOMP,
)

V1_PLANNER_GUIDE_VERSION = GUIDE_VERSION
V1_PLANNER_GUIDE_PROFILE_VERSION = _DATA_PROFILE_VERSION
V1_PLANNER_GUIDE_RETRIEVED = GUIDE_RETRIEVED
V1_CONTROL_SCENES_VERSION = "v1-planner-guide-control-1"

_ALLOWED_PROFILES = ("normal", "slow", "compare")
_REQUIRED_BASE_SOURCE_IDS = ("profile-iiwa-arm-31", "task-matrix")
_GUIDE_AVAILABILITY_CAVEAT = (
    "Все 31 пара профиля iiwa_arm_31-1.0 указаны как доступные по условию эксперимента; "
    "это не измеренная доступность на установке или роботе. Профиль и факты участка "
    "определяют применимость; отсутствие основания для предпочтения не равно запрету."
)
_CONTEXT_BUDGET_NOTE = (
    "Компактное представление перечисляет все доступные пары и определения их требований; "
    "при переполнении контекста запрос останавливается до отправки, пары и описания не сокращаются."
)
_FACT_REQUIREMENT_NOTE = (
    "Требование считается выполненным только при явном подтверждении true; "
    "отсутствие факта не подтверждает его. Условия симуляции профиля "
    "(configured_pilz_pipeline/configured_ompl_pipeline/configured_chomp_pipeline/"
    "configured_stomp_pipeline/cartesian_limits) задаются в planning_capabilities, "
    "условие участка zero_start_velocity — в planning_facts, и учитываются только "
    "с source=simulation_condition. Запрет (prohibited/blocked) отличается "
    "от отсутствия основания для предпочтения (no_preference)."
)
KNOWN_BENCHMARK_EVIDENCE: frozenset[str] = frozenset()
_LAZY_PAIRS = frozenset(
    {
        "ompl/SBL",
        "ompl/LBKPIECE",
        "ompl/LazyPRM",
        "ompl/LazyPRMstar",
        "ompl/LazyRRT",
    }
)
_LAZY_MAP_PAIRS = frozenset({"ompl/LazyPRM", "ompl/LazyPRMstar"})
_MAP_PAIRS = frozenset(
    {"ompl/PRM", "ompl/PRMstar", "ompl/LazyPRM", "ompl/LazyPRMstar"}
)
_OPTIMUM_CLAIM_FACTS = frozenset(
    {
        "shortest_path_expected",
        "length_optimality_required",
        "exact_optimum_expected",
        "global_optimum_expected",
        "exact_minimum_required",
        "small_budget_optimum_expected",
    }
)
CONSTRAINT_SELECT_FACTS: dict[str, tuple[str, ...]] = {
    "pilz_industrial_motion_planner/LIN": ("strict_linear_required",),
    "pilz_industrial_motion_planner/CIRC": (
        "circular_arc_required",
        "aux_ref_center",
    ),
    "pilz_industrial_motion_planner/SEQUENCE": (
        "sequence_required",
        "segments_lin_and_circ",
    ),
}
HEURISTIC_RULE_PREREQUISITES: dict[str, tuple[str, ...]] = {
    "pilz_industrial_motion_planner/PTP": ("free_transition",),
    "ompl/RRTConnect": ("detour_required", "fast_feasible_preference"),
    "ompl/RRTstar": (
        "single_query",
        "sufficient_time",
        "cost_function_configured",
        "path_cost_improvement_preference",
    ),
    "ompl/PRM": (
        "repeated_queries",
        "same_scene",
        "map_persistence_configured",
    ),
    "ompl/PRMstar": (
        "repeated_queries",
        "same_scene",
        "map_persistence_configured",
    ),
    "ompl/LazyPRM": (
        "repeated_queries",
        "same_scene",
        "map_persistence_configured",
    ),
    "ompl/LazyPRMstar": (
        "repeated_queries",
        "same_scene",
        "map_persistence_configured",
    ),
}
_FORBIDDEN_RANKING_CLAIMS = (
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
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class GuideSource(StrictModel):
    id: str
    title: str
    url: str
    version: str
    retrieved: str
    kind: Literal["profile", "matrix", "official_docs", "official_source"]
    note: str = ""


class GuideEntry(StrictModel):
    pair_id: str
    pipeline: str
    planner: str
    title: str
    purpose: str
    suitable_task: str
    distinguishing_feature: str
    compatible_goals: list[str]
    goal_notes: list[str]
    allowed_profiles: list[str]
    requirements: list[str]
    selection_dependencies: list[str]
    limitations: list[str]
    integration_notes: list[str]
    positive_example: str
    negative_example: str
    sources: list[GuideSource]


GUIDE_SOURCES: dict[str, GuideSource] = {
    source_id: GuideSource.model_validate(raw)
    for source_id, raw in _DATA_SOURCES.items()
}
GUIDE_ENTRIES: tuple[GuideEntry, ...] = tuple(
    GuideEntry.model_validate(
        {
            **raw,
            "sources": [
                GUIDE_SOURCES[source_id].model_dump(mode="python")
                for source_id in raw["sources"]
            ],
        }
    )
    for raw in ENTRY_DEFS
)
GUIDE_PAIR_IDS: tuple[str, ...] = tuple(entry.pair_id for entry in GUIDE_ENTRIES)
GUIDE_BY_ID: dict[str, GuideEntry] = {
    entry.pair_id: entry for entry in GUIDE_ENTRIES
}


class V1TeachingCase(StrictModel):
    id: str
    kind: Literal["positive", "counterexample"]
    pair_id: str
    group_id: str
    scene_id: str
    task: str
    action: str
    goal_type: str
    facts: list[str]
    expected: Literal["select", "prohibited", "blocked", "no_preference"]
    expected_pairs: list[str] = Field(default_factory=list)
    alternative_pairs: list[str] = Field(default_factory=list)
    rationale: str
    basis: Literal["constraint", "heuristic", "benchmark"] | None = None
    benchmark_ref: str | None = None


V1_TEACHING_CASES: tuple[V1TeachingCase, ...] = tuple(
    V1TeachingCase.model_validate(case) for case in TEACHING_CASE_DEFS
)


class GuideValidationIssue(StrictModel):
    code: str
    pair_id: str | None = None
    path: list[str | int] = Field(default_factory=list)
    message: str


class GuideValidationReport(StrictModel):
    version: str = "v1-planner-guide-validation-1"
    guide_version: str = V1_PLANNER_GUIDE_VERSION
    profile_version: str = V1_PLANNER_GUIDE_PROFILE_VERSION
    valid: bool = True
    pair_count: int = 31
    missing: list[str] = Field(default_factory=list)
    unexpected: list[str] = Field(default_factory=list)
    duplicates: list[str] = Field(default_factory=list)
    issues: list[GuideValidationIssue] = Field(default_factory=list)

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def has(self, code: str) -> bool:
        return any(issue.code == code for issue in self.issues)

    def raise_for_errors(self) -> None:
        if not self.valid:
            raise V1PlannerGuideError(self)


class V1PlannerGuideError(ValueError):
    def __init__(self, report: GuideValidationReport) -> None:
        first = report.issues[0] if report.issues else None
        self.report = report
        self.issues = list(report.issues)
        self.code = first.code if first is not None else "GUIDE_INVALID"
        self.message = first.message if first is not None else "invalid planner guide"
        super().__init__(f"{self.code}: {self.message}")


def _ordered_entries(entries: Iterable[GuideEntry]) -> list[GuideEntry]:
    items = list(entries)
    canonical = {pair_id: index for index, pair_id in enumerate(EXPECTED_V1_PAIR_IDS)}
    return sorted(
        items,
        key=lambda entry: (
            canonical.get(entry.pair_id, len(canonical)),
            entry.pair_id,
        ),
    )


def _required_source_ids_for(entry: GuideEntry) -> list[str]:
    required = [PROFILE_SOURCE_ID, MATRIX_SOURCE_ID]
    if entry.pipeline == PILZ:
        required.append("moveit-pilz")
    elif entry.pipeline == OMPL:
        required.extend(["ompl-planners", "moveit-ompl", f"ompl-class-{entry.planner}"])
    elif entry.pipeline == CHOMP:
        required.append("moveit-chomp")
    elif entry.pipeline == STOMP:
        required.append("moveit-stomp")
    return required


def _valid_source_url(source: GuideSource) -> bool:
    url = source.url.strip()
    if not url:
        return False
    if source.kind in {"profile", "matrix"}:
        return (
            not url.startswith(("http://", "https://", "/"))
            and ".." not in Path(url).parts
            and url.startswith("openspec/changes/")
            and url.endswith(".md")
        )
    parsed = urlparse(url)
    if source.kind == "official_docs":
        return (
            parsed.scheme == "https"
            and parsed.netloc in {"moveit.picknik.ai", "ompl.kavrakilab.org"}
            and parsed.path.endswith(".html")
        )
    if source.kind == "official_source":
        return (
            parsed.scheme == "https"
            and parsed.netloc == "github.com"
            and parsed.path.startswith("/ompl/ompl/")
        )
    return False


def _source_topic_matches(entry: GuideEntry, source: GuideSource) -> bool:
    sid = source.id
    if sid in {PROFILE_SOURCE_ID, MATRIX_SOURCE_ID}:
        return True
    if sid == "moveit-pilz":
        return entry.pipeline == PILZ
    if sid == "moveit-chomp":
        return entry.pipeline == CHOMP
    if sid == "moveit-stomp":
        return entry.pipeline == STOMP
    if sid in {
        "moveit-ompl",
        "ompl-planners",
        "ompl-projections",
        "ompl-optimal",
        "ompl-source-2.0.3",
    }:
        return entry.pipeline == OMPL
    if sid.startswith("ompl-class-"):
        return entry.pipeline == OMPL and sid == f"ompl-class-{entry.planner}"
    return False


def validate_guide_entries(
    entries: Iterable[GuideEntry] | None = None,
) -> GuideValidationReport:
    items = list(GUIDE_ENTRIES if entries is None else entries)
    issues: list[GuideValidationIssue] = []
    pair_ids = [entry.pair_id for entry in items]
    seen: set[str] = set()
    duplicates: set[str] = set()
    for pair_id in pair_ids:
        if pair_id in seen:
            duplicates.add(pair_id)
        seen.add(pair_id)
    expected = set(EXPECTED_V1_PAIR_SET)
    unique_ids = seen
    missing = sorted(expected - unique_ids)
    unexpected = sorted(unique_ids - expected)
    for pair_id in missing:
        issues.append(
            GuideValidationIssue(
                code="GUIDE_PAIR_MISSING",
                pair_id=pair_id,
                path=["entries"],
                message=f"pair {pair_id!r} is missing from the guide",
            )
        )
    for pair_id in unexpected:
        issues.append(
            GuideValidationIssue(
                code="GUIDE_PAIR_UNEXPECTED",
                pair_id=pair_id,
                path=["entries"],
                message=f"pair {pair_id!r} is not part of iiwa_arm_31",
            )
        )
    for pair_id in sorted(duplicates):
        issues.append(
            GuideValidationIssue(
                code="GUIDE_PAIR_DUPLICATE",
                pair_id=pair_id,
                path=["entries"],
                message=f"pair {pair_id!r} occurs more than once in the guide",
            )
        )

    required_scalar_fields = (
        "title",
        "purpose",
        "suitable_task",
        "distinguishing_feature",
        "positive_example",
        "negative_example",
    )
    required_list_fields = (
        "compatible_goals",
        "goal_notes",
        "allowed_profiles",
        "requirements",
        "selection_dependencies",
        "limitations",
        "integration_notes",
        "sources",
    )
    seen_descriptions: dict[tuple[str, str], str] = {}

    for index, entry in enumerate(items):
        base_path = ["entries", index]
        entry_label = entry.pair_id or f"index:{index}"
        if entry.pair_id != f"{entry.pipeline}/{entry.planner}":
            issues.append(
                GuideValidationIssue(
                    code="GUIDE_PAIR_ID_MISMATCH",
                    pair_id=entry.pair_id,
                    path=[*base_path, "pair_id"],
                    message=(
                        f"pair_id {entry.pair_id!r} does not match "
                        f"{entry.pipeline!r}/{entry.planner!r}"
                    ),
                )
            )
        for field_name in required_scalar_fields:
            value = getattr(entry, field_name)
            if not isinstance(value, str) or not value.strip():
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_EMPTY_FIELD",
                        pair_id=entry_label,
                        path=[*base_path, field_name],
                        message=f"{field_name} must be non-empty for {entry_label!r}",
                    )
                )
            else:
                normalized = value.strip().casefold()
                key = (field_name, normalized)
                if key in seen_descriptions and seen_descriptions[key] != entry_label:
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_DUPLICATE_DESCRIPTION",
                            pair_id=entry_label,
                            path=[*base_path, field_name],
                            message=(
                                f"duplicate {field_name} between "
                                f"{seen_descriptions[key]!r} and {entry_label!r}"
                            ),
                        )
                    )
                else:
                    seen_descriptions[key] = entry_label
        for field_name in required_list_fields:
            values = getattr(entry, field_name)
            if not values:
                if field_name == "sources":
                    continue
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_EMPTY_FIELD",
                        pair_id=entry_label,
                        path=[*base_path, field_name],
                        message=f"{field_name} must not be empty for {entry_label!r}",
                    )
                )
                continue
            if field_name != "sources":
                for item_index, value in enumerate(values):
                    if not isinstance(value, str) or not value.strip():
                        issues.append(
                            GuideValidationIssue(
                                code="GUIDE_EMPTY_FIELD",
                                pair_id=entry_label,
                                path=[*base_path, field_name, item_index],
                                message=(
                                    f"{field_name}[{item_index}] must be non-empty "
                                    f"for {entry_label!r}"
                                ),
                            )
                        )
            if field_name != "sources":
                duplicates_in_list = sorted(
                    {value for value in values if values.count(value) > 1}
                )
                for duplicated in duplicates_in_list:
                    if field_name == "requirements":
                        code = "GUIDE_DUPLICATE_REQUIREMENT"
                    elif field_name == "selection_dependencies":
                        code = "GUIDE_DUPLICATE_DEPENDENCY"
                    else:
                        code = "GUIDE_DUPLICATE_ITEM"
                    issues.append(
                        GuideValidationIssue(
                            code=code,
                            pair_id=entry_label,
                            path=[*base_path, field_name],
                            message=(
                                f"duplicate {field_name} entry {duplicated!r} "
                                f"for {entry_label!r}"
                            ),
                        )
                    )
        # Compatibility must match the static profile exactly.
        registry = PAIR_REGISTRY.get(entry.pair_id)
        if registry is not None:
            if (
                not entry.compatible_goals
                or len(entry.compatible_goals) != len(set(entry.compatible_goals))
                or set(entry.compatible_goals) != set(registry.supported_goals)
                or any(goal not in GOAL_TYPES for goal in entry.compatible_goals)
            ):
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_GOAL_MISMATCH",
                        pair_id=entry_label,
                        path=[*base_path, "compatible_goals"],
                        message=(
                            f"compatible goals {entry.compatible_goals!r} do not match "
                            f"profile {list(registry.supported_goals)!r}"
                        ),
                    )
                )
            if (
                not entry.allowed_profiles
                or len(entry.allowed_profiles) != len(set(entry.allowed_profiles))
                or set(entry.allowed_profiles) != set(registry.allowed_profiles)
                or any(profile not in _ALLOWED_PROFILES for profile in entry.allowed_profiles)
            ):
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_PROFILE_MISMATCH",
                        pair_id=entry_label,
                        path=[*base_path, "allowed_profiles"],
                        message=(
                            f"allowed profiles {entry.allowed_profiles!r} do not match "
                            f"profile {list(registry.allowed_profiles)!r}"
                        ),
                    )
                )
        # Requirement and selection-dependency vocabularies are closed.
        for req_index, requirement in enumerate(entry.requirements):
            if requirement not in REQUIREMENT_DESCRIPTIONS:
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_UNKNOWN_REQUIREMENT",
                        pair_id=entry_label,
                        path=[*base_path, "requirements", req_index],
                        message=f"unknown requirement token {requirement!r}",
                    )
                )
        for dep_index, dependency in enumerate(entry.selection_dependencies):
            if dependency not in SELECTION_DEPENDENCY_DESCRIPTIONS:
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_UNKNOWN_DEPENDENCY",
                        pair_id=entry_label,
                        path=[*base_path, "selection_dependencies", dep_index],
                        message=f"unknown selection dependency {dependency!r}",
                    )
                )
        # Source metadata must be verifiable, versioned and thematic.
        if not entry.sources:
            issues.append(
                GuideValidationIssue(
                    code="GUIDE_SOURCE_MISSING",
                    pair_id=entry_label,
                    path=[*base_path, "sources"],
                    message=f"no sources declared for {entry_label!r}",
                )
            )
        else:
            source_ids = [source.id for source in entry.sources]
            for duplicate_source_id in sorted(
                {sid for sid in source_ids if source_ids.count(sid) > 1}
            ):
                issues.append(
                    GuideValidationIssue(
                        code="GUIDE_SOURCE_DUPLICATE",
                        pair_id=entry_label,
                        path=[*base_path, "sources"],
                        message=f"duplicate source id {duplicate_source_id!r}",
                    )
                )
            present = set(source_ids)
            for required_source_id in _required_source_ids_for(entry):
                if required_source_id not in present:
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_MISSING",
                            pair_id=entry_label,
                            path=[*base_path, "sources"],
                            message=(
                                f"required source {required_source_id!r} is missing "
                                f"for {entry_label!r}"
                            ),
                        )
                    )
            if entry.pipeline == OMPL:
                thematic_required: list[str] = []
                if "projection_or_default_projection" in entry.requirements:
                    thematic_required.append("ompl-projections")
                if "cost_function" in entry.requirements:
                    thematic_required.append("ompl-optimal")
                if entry.planner in {"EST", "BiEST", "STRIDE", "ProjEST"}:
                    thematic_required.append("ompl-source-2.0.3")
                for required_source_id in thematic_required:
                    if required_source_id not in present:
                        issues.append(
                            GuideValidationIssue(
                                code="GUIDE_SOURCE_TOPIC_MISMATCH",
                                pair_id=entry_label,
                                path=[*base_path, "sources"],
                                message=(
                                    f"thematic source {required_source_id!r} is "
                                    f"required for {entry_label!r}"
                                ),
                            )
                        )
            for source_index, source in enumerate(entry.sources):
                source_path = [*base_path, "sources", source_index]
                if not source.id.strip() or not source.title.strip():
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_FIELD_MISSING",
                            pair_id=entry_label,
                            path=source_path,
                            message="source id and title must be non-empty",
                        )
                    )
                if not source.url.strip():
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_URL_MISSING",
                            pair_id=entry_label,
                            path=[*source_path, "url"],
                            message="source url must be non-empty",
                        )
                    )
                elif not _valid_source_url(source):
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_URL_INVALID",
                            pair_id=entry_label,
                            path=[*source_path, "url"],
                            message=(
                                f"source url {source.url!r} is invalid for "
                                f"kind {source.kind!r}"
                            ),
                        )
                    )
                if not source.version.strip():
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_VERSION_MISSING",
                            pair_id=entry_label,
                            path=[*source_path, "version"],
                            message="source version must be non-empty",
                        )
                    )
                date_valid = False
                if source.retrieved.strip() and _DATE_RE.fullmatch(source.retrieved):
                    try:
                        date.fromisoformat(source.retrieved)
                        date_valid = True
                    except ValueError:
                        date_valid = False
                if not date_valid:
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_DATE_INVALID",
                            pair_id=entry_label,
                            path=[*source_path, "retrieved"],
                            message=(
                                "source retrieved date must be a valid calendar "
                                f"date YYYY-MM-DD, got {source.retrieved!r}"
                            ),
                        )
                    )
                if not _source_topic_matches(entry, source):
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_SOURCE_TOPIC_MISMATCH",
                            pair_id=entry_label,
                            path=[*source_path],
                            message=(
                                f"source {source.id!r} is not thematically valid "
                                f"for {entry_label!r}"
                            ),
                        )
                    )
        # No unconfirmed ranking/superiority claims in prose fields.
        prose_fields: list[tuple[str, list[str]]] = [
            ("title", [entry.title]),
            ("purpose", [entry.purpose]),
            ("suitable_task", [entry.suitable_task]),
            ("distinguishing_feature", [entry.distinguishing_feature]),
            ("goal_notes", entry.goal_notes),
            ("limitations", entry.limitations),
            ("integration_notes", entry.integration_notes),
            ("positive_example", [entry.positive_example]),
            ("negative_example", [entry.negative_example]),
        ]
        for field_name, texts in prose_fields:
            for text in texts:
                low = text.casefold()
                if any(claim in low for claim in _FORBIDDEN_RANKING_CLAIMS):
                    issues.append(
                        GuideValidationIssue(
                            code="GUIDE_RANKING_CLAIM",
                            pair_id=entry_label,
                            path=[*base_path, field_name],
                            message=(
                                f"unconfirmed ranking/superiority claim in "
                                f"{field_name}: {text!r}"
                            ),
                        )
                    )

    return GuideValidationReport(
        valid=not issues,
        pair_count=len(items),
        missing=missing,
        unexpected=unexpected,
        duplicates=sorted(duplicates),
        issues=issues,
    )


def validate_guide(entries: Iterable[GuideEntry] | None = None) -> GuideValidationReport:
    return validate_guide_entries(entries)


def missing_guide_requirements(
    pair_id: str, facts: Mapping[str, Any]
) -> list[str]:
    """Return requirement tokens not confirmed ``True`` by public facts.

    Unknown or missing facts never satisfy a requirement.
    """
    entry = GUIDE_BY_ID[pair_id]
    return [
        requirement
        for requirement in entry.requirements
        if facts.get(requirement) is not True
    ]


_PROFILE_CAPABILITY_REQUIREMENTS: dict[str, str] = {
    "projection_or_default_projection": "projection_available",
    "state_space_metric": "state_space_metric",
    "cost_function": "cost_function_available",
    "initial_trajectory": "initial_trajectory_available",
    "path_shortening_support": "path_shortening_support",
    "sampling_batch_budget": "sampling_batch_budget",
    "goal_state_for_reverse_tree": "reverse_goal_available",
    "iteration_budget": "iteration_budget_available",
    "lazy_validation": "lazy_validation_allowed",
}
_INSTALLATION_PROFILE_REQUIREMENTS: tuple[str, ...] = (
    "configured_pilz_pipeline",
    "configured_ompl_pipeline",
    "configured_chomp_pipeline",
    "configured_stomp_pipeline",
    "cartesian_limits",
)


def _tri_value(value: Any) -> bool | str:
    return value if value in {True, False, "unknown"} else "unknown"


def requirement_facts_from_public(public: Any) -> dict[str, bool | str] | None:
    """Derive guide requirement facts from the public input only.

    Profile-level installation/launch conditions come from
    ``catalog.planning_capabilities`` and section-level start conditions from
    ``requirements.planning_facts``.  Scope is never mixed: a token placed in
    the other structure is ignored (and unknown fields are rejected by the
    strict models).  ``None`` means a legacy input without either block.
    """
    requirements = getattr(public, "requirements", None)
    catalog = getattr(public, "catalog", None)
    section = getattr(requirements, "planning_facts", None)
    capabilities = getattr(catalog, "planning_capabilities", None)
    if section is None and capabilities is None:
        return None
    facts: dict[str, bool | str] = {}
    if capabilities is not None:
        for requirement, attribute in _PROFILE_CAPABILITY_REQUIREMENTS.items():
            facts[requirement] = _tri_value(getattr(capabilities, attribute, "unknown"))
        if getattr(capabilities, "source", None) == "simulation_condition":
            for requirement in _INSTALLATION_PROFILE_REQUIREMENTS:
                facts[requirement] = _tri_value(
                    getattr(capabilities, requirement, "unknown")
                )
        else:
            for requirement in _INSTALLATION_PROFILE_REQUIREMENTS:
                facts[requirement] = "unknown"
    else:
        for requirement in (*_PROFILE_CAPABILITY_REQUIREMENTS, *_INSTALLATION_PROFILE_REQUIREMENTS):
            facts[requirement] = "unknown"
    if section is not None and getattr(section, "source", None) == "simulation_condition":
        facts["zero_start_velocity"] = _tri_value(
            getattr(section, "zero_start_velocity", "unknown")
        )
    else:
        facts["zero_start_velocity"] = "unknown"
    return facts


def derive_requirement_facts(facts: Iterable[str]) -> dict[str, bool]:
    """Machine link: turn closed fact tokens into requirement truth values."""
    fact_list = list(facts)
    true_reqs = {
        FACT_REQUIREMENT_TRUE[fact]
        for fact in fact_list
        if fact in FACT_REQUIREMENT_TRUE
    }
    false_reqs = {
        FACT_REQUIREMENT_FALSE[fact]
        for fact in fact_list
        if fact in FACT_REQUIREMENT_FALSE
    }
    result: dict[str, bool] = {
        req: True for req in sorted(true_reqs - false_reqs)
    }
    result.update({req: False for req in sorted(false_reqs - true_reqs)})
    return result


def fact_requirement_conflicts(facts: Iterable[str]) -> list[str]:
    fact_list = list(facts)
    true_reqs = {
        FACT_REQUIREMENT_TRUE[fact]
        for fact in fact_list
        if fact in FACT_REQUIREMENT_TRUE
    }
    false_reqs = {
        FACT_REQUIREMENT_FALSE[fact]
        for fact in fact_list
        if fact in FACT_REQUIREMENT_FALSE
    }
    return sorted(true_reqs & false_reqs)


def preference_absence_facts(facts: Iterable[str]) -> list[str]:
    return sorted(
        {fact for fact in facts if fact in PREFERENCE_ABSENCE_FACTS}
    )


def hard_violations_for(pair_id: str, facts: Iterable[str]) -> list[str]:
    """Return hard-constraint violation rule codes for a pair and facts."""
    fact_set = set(facts)
    violations: list[str] = []
    if "strict_linear_required" in fact_set and pair_id != f"{PILZ}/LIN":
        violations.append("mandatory_linear_requires_pilz_lin")
    if (
        "direct_path_blocked" in fact_set
        and pair_id == f"{PILZ}/LIN"
        and "strict_linear_required" in fact_set
    ):
        violations.append("mandatory_linear_path_blocked")
    if "detour_substitution_attempted" in fact_set and pair_id != f"{PILZ}/LIN":
        violations.append("mandatory_linear_substitution_forbidden")
    if pair_id == f"{PILZ}/SEQUENCE" and (
        "non_motion_boundary_inside" in fact_set
        or "blend_profile_not_allowed" in fact_set
    ):
        violations.append("sequence_segment_constraints_violated")
    if "execution_before_validation" in fact_set and pair_id in _LAZY_PAIRS:
        violations.append("lazy_validation_required_before_execution")
    if "lazy_revalidation_skipped" in fact_set and pair_id in _LAZY_MAP_PAIRS:
        violations.append("lazy_map_revalidation_required")
    if (
        fact_set & {"old_checks_reuse_attempted", "old_checks_reused"}
        and pair_id in _MAP_PAIRS
    ):
        violations.append("map_revalidation_required_for_changed_scene")
    if "hard_constraint_relaxation_attempted" in fact_set:
        violations.append("hard_constraints_stay_hard")
    if fact_set & _OPTIMUM_CLAIM_FACTS:
        violations.append("optimum_not_guaranteed")
    if "solution_guarantee_expected" in fact_set:
        violations.append("sampling_batch_solution_not_guaranteed")
    if "one_step_improvement_expected" in fact_set and pair_id == f"{OMPL}/AnytimePathShortening":
        violations.append("anytime_improvement_requires_time_and_support")
    if "joint_count_as_advantage_claim" in fact_set:
        violations.append("joint_count_not_advantage_evidence")
    if "selection_basis_only_name" in fact_set:
        violations.append("selection_basis_missing")
    if "custom_cost_plugin_assumed" in fact_set and pair_id == f"{STOMP}/STOMP":
        violations.append("custom_cost_plugin_not_guaranteed")
    return violations


class TeachingValidationIssue(StrictModel):
    code: str
    case_id: str | None = None
    message: str


class TeachingValidationReport(StrictModel):
    version: str = "v1-teaching-cases-validation-1"
    valid: bool = True
    positive_count: int = 0
    counterexample_count: int = 0
    issues: list[TeachingValidationIssue] = Field(default_factory=list)

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def has(self, code: str) -> bool:
        return any(issue.code == code for issue in self.issues)

    def raise_for_errors(self) -> None:
        if not self.valid:
            raise V1TeachingCasesError(self)


class V1TeachingCasesError(ValueError):
    def __init__(self, report: TeachingValidationReport) -> None:
        self.report = report
        self.issues = list(report.issues)
        first = report.issues[0] if report.issues else None
        self.code = first.code if first is not None else "TEACHING_CASES_INVALID"
        self.message = first.message if first is not None else "invalid teaching cases"
        super().__init__(f"{self.code}: {self.message}")


def validate_teaching_cases(
    cases: Iterable[V1TeachingCase] | None = None,
) -> TeachingValidationReport:
    items = list(V1_TEACHING_CASES if cases is None else cases)
    issues: list[TeachingValidationIssue] = []

    positives = [case for case in items if case.kind == "positive"]
    negatives = [case for case in items if case.kind == "counterexample"]
    if len(positives) < 31:
        issues.append(
            TeachingValidationIssue(
                code="CASE_COUNTS_INSUFFICIENT",
                message=f"positive examples {len(positives)} < 31",
            )
        )
    if len(negatives) < 31:
        issues.append(
            TeachingValidationIssue(
                code="CASE_COUNTS_INSUFFICIENT",
                message=f"counterexamples {len(negatives)} < 31",
            )
        )
    expected_pairs = set(EXPECTED_V1_PAIR_SET)
    for kind, subset in (("positive", positives), ("counterexample", negatives)):
        covered = {case.pair_id for case in subset}
        for pair_id in sorted(expected_pairs - covered):
            issues.append(
                TeachingValidationIssue(
                    code="CASE_PAIR_COVERAGE_MISSING",
                    message=f"pair {pair_id!r} has no {kind} example",
                )
            )
    for field_name, code in (
        ("id", "CASE_ID_DUPLICATE"),
        ("task", "CASE_TASK_DUPLICATE"),
        ("rationale", "CASE_RATIONALE_DUPLICATE"),
    ):
        values = [getattr(case, field_name) for case in items]
        for duplicate in sorted({value for value in values if values.count(value) > 1}):
            issues.append(
                TeachingValidationIssue(
                    code=code,
                    message=f"duplicate {field_name}: {duplicate!r}",
                )
            )

    for case in items:
        def add(
            code: str,
            message: str,
            case_id: str | None = case.id,
        ) -> None:
            issues.append(
                TeachingValidationIssue(
                    code=code, case_id=case_id, message=message
                )
            )

        for field_name in ("id", "pair_id", "group_id", "scene_id", "task", "action", "goal_type", "rationale"):
            value = getattr(case, field_name)
            if not isinstance(value, str) or not value.strip():
                add("CASE_EMPTY_FIELD", f"{field_name} must be non-empty", case.id)
        entry = GUIDE_BY_ID.get(case.pair_id)
        if entry is None:
            add("CASE_UNKNOWN_PAIR", f"unknown pair {case.pair_id!r}", case.id)
            continue
        if case.goal_type not in entry.compatible_goals:
            add(
                "CASE_GOAL_INCOMPATIBLE",
                f"goal_type {case.goal_type!r} not compatible with {case.pair_id!r}",
                case.id,
            )
        if not case.facts:
            add("CASE_EMPTY_FIELD", "facts must not be empty", case.id)
        if len(case.facts) != len(set(case.facts)):
            add("CASE_DUPLICATE_FACT", "facts must not repeat", case.id)
        for fact in case.facts:
            if fact not in FACT_DESCRIPTIONS:
                add("CASE_UNKNOWN_FACT", f"unknown fact token {fact!r}", case.id)
        for req in fact_requirement_conflicts(case.facts):
            add(
                "CASE_CONTRADICTORY_FACTS",
                f"facts both confirm and deny requirement {req!r}",
                case.id,
            )
        derived = derive_requirement_facts(case.facts)
        missing_requirements = [
            req for req in entry.requirements if derived.get(req) is not True
        ]
        hard_violations = hard_violations_for(case.pair_id, case.facts)
        pref_absence = preference_absence_facts(case.facts)
        fact_set = set(case.facts)

        if case.kind == "positive":
            if case.expected != "select":
                add(
                    "CASE_KIND_EXPECTED_MISMATCH",
                    "positive example must expect select",
                )
            if case.expected_pairs != [case.pair_id]:
                add(
                    "CASE_EXPECTED_PAIRS_MISMATCH",
                    "positive example must expect exactly its pair",
                )
        else:
            if case.expected == "select":
                add(
                    "CASE_KIND_EXPECTED_MISMATCH",
                    "counterexample must not expect select",
                )
            if case.expected_pairs:
                add(
                    "CASE_EXPECTED_PAIRS_MISMATCH",
                    "counterexample must not select expected pairs",
                )

        if case.expected == "select":
            if missing_requirements or hard_violations:
                add(
                    "CASE_SELECT_NOT_SUPPORTED",
                    "select requires all requirements satisfied and no hard violation; "
                    f"missing={missing_requirements}, violations={hard_violations}",
                )
        elif case.expected == "prohibited":
            if not missing_requirements and not hard_violations:
                add(
                    "CASE_PROHIBITION_UNSUPPORTED",
                    "prohibited requires a missing requirement or hard violation",
                )
        elif case.expected == "blocked":
            if "mandatory_linear_path_blocked" not in hard_violations:
                add(
                    "CASE_BLOCKED_UNSUPPORTED",
                    "blocked requires blocked mandatory linear path rule",
                )
            if case.alternative_pairs:
                add(
                    "CASE_BLOCKED_HAS_ALTERNATIVE",
                    "blocked mandatory path must not recommend an alternative pair",
                )
        elif case.expected == "no_preference":
            if missing_requirements or hard_violations:
                add(
                    "CASE_NO_PREFERENCE_UNSUPPORTED",
                    "no_preference requires an admissible pair without hard violation; "
                    f"missing={missing_requirements}, violations={hard_violations}",
                )
            elif not pref_absence:
                add(
                    "CASE_NO_PREFERENCE_UNSUPPORTED",
                    "no_preference requires an explicit preference-absence fact",
                )

        # Alternatives must be semantically compatible with the same scene.
        for alternative in case.alternative_pairs:
            alt_entry = GUIDE_BY_ID.get(alternative)
            if alternative not in expected_pairs or alt_entry is None:
                add(
                    "CASE_ALTERNATIVE_UNKNOWN",
                    f"unknown alternative pair {alternative!r}",
                )
                continue
            if alternative == case.pair_id:
                add("CASE_ALTERNATIVE_SELF", "alternative must differ from target pair")
            if case.goal_type not in alt_entry.compatible_goals:
                add(
                    "CASE_ALTERNATIVE_INCOMPATIBLE",
                    f"alternative {alternative!r} does not support goal_type {case.goal_type!r}",
                )
            if "strict_linear_required" in fact_set and alternative != f"{PILZ}/LIN":
                add(
                    "CASE_ALTERNATIVE_INCOMPATIBLE",
                    f"strict linear motion cannot be replaced by {alternative!r}",
                )
            if fact_set & {"direct_path_blocked", "detour_substitution_forbidden"}:
                add(
                    "CASE_ALTERNATIVE_INCOMPATIBLE",
                    f"blocked/no-detour mandatory path must not recommend {alternative!r}",
                )
            alternative_missing = missing_guide_requirements(
                alternative, derive_requirement_facts(case.facts)
            )
            alternative_violations = hard_violations_for(
                alternative, case.facts
            )
            if alternative_missing:
                add(
                    "CASE_ALTERNATIVE_MISSING_REQUIREMENT",
                    f"alternative {alternative!r} has missing requirements "
                    f"{alternative_missing!r}",
                )
            if alternative_violations:
                add(
                    "CASE_ALTERNATIVE_HARD_VIOLATION",
                    f"alternative {alternative!r} violates hard constraints "
                    f"{alternative_violations!r}",
                )

        # Basis: constraint/heuristic/benchmark or explicitly absent.
        if case.basis is not None and case.basis not in ALLOWED_BASIS:
            add("CASE_BASIS_INVALID", f"basis {case.basis!r} is not allowed")
        elif case.basis == "benchmark":
            if case.benchmark_ref not in KNOWN_BENCHMARK_EVIDENCE:
                add(
                    "CASE_BENCHMARK_UNSUPPORTED",
                    "benchmark basis requires known measured benchmark evidence",
                )
        elif case.basis == "heuristic":
            prerequisites = HEURISTIC_RULE_PREREQUISITES.get(case.pair_id)
            if (
                case.expected != "select"
                or prerequisites is None
                or not set(prerequisites).issubset(fact_set)
            ):
                add(
                    "CASE_HEURISTIC_NO_RULE",
                    "heuristic basis must match a versioned v1 preference rule and its facts",
                )
        elif case.basis == "constraint":
            if case.expected == "select":
                prerequisites = CONSTRAINT_SELECT_FACTS.get(case.pair_id)
                if prerequisites is None or not set(prerequisites).issubset(fact_set):
                    add(
                        "CASE_CONSTRAINT_BASIS_MISMATCH",
                        "constraint select basis requires a hard constraint forcing the pair",
                    )
            elif case.expected in {"prohibited", "blocked"}:
                if not missing_requirements and not hard_violations:
                    add(
                        "CASE_CONSTRAINT_BASIS_MISMATCH",
                        "constraint prohibition requires a hard violation or missing requirement",
                    )
            else:
                add(
                    "CASE_CONSTRAINT_BASIS_MISMATCH",
                    "no_preference must use absence of basis, not constraint",
                )

    return TeachingValidationReport(
        valid=not issues,
        positive_count=len(positives),
        counterexample_count=len(negatives),
        issues=issues,
    )


# ---------------------------------------------------------------------------
# Full and compact payloads
# ---------------------------------------------------------------------------


def _guide_source_dict(source: GuideSource) -> dict[str, Any]:
    return {
        "id": source.id,
        "title": source.title,
        "url": source.url,
        "version": source.version,
        "retrieved": source.retrieved,
        "kind": source.kind,
        "note": source.note,
    }


def full_guide_payload(entries: Iterable[GuideEntry] | None = None) -> dict[str, Any]:
    items = _ordered_entries(GUIDE_ENTRIES if entries is None else entries)
    return {
        "version": V1_PLANNER_GUIDE_VERSION,
        "profile_version": V1_PLANNER_GUIDE_PROFILE_VERSION,
        "pair_count": len(items),
        "availability": "available_by_experimental_condition",
        "not_measured_on_installation": True,
        "availability_caveat": _GUIDE_AVAILABILITY_CAVEAT,
        "context_policy": _CONTEXT_BUDGET_NOTE,
        "fact_requirement_note": _FACT_REQUIREMENT_NOTE,
        "requirement_definitions": {
            token: REQUIREMENT_DESCRIPTIONS[token]
            for token in sorted(REQUIREMENT_DESCRIPTIONS)
        },
        "entries": [
            {
                "pair_id": entry.pair_id,
                "pipeline": entry.pipeline,
                "planner": entry.planner,
                "title": entry.title,
                "purpose": entry.purpose,
                "suitable_task": entry.suitable_task,
                "distinguishing_feature": entry.distinguishing_feature,
                "compatible_goals": list(entry.compatible_goals),
                "goal_notes": list(entry.goal_notes),
                "allowed_profiles": list(entry.allowed_profiles),
                "requirements": list(entry.requirements),
                "selection_dependencies": list(entry.selection_dependencies),
                "limitations": list(entry.limitations),
                "integration_notes": list(entry.integration_notes),
                "positive_example": entry.positive_example,
                "negative_example": entry.negative_example,
                "sources": [_guide_source_dict(source) for source in entry.sources],
            }
            for entry in items
        ],
    }


def compact_guide_payload(
    available_pairs: Iterable[str] | None = None,
) -> dict[str, Any]:
    if available_pairs is None:
        selected = set(GUIDE_PAIR_IDS)
    else:
        values = list(available_pairs)
        duplicates = sorted({value for value in values if values.count(value) > 1})
        if duplicates:
            raise ValueError(f"duplicate planner pairs: {duplicates}")
        unexpected = sorted(set(values) - set(GUIDE_PAIR_IDS))
        if unexpected:
            raise ValueError(f"unknown planner pairs: {unexpected}")
        selected = set(values)
    ordered = [entry for entry in GUIDE_ENTRIES if entry.pair_id in selected]
    used_requirements = sorted(
        {req for entry in ordered for req in entry.requirements}
    )
    return {
        "version": V1_PLANNER_GUIDE_VERSION,
        "profile_version": V1_PLANNER_GUIDE_PROFILE_VERSION,
        "guide_hash": v1_planner_guide_hash(),
        "pair_count": len(ordered),
        "availability": "available_by_experimental_condition",
        "not_measured_on_installation": True,
        "availability_caveat": _GUIDE_AVAILABILITY_CAVEAT,
        "context_policy": _CONTEXT_BUDGET_NOTE,
        "fact_requirement_note": _FACT_REQUIREMENT_NOTE,
        "requirement_definitions": {
            token: REQUIREMENT_DESCRIPTIONS[token]
            for token in used_requirements
        },
        "entries": [
            {
                "pair_id": entry.pair_id,
                "purpose": entry.purpose,
                "suitable_task": entry.suitable_task,
                "compatible_goals": list(entry.compatible_goals),
                "requirements": list(entry.requirements),
                "limitations": list(entry.limitations),
            }
            for entry in ordered
        ],
    }


def canonical_guide_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def v1_planner_guide_hash() -> str:
    return hashlib.sha256(
        canonical_guide_json(full_guide_payload()).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Catalog validation (ordinary inputs and explicitly restricted controls)
# ---------------------------------------------------------------------------


class CatalogRestriction(StrictModel):
    id: str = Field(min_length=1)
    reason: Literal[
        "planner_unavailable",
        "required_planner_unavailable",
        "installation_profile_subset",
        "explicit_control_counterexample",
    ]
    reason_text: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    removed_pairs: list[str] = Field(min_length=1)
    required_pair: str | None = None

    @field_validator("id", "reason_text", "evidence")
    @classmethod
    def _non_blank(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f"{info.field_name} must not be blank")
        return value

    @field_validator("removed_pairs")
    @classmethod
    def _unique_removed(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("removed_pairs must not repeat entries")
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("removed_pairs entries must be non-empty strings")
        return values


class CatalogValidationIssue(StrictModel):
    code: str
    path: list[str | int] = Field(default_factory=list)
    message: str
    pair_id: str | None = None


class CatalogValidationReport(StrictModel):
    version: str = "v1-catalog-validation-1"
    profile_version: str = V1_PLANNER_GUIDE_PROFILE_VERSION
    case_id: str | None = None
    mode: Literal["ordinary", "restricted"] = "ordinary"
    ok: bool = True
    expected_count: int = 31
    actual_count: int = 0
    unique_count: int = 0
    missing: list[str] = Field(default_factory=list)
    unexpected: list[str] = Field(default_factory=list)
    duplicates: list[str] = Field(default_factory=list)
    restriction_id: str | None = None
    issues: list[CatalogValidationIssue] = Field(default_factory=list)

    @property
    def valid(self) -> bool:
        return self.ok

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def has(self, code: str) -> bool:
        return any(issue.code == code for issue in self.issues)

    def raise_for_errors(self) -> None:
        if not self.ok:
            raise V1CatalogValidationError(self)


class V1CatalogValidationError(ValueError):
    def __init__(self, report: CatalogValidationReport) -> None:
        self.report = report
        self.case_id = report.case_id
        self.mode = report.mode
        self.missing = list(report.missing)
        self.unexpected = list(report.unexpected)
        self.duplicates = list(report.duplicates)
        self.issues = list(report.issues)
        first = report.issues[0] if report.issues else None
        self.code = first.code if first is not None else "CATALOG_INVALID"
        prefix = f"case {report.case_id!r}" if report.case_id else "case <unknown>"
        parts = [f"{prefix}: invalid catalog ({report.mode})"]
        if report.missing:
            parts.append(f"missing={report.missing}")
        if report.unexpected:
            parts.append(f"unexpected={report.unexpected}")
        if report.duplicates:
            parts.append(f"duplicates={report.duplicates}")
        if first is not None:
            parts.append(f"{first.code}: {first.message}")
        super().__init__("; ".join(parts))


def _case_prefix(case_id: str | None) -> str:
    return f"case {case_id!r}: " if case_id else ""


def _normalize_restriction(
    restriction: CatalogRestriction | Mapping[str, Any] | None,
) -> CatalogRestriction | None:
    if restriction is None:
        return None
    if isinstance(restriction, CatalogRestriction):
        return restriction
    return CatalogRestriction.model_validate(restriction)


def validate_catalog_pairs(
    pairs: Iterable[str],
    *,
    case_id: str | None = None,
    restriction: CatalogRestriction | Mapping[str, Any] | None = None,
) -> CatalogValidationReport:
    values = [pairs] if isinstance(pairs, str) else list(pairs)
    parsed_restriction = _normalize_restriction(restriction)
    mode: Literal["ordinary", "restricted"] = (
        "restricted" if parsed_restriction is not None else "ordinary"
    )
    issues: list[CatalogValidationIssue] = []
    expected = set(EXPECTED_V1_PAIR_SET)
    unique_sequence: list[str] = []
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
        if counts[value] == 1:
            unique_sequence.append(value)
    duplicates = sorted({value for value, count in counts.items() if count > 1})
    unique_set = set(unique_sequence)
    missing = sorted(expected - unique_set)
    unexpected = sorted(unique_set - expected)
    prefix = _case_prefix(case_id)

    if not values:
        issues.append(
            CatalogValidationIssue(
                code="CATALOG_EMPTY",
                path=["catalog", "pairs"],
                message=f"{prefix}catalog.pairs must not be empty",
            )
        )
    for pair_id in duplicates:
        issues.append(
            CatalogValidationIssue(
                code="CATALOG_PAIR_DUPLICATE",
                path=["catalog", "pairs"],
                pair_id=pair_id,
                message=f"{prefix}pair {pair_id!r} is duplicated",
            )
        )
    for pair_id in unexpected:
        issues.append(
            CatalogValidationIssue(
                code="CATALOG_PAIR_UNEXPECTED",
                path=["catalog", "pairs"],
                pair_id=pair_id,
                message=f"{prefix}pair {pair_id!r} is not in iiwa_arm_31",
            )
        )
    if parsed_restriction is None:
        for pair_id in missing:
            issues.append(
                CatalogValidationIssue(
                    code="CATALOG_PAIR_MISSING",
                    path=["catalog", "pairs"],
                    pair_id=pair_id,
                    message=f"{prefix}pair {pair_id!r} is missing from catalog.pairs",
                )
            )

    if parsed_restriction is not None:
        restriction_id = parsed_restriction.id
        removed = set(parsed_restriction.removed_pairs)
        invalid_removed = sorted(removed - expected)
        for pair_id in invalid_removed:
            issues.append(
                CatalogValidationIssue(
                    code="RESTRICTION_INVALID_REMOVED_PAIR",
                    path=["restriction", "removed_pairs"],
                    pair_id=pair_id,
                    message=(
                        f"{prefix}restriction removes non-profile pair "
                        f"{pair_id!r}"
                    ),
                )
            )
        if set(parsed_restriction.removed_pairs) != set(missing):
            issues.append(
                CatalogValidationIssue(
                    code="RESTRICTION_REMOVED_PAIRS_MISMATCH",
                    path=["restriction", "removed_pairs"],
                    message=(
                        f"{prefix}restriction removed_pairs="
                        f"{sorted(parsed_restriction.removed_pairs)!r} != "
                        f"actual missing={missing!r}"
                    ),
                )
            )
        if parsed_restriction.reason == "required_planner_unavailable":
            required = parsed_restriction.required_pair
            if (
                required is None
                or required not in removed
                or required not in set(missing)
            ):
                issues.append(
                    CatalogValidationIssue(
                        code="RESTRICTION_REQUIRED_PAIR_NOT_REMOVED",
                        path=["restriction", "required_pair"],
                        pair_id=required,
                        message=(
                            f"{prefix}required_pair {required!r} must be explicitly "
                            "removed from catalog.pairs"
                        ),
                    )
                )
    else:
        restriction_id = None
        if missing:
            issues.append(
                CatalogValidationIssue(
                    code="CATALOG_RESTRICTION_REQUIRED",
                    path=["catalog", "pairs"],
                    message=(
                        f"{prefix}reduced catalog.pairs requires an explicit "
                        "restricted counterexample marker"
                    ),
                )
            )

    return CatalogValidationReport(
        case_id=case_id,
        mode=mode,
        ok=not issues,
        actual_count=len(values),
        unique_count=len(unique_set),
        missing=missing,
        unexpected=unexpected,
        duplicates=duplicates,
        restriction_id=restriction_id,
        issues=issues,
    )


def require_valid_catalog(
    pairs: Iterable[str],
    *,
    case_id: str | None = None,
    restriction: CatalogRestriction | Mapping[str, Any] | None = None,
) -> CatalogValidationReport:
    report = validate_catalog_pairs(
        pairs, case_id=case_id, restriction=restriction
    )
    report.raise_for_errors()
    return report


def _missing_catalog_report(
    *,
    case_id: str | None,
    restriction: CatalogRestriction | Mapping[str, Any] | None,
    code: str = "CATALOG_FIELD_MISSING",
    message: str = "catalog.pairs was not found",
) -> CatalogValidationReport:
    parsed_restriction = _normalize_restriction(restriction)
    return CatalogValidationReport(
        case_id=case_id,
        mode="restricted" if parsed_restriction is not None else "ordinary",
        ok=False,
        actual_count=0,
        unique_count=0,
        restriction_id=parsed_restriction.id if parsed_restriction is not None else None,
        issues=[
            CatalogValidationIssue(
                code=code,
                path=["catalog", "pairs"],
                message=f"{_case_prefix(case_id)}{message}",
            )
        ],
    )


def _extract_catalog_pairs(source: Any) -> list[str] | None:
    if isinstance(source, str):
        source = json.loads(source)
    if hasattr(source, "catalog") and hasattr(source.catalog, "pairs"):
        return list(source.catalog.pairs)
    if isinstance(source, Mapping):
        catalog = source.get("catalog")
        if isinstance(catalog, Mapping) and "pairs" in catalog:
            pairs = catalog["pairs"]
            if isinstance(pairs, list):
                return list(pairs)
            return None
        public_input = source.get("public_input")
        if public_input is not None:
            return _extract_catalog_pairs(public_input)
        public = source.get("public")
        if public is not None:
            return _extract_catalog_pairs(public)
    return None


def validate_public_catalog(
    public: Any,
    *,
    case_id: str | None = None,
    restriction: CatalogRestriction | Mapping[str, Any] | None = None,
) -> CatalogValidationReport:
    try:
        pairs = _extract_catalog_pairs(public)
    except (TypeError, ValueError, json.JSONDecodeError):
        return _missing_catalog_report(
            case_id=case_id,
            restriction=restriction,
            code="CATALOG_FIELD_MISSING",
            message="serialized public input is not valid JSON/object with catalog.pairs",
        )
    if pairs is None:
        return _missing_catalog_report(case_id=case_id, restriction=restriction)
    return validate_catalog_pairs(pairs, case_id=case_id, restriction=restriction)


def validate_serialized_catalog(
    payload: str | Mapping[str, Any],
    *,
    case_id: str | None = None,
    restriction: CatalogRestriction | Mapping[str, Any] | None = None,
) -> CatalogValidationReport:
    return validate_public_catalog(
        payload, case_id=case_id, restriction=restriction
    )


# ---------------------------------------------------------------------------
# Independent control scenes and split isolation helpers
# ---------------------------------------------------------------------------


class V1ControlScene(StrictModel):
    id: str
    base_scene_id: str
    group_id: str
    description: str
    action: str
    goal_type: str
    conditions: dict[str, Any]
    catalog_restriction: dict[str, Any] | None = None
    guide_facts: dict[str, dict[str, bool]] = Field(default_factory=dict)
    expected: dict[str, Any]
    rationale: str


class V1ControlSceneSet(StrictModel):
    version: str
    scenes: list[V1ControlScene]
    split_plan: dict[str, list[str]]


class ControlSceneValidationIssue(StrictModel):
    code: str
    scene_id: str | None = None
    message: str


class ControlSceneValidationReport(StrictModel):
    version: str = "v1-control-scenes-validation-1"
    valid: bool = True
    scene_count: int = 0
    base_scene_count: int = 0
    canonical_base_count: int = 0
    issues: list[ControlSceneValidationIssue] = Field(default_factory=list)

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def has(self, code: str) -> bool:
        return any(issue.code == code for issue in self.issues)

    def raise_for_errors(self) -> None:
        if not self.valid:
            raise V1ControlScenesError(self)


class V1ControlScenesError(ValueError):
    def __init__(self, report: ControlSceneValidationReport) -> None:
        self.report = report
        self.issues = list(report.issues)
        first = report.issues[0] if report.issues else None
        self.code = first.code if first is not None else "CONTROL_SCENES_INVALID"
        self.message = first.message if first is not None else "invalid control scenes"
        super().__init__(f"{self.code}: {self.message}")


DEFAULT_CONTROL_SCENES_PATH = (
    Path(__file__).resolve().parent / "v1_planner_guide_scenes.json"
)


def load_control_scenes(path: Path | str | None = None) -> V1ControlSceneSet:
    target = Path(path) if path is not None else DEFAULT_CONTROL_SCENES_PATH
    return V1ControlSceneSet.model_validate(
        json.loads(target.read_text(encoding="utf-8"))
    )


_BASE_SCENE_CONDITION_KEYS = (
    "mandatory_linear",
    "detour_required",
    "repeated_queries",
)


def canonical_base_scene(scene: V1ControlScene) -> dict[str, Any]:
    """Canonical source task content independent of ids and variations.

    Derived experiments vary preference, timing, map persistence, capability
    facts and labels; those fields are excluded.  Only the underlying task
    shape (action, goal type and hard path/query regime) identifies the base
    source scene, so renaming ids or changing one variation factor cannot hide
    a linked-variant split leak.
    """
    conditions = scene.conditions or {}
    return {
        "action": scene.action,
        "goal_type": scene.goal_type,
        "mandatory_linear": conditions.get("mandatory_linear") is True,
        "detour_required": conditions.get("detour_required") is True,
        "repeated_queries": conditions.get("repeated_queries") is True,
    }


def canonical_base_scene_key(scene: V1ControlScene) -> str:
    return json.dumps(
        canonical_base_scene(scene),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def validate_control_scene_set(
    control: V1ControlSceneSet,
) -> ControlSceneValidationReport:
    issues: list[ControlSceneValidationIssue] = []

    def add(code: str, message: str, scene_id: str | None = None) -> None:
        issues.append(
            ControlSceneValidationIssue(
                code=code, scene_id=scene_id, message=message
            )
        )

    if control.version != V1_CONTROL_SCENES_VERSION:
        add(
            "SCENE_VERSION_INVALID",
            f"expected version {V1_CONTROL_SCENES_VERSION!r}, got {control.version!r}",
        )
    scene_ids = [scene.id for scene in control.scenes]
    for duplicate in sorted(
        {scene_id for scene_id in scene_ids if scene_ids.count(scene_id) > 1}
    ):
        add("SCENE_ID_DUPLICATE", f"duplicate scene id {duplicate!r}", duplicate)
    scene_by_id = {scene.id: scene for scene in control.scenes}
    try:
        from qwen_sg.v1_corpus import protected_control_identifiers

        protected = protected_control_identifiers()
    except Exception:  # noqa: BLE001 - validation remains usable standalone
        protected = {"ids": set(), "groups": set(), "bases": set()}
    for scene in control.scenes:
        if (
            scene.id in protected["ids"]
            or scene.group_id in protected["groups"]
            or scene.base_scene_id in protected["bases"]
            or str(scene.id).startswith("v1-demo-")
            or str(scene.group_id).startswith("v1-demo-isolated-")
        ):
            add(
                "SCENE_DEMONSTRATION_LEAK",
                f"scene {scene.id!r}/{scene.group_id!r} leaks a protected demonstration",
                scene.id,
            )
        for field_name in ("id", "base_scene_id", "group_id", "description", "rationale"):
            if not getattr(scene, field_name).strip():
                add(
                    "SCENE_EMPTY_FIELD",
                    f"{field_name} must be non-empty",
                    scene.id,
                )
    base_to_canonical: dict[str, set[str]] = {}
    canonical_to_bases: dict[str, set[str]] = {}
    group_to_bases: dict[str, set[str]] = {}
    canonical_by_id: dict[str, str] = {}
    for scene in control.scenes:
        canonical_key = canonical_base_scene_key(scene)
        canonical_by_id[scene.id] = canonical_key
        base_to_canonical.setdefault(scene.base_scene_id, set()).add(canonical_key)
        canonical_to_bases.setdefault(canonical_key, set()).add(scene.base_scene_id)
        group_to_bases.setdefault(scene.group_id, set()).add(scene.base_scene_id)
    for base_id, canonical_keys in sorted(base_to_canonical.items()):
        if len(canonical_keys) > 1:
            add(
                "SCENE_BASE_ID_MISMATCH",
                f"base_scene_id {base_id!r} spans multiple canonical base scenes "
                f"{sorted(canonical_keys)!r}",
            )
    for canonical_key, bases in sorted(canonical_to_bases.items()):
        if len(bases) > 1:
            add(
                "SCENE_BASE_ID_MISMATCH",
                f"canonical base scene {canonical_key!r} spans multiple "
                f"base_scene_id values {sorted(bases)!r}",
            )
    for group_id, bases in sorted(group_to_bases.items()):
        if len(bases) > 1:
            add(
                "SCENE_BASE_GROUP_MISMATCH",
                f"group_id {group_id!r} spans multiple base_scene_id values {sorted(bases)!r}",
            )
    expected_splits = {"train", "validation", "test"}
    present_splits = set(control.split_plan)
    for split_name in sorted(expected_splits - present_splits):
        add("SCENE_SPLIT_KEY_MISSING", f"split_plan missing key {split_name!r}")
    for split_name in sorted(present_splits - expected_splits):
        add("SCENE_SPLIT_KEY_UNKNOWN", f"split_plan has unknown key {split_name!r}")
    all_items: list[str] = []
    for split_name, items in sorted(control.split_plan.items()):
        for item in items:
            all_items.append(item)
            if item not in scene_by_id:
                add(
                    "SCENE_SPLIT_UNKNOWN",
                    f"split_plan[{split_name!r}] references unknown scene {item!r}",
                    item,
                )
    for duplicate in sorted(
        {item for item in all_items if all_items.count(item) > 1}
    ):
        add(
            "SCENE_SPLIT_DUPLICATE",
            f"scene {duplicate!r} appears more than once in split_plan",
            duplicate,
        )
    planned = set(all_items)
    for scene_id in scene_ids:
        if scene_id not in planned:
            add(
                "SCENE_SPLIT_MISSING",
                f"scene {scene_id!r} is absent from split_plan",
                scene_id,
            )
    known_split_plan = {
        split_name: [item for item in items if item in scene_by_id]
        for split_name, items in control.split_plan.items()
    }
    base_by_id = {scene.id: scene.base_scene_id for scene in control.scenes}
    for base_id, splits in find_group_split_leaks(
        base_by_id, known_split_plan
    ).items():
        add(
            "SCENE_BASE_SCENE_SPLIT_LEAK",
            f"derived scenes of base_scene_id {base_id!r} appear in splits {splits!r}",
        )
    for canonical_key, splits in find_group_split_leaks(
        canonical_by_id, known_split_plan
    ).items():
        add(
            "SCENE_CANONICAL_BASE_SPLIT_LEAK",
            f"derived scenes of canonical base {canonical_key!r} appear in splits {splits!r}",
        )
    return ControlSceneValidationReport(
        valid=not issues,
        scene_count=len(control.scenes),
        base_scene_count=len(base_to_canonical),
        canonical_base_count=len(canonical_to_bases),
        issues=issues,
    )


def find_group_split_leaks(
    group_by_id: Mapping[str, str],
    split_items: Mapping[str, Iterable[str]],
) -> dict[str, list[str]]:
    """Return groups whose linked items appear in more than one split."""
    group_splits: dict[str, set[str]] = {}
    for split_name, items in split_items.items():
        for item in items:
            if item not in group_by_id:
                raise KeyError(f"unknown item {item!r} in split {split_name!r}")
            group_splits.setdefault(group_by_id[item], set()).add(split_name)
    return {
        group_id: sorted(splits)
        for group_id, splits in sorted(group_splits.items())
        if len(splits) > 1
    }


__all__ = [
    "ALLOWED_BASIS",
    "CONSTRAINT_SELECT_FACTS",
    "DEFAULT_CONTROL_SCENES_PATH",
    "FACT_DESCRIPTIONS",
    "GUIDE_BY_ID",
    "GUIDE_ENTRIES",
    "GUIDE_PAIR_IDS",
    "GUIDE_SOURCES",
    "HEURISTIC_RULE_PREREQUISITES",
    "KNOWN_BENCHMARK_EVIDENCE",
    "REQUIREMENT_DESCRIPTIONS",
    "SELECTION_DEPENDENCY_DESCRIPTIONS",
    "V1_CONTROL_SCENES_VERSION",
    "V1_PLANNER_GUIDE_PROFILE_VERSION",
    "V1_PLANNER_GUIDE_RETRIEVED",
    "V1_PLANNER_GUIDE_VERSION",
    "V1_TEACHING_CASES",
    "CatalogRestriction",
    "CatalogValidationIssue",
    "CatalogValidationReport",
    "ControlSceneValidationIssue",
    "ControlSceneValidationReport",
    "GuideEntry",
    "GuideSource",
    "GuideValidationIssue",
    "GuideValidationReport",
    "TeachingValidationIssue",
    "TeachingValidationReport",
    "V1CatalogValidationError",
    "V1ControlScene",
    "V1ControlSceneSet",
    "V1ControlScenesError",
    "V1PlannerGuideError",
    "V1TeachingCase",
    "V1TeachingCasesError",
    "canonical_base_scene",
    "canonical_base_scene_key",
    "canonical_guide_json",
    "compact_guide_payload",
    "derive_requirement_facts",
    "fact_requirement_conflicts",
    "find_group_split_leaks",
    "full_guide_payload",
    "hard_violations_for",
    "load_control_scenes",
    "missing_guide_requirements",
    "preference_absence_facts",
    "require_valid_catalog",
    "requirement_facts_from_public",
    "v1_planner_guide_hash",
    "validate_catalog_pairs",
    "validate_control_scene_set",
    "validate_guide",
    "validate_guide_entries",
    "validate_public_catalog",
    "validate_serialized_catalog",
    "validate_teaching_cases",
]
