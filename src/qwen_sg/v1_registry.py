"""v1 planner profile ``iiwa_arm`` and versioned preference rules.

The v1 registry is deliberately separate from the sg-1/sg-2 capability
registry.  It contains exactly the 31 pairs of the target profile and uses
case-sensitive canonical ids ``pipeline/planner`` (including the full
``pilz_industrial_motion_planner`` pipeline name).  All metadata is static and
offline: no ROS/MoveIt process is started and availability in the main profile
means "available by experimental condition", not "measured on the robot".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from pydantic import Field

from qwen_sg.models import StrictModel

V1_REGISTRY_VERSION = "iiwa_arm_31-1.0"
V1_SOURCE_SLICE = "ros2_iiwa7 dev ad77a3c"
V1_SOURCE_FILE = "src/iiwa_config/config/moveit/ompl_planning.yaml"
V1_PREFERENCE_RULES_VERSION = "v1-preferences-1"
PREFERENCE_RULES_VERSION = V1_PREFERENCE_RULES_VERSION

PILZ = "pilz_industrial_motion_planner"
OMPL = "ompl"
CHOMP = "chomp"
STOMP = "stomp"

_MOTION_PIPELINES = (PILZ, OMPL, CHOMP, STOMP)
_GENERAL_GOALS = ("joints", "pose", "named")
_PLANNING_GOALS = ("joints", "pose", "named", "cartesian")


@dataclass(frozen=True)
class PairRecord:
    pipeline: str
    planner: str
    supported_goals: tuple[str, ...]
    distinguishing_feature: str
    prerequisites: tuple[str, ...] = ()
    allowed_profiles: tuple[str, ...] = ("normal", "slow", "compare")
    constraints: tuple[str, ...] = ()
    positive_example: str = ""
    negative_example: str = ""
    selection_dependencies: tuple[str, ...] = ()

    @property
    def pair_id(self) -> str:
        return f"{self.pipeline}/{self.planner}"


def _pair(
    pipeline: str,
    planner: str,
    goals: tuple[str, ...],
    feature: str,
    *,
    prerequisites: tuple[str, ...] = (),
    constraints: tuple[str, ...] = (),
    dependencies: tuple[str, ...] = (),
    positive: str = "",
    negative: str = "",
) -> PairRecord:
    return PairRecord(
        pipeline=pipeline,
        planner=planner,
        supported_goals=goals,
        distinguishing_feature=feature,
        prerequisites=prerequisites,
        constraints=constraints,
        selection_dependencies=dependencies,
        positive_example=positive or f"Допустимая задача типа {goals[0]} для {pipeline}/{planner}.",
        negative_example=negative
        or f"Цель несовместимого типа или недоступная пара {pipeline}/{planner}.",
    )


# The exact 31 pairs listed in openspec/changes/generate-v1-graphs/planners.md.
PAIR_RECORDS: tuple[PairRecord, ...] = (
    _pair(PILZ, "PTP", _GENERAL_GOALS, "Переход к конфигурации без требования прямой TCP.",
          prerequisites=("joint_or_pose_goal",),
          constraints=("no_mandatory_cartesian_line",)),
    _pair(PILZ, "LIN", ("pose",), "Строго прямолинейный участок TCP.",
          prerequisites=("pose_goal", "cartesian_line_required"),
          constraints=("no_detour_substitution",)),
    _pair(PILZ, "CIRC", ("circular", "pose"), "Дуга с заданным центром или промежуточной точкой.",
          prerequisites=("pose_goal", "circular_aux_ref"),
          constraints=("aux_ref_required",)),
    _pair(PILZ, "SEQUENCE", ("sequence",), "Согласованные сегменты; не склеивать через захват, ожидание или проверку.",
          prerequisites=("segments_required",),
          constraints=("segments_required", "last_blend_stop",
                       "profile_blend_requires_allowed_profile")),
    _pair(OMPL, "AnytimePathShortening", _PLANNING_GOALS,
          "Улучшение найденных путей сокращением и гибридизацией.",
          dependencies=("path_shortening", "path_shortening_support")),
    _pair(OMPL, "SBL", _PLANNING_GOALS,
          "Двунаправленный ленивый поиск, отложенные проверки.",
          dependencies=("lazy_validation", "projection")),
    _pair(OMPL, "EST", _PLANNING_GOALS,
          "Расширение дерева в менее исследованные области."),
    _pair(OMPL, "LBKPIECE", _PLANNING_GOALS,
          "Двунаправленное исследование по проекции с ленивыми проверками.",
          dependencies=("projection", "lazy_validation")),
    _pair(OMPL, "BKPIECE", _PLANNING_GOALS,
          "Двунаправленное исследование по проекции.",
          dependencies=("projection",)),
    _pair(OMPL, "KPIECE", _PLANNING_GOALS,
          "Расширение по покрытию ячеек проекции.",
          dependencies=("projection",)),
    _pair(OMPL, "RRT", _PLANNING_GOALS,
          "Базовое однонаправленное дерево поиска."),
    _pair(OMPL, "RRTConnect", _PLANNING_GOALS,
          "Быстрое соединение деревьев старта и цели."),
    _pair(OMPL, "RRTstar", _PLANNING_GOALS,
          "Улучшение стоимости найденного решения с ростом бюджета.",
          dependencies=("cost_function", "path_cost_improvement")),
    _pair(OMPL, "TRRT", _PLANNING_GOALS,
          "Переходы с учётом ландшафта стоимости.",
          dependencies=("cost_function",)),
    _pair(OMPL, "PRM", _PLANNING_GOALS,
          "Дорожная карта; выгода повторных запросов требует сохранения карты.",
          dependencies=("roadmap", "map_persistence")),
    _pair(OMPL, "PRMstar", _PLANNING_GOALS,
          "Вариант дорожной карты с асимптотической оптимизацией.",
          dependencies=("roadmap", "map_persistence", "cost_function")),
    _pair(OMPL, "FMT", _PLANNING_GOALS,
          "Пакет выборок и распространение фронта по стоимости.",
          dependencies=("cost_function", "sampling_batch_budget")),
    _pair(OMPL, "BFMT", _PLANNING_GOALS,
          "Двунаправленный вариант FMT.",
          dependencies=("cost_function", "sampling_batch_budget",
                        "goal_state_for_reverse_tree")),
    _pair(OMPL, "PDST", _PLANNING_GOALS,
          "Исследование через разбиение проецируемого пространства.",
          dependencies=("projection",)),
    _pair(OMPL, "STRIDE", _PLANNING_GOALS,
          "Оценка плотности выборок через метрическую структуру.",
          dependencies=("state_space_metric",)),
    _pair(OMPL, "BiTRRT", _PLANNING_GOALS,
          "Двунаправленный поиск с переходами по стоимости.",
          dependencies=("cost_function", "goal_state_for_reverse_tree")),
    _pair(OMPL, "LBTRRT", _PLANNING_GOALS,
          "Компромисс качества пути и поиска через нижнюю оценку.",
          dependencies=("cost_function",)),
    _pair(OMPL, "BiEST", _PLANNING_GOALS,
          "Двунаправленное расширение EST.",
          dependencies=("goal_state_for_reverse_tree",)),
    _pair(OMPL, "ProjEST", _PLANNING_GOALS,
          "EST с оценкой плотности в проекции.",
          dependencies=("projection",)),
    _pair(OMPL, "LazyPRM", _PLANNING_GOALS,
          "Дорожная карта с отложенной проверкой рёбер.",
          dependencies=("roadmap", "map_persistence", "lazy_validation")),
    _pair(OMPL, "LazyPRMstar", _PLANNING_GOALS,
          "Ленивые проверки и асимптотическая оптимизация карты.",
          dependencies=("roadmap", "map_persistence", "lazy_validation", "cost_function")),
    _pair(OMPL, "SPARS", _PLANNING_GOALS,
          "Разреженная дорожная карта, приближённое качество.",
          dependencies=("roadmap", "cost_function")),
    _pair(OMPL, "SPARStwo", _PLANNING_GOALS,
          "Вариант разреженной карты с иной организацией построения.",
          dependencies=("roadmap", "cost_function")),
    _pair(OMPL, "LazyRRT", _PLANNING_GOALS,
          "Дерево с отложенной проверкой пути.",
          dependencies=("lazy_validation",)),
    _pair(CHOMP, "CHOMP", _PLANNING_GOALS,
          "Градиентная оптимизация гладкости и обхода препятствий.",
          prerequisites=("initial_trajectory_required",),
          dependencies=("cost_function", "initial_trajectory")),
    _pair(STOMP, "STOMP", _PLANNING_GOALS,
          "Стохастическая оптимизация траектории.",
          prerequisites=("initial_trajectory_required",),
          dependencies=("cost_function", "initial_trajectory", "iteration_budget")),
)

PAIR_REGISTRY: dict[str, PairRecord] = {pair.pair_id: pair for pair in PAIR_RECORDS}
V1_PAIR_IDS: tuple[str, ...] = tuple(pair.pair_id for pair in PAIR_RECORDS)
V1_PAIR_SET: frozenset[str] = frozenset(V1_PAIR_IDS)
PAIR_IDS = V1_PAIR_IDS
assert len(V1_PAIR_IDS) == 31
assert len(V1_PAIR_SET) == 31
# Immutable canonical target profile used to detect substitutions (for example
# ompl/TRRT -> ompl/Thunder) even if module data is monkeypatched in tests.
EXPECTED_V1_PAIR_IDS: tuple[str, ...] = tuple(V1_PAIR_IDS)
EXPECTED_V1_PAIR_SET: frozenset[str] = frozenset(EXPECTED_V1_PAIR_IDS)

# The old sg-2 benchmark list is intentionally not touched: it contains
# different OMPL names (AORRTC, CForest, InformedRRTstar, Lightning,
# RRTXstatic, RRTsharp, Thunder).
_LEGACY_SG2_ONLY_OMPL = frozenset(
    {
        "ompl/AORRTC",
        "ompl/CForest",
        "ompl/InformedRRTstar",
        "ompl/Lightning",
        "ompl/RRTXstatic",
        "ompl/RRTsharp",
        "ompl/Thunder",
    }
)

GOAL_TYPES: tuple[str, ...] = (
    "joints",
    "named",
    "pose",
    "relative",
    "cartesian",
    "circular",
    "sequence",
)
REGISTRY_GOAL_TYPES: tuple[str, ...] = (
    "joints",
    "named",
    "pose",
    "cartesian",
    "circular",
    "sequence",
)
SEGMENT_MOTIONS = ("ptp", "lin", "circ")
SEGMENT_GOALS = ("joints", "pose")
BLEND_MODES = ("stop", "profile")


class RegistryIssue(StrictModel):
    code: str
    path: list[str | int] = Field(default_factory=list)
    message: str


class PairSetComparison(StrictModel):
    version: str = V1_REGISTRY_VERSION
    expected_count: int = 31
    actual_count: int = 0
    exact: bool = False
    matching: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    unexpected: list[str] = Field(default_factory=list)
    duplicates: list[str] = Field(default_factory=list)


def compare_v1_pair_set(pairs: Iterable[str]) -> PairSetComparison:
    """Compare the exact case-sensitive pair set, not only its size."""
    values = list(pairs)
    seen: set[str] = set()
    duplicates: list[str] = []
    valid: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.append(value)
            continue
        seen.add(value)
        valid.add(value)
    expected = set(EXPECTED_V1_PAIR_SET)
    matching = sorted(expected & valid)
    missing = sorted(expected - valid)
    unexpected = sorted(valid - expected)
    return PairSetComparison(
        actual_count=len(valid),
        exact=(not missing and not unexpected and not duplicates and len(valid) == 31),
        matching=matching,
        missing=missing,
        unexpected=unexpected,
        duplicates=sorted(set(duplicates)),
    )


def pair_record(pair_id: str) -> PairRecord | None:
    return PAIR_REGISTRY.get(pair_id)


def pair_supports_goal_type(
    pair_id: str,
    goal_type: str,
    *,
    profile_permission_relative: bool = False,
) -> tuple[bool, list[str]]:
    """Hard compatibility filter for a (pair, goal_type) combination."""
    record = PAIR_REGISTRY.get(pair_id)
    if record is None:
        return False, ["unknown_pair"]
    if goal_type == "relative":
        if not profile_permission_relative:
            return False, ["relative_requires_explicit_profile_permission"]
        if "pose" in record.supported_goals:
            return True, []
        return False, ["relative_requires_pose_capable_pair"]
    if goal_type not in REGISTRY_GOAL_TYPES:
        return False, ["unknown_goal_type"]
    if goal_type in record.supported_goals:
        # Pilz LIN explicitly requires pose and must not be used with joints;
        # PTP/CIRC etc. already declare exact supported goals above.
        return True, []
    return False, ["goal_type_not_supported"]


def validate_segment_for_pair(
    segment: Mapping[str, Any],
    pair_id: str,
    *,
    profile_permissions: Iterable[str] = (),
) -> list[RegistryIssue]:
    issues: list[RegistryIssue] = []
    record = PAIR_REGISTRY.get(pair_id)
    if record is None:
        return [RegistryIssue(code="UNKNOWN_PAIR", message=f"unknown pair {pair_id!r}")]
    motion = segment.get("motion")
    goal_type = segment.get("goal_type")
    blend = segment.get("blend")
    aux_ref = segment.get("aux_ref")
    if motion not in SEGMENT_MOTIONS:
        issues.append(RegistryIssue(code="INVALID_SEGMENT_MOTION", path=["motion"],
                                    message=f"unsupported segment motion {motion!r}"))
    if goal_type not in SEGMENT_GOALS:
        issues.append(RegistryIssue(code="INVALID_SEGMENT_GOAL", path=["goal_type"],
                                    message="segment goal_type must be joints or pose"))
    if blend not in BLEND_MODES:
        issues.append(RegistryIssue(code="INVALID_SEGMENT_BLEND", path=["blend"],
                                    message="segment blend must be stop or profile"))
    if motion == "ptp":
        if pair_id != f"{PILZ}/SEQUENCE":
            issues.append(RegistryIssue(code="SEGMENT_REQUIRES_SEQUENCE", path=["motion"],
                                        message="ptp segment is only valid inside Pilz SEQUENCE"))
        if goal_type not in ("joints", "pose"):
            issues.append(RegistryIssue(code="PTP_SEGMENT_GOAL", path=["goal_type"],
                                        message="ptp segment requires joints or pose"))
        if aux_ref is not None:
            issues.append(RegistryIssue(code="AUX_REF_FORBIDDEN", path=["aux_ref"],
                                        message="aux_ref is forbidden for ptp segment"))
    elif motion == "lin":
        if pair_id != f"{PILZ}/SEQUENCE":
            issues.append(RegistryIssue(code="SEGMENT_REQUIRES_SEQUENCE", path=["motion"],
                                        message="lin segment is only valid inside Pilz SEQUENCE"))
        if goal_type != "pose":
            issues.append(RegistryIssue(code="LIN_SEGMENT_REQUIRES_POSE", path=["goal_type"],
                                        message="lin segment requires pose"))
        if aux_ref is not None:
            issues.append(RegistryIssue(code="AUX_REF_FORBIDDEN", path=["aux_ref"],
                                        message="aux_ref is forbidden for lin segment"))
    elif motion == "circ":
        if pair_id != f"{PILZ}/SEQUENCE":
            issues.append(RegistryIssue(code="SEGMENT_REQUIRES_SEQUENCE", path=["motion"],
                                        message="circ segment is only valid inside Pilz SEQUENCE"))
        if goal_type != "pose":
            issues.append(RegistryIssue(code="CIRC_SEGMENT_REQUIRES_POSE", path=["goal_type"],
                                        message="circ segment requires pose"))
        if aux_ref is None:
            issues.append(RegistryIssue(code="CIRC_SEGMENT_AUX_REQUIRED", path=["aux_ref"],
                                        message="circ segment requires center/mid aux_ref"))
    if blend == "profile" and "profile" not in profile_permissions:
        issues.append(RegistryIssue(code="BLEND_PROFILE_NOT_ALLOWED", path=["blend"],
                                    message="blend:profile requires an allowed profile"))
    return issues


def validate_motion_contract(
    *,
    pair_id: str,
    goal_type: str,
    profile: str | None = None,
    aux_ref: str | None = None,
    segments: list[Mapping[str, Any]] | None = None,
    profile_permissions: Iterable[str] = ("normal", "slow", "compare"),
    explicit_relative_permission: bool = False,
    direct_required: bool = False,
    detour_used: bool = False,
    available_pairs: Iterable[str] | None = None,
) -> list[RegistryIssue]:
    """Validate the v1 narrower motion contract from planners.md."""
    issues: list[RegistryIssue] = []
    perms = tuple(profile_permissions)
    if available_pairs is not None and pair_id not in set(available_pairs):
        issues.append(RegistryIssue(code="PAIR_UNAVAILABLE", path=["planner"],
                                    message=f"pair {pair_id!r} is not available in catalog"))
    if pair_id not in PAIR_REGISTRY:
        issues.append(RegistryIssue(code="UNKNOWN_PAIR", path=["planner"],
                                    message=f"pair {pair_id!r} is not in iiwa_arm profile"))
        return issues
    record = PAIR_REGISTRY[pair_id]
    if goal_type not in GOAL_TYPES:
        issues.append(RegistryIssue(code="UNKNOWN_GOAL_TYPE", path=["goal_type"],
                                    message=f"unknown goal_type {goal_type!r}"))
        return issues
    if goal_type == "relative":
        if not explicit_relative_permission:
            issues.append(RegistryIssue(code="RELATIVE_NOT_PERMITTED", path=["goal_type"],
                                        message="relative goal requires explicit profile permission"))
        if "pose" not in record.supported_goals:
            issues.append(RegistryIssue(code="RELATIVE_REQUIRES_POSE", path=["planner"],
                                        message="relative goal requires a pose-capable pair"))
    elif goal_type not in record.supported_goals:
        issues.append(RegistryIssue(code="GOAL_TYPE_INCOMPATIBLE", path=["goal_type"],
                                    message=f"pair {pair_id!r} does not support {goal_type!r}"))
    if profile is not None and profile not in record.allowed_profiles and profile not in perms:
        issues.append(RegistryIssue(code="PROFILE_NOT_ALLOWED", path=["profile"],
                                    message=f"profile {profile!r} is not allowed for {pair_id!r}"))
    if pair_id == f"{PILZ}/SEQUENCE":
        if goal_type != "sequence":
            issues.append(RegistryIssue(code="SEQUENCE_REQUIRES_SEQUENCE_GOAL", path=["goal_type"],
                                        message="Pilz SEQUENCE requires goal_type sequence"))
        if not segments:
            issues.append(RegistryIssue(code="SEQUENCE_SEGMENTS_REQUIRED", path=["segments"],
                                        message="Pilz SEQUENCE requires non-empty segments"))
        else:
            if segments[-1].get("blend") != "stop":
                issues.append(RegistryIssue(code="SEQUENCE_LAST_BOUNDARY_STOP",
                                            path=["segments", len(segments) - 1, "blend"],
                                            message="last sequence segment must stop"))
            for index, segment in enumerate(segments):
                seg_issues = validate_segment_for_pair(segment, pair_id, profile_permissions=perms)
                for item in seg_issues:
                    issues.append(
                        RegistryIssue(
                            code=item.code,
                            path=["segments", index, *item.path],
                            message=item.message,
                        )
                    )
            if any(seg.get("goal_type") == "sequence" for seg in segments):
                issues.append(RegistryIssue(code="NESTED_SEQUENCE_FORBIDDEN", path=["segments"],
                                            message="nested sequences are forbidden"))
    else:
        if segments:
            issues.append(RegistryIssue(code="SEGMENTS_FORBIDDEN", path=["segments"],
                                        message="segments are only valid for Pilz SEQUENCE"))
        if aux_ref is not None and pair_id != f"{PILZ}/CIRC":
            issues.append(RegistryIssue(code="AUX_REF_FORBIDDEN", path=["aux_ref"],
                                        message="aux_ref is only valid for CIRC or circ segment"))
    if pair_id == f"{PILZ}/CIRC":
        if goal_type not in ("circular", "pose"):
            issues.append(RegistryIssue(code="CIRC_GOAL_INCOMPATIBLE", path=["goal_type"],
                                        message="CIRC requires circular or pose"))
        if aux_ref is None:
            issues.append(RegistryIssue(code="CIRC_AUX_REQUIRED", path=["aux_ref"],
                                        message="CIRC requires one aux_ref (center or mid)"))
    if direct_required and pair_id == f"{PILZ}/LIN" and detour_used:
        issues.append(RegistryIssue(code="DIRECT_PROPERTY_CHANGED", path=["motion"],
                                    message="mandatory linear segment cannot be replaced by detour"))
    if direct_required and goal_type in ("circular", "sequence") and pair_id.startswith(f"{OMPL}/"):
        issues.append(RegistryIssue(code="DIRECT_PROPERTY_CHANGED", path=["motion"],
                                    message="mandatory Cartesian/linear property cannot be changed"))
    # Do not invent dependencies not declared for the pair.
    return issues


# ---------------------------------------------------------------------------
# Preference rules (versioned heuristics, not measurements)
# ---------------------------------------------------------------------------

PREFERENCE_RULES: tuple[dict[str, Any], ...] = (
    {
        "id": "free_transition_ptp",
        "version": V1_PREFERENCE_RULES_VERSION,
        "source": "openspec:planners.md#Разметка без измерений",
        "description": "свободный переход без предписанной формы и без иных предпочтений — PTP",
        "recommended": (f"{PILZ}/PTP",),
    },
    {
        "id": "fast_detour_rrtconnect",
        "version": V1_PREFERENCE_RULES_VERSION,
        "source": "openspec:planners.md#Разметка без измерений",
        "description": "требуется обход, приоритет — быстро получить допустимый путь — RRTConnect",
        "recommended": (f"{OMPL}/RRTConnect",),
    },
    {
        "id": "cost_improvement_rrtstar",
        "version": V1_PREFERENCE_RULES_VERSION,
        "source": "openspec:planners.md#Разметка без измерений",
        "description": "приоритет — улучшение стоимости при достаточном времени, одиночный запрос — RRTstar",
        "recommended": (f"{OMPL}/RRTstar",),
    },
    {
        "id": "repeated_query_map",
        "version": V1_PREFERENCE_RULES_VERSION,
        "source": "openspec:planners.md#Разметка без измерений",
        "description": "повторные запросы на неизменной сцене с сохранением карты — PRM/PRMstar/LazyPRM/LazyPRMstar",
        "recommended": (
            f"{OMPL}/PRM",
            f"{OMPL}/PRMstar",
            f"{OMPL}/LazyPRM",
            f"{OMPL}/LazyPRMstar",
        ),
    },
)
PREFERENCE_RULES_BY_ID = {rule["id"]: rule for rule in PREFERENCE_RULES}


class PlannerSelection(StrictModel):
    version: str = V1_REGISTRY_VERSION
    rule_version: str = V1_PREFERENCE_RULES_VERSION
    available_pairs: list[str] = Field(default_factory=list)
    admissible_pairs: list[str] = Field(default_factory=list)
    rejected_pairs: dict[str, list[str]] = Field(default_factory=dict)
    preferred_pairs: list[str] = Field(default_factory=list)
    preference_determined: bool = False
    matched_rules: list[str] = Field(default_factory=list)
    rule_sources: list[str] = Field(default_factory=list)
    preference_basis: str = "constraint"
    lazy_planners_highlighted: list[str] = Field(default_factory=list)
    mandatory_requirements: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# Actions that require a strictly linear TCP segment in the narrow v1
# profile.  A catalog ``requirements.linear`` may add more; it can never remove
# the default mandatory descent/lift/lower semantics for these actions.
DEFAULT_LINEAR_ACTIONS = frozenset({"descend", "lift", "lower"})

# Mapping from public capability facts to registry dependency tokens.  The
# guide's requirements use the same capability vocabulary; consistency is
# enforced by regression tests in tests/test_v1_planner_guide.py.
CAPABILITY_DEPENDENCY_KEYS: dict[str, str] = {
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
_DEPENDENCY_ARG_ISSUE: dict[str, tuple[str, str]] = {
    "projection": ("projection_available", "projection_unavailable"),
    "state_space_metric": ("state_space_metric", "state_space_metric_unavailable"),
    "cost_function": ("cost_function_available", "cost_function_unavailable"),
    "initial_trajectory": ("initial_trajectory_available", "initial_trajectory_required"),
    "path_shortening_support": (
        "path_shortening_support_available", "path_shortening_support_unavailable"
    ),
    "sampling_batch_budget": (
        "sampling_batch_budget_available", "sampling_batch_budget_unavailable"
    ),
    "goal_state_for_reverse_tree": (
        "reverse_goal_available", "reverse_goal_unavailable"
    ),
    "iteration_budget": ("iteration_budget_available", "iteration_budget_unavailable"),
    "lazy_validation": ("lazy_validation_allowed", "lazy_validation_unavailable"),
}
PROJECTION_DEPENDENCY_PAIRS: frozenset[str] = frozenset(
    pair.pair_id for pair in PAIR_RECORDS if "projection" in pair.selection_dependencies
)
METRIC_DEPENDENCY_PAIRS: frozenset[str] = frozenset(
    pair.pair_id
    for pair in PAIR_RECORDS
    if "state_space_metric" in pair.selection_dependencies
)


def planner_capability_requirements(pair_id: str) -> tuple[str, ...]:
    record = PAIR_REGISTRY.get(pair_id)
    if record is None:
        return ()
    return tuple(
        dependency
        for dependency in record.selection_dependencies
        if dependency in _DEPENDENCY_ARG_ISSUE
    )


def validate_planner_capabilities(
    pair_id: str,
    *,
    projection_available: bool | None = None,
    state_space_metric: bool | None = None,
    cost_function_available: bool | None = None,
    initial_trajectory_available: bool | None = None,
    path_shortening_support_available: bool | None = None,
    sampling_batch_budget_available: bool | None = None,
    reverse_goal_available: bool | None = None,
    iteration_budget_available: bool | None = None,
    lazy_validation_allowed: bool | None = None,
) -> list[RegistryIssue]:
    """Reject a pair when an explicitly required public capability is false.

    ``None`` means the caller did not provide the fact (legacy behaviour);
    new public inputs with ``planning_capabilities`` pass explicit booleans
    where unknown maps to ``False`` and therefore does not confirm a capability.
    """
    values = {
        "projection_available": projection_available,
        "state_space_metric": state_space_metric,
        "cost_function_available": cost_function_available,
        "initial_trajectory_available": initial_trajectory_available,
        "path_shortening_support_available": path_shortening_support_available,
        "sampling_batch_budget_available": sampling_batch_budget_available,
        "reverse_goal_available": reverse_goal_available,
        "iteration_budget_available": iteration_budget_available,
        "lazy_validation_allowed": lazy_validation_allowed,
    }
    issues: list[RegistryIssue] = []
    for dependency in planner_capability_requirements(pair_id):
        arg_name, code = _DEPENDENCY_ARG_ISSUE[dependency]
        if values.get(arg_name) is False:
            issues.append(
                RegistryIssue(
                    code=code,
                    path=["planner"],
                    message=(
                        f"pair {pair_id!r} requires capability {dependency!r} "
                        "which is publicly unavailable"
                    ),
                )
            )
    return issues


def selection_kwargs_from_public(public: Any) -> dict[str, Any]:
    """Derive versioned selection facts from a public input.

    Missing optional blocks preserve legacy behaviour (unknown keys omitted).
    When a block is present, only explicit ``True`` confirms a capability;
    ``unknown`` maps to ``False`` and cannot justify a pair or preference.
    """
    kwargs: dict[str, Any] = {}
    requirements = getattr(public, "requirements", None)
    catalog = getattr(public, "catalog", None)
    facts = getattr(requirements, "planning_facts", None)
    capabilities = getattr(catalog, "planning_capabilities", None)
    if facts is not None:
        kwargs.update(
            {
                "sufficient_time": facts.sufficient_time is True,
                "single_query": facts.single_query is True,
                "repeated_queries": facts.repeated_queries is True,
                "same_scene": facts.same_scene is True,
                "expensive_validation_checks": facts.expensive_validation_checks is True,
                "detour_required": facts.detour_required is True,
            }
        )
    if capabilities is not None:
        kwargs.update(
            {
                "projection_available": capabilities.projection_available is True,
                "state_space_metric": capabilities.state_space_metric is True,
                "cost_function_available": capabilities.cost_function_available is True,
                "initial_trajectory_available": (
                    capabilities.initial_trajectory_available is True
                ),
                "map_persistence_available": (
                    capabilities.map_persistence_available is True
                ),
                "path_shortening_support": (
                    capabilities.path_shortening_support is True
                ),
                "sampling_batch_budget": capabilities.sampling_batch_budget is True,
                "reverse_goal_available": capabilities.reverse_goal_available is True,
                "iteration_budget_available": (
                    capabilities.iteration_budget_available is True
                ),
                "lazy_validation_allowed": capabilities.lazy_validation_allowed is True,
            }
        )
    return kwargs


def _canonical_pairs_value(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [str(value)]
    return [str(item) for item in value]


def select_planners(
    *,
    action: str,
    goal_type: str,
    available_pairs: Iterable[str],
    mandatory_linear: bool = False,
    requirements: Mapping[str, Any] | None = None,
    relation_direct: bool | None = None,
    relation_detour: bool | None = None,
    preference: str | None = None,
    detour_required: bool = False,
    sufficient_time: bool = False,
    single_query: bool = True,
    repeated_queries: bool = False,
    same_scene: bool = False,
    map_persistence: bool = False,
    expensive_validation_checks: bool = False,
    explicit_relative_permission: bool = False,
    has_initial_trajectory: bool | None = None,
    profile: str | None = None,
    profile_permissions: Iterable[str] = ("normal", "slow", "compare"),
    projection_available: bool | None = None,
    projection_or_default_projection: bool | None = None,
    state_space_metric: bool | None = None,
    cost_function_available: bool | None = None,
    cost_function: bool | None = None,
    initial_trajectory_available: bool | None = None,
    initial_trajectory: bool | None = None,
    map_persistence_available: bool | None = None,
    path_shortening_support: bool | None = None,
    sampling_batch_budget: bool | None = None,
    reverse_goal_available: bool | None = None,
    iteration_budget_available: bool | None = None,
    lazy_validation_allowed: bool | None = None,
) -> PlannerSelection:
    """Filter admissible pairs and apply all matching versioned rules.

    Rules are heuristics, not measurements.  All matched rules are equal and
    their recommendations are unioned after hard filtering.  If no rule
    matches or all recommended pairs are filtered out, preference is
    undetermined (excluded from the preference denominator).
    """
    if projection_available is None and projection_or_default_projection is not None:
        projection_available = projection_or_default_projection
    if cost_function_available is None and cost_function is not None:
        cost_function_available = cost_function
    if initial_trajectory_available is None and initial_trajectory is not None:
        initial_trajectory_available = initial_trajectory
    if initial_trajectory_available is not None:
        has_initial_trajectory = initial_trajectory_available
    if map_persistence_available is not None:
        effective_map_persistence = map_persistence_available is True
    else:
        effective_map_persistence = bool(map_persistence)
    available = sorted(set(_canonical_pairs_value(available_pairs)))
    req = dict(requirements or {})
    linear_actions: set[str] = set(DEFAULT_LINEAR_ACTIONS)
    for item in req.get("linear") or []:
        linear_actions.add(str(item))
    mandatory = bool(mandatory_linear or action in linear_actions)
    preferred_hint = preference or (str(req.get("preference")) if req.get("preference") is not None else None)
    mandatory_requirements: list[str] = []
    if mandatory:
        mandatory_requirements.append("strict_linear")
    admissible: list[str] = []
    rejected: dict[str, list[str]] = {}
    for pair_id in available:
        reasons: list[str] = []
        if pair_id not in PAIR_REGISTRY:
            reasons.append("unknown_pair")
        else:
            record = PAIR_REGISTRY[pair_id]
            ok, why = pair_supports_goal_type(
                pair_id,
                goal_type,
                profile_permission_relative=explicit_relative_permission,
            )
            if not ok:
                reasons.extend(why)
            if mandatory:
                if goal_type == "pose" and pair_id == f"{PILZ}/LIN":
                    pass
                else:
                    reasons.append("mandatory_linear_requires_pilz_lin")
            if pair_id in {f"{CHOMP}/CHOMP", f"{STOMP}/STOMP"} and has_initial_trajectory is False:
                reasons.append("initial_trajectory_required")
            if (
                pair_id == f"{PILZ}/SEQUENCE"
                and goal_type != "sequence"
            ):
                reasons.append("sequence_requires_sequence_goal")
            if (
                goal_type == "sequence"
                and pair_id != f"{PILZ}/SEQUENCE"
            ):
                reasons.append("sequence_requires_pilz_sequence")
            if goal_type == "circular" and pair_id != f"{PILZ}/CIRC":
                reasons.append("circular_requires_pilz_circ")
            if profile is not None and profile not in record.allowed_profiles and profile not in tuple(profile_permissions):
                reasons.append("profile_not_allowed")
            for capability_issue in validate_planner_capabilities(
                pair_id,
                projection_available=projection_available,
                state_space_metric=state_space_metric,
                cost_function_available=cost_function_available,
                initial_trajectory_available=initial_trajectory_available,
                path_shortening_support_available=path_shortening_support,
                sampling_batch_budget_available=sampling_batch_budget,
                reverse_goal_available=reverse_goal_available,
                iteration_budget_available=iteration_budget_available,
                lazy_validation_allowed=lazy_validation_allowed,
            ):
                reasons.append(capability_issue.code)
            detour = bool(detour_required or (relation_detour is True and relation_direct is False))
            if detour and record.pipeline == PILZ:
                reasons.append("detour_requires_sampling_or_optimization_planner")
            # A free (non-detour) transition keeps all compatible pairs and
            # preference decides whether PTP or another admissible pair wins.
        if reasons:
            rejected[pair_id] = sorted(set(reasons))
        else:
            admissible.append(pair_id)

    matched: list[str] = []
    recommended: list[str] = []
    sources: list[str] = []
    basis = "constraint"
    detour = bool(detour_required or (relation_detour is True and relation_direct is False))
    pref_text = (preferred_hint or "").casefold()
    free_transition = not mandatory and goal_type in {"joints", "pose", "named"} and not detour
    if free_transition and not any(
        key in pref_text for key in ("cost", "дешев", "стоим", "rrtstar", "map")
    ):
        rule = PREFERENCE_RULES_BY_ID["free_transition_ptp"]
        matched.append(rule["id"])
        recommended.extend(rule["recommended"])
        sources.append(f"{rule['source']}@{rule['version']}")
        basis = "heuristic"
    if detour and any(
        token in pref_text
        for token in ("fast", "быстр", "feasible_detour", "detour", "максимально быстр")
    ):
        rule = PREFERENCE_RULES_BY_ID["fast_detour_rrtconnect"]
        matched.append(rule["id"])
        recommended.extend(rule["recommended"])
        sources.append(f"{rule['source']}@{rule['version']}")
        basis = "heuristic"
    if (
        any(token in pref_text for token in ("cost", "стоим", "качеств", "rrtstar", "minimize"))
        and sufficient_time
        and single_query
        and cost_function_available is not False
    ):
        rule = PREFERENCE_RULES_BY_ID["cost_improvement_rrtstar"]
        matched.append(rule["id"])
        recommended.extend(rule["recommended"])
        sources.append(f"{rule['source']}@{rule['version']}")
        basis = "heuristic"
    if repeated_queries and same_scene and effective_map_persistence:
        rule = PREFERENCE_RULES_BY_ID["repeated_query_map"]
        matched.append(rule["id"])
        recommended.extend(rule["recommended"])
        sources.append(f"{rule['source']}@{rule['version']}")
        basis = "heuristic"

    lazy_highlight: list[str] = []
    if expensive_validation_checks and "repeated_query_map" in matched:
        lazy_highlight = sorted(
            {f"{OMPL}/LazyPRM", f"{OMPL}/LazyPRMstar"} & set(admissible)
        )
    admissible_set = set(admissible)
    preferred = sorted({pair for pair in recommended if pair in admissible_set})
    determined = bool(preferred)
    if not determined:
        notes = ["preference_undetermined"]
    else:
        notes = []
    if expensive_validation_checks and "repeated_query_map" in matched and not lazy_highlight:
        notes.append("lazy_variants_unavailable")
    if not admissible:
        notes.append("no_admissible_pairs")
    return PlannerSelection(
        available_pairs=available,
        admissible_pairs=sorted(admissible),
        rejected_pairs=rejected,
        preferred_pairs=preferred,
        preference_determined=determined,
        matched_rules=matched,
        rule_sources=sources,
        preference_basis=basis,
        lazy_planners_highlighted=lazy_highlight,
        mandatory_requirements=mandatory_requirements,
        notes=notes,
    )


def pair_evidence(pair_id: str) -> dict[str, Any]:
    """Return versioned source metadata for a pair (never a measured claim)."""
    record = PAIR_REGISTRY.get(pair_id)
    if record is None:
        raise KeyError(pair_id)
    return {
        "pair_id": pair_id,
        "source": V1_SOURCE_SLICE,
        "source_file": V1_SOURCE_FILE,
        "registry_version": V1_REGISTRY_VERSION,
        "availability": "available_by_experimental_condition",
        "not_measured_on_installation": True,
        "supported_goals": list(record.supported_goals),
        "prerequisites": list(record.prerequisites),
        "allowed_profiles": list(record.allowed_profiles),
        "constraints": list(record.constraints),
        "positive_example": record.positive_example,
        "negative_example": record.negative_example,
        "selection_dependencies": list(record.selection_dependencies),
        "distinguishing_feature": record.distinguishing_feature,
    }


def all_pair_evidence() -> list[dict[str, Any]]:
    return [pair_evidence(pair_id) for pair_id in V1_PAIR_IDS]


__all__ = [
    "BLEND_MODES",
    "CHOMP",
    "DEFAULT_LINEAR_ACTIONS",
    "EXPECTED_V1_PAIR_IDS",
    "EXPECTED_V1_PAIR_SET",
    "GOAL_TYPES",
    "OMPL",
    "PAIR_IDS",
    "PAIR_RECORDS",
    "PAIR_REGISTRY",
    "PILZ",
    "PROJECTION_DEPENDENCY_PAIRS",
    "METRIC_DEPENDENCY_PAIRS",
    "CAPABILITY_DEPENDENCY_KEYS",
    "PREFERENCE_RULES",
    "PREFERENCE_RULES_BY_ID",
    "PREFERENCE_RULES_VERSION",
    "PairRecord",
    "PairSetComparison",
    "PlannerSelection",
    "RegistryIssue",
    "SEGMENT_GOALS",
    "SEGMENT_MOTIONS",
    "V1_PAIR_IDS",
    "V1_PAIR_SET",
    "V1_PREFERENCE_RULES_VERSION",
    "V1_REGISTRY_VERSION",
    "V1_SOURCE_FILE",
    "V1_SOURCE_SLICE",
    "STOMP",
    "all_pair_evidence",
    "compare_v1_pair_set",
    "pair_evidence",
    "pair_record",
    "pair_supports_goal_type",
    "planner_capability_requirements",
    "selection_kwargs_from_public",
    "select_planners",
    "validate_motion_contract",
    "validate_planner_capabilities",
    "validate_segment_for_pair",
]
