"""Deterministic task/catalog and continuation compatibility checks for v1.

Runs before ``program`` is allowed to start.  It complements the independent
``task_check`` role for free-text wording by checking the operation family,
public catalog actions/goals and tool-change preconditions structurally.  It
preserves legitimate ``blocked`` and ``clarification_required`` tasks (missing
capabilities, unavailable pairs, ambiguous targets) and only rejects tasks
whose requested effect contradicts the catalog or continuation progress.
"""

from __future__ import annotations

import re

from pydantic import Field

from qwen_sg.models import StrictModel
from qwen_sg.v1_catalog import get_vocabulary, parse_fact_text
from qwen_sg.v1_models import V1PublicCase
from qwen_sg.v1_task_semantics import requested_effects

_EFFECT_ACTIONS: dict[str, tuple[str, ...]] = {
    "handover": ("request_handover", "handover", "release_to_human"),
    "mark": ("mark_point",),
    "scan": ("scan_label",),
    "dispense": ("dispense_path",),
    "apply": ("apply_tool",),
    "transfer": ("transfer", "place_part", "approach"),
}
_SEMANTIC_FAMILY = {
    "pick_place": "transfer",
    "simple_placement": "transfer",
    "transfer": "transfer",
    "handover": "handover",
    "tool_use": "tool_use",
    "composite": "composite",
    "servo": "servo",
    "trajectory": "trajectory",
    "control": "control",
    "parallel": "parallel",
}


class TaskCompatibilityIssue(StrictModel):
    code: str
    path: list[str | int] = Field(default_factory=list)
    message: str
    evidence: str | None = None


class V1TaskCompatibilityReport(StrictModel):
    version: str = "v1-task-compat-3"
    ok: bool = True
    checked_effects: list[str] = Field(default_factory=list)
    requested_family: str = "transfer"
    allowed_family: str | None = None
    matched_actions: list[str] = Field(default_factory=list)
    matched_goals: list[str] = Field(default_factory=list)
    confirmed_changes: list[str] = Field(default_factory=list)
    installed_confirmed: list[str] = Field(default_factory=list)
    required_tool_changes: list[str] = Field(default_factory=list)
    change_permitted: dict[str, bool] = Field(default_factory=dict)
    continuation_checked: bool = False
    issues: list[TaskCompatibilityIssue] = Field(default_factory=list)


def _norm(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _requested_effects(instruction: str) -> list[str]:
    return requested_effects(instruction)


def _requested_family(public: V1PublicCase, effects: list[str]) -> str:
    from qwen_sg.v1_planner import analyze_v1_public

    analyzed = _SEMANTIC_FAMILY.get(str(analyze_v1_public(public)["family"]), "transfer")
    if "handover" in effects:
        return "handover"
    if "transfer" in effects and "mark" in effects:
        return "composite"
    if "mark" in effects or "scan" in effects or "dispense" in effects or "apply" in effects:
        return "tool_use"
    return analyzed


def _goal_matches_effect(
    public: V1PublicCase, effect: str, *, explicit_zone: str | None
) -> list[str]:
    purposes = {
        "transfer": {"transfer", "place_part"},
        "handover": {"transfer", "handover"},
    }.get(effect)
    if purposes is None:
        return []
    matched: list[str] = []
    for ref, entry in sorted(public.catalog.goals.items()):
        goal_type, target, purpose = entry
        del goal_type
        if purpose not in purposes:
            continue
        if explicit_zone is not None and target != explicit_zone:
            continue
        matched.append(ref)
    return matched


def _normalize_family(value: str | None) -> str | None:
    if not value:
        return None
    return _SEMANTIC_FAMILY.get(value, value)


def _consistency_zone_tokens(instruction: str, zone_ids: set[str]) -> tuple[str | None, str | None]:
    """Extract explicit source/destination zone tokens from public wording."""
    text = instruction.replace("ё", "е").replace("Ё", "Е")
    source: str | None = None
    target: str | None = None
    lower_map = {zone.casefold(): zone for zone in zone_ids}

    def resolve(token: str) -> str:
        cleaned = token.rstrip(".,;:!?")
        return lower_map.get(cleaned.casefold(), cleaned)

    source_patterns = (
        r"(?:из|от|со)\s+зон[ыа]\s+([A-Za-z][A-Za-z0-9_.-]*)",
        r"from\s+zone\s+([A-Za-z][A-Za-z0-9_.-]*)",
    )
    target_patterns = (
        r"(?:в|во|на)\s+зон[уеа]\s+([A-Za-z][A-Za-z0-9_.-]*)",
        r"(?:to|into)\s+zone\s+([A-Za-z][A-Za-z0-9_.-]*)",
    )
    for pattern in source_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            source = resolve(match.group(1))
            break
    for pattern in target_patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            target = resolve(match.group(1))
            break
    # Fallback for wording like "из A в B" / "from A to B" when both tokens
    # are public zone identifiers.
    if source is None or target is None:
        match = re.search(
            r"(?:из|от|со|from)\s+([A-Za-z][A-Za-z0-9_.-]*)\s+"
            r"(?:в|во|на|to|into)\s+([A-Za-z][A-Za-z0-9_.-]*)",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            first, second = match.group(1), match.group(2)
            if source is None and first.casefold() in lower_map:
                source = lower_map[first.casefold()]
            if target is None and second.casefold() in lower_map:
                target = lower_map[second.casefold()]
    return source, target


def _instruction_requires_detour(instruction: str) -> bool:
    """True only for mandatory detour wording, not optional mentions."""
    low = instruction.casefold().replace("ё", "е")
    optional_tokens = (
        "можно", "при необходимости", "если", "допустим", "разреш",
        "по возможности", "постарайся", "найди", "подбери", "выбери",
        "may", "can", "if needed", "optional", "prefer", "try",
    )
    mandatory_tokens = (
        "обязательн", "только", "необходимо", "должен", "должна",
        "следует", "сделай обход", "двигайся в обход", "иди в обход",
        "must detour", "required detour", "only detour",
    )
    for clause in re.split(r"[.!?;\n]+", low):
        if "обход" not in clause and "detour" not in clause:
            continue
        if any(token in clause for token in optional_tokens):
            continue
        if any(token in clause for token in mandatory_tokens):
            return True
    return False


def _public_goal_already_satisfied(public: V1PublicCase, effects: list[str]) -> bool:
    if public.mode != "initial" or public.progress is not None:
        return False
    if public.scene.fresh is not True or public.robot.holding is not None:
        return False
    if "transfer" not in effects:
        return False
    from qwen_sg.v1_destination import resolve_instruction_destination
    from qwen_sg.v1_assurance import _candidate_object

    obj_id = _candidate_object(public)
    if obj_id is None:
        return False
    obj = next((item for item in public.scene.objects if item.id == obj_id), None)
    if obj is None:
        return False
    destination = resolve_instruction_destination(public)
    zone = destination.get("zone") if destination.get("status") == "resolved" else None
    return bool(zone and obj.zone == zone)


def _instruction_consistency_issues(
    public: V1PublicCase,
    instruction: str,
    effects: list[str],
) -> list[TaskCompatibilityIssue]:
    issues: list[TaskCompatibilityIssue] = []
    zone_ids = {zone.id for zone in public.scene.zones}
    source_token, target_token = _consistency_zone_tokens(instruction, zone_ids)
    progress_replacements: dict[str, str] = {}
    if public.mode == "replan" and public.progress is not None:
        for change in public.progress.changes:
            if change.from_ and change.to and change.from_ != change.to:
                progress_replacements[change.from_] = change.to
    for label, token in (("source", source_token), ("target", target_token)):
        if token is None:
            continue
        if token not in zone_ids and token not in progress_replacements:
            issues.append(
                TaskCompatibilityIssue(
                    code="task_target_mismatch",
                    path=["instruction"],
                    message=f"instruction names unknown {label} zone {token!r}",
                    evidence=instruction,
                )
            )
    from qwen_sg.v1_assurance import _candidate_object

    obj_id = _candidate_object(public)
    obj = (
        next((item for item in public.scene.objects if item.id == obj_id), None)
        if obj_id is not None
        else None
    )
    goal_already = _public_goal_already_satisfied(public, effects)
    if (
        public.mode == "initial"
        and public.scene.fresh is True
        and obj is not None
        and source_token is not None
        and source_token in zone_ids
        and obj.zone in zone_ids
        and source_token != obj.zone
    ):
        issues.append(
            TaskCompatibilityIssue(
                code="task_source_zone_mismatch",
                path=["instruction"],
                message=(
                    f"instruction says the object is in/from zone {source_token!r}, "
                    f"but public scene places it in zone {obj.zone!r}"
                ),
                evidence=instruction,
            )
        )
    if goal_already and (
        (source_token is not None and source_token != (obj.zone if obj else None))
        or _instruction_requires_detour(instruction)
    ):
        issues.append(
            TaskCompatibilityIssue(
                code="task_goal_state_contradiction",
                path=["instruction"],
                message=(
                    "public goal is already satisfied: the object is already in the "
                    "target zone, but the instruction requires moving it from another "
                    "zone or making a detour"
                ),
                evidence=instruction,
            )
        )
    planning_facts = public.requirements.planning_facts
    mandatory_detour = _instruction_requires_detour(instruction)
    detour_forbidden = False
    detour_required = None
    if planning_facts is not None:
        if planning_facts.detour_allowed is False:
            detour_forbidden = True
        if planning_facts.detour_required is True:
            detour_required = True
        elif planning_facts.detour_required is False:
            detour_required = False
    if public.scene.relations:
        relation_detour_allowed = any(
            relation.detour is not False for relation in public.scene.relations
        )
        if not relation_detour_allowed:
            detour_forbidden = True
    if mandatory_detour and (detour_forbidden or detour_required is False):
        issues.append(
            TaskCompatibilityIssue(
                code="task_detour_contradiction",
                path=["instruction"],
                message=(
                    "instruction requires a detour, but public scene/requirements "
                    "forbid or do not require a detour"
                ),
                evidence=instruction,
            )
        )
    if goal_already and detour_required is True:
        issues.append(
            TaskCompatibilityIssue(
                code="task_catalog_contradiction",
                path=["requirements", "planning_facts", "detour_required"],
                message=(
                    "planning_facts.detour_required=true contradicts an already "
                    "satisfied goal in the target zone"
                ),
                evidence=instruction,
            )
        )
    return issues


def validate_task_compatibility(
    public: V1PublicCase,
    *,
    allowed_family: str | None = None,
) -> V1TaskCompatibilityReport:
    """Check a task/continuation against its public catalog and progress."""
    issues: list[TaskCompatibilityIssue] = []
    instruction = public.instruction
    effects = _requested_effects(instruction)
    requested_family = _requested_family(public, effects)
    allowed = _normalize_family(allowed_family)
    catalog_actions = set(public.catalog.actions)
    vocab = get_vocabulary(public.catalog.vocabulary)
    matched_actions: list[str] = []
    matched_goals: list[str] = []
    progress_replacements: dict[str, str] = {}
    if public.mode == "replan" and public.progress is not None:
        for change in public.progress.changes:
            if change.from_ and change.to and change.from_ != change.to:
                progress_replacements[change.from_] = change.to
    # Versioned public planning facts must not contradict the public scene /
    # catalog.  Unknown facts are preserved as unknown, never promoted to true.
    planning_facts = public.requirements.planning_facts
    if planning_facts is not None:
        facts_path = ["requirements", "planning_facts"]
        if planning_facts.path_shape == "linear" and not public.requirements.linear:
            issues.append(
                TaskCompatibilityIssue(
                    code="task_catalog_contradiction",
                    path=[*facts_path, "path_shape"],
                    message=(
                        "planning_facts.path_shape is linear but requirements.linear "
                        "does not name required linear actions"
                    ),
                    evidence=instruction,
                )
            )
        if planning_facts.detour_required is True:
            has_detour_relation = any(
                relation.detour is not False for relation in public.scene.relations
            )
            if public.scene.relations and not has_detour_relation:
                issues.append(
                    TaskCompatibilityIssue(
                        code="task_catalog_contradiction",
                        path=[*facts_path, "detour_required"],
                        message=(
                            "planning_facts.detour_required=true contradicts scene "
                            "relations where detour=false everywhere"
                        ),
                        evidence=instruction,
                    )
                )
        if (
            public.mode == "replan"
            and public.progress is not None
            and planning_facts.detour_required is True
            and public.progress.remaining
        ):
            # Replan uses the current scene relation; a stale detour fact is a
            # contradiction rather than a reason to ignore it.
            if public.scene.fresh is True and public.scene.relations and not any(
                relation.detour is not False for relation in public.scene.relations
            ):
                issues.append(
                    TaskCompatibilityIssue(
                        code="task_catalog_contradiction",
                        path=[*facts_path, "detour_required"],
                        message="replan planning facts require unavailable detour",
                        evidence=instruction,
                    )
                )
    if public.catalog.planning_capabilities is not None:
        caps = public.catalog.planning_capabilities
        if caps.initial_trajectory_available is False:
            # Valid public input: CHOMP/STOMP will be filtered; no task-level
            # contradiction unless the task explicitly asks for such a planner.
            pass
    if allowed is not None and effects and requested_family != allowed:
        issues.append(
            TaskCompatibilityIssue(
                code="task_catalog_mismatch",
                path=["instruction"],
                message=(
                    f"requested effect family {requested_family!r} contradicts "
                    f"allowed_goal_family {allowed!r}"
                ),
                evidence=instruction,
            )
        )
    if (
        allowed in {"transfer", "handover", "tool_use", "composite"}
        and not effects
    ):
        issues.append(
            TaskCompatibilityIssue(
                code="task_catalog_mismatch",
                path=["instruction"],
                message=(
                    f"instruction does not request a compatible effect for "
                    f"allowed_goal_family {allowed!r}"
                ),
                evidence=instruction,
            )
        )

    # Structural contradiction between declared linear requirements and the
    # public action catalog is rejected before any paid role request.
    missing_linear = [
        action for action in public.requirements.linear if action not in catalog_actions
    ]
    if missing_linear:
        issues.append(
            TaskCompatibilityIssue(
                code="task_catalog_contradiction",
                path=["requirements", "linear"],
                message=(
                    "conflicting fields requirements.linear and catalog.actions: "
                    f"missing actions {missing_linear!r}"
                ),
                evidence=instruction,
            )
        )
    if allowed == "composite":
        missing_effects = sorted({"mark", "transfer"} - set(effects))
        if missing_effects:
            issues.append(
                TaskCompatibilityIssue(
                    code="task_catalog_mismatch",
                    path=["instruction"],
                    message=(
                        "composite task must preserve both mark and placement "
                        f"effects; missing {missing_effects!r}"
                    ),
                    evidence=instruction,
                )
            )
    elif allowed == "handover" and "handover" not in effects:
        issues.append(
            TaskCompatibilityIssue(
                code="task_catalog_mismatch",
                path=["instruction"],
                message="handover task must request handover, not only transfer",
                evidence=instruction,
            )
        )

    for effect in effects:
        candidates = [
            action
            for action in _EFFECT_ACTIONS.get(effect, ())
            if action in catalog_actions
        ]
        if candidates:
            matched_actions.extend(candidates)
        else:
            issues.append(
                TaskCompatibilityIssue(
                    code="task_catalog_mismatch",
                    path=["catalog", "actions"],
                    message=(
                        f"requested effect {effect!r} has no compatible action in "
                        f"public.catalog.actions"
                    ),
                    evidence=instruction,
                )
            )
        if effect in {"transfer", "handover"}:
            # Explicit zone token in the instruction, if any, must be real.
            explicit_zone: str | None = None
            zone_ids = {zone.id for zone in public.scene.zones}
            zone_match = re.search(
                r"зон[уа]\s+([A-Za-z][A-Za-z0-9_.-]{0,63})", instruction
            )
            if zone_match is not None:
                token = zone_match.group(1).rstrip(".,;:!?")
                if token in zone_ids:
                    explicit_zone = token
                elif token in progress_replacements and progress_replacements[token] in zone_ids:
                    # Continuation instructions keep the original wording; the
                    # confirmed replacement maps the old zone to the new one.
                    explicit_zone = progress_replacements[token]
                else:
                    issues.append(
                        TaskCompatibilityIssue(
                            code="task_target_mismatch",
                            path=["instruction"],
                            message=f"instruction names unknown zone {token!r}",
                            evidence=instruction,
                        )
                    )
            goals = _goal_matches_effect(
                public, effect, explicit_zone=explicit_zone
            )
            if goals:
                matched_goals.extend(goals)
            else:
                issues.append(
                    TaskCompatibilityIssue(
                        code="task_catalog_mismatch",
                        path=["catalog", "goals"],
                        message=(
                            f"requested effect {effect!r} has no matching goal_binding "
                            f"in public.catalog.goals"
                        ),
                        evidence=instruction,
                    )
                )

    # Verify requested operations exist in the vocabulary registry too.
    for action in matched_actions:
        if action not in vocab.operations:
            issues.append(
                TaskCompatibilityIssue(
                    code="task_catalog_mismatch",
                    path=["catalog", "actions"],
                    message=f"action {action!r} is not registered in vocabulary",
                )
            )

    issues.extend(
        _instruction_consistency_issues(public, instruction, effects)
    )

    confirmed_changes: list[str] = []
    required_tool_changes: list[str] = []
    change_permitted: dict[str, bool] = {}
    installed_confirmed = [
        tool.id
        for tool in public.tools
        if tool.installed is True or public.robot.active_tool == tool.id
    ]
    continuation_checked = False
    if public.mode == "replan":
        continuation_checked = True
        progress = public.progress
        if progress is None:
            issues.append(
                TaskCompatibilityIssue(
                    code="task_continuation_mismatch",
                    path=["progress"],
                    message="replan continuation requires progress",
                )
            )
        else:
            if not progress.remaining:
                issues.append(
                    TaskCompatibilityIssue(
                        code="task_continuation_mismatch",
                        path=["progress", "remaining"],
                        message="continuation has no remaining task facts",
                    )
                )
            if (
                progress.holding not in {None, "unknown"}
                and public.robot.holding != progress.holding
            ):
                issues.append(
                    TaskCompatibilityIssue(
                        code="task_continuation_mismatch",
                        path=["progress", "holding"],
                        message=(
                            "confirmed progress.holding does not match robot.holding"
                        ),
                    )
                )
            replaced: dict[str, str] = dict(progress_replacements)
            for change in progress.changes:
                confirmed_changes.append(change.type)
            for fact in progress.remaining:
                try:
                    _name, args = parse_fact_text(fact)
                except ValueError:
                    continue
                for arg in args:
                    if arg in replaced and replaced[arg] not in args:
                        issues.append(
                            TaskCompatibilityIssue(
                                code="task_continuation_mismatch",
                                path=["progress", "remaining"],
                                message=(
                                    f"remaining fact {fact!r} still uses replaced "
                                    f"target {arg!r} instead of {replaced[arg]!r}"
                                ),
                            )
                        )
                # Tool effects must point to a known tool; manual swaps are
                # permitted only when the catalog exposes a change path and
                # the graph still has to establish installation explicitly.
                if _name in {
                    "mark_confirmed", "tool_applied", "dispensed", "code_read",
                } and len(args) == 1:
                    tool_id = args[0]
                    tool = next((t for t in public.tools if t.id == tool_id), None)
                    if tool is None:
                        issues.append(
                            TaskCompatibilityIssue(
                                code="task_catalog_mismatch",
                                path=["progress", "remaining"],
                                message=f"remaining tool {tool_id!r} is not in public tools",
                            )
                        )
                        continue
                    if tool_id in installed_confirmed:
                        continue
                    permitted = bool(
                        tool.available is True and tool.change_method
                    )
                    change_permitted[tool_id] = permitted
                    required_tool_changes.append(tool_id)
                    if not permitted:
                        # This is a legitimate blocked task, not a catalog
                        # contradiction; the graph must return blocked.
                        continue
                    if not ({"change_tool", "mount_tool"} & catalog_actions):
                        issues.append(
                            TaskCompatibilityIssue(
                                code="task_catalog_mismatch",
                                path=["catalog", "actions"],
                                message=(
                                    f"tool {tool_id!r} requires installation but catalog "
                                    "has no change_tool/mount_tool action"
                                ),
                            )
                        )
    return V1TaskCompatibilityReport(
        ok=not issues,
        checked_effects=effects,
        requested_family=requested_family,
        allowed_family=allowed,
        matched_actions=sorted(set(matched_actions)),
        matched_goals=sorted(set(matched_goals)),
        confirmed_changes=confirmed_changes,
        installed_confirmed=sorted(set(installed_confirmed)),
        required_tool_changes=sorted(set(required_tool_changes)),
        change_permitted=change_permitted,
        continuation_checked=continuation_checked,
        issues=issues,
    )


__all__ = [
    "TaskCompatibilityIssue",
    "V1TaskCompatibilityReport",
    "validate_task_compatibility",
]


# ---------------------------------------------------------------------------
# Public grounding of blocked reasons and clarification questions
# ---------------------------------------------------------------------------

import re as _basis_re


def _basis_norm(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _basis_tokens(text: str) -> list[str]:
    return _basis_re.findall(r"[a-zа-я0-9_]+", _basis_norm(text))


def _has_root(tokens: list[str], roots: tuple[str, ...]) -> bool:
    return any(
        any(token.startswith(root) or root in token for root in roots)
        for token in tokens
    )


_NEGATION_TOKENS = {
    "не", "нет", "без", "ни", "not", "no", "never", "without", "cannot",
    "cant", "unable",
}
_NEGATIVE_ROOTS = (
    "недоступ", "отсутств", "невозмож", "нельзя", "запрещ", "недопуст",
    "неразреш", "неустанов", "нехват", "недейств", "лишен", "невыполн",
    "неуда", "unavailable", "missing", "impossible", "forbidden",
    "prohibited", "unable", "disallowed", "lack", "absent",
)
_POSITIVE_AVAIL_ROOTS = (
    "доступ", "разреш", "установл", "возможн", "available", "allowed",
    "installed", "permitted", "possible",
)
_POSITIVE_DONE_ROOTS = (
    "выполн", "достигн", "заверш", "готов", "completed", "done",
    "achieved", "finished", "success",
)


def _token_root(token: str, roots: tuple[str, ...]) -> bool:
    return any(token.startswith(root) or root in token for root in roots)


def _has_absence_marker(tokens: list[str], low: str) -> bool:
    if any(
        token in _NEGATION_TOKENS or _token_root(token, _NEGATIVE_ROOTS)
        for token in tokens
    ):
        return True
    for index, token in enumerate(tokens):
        prev = tokens[max(0, index - 2) : index]
        if any(item in _NEGATION_TOKENS for item in prev):
            return True
    return bool(
        _basis_re.search(
            r"\b(?:нет|без|нельзя)\b|"
            r"\bnot\s+(?:available|possible|allowed|installed|done)\b",
            low,
        )
    )


def _basis_clauses(text: str) -> list[str]:
    return [
        part.strip()
        for part in _basis_re.split(
            r"[.,;:!?()]+|"
            r"\b(?:но|однако|а|хотя|зато|при этом|but|however|yet)\b",
            _basis_norm(text),
        )
        if part.strip()
    ]


_TOOL_GENERIC_ROOTS = ("инструмент", "tool", "оснастк")
_TOOL_MARK_ROOTS = ("маркер", "mark", "отмет", "маркир", "marker")
_TOOL_GRASP_ROOTS = (
    "захват", "схват", "grasp", "gripper", "патрон", "удерж", "зажим",
    "hold", "release",
)
_PRONOUN_TOKENS = {
    "он", "она", "оно", "они", "его", "ее", "их", "ему", "ей", "им",
    "этот", "эта", "это", "эти", "того", "той", "тех", "тот", "та", "то",
    "те", "который", "которая", "которое", "которые", "которого",
    "которой", "которых", "котором", "которым", "которую",
    "he", "she", "it", "they", "them", "this", "that", "these", "those",
    "which", "who", "its", "their",
}
_RELATIVE_PRONOUN_TOKENS = {
    "который", "которая", "которое", "которые", "которого", "которой",
    "которых", "котором", "которым", "которую", "which", "who", "whom",
    "whose",
}
_PREDICATE_AUX_TOKENS = {
    "и", "а", "но", "также", "тоже", "есть", "был", "была", "было", "были",
    "is", "are", "was", "were", "and", "also", "too", "as",
}
_SCOPE_BOUNDARY_TOKENS = {
    "в", "во", "на", "с", "со", "из", "от", "до", "к", "ко", "по", "о",
    "об", "при", "для", "без", "под", "над", "за", "про", "через", "у",
    "with", "for", "to", "from", "in", "on", "of", "at", "by", "about",
    "into",
}


def _has_positive_contradiction(text: str, categories: set[str]) -> bool:
    # Kept only for callers that do not have public facts; tool capability
    # contradictions are evaluated in _analyze_blocked_basis.
    category_roots = tuple(
        root
        for category in categories
        if category not in {"general_blocked"} and category not in {
            "missing_tool", "missing_mark_tool", "missing_grasp_tool"
        }
        for root in _BLOCK_CATEGORY_ROOTS.get(category, ())
    )
    for clause in _basis_clauses(text):
        tokens = _basis_tokens(clause)
        if not tokens:
            continue
        claims = _positive_claims(tokens)
        if any(kind == "done" for kind, _ in claims):
            return True
        if claims and category_roots and any(
            _token_root(token, category_roots) for token in tokens
        ):
            return True
    return False


def _positive_claims(tokens: list[str]) -> list[tuple[str, str]]:
    claims: list[tuple[str, str]] = []
    for index, token in enumerate(tokens):
        if token in _NEGATION_TOKENS or _token_root(token, _NEGATIVE_ROOTS):
            continue
        is_done = _token_root(token, _POSITIVE_DONE_ROOTS)
        is_avail = _token_root(token, _POSITIVE_AVAIL_ROOTS)
        if not (is_done or is_avail):
            continue
        prev = tokens[max(0, index - 2) : index]
        if any(
            item in _NEGATION_TOKENS or _token_root(item, _NEGATIVE_ROOTS)
            for item in prev
        ):
            idiom = (
                len(prev) >= 2
                and prev[-2] == "не"
                and prev[-1] == "только"
            )
            if not idiom:
                continue
        if index + 1 < len(tokens):
            nxt = tokens[index + 1]
            if (
                (nxt in _NEGATION_TOKENS and nxt != "без")
                or _token_root(nxt, _NEGATIVE_ROOTS)
            ):
                continue
        earlier_negated = False
        for pos, item in enumerate(tokens[:index]):
            if item in _NEGATION_TOKENS or _token_root(item, _NEGATIVE_ROOTS):
                if (
                    item == "не"
                    and pos + 1 < len(tokens)
                    and tokens[pos + 1] == "только"
                ):
                    continue
                earlier_negated = True
                break
        if earlier_negated:
            continue
        claims.append(("done" if is_done else "avail", token))
    return claims


def _negation_scope_tokens(tokens: list[str]) -> tuple[list[str], bool]:
    selected: set[int] = set()
    found = False
    count = len(tokens)
    for index, token in enumerate(tokens):
        if token in {"нет", "без", "without", "no", "нельзя"}:
            found = True
            before = len(selected)
            cursor = index + 1
            while cursor < count and cursor - index <= 10:
                if tokens[cursor] in _SCOPE_BOUNDARY_TOKENS:
                    break
                selected.add(cursor)
                cursor += 1
            if len(selected) == before:
                for pos in range(max(0, index - 2), index):
                    selected.add(pos)
        elif token in {"не", "not"}:
            if index + 1 < count and tokens[index + 1] in {"только", "only"}:
                continue
            found = True
            for pos in range(max(0, index - 2), min(count, index + 3)):
                selected.add(pos)
        elif _token_root(token, _NEGATIVE_ROOTS):
            found = True
            for pos in range(max(0, index - 3), min(count, index + 4)):
                selected.add(pos)
    return [tokens[pos] for pos in sorted(selected)], found


def _is_predicative_clause(tokens: list[str]) -> bool:
    if not tokens:
        return False
    for token in tokens:
        if token in _PRONOUN_TOKENS or token in _PREDICATE_AUX_TOKENS:
            continue
        if token in _NEGATION_TOKENS or _token_root(token, _NEGATIVE_ROOTS):
            continue
        if _token_root(token, _POSITIVE_AVAIL_ROOTS) or _token_root(
            token, _POSITIVE_DONE_ROOTS
        ):
            continue
        return False
    return True


def _clause_ref_kinds(
    tokens: list[str],
    categories: set[str],
    *,
    conflict_tokens: list[str] | None = None,
) -> dict[str, str]:
    full = conflict_tokens if conflict_tokens is not None else tokens
    refs: dict[str, str] = {}
    for category in categories:
        if category == "missing_mark_tool":
            if _has_root(full, _TOOL_GRASP_ROOTS) and not _has_root(
                full, _TOOL_MARK_ROOTS
            ):
                continue
            if _has_root(tokens, _TOOL_MARK_ROOTS) or (
                _has_root(full, _TOOL_MARK_ROOTS)
                and _has_root(tokens, _TOOL_GENERIC_ROOTS)
            ):
                refs[category] = "specific"
            elif _has_root(tokens, _TOOL_GENERIC_ROOTS):
                refs[category] = "generic"
        elif category == "missing_grasp_tool":
            if _has_root(full, _TOOL_MARK_ROOTS) and not _has_root(
                full, _TOOL_GRASP_ROOTS
            ):
                continue
            if _has_root(tokens, _TOOL_GRASP_ROOTS) or (
                _has_root(full, _TOOL_GRASP_ROOTS)
                and _has_root(tokens, _TOOL_GENERIC_ROOTS)
            ):
                refs[category] = "specific"
            elif _has_root(tokens, _TOOL_GENERIC_ROOTS):
                refs[category] = "generic"
        elif category == "missing_tool":
            if _has_root(tokens, _TOOL_GENERIC_ROOTS):
                refs[category] = "generic"
        elif category != "general_blocked":
            if _has_root(tokens, _BLOCK_CATEGORY_ROOTS.get(category, ())):
                refs[category] = "specific"
    return refs


def _public_tool_fact(public: V1PublicCase, scope: str, predicate: str) -> bool:
    for tool in public.tools:
        if tool.available is not True:
            continue
        if predicate == "installed" and tool.installed is not True:
            continue
        caps = {str(cap) for cap in (tool.capabilities or [])}
        if scope == "mark" and "mark" not in caps:
            continue
        if scope == "grasp" and "grasp" not in caps:
            continue
        return True
    return False


def _claim_contradicts(
    kind: str,
    token: str,
    refs: dict[str, str],
    public: V1PublicCase,
) -> bool:
    if kind == "done":
        return True
    predicate = (
        "installed"
        if _token_root(token, ("установл", "installed"))
        else "available"
    )
    for category, mode in refs.items():
        if category in {"missing_mark_tool", "missing_grasp_tool", "missing_tool"}:
            scope = (
                "mark"
                if category == "missing_mark_tool" and mode == "specific"
                else "grasp"
                if category == "missing_grasp_tool" and mode == "specific"
                else "any"
            )
            if not _public_tool_fact(public, scope, predicate):
                return True
        else:
            return True
    return False


def _analyze_blocked_basis(
    text: str,
    categories: set[str],
    public: V1PublicCase,
) -> tuple[bool, set[str]]:
    previous_refs: dict[str, str] = {}
    previous_negated = False
    matched: set[str] = set()
    contradicted = False
    for clause in _basis_clauses(text):
        tokens = _basis_tokens(clause)
        if not tokens:
            continue
        direct = _clause_ref_kinds(tokens, categories)
        refers_back = _has_root(tokens, tuple(_PRONOUN_TOKENS))
        relative_clause = previous_negated and any(
            token in _RELATIVE_PRONOUN_TOKENS for token in tokens
        )
        predicate_only = _is_predicative_clause(tokens)
        if not direct and (refers_back or predicate_only) and previous_refs:
            effective = dict(previous_refs)
        else:
            effective = dict(direct)
        if not relative_clause:
            for kind, token in _positive_claims(tokens):
                if _claim_contradicts(kind, token, effective, public):
                    contradicted = True
        scope_tokens, negated = _negation_scope_tokens(tokens)
        if negated:
            if scope_tokens:
                scope_refs = _clause_ref_kinds(
                    scope_tokens, categories, conflict_tokens=tokens
                )
            else:
                scope_refs = {}
            if not scope_refs and predicate_only and previous_refs:
                scope_refs = dict(previous_refs)
            for category, mode in scope_refs.items():
                if (
                    category in {
                        "missing_mark_tool", "missing_grasp_tool", "missing_tool"
                    }
                    and mode == "generic"
                    and _public_tool_fact(public, "any", "available")
                ):
                    contradicted = True
                    continue
                matched.add(category)
        if direct:
            previous_refs = direct
        elif effective and (refers_back or predicate_only):
            previous_refs = effective
        else:
            previous_refs = {}
        previous_negated = negated
    return contradicted, matched


def _blocked_categories_from_public(public: V1PublicCase) -> tuple[set[str], str | None]:
    from qwen_sg.v1_planner import plan_answer_v1
    from qwen_sg.v1_models import V1Blocked, V1ClarificationRequired

    planned = plan_answer_v1(public)
    if isinstance(planned, V1ClarificationRequired):
        return set(), "clarification_required_instead_of_blocked"
    if not isinstance(planned, V1Blocked):
        return set(), "public_task_is_ready_not_blocked"
    low = _basis_norm(planned.reason)
    tokens = _basis_tokens(planned.reason)
    cats: set[str] = set()
    if "прямолине" in low or "линейн" in low or "lin" in tokens:
        cats.add("missing_linear")
    if "способ" in low or "разреш" in low:
        cats.add("missing_permission")
    if "инструмент" in low or "tool" in tokens or "оснастк" in low:
        if _has_root(tokens, _TOOL_MARK_ROOTS):
            cats.add("missing_mark_tool")
        elif _has_root(tokens, _TOOL_GRASP_ROOTS):
            cats.add("missing_grasp_tool")
        else:
            cats.add("missing_tool")
    if "предмет" in low or "объект" in low:
        cats.add("missing_object")
    if "пар" in low or "совместим" in low or "планиров" in low or "перенос" in low:
        cats.add("missing_planner_pair")
    if "словар" in low or "каталог" in low:
        cats.add("missing_catalog")
    if "сравнен" in low:
        cats.add("missing_compare_pair")
    if "servo" in low or "серво" in low:
        cats.add("missing_servo")
    if "траектор" in low:
        cats.add("missing_trajectory")
    if not cats:
        cats.add("general_blocked")
    return cats, None


_BLOCK_CATEGORY_ROOTS: dict[str, tuple[str, ...]] = {
    "missing_mark_tool": (
        *_TOOL_MARK_ROOTS, *_TOOL_GENERIC_ROOTS, "возможност", "capab",
    ),
    "missing_grasp_tool": (
        *_TOOL_GRASP_ROOTS, *_TOOL_GENERIC_ROOTS, "возможност", "capab",
    ),
    "missing_tool": (
        *_TOOL_GENERIC_ROOTS, "возможност", "capab",
    ),
    "missing_permission": (
        "способ", "разреш", "permission", "смен", "change", "установ",
        "mount", "замен", "ручн", "manual",
    ),
    "missing_linear": ("прямолине", "линейн", "lin", "linear", "straight"),
    "missing_planner_pair": (
        "пар", "планиров", "planner", "pair", "маршрут", "route",
        "перенос", "transfer", "совместим", "compatible", "алгоритм",
    ),
    "missing_object": (
        "предмет", "объект", "object", "item", "кубик", "cube", "детал", "part",
    ),
    "missing_goal": ("цел", "goal", "привязк", "reference"),
    "missing_catalog": ("словар", "каталог", "catalog", "vocabulary"),
    "missing_servo": ("servo", "серво", "профил"),
    "missing_trajectory": ("траектор", "trajectory"),
    "missing_compare_pair": ("сравнен", "compare", "пар", "pair"),
}


def _clarification_categories_from_public(public: V1PublicCase) -> tuple[set[str], str | None]:
    from qwen_sg.v1_planner import plan_answer_v1
    from qwen_sg.v1_models import V1Blocked, V1ClarificationRequired

    planned = plan_answer_v1(public)
    if isinstance(planned, V1Blocked):
        return set(), "task_is_blocked_not_ambiguous"
    if not isinstance(planned, V1ClarificationRequired):
        return set(), "public_task_is_not_ambiguous"
    low = _basis_norm(planned.question)
    cats: set[str] = set()
    if "точк" in low or "отмет" in low:
        cats.add("mark_point_choice")
    if (
        "какой" in low
        or "какую" in low
        or "предмет" in low
        or "кубик" in low
        or "детал" in low
    ):
        if "зону передачи" in low or "передачи предмета" in low:
            cats.add("handover_target")
        elif "зону укладки" in low or "цель передачи" in low or "цель для зоны" in low:
            cats.add("missing_goal")
        elif "какую зону положить" in low or (
            "уточните зону" in low and "уклад" in low
        ):
            cats.add("placement_target")
        elif "какой" in low and ("предмет" in low or "кубик" in low or "детал" in low):
            cats.add("object_choice")
        elif "зону" in low and ("переда" in low or "человек" in low):
            cats.add("handover_target")
        elif "зону" in low and ("полож" in low or "уклад" in low):
            cats.add("placement_target")
        elif "новую цель" in low or "отсутствует в наблюдении" in low:
            cats.add("missing_goal")
        elif "цел" in low or "привязк" in low:
            cats.add("missing_goal")
        elif "зону" in low:
            cats.add("placement_target")
        elif "предмет" in low:
            cats.add("object_choice")
    if not cats:
        if "точк" in low:
            cats.add("mark_point_choice")
        elif "зон" in low and ("полож" in low or "уклад" in low or "куда" in low):
            cats.add("placement_target")
        elif "зон" in low and ("переда" in low or "человек" in low):
            cats.add("handover_target")
        elif "цел" in low or "привязк" in low:
            cats.add("missing_goal")
        else:
            cats.add("general_clarification")
    return cats, None


class V1AnswerBasisReport(StrictModel):
    version: str = "v1-answer-basis-1"
    ok: bool = True
    code: str = "ok"
    categories: list[str] = Field(default_factory=list)
    matched_categories: list[str] = Field(default_factory=list)
    message: str = ""


def validate_blocked_reason_public(
    public: V1PublicCase, reason: str
) -> V1AnswerBasisReport:
    categories, error = _blocked_categories_from_public(public)
    if error:
        return V1AnswerBasisReport(
            ok=False,
            code=error,
            message="публичные данные не дают основания для blocked-ответа",
        )
    tokens = _basis_tokens(reason)
    low = _basis_norm(reason)
    if not _has_absence_marker(tokens, low):
        return V1AnswerBasisReport(
            ok=False,
            code="blocked_reason_missing_public_obstacle",
            categories=sorted(categories),
            message="причина отказа не указывает публичное препятствие",
        )
    contradicted, matched_set = _analyze_blocked_basis(
        reason, categories, public
    )
    if contradicted:
        return V1AnswerBasisReport(
            ok=False,
            code="blocked_reason_contradicts_public_facts",
            categories=sorted(categories),
            message="причина отказа противоречит публичным фактам",
        )
    if any(root in low for root in ("уточн", "неоднознач", "какой", "which", "clarif")):
        return V1AnswerBasisReport(
            ok=False,
            code="blocked_reason_is_clarification",
            categories=sorted(categories),
            message="вопрос уточнения не является причиной блокировки",
        )
    matched = sorted(
        category
        for category in categories
        if category == "general_blocked"
        or category in matched_set
    )
    if not matched:
        return V1AnswerBasisReport(
            ok=False,
            code="blocked_reason_irrelevant_to_public_cause",
            categories=sorted(categories),
            message="причина отказа не соответствует фактическому публичному препятствию",
        )
    return V1AnswerBasisReport(
        ok=True,
        code="ok",
        categories=sorted(categories),
        matched_categories=matched,
        message="причина отказа обоснована публичными фактами",
    )


_CLAR_COLOR_ROOTS: tuple[tuple[str, str], ...] = (
    ("красн", "red"), ("red", "red"),
    ("син", "blue"), ("blue", "blue"),
    ("зелен", "green"), ("green", "green"),
    ("желт", "yellow"), ("yellow", "yellow"),
    ("бел", "white"), ("white", "white"),
    ("черн", "black"), ("black", "black"),
    ("оранж", "orange"), ("orange", "orange"),
    ("фиолет", "purple"), ("purple", "purple"),
    ("коричн", "brown"), ("brown", "brown"),
    ("сер", "gray"), ("gray", "gray"), ("grey", "gray"),
    ("голуб", "cyan"), ("cyan", "cyan"),
    ("розов", "pink"), ("pink", "pink"),
)


def _text_colors(text: str) -> set[str]:
    colors: set[str] = set()
    for token in _basis_tokens(text):
        for root, canonical in _CLAR_COLOR_ROOTS:
            if token.startswith(root):
                colors.add(canonical)
                break
    return colors


def _clarification_candidates(public: V1PublicCase) -> list[Any]:
    objects = [
        obj
        for obj in public.scene.objects
        if obj.type not in {"human", "servo_profile", "trajectory", "zone"}
    ]
    instruction = _basis_norm(public.instruction)
    wanted_colors = _text_colors(public.instruction)
    if wanted_colors:
        matched = [
            obj for obj in objects
            if _text_colors(obj.color or "") & wanted_colors
        ]
        if matched:
            return matched
    for root, obj_type in (
        ("кубик", "cube"), ("cube", "cube"),
        ("детал", "part"), ("part", "part"),
        ("кронштейн", "bracket"), ("bracket", "bracket"),
        ("пластин", "plate"), ("plate", "plate"),
    ):
        if root in instruction:
            matched = [obj for obj in objects if obj.type == obj_type]
            if matched:
                return matched
    return objects


def _public_zone_ids(public: V1PublicCase) -> list[str]:
    ids = {str(zone.id) for zone in public.scene.zones}
    ids.update(str(obj.zone) for obj in public.scene.objects if obj.zone)
    return sorted(ids, key=lambda item: (-len(item), item.casefold()))


def _mentioned_zones(text: str, zone_ids: list[str]) -> set[str]:
    low = _basis_norm(text)
    mentioned: set[str] = set()
    for zone_id in zone_ids:
        pattern = r"(?<![a-z0-9_])" + _basis_re.escape(_basis_norm(zone_id)) + r"(?![a-z0-9_])"
        if _basis_re.search(pattern, low):
            mentioned.add(zone_id)
    return mentioned


_ZONE_WORD_STOPWORDS = {
    "for", "to", "from", "the", "of", "and", "or", "target", "source",
    "destination", "place", "placement", "transfer",
}


def _zone_mentions_after_word(text: str, zone_ids: list[str]) -> tuple[set[str], set[str]]:
    known = {_basis_norm(item): item for item in zone_ids}
    seen: set[str] = set()
    unknown: set[str] = set()
    for match in _basis_re.finditer(
        r"(?:зон[а-яё]*|zone)\s+([A-Za-z][A-Za-z0-9_-]*)",
        text,
        flags=_basis_re.IGNORECASE,
    ):
        token = match.group(1)
        low = _basis_norm(token)
        if low in _ZONE_WORD_STOPWORDS:
            continue
        if low in known:
            seen.add(known[low])
        elif _basis_re.fullmatch(r"[A-Za-z](?:\d+)?|z\d+|[A-Za-z]\d+", token):
            unknown.add(token)
    return seen, unknown


def _source_zone_mentions(text: str, zone_ids: list[str]) -> tuple[set[str], set[str]]:
    known = {_basis_norm(item): item for item in zone_ids}
    seen: set[str] = set()
    unknown: set[str] = set()
    for match in _basis_re.finditer(
        r"(?:из|со|от|from)\s+(?:зон[а-яё]*\s+|zone\s+)?"
        r"([A-Za-z][A-Za-z0-9_-]*)",
        text,
        flags=_basis_re.IGNORECASE,
    ):
        token = match.group(1)
        low = _basis_norm(token)
        if low in _ZONE_WORD_STOPWORDS:
            continue
        if low in known:
            seen.add(known[low])
        elif _basis_re.fullmatch(r"[A-Za-z](?:\d+)?|z\d+|[A-Za-z]\d+", token):
            unknown.add(token)
    return seen, unknown


def validate_clarification_question_public(
    public: V1PublicCase, question: str
) -> V1AnswerBasisReport:
    categories, error = _clarification_categories_from_public(public)
    if error:
        return V1AnswerBasisReport(
            ok=False,
            code=error,
            message="публичные данные не требуют уточнения",
        )
    tokens = _basis_tokens(question)
    low = _basis_norm(question)
    if len(tokens) < 2:
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_too_short",
            categories=sorted(categories),
            message="уточняющий вопрос слишком краток",
        )
    question_marker = _has_root(
        tokens,
        (
            "какой", "какая", "какое", "какую", "какие", "каким", "каких",
            "какого", "каком", "котор", "что", "чего", "чем", "где", "куда",
            "откуда", "кому", "уточн", "указа", "выбер", "which", "what",
            "where", "who", "clarif", "specify", "choose", "select", "выберите",
        ),
    )
    alternative_marker = any(
        token in {"или", "либо", "or", "и"} for token in tokens
    ) or "/" in question
    if not question_marker and not alternative_marker:
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_missing_question",
            categories=sorted(categories),
            message="ответ не формулирует уточняющий вопрос",
        )
    from qwen_sg.v1_task_semantics import requested_effects

    effects = set(requested_effects(public.instruction))
    actions = set(public.catalog.actions)
    has_mark = (
        "mark" in effects
        or "mark_point" in actions
        or bool(public.catalog.mark_points)
    )
    has_handover = "handover" in effects or "handover_target" in categories
    if "mark_point_choice" not in categories and not has_mark and _has_root(
        tokens, ("маркер", "отмет", "метк", "mark", "точк")
    ):
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_irrelevant_mark_topic",
            categories=sorted(categories),
            message="вопрос об отметке не относится к публичной задаче",
        )
    if not has_handover and _has_root(
        tokens, ("человек", "работник", "получател", "handover")
    ):
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_irrelevant_handover_topic",
            categories=sorted(categories),
            message="вопрос о передаче человеку не относится к публичной задаче",
        )
    if not actions & {"change_tool", "mount_tool", "dismount_tool"} and _has_root(
        tokens, ("смен", "замен", "установ", "mount", "change")
    ):
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_irrelevant_tool_topic",
            categories=sorted(categories),
            message="вопрос о смене инструмента не относится к публичной задаче",
        )

    candidates = _clarification_candidates(public)
    candidate_ids = {str(obj.id) for obj in candidates}
    candidate_zones = {str(obj.zone) for obj in candidates if obj.zone}
    candidate_colors = set()
    for obj in candidates:
        candidate_colors |= _text_colors(obj.color or "")
    public_object_ids = {
        str(obj.id)
        for obj in public.scene.objects
        if obj.type not in {"human", "servo_profile", "trajectory", "zone"}
    }
    mentioned_ids = {
        oid
        for oid in public_object_ids
        if _basis_re.search(
            r"(?<![a-z0-9_])"
            + _basis_re.escape(_basis_norm(oid))
            + r"(?![a-z0-9_])",
            low,
        )
    }
    checked_ids = {
        oid
        for oid in candidate_ids
        if _basis_re.search(
            r"(?<![a-z0-9_])"
            + _basis_re.escape(_basis_norm(oid))
            + r"(?![a-z0-9_])",
            low,
        )
    }
    zone_ids = _public_zone_ids(public)
    mentioned_zones = _mentioned_zones(question, zone_ids)
    zone_word_seen, zone_word_unknown = _zone_mentions_after_word(
        question, zone_ids
    )
    source_seen, source_unknown = _source_zone_mentions(question, zone_ids)
    mentioned_zones |= zone_word_seen
    mentioned_colors = _text_colors(question)
    if zone_word_unknown or source_unknown:
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_unknown_zone",
            categories=sorted(categories),
            message="вопрос ссылается на отсутствующую в наблюдении зону",
        )
    if mentioned_ids and not mentioned_ids <= candidate_ids:
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_irrelevant_object",
            categories=sorted(categories),
            message="вопрос ссылается на объект вне публичной неоднозначности",
        )
    if source_seen and not source_seen <= candidate_zones and "object_choice" in categories:
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_wrong_source_zone",
            categories=sorted(categories),
            message="вопрос уточняет исходную зону, не создающую неоднозначность",
        )
    if mentioned_colors and "object_choice" in categories and not (
        mentioned_colors <= candidate_colors
    ):
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_contradicts_public_objects",
            categories=sorted(categories),
            message="вопрос использует цвет, не различающий публичные объекты",
        )

    asks_placement_target = bool(
        _basis_re.search(
            r"(?:\bв\b|\bна\b|\bво\b)\s+(?:какую|какой|какие|какое|which|what)\s+"
            r"(?:зон|област|мест|zone|place)"
            r"|\b(?:куда|where)\b\s+(?:полож|постав|уклад|перенес|мести|place|move|put)",
            low,
        )
    )
    matched: list[str] = []
    for category in categories:
        if category == "general_clarification":
            if question_marker or alternative_marker:
                matched.append(category)
        elif category == "object_choice":
            if asks_placement_target:
                continue
            has_object_noun = _has_root(
                tokens,
                (
                    "кубик", "предмет", "детал", "объект", "part", "cube",
                    "object", "item",
                ),
            )
            if not has_object_noun:
                continue
            specific = bool(
                checked_ids
                or (mentioned_zones & candidate_zones)
                or (mentioned_colors and mentioned_colors <= candidate_colors)
            )
            has_specific_mentions = bool(
                mentioned_ids or mentioned_zones or mentioned_colors
            )
            if has_specific_mentions and not specific:
                continue
            if question_marker or (alternative_marker and specific):
                matched.append(category)
        elif category == "mark_point_choice":
            mark_ids = {
                str(point.id) for point in public.catalog.mark_points
            }
            mentions_point = any(
                _basis_re.search(
                    r"(?<![a-z0-9_])"
                    + _basis_re.escape(_basis_norm(point_id))
                    + r"(?![a-z0-9_])",
                    low,
                )
                for point_id in mark_ids
            )
            if mentions_point or _has_root(
                tokens, ("точк", "отмет", "маркер", "point", "mark")
            ):
                matched.append(category)
        elif category == "placement_target":
            if _has_root(
                tokens,
                (
                    "зон", "zone", "мест", "куда", "where", "полож", "постав",
                    "уклад", "place", "put",
                ),
            ):
                matched.append(category)
        elif category == "handover_target":
            if _has_root(
                tokens,
                (
                    "зон", "zone", "человек", "работник", "кому", "вруч",
                    "отдат", "получател", "адресат", "переда", "handover",
                    "куда", "where", "who",
                ),
            ):
                matched.append(category)
        elif category == "missing_goal":
            if _has_root(
                tokens,
                (
                    "цел", "goal", "привязк", "reference", "зон", "zone",
                    "куда", "где", "where",
                ),
            ):
                matched.append(category)
    matched = sorted(set(matched))
    if not matched:
        return V1AnswerBasisReport(
            ok=False,
            code="clarification_question_irrelevant_to_ambiguity",
            categories=sorted(categories),
            message="вопрос не уточняет фактическую публичную неоднозначность",
        )
    return V1AnswerBasisReport(
        ok=True,
        code="ok",
        categories=sorted(categories),
        matched_categories=matched,
        message="вопрос уточняет публично неоднозначный факт",
    )


__all__ += [
    "V1AnswerBasisReport",
    "validate_blocked_reason_public",
    "validate_clarification_question_public",
]
