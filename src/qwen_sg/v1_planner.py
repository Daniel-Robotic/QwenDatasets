"""Deterministic offline v1 planner and role helpers.

The planner reconstructs a situational graph purely from the public input and
the versioned vocabulary/planner rules.  It never reads hidden events,
reference answers or expected terminals.  The cube scenarios are covered by a
parameterized graph template; extended families (handover, tool use,
composite, servo, trajectory, control, planner comparison) use the same
principles and all outputs pass the strict static validator.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from qwen_sg.v1_catalog import (
    FULL_VOCABULARY,
    Vocabulary,
    classify_capabilities,
    get_vocabulary,
)
from qwen_sg.v1_graph import node_outcomes, validate_graph
from qwen_sg.v1_models import (
    V1ActionNode,
    V1Blocked,
    V1ClarificationRequired,
    V1PublicCase,
    V1Ready,
    canonical_v1_json,
    parse_v1_public,
)
from qwen_sg.v1_registry import (
    PAIR_REGISTRY,
    PILZ,
    V1_PAIR_IDS,
    V1_PAIR_SET,
    select_planners,
    selection_kwargs_from_public,
    validate_planner_capabilities,
)
from qwen_sg.v1_task_semantics import requested_effects

_COLOR_RE = {
    "красн": "red",
    "red": "red",
    "син": "blue",
    "blue": "blue",
    "зелен": "green",
    "green": "green",
    "желт": "yellow",
    "yellow": "yellow",
    "бел": "white",
    "white": "white",
    "черн": "black",
    "black": "black",
    "оранж": "orange",
    "orange": "orange",
    "фиолет": "purple",
    "purple": "purple",
    "коричн": "brown",
    "brown": "brown",
    "сер": "gray",
    "grey": "gray",
    "gray": "gray",
    "голуб": "cyan",
    "cyan": "cyan",
    "розов": "pink",
    "pink": "pink",
}
_COLOR_CANON = {
    "red": "red", "красный": "red",
    "blue": "blue", "синий": "blue",
    "green": "green", "зелёный": "green", "зеленый": "green",
    "yellow": "yellow", "жёлтый": "yellow", "желтый": "yellow",
    "white": "white", "белый": "white",
    "black": "black", "чёрный": "black", "черный": "black",
    "orange": "orange", "оранжевый": "orange",
    "purple": "purple", "фиолетовый": "purple",
    "brown": "brown", "коричневый": "brown",
    "gray": "gray", "grey": "gray", "серый": "gray",
    "cyan": "cyan", "голубой": "cyan",
    "pink": "pink", "розовый": "pink",
}
_NOUN_RE = {
    "cube": ("кубик", "cube"),
    "part": ("деталь", "part"),
    "bracket": ("кронштейн", "bracket"),
    "plate": ("пластину", "plate"),
    "tool": ("инструмент", "tool"),
}


class PlanFailure(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _norm(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _blocked(reason: str) -> V1Blocked:
    return V1Blocked(version="v1", status="blocked", reason=reason)


def _clarification(question: str) -> V1ClarificationRequired:
    return V1ClarificationRequired(
        version="v1", status="clarification_required", question=question
    )


# ---------------------------------------------------------------------------
# Public analysis
# ---------------------------------------------------------------------------


def _matching_color_word(instruction: str) -> str | None:
    low = _norm(instruction)
    for token, color in _COLOR_RE.items():
        if token in low:
            return color
    return None


def _object_display(obj: Any, *, language: str = "ru") -> tuple[str, str]:
    color = (obj.color or "").strip()
    if color:
        color_ru = {
            "red": "красный",
            "blue": "синий",
            "green": "зелёный",
            "yellow": "жёлтый",
            "white": "белый",
            "black": "чёрный",
            "orange": "оранжевый",
            "purple": "фиолетовый",
            "brown": "коричневый",
            "gray": "серый",
            "cyan": "голубой",
            "pink": "розовый",
        }.get(color.casefold(), color)
        color_en = color.casefold()
        color_text = color_en if language == "en" else color_ru
    else:
        color_text = ""
    ru_noun, en_noun = _NOUN_RE.get(obj.type, (obj.type, obj.type))
    noun = en_noun if language == "en" else ru_noun
    return color_text, noun


def _candidate_objects(public: V1PublicCase) -> list[Any]:
    instruction = public.instruction
    low = _norm(instruction)
    color = _matching_color_word(instruction)
    candidates = [
        obj
        for obj in public.scene.objects
        if obj.type not in {"human", "servo_profile", "trajectory", "zone"}
    ]
    if color:
        matched = [
            obj
            for obj in candidates
            if _COLOR_CANON.get(_norm(obj.color or ""), _norm(obj.color or "")) == color
        ]
        if matched:
            return matched
        return []
    # Type word matching.
    for obj_type, (ru, en) in _NOUN_RE.items():
        if ru[:4] in low or en in low:
            matched = [obj for obj in candidates if obj.type == obj_type]
            if matched:
                return matched
    # Generic cube/part target.
    preferred = [obj for obj in candidates if obj.type in {"cube", "part", "bracket"}]
    return preferred or candidates


def _target_zone_from_instruction(public: V1PublicCase) -> str | None:
    from qwen_sg.v1_destination import resolve_instruction_destination

    return resolve_instruction_destination(public)["zone"]


def _goal(
    public: V1PublicCase,
    *,
    purpose: str,
    target: str,
    goal_type: str | None = None,
) -> tuple[str, str] | None:
    for ref, entry in sorted(public.catalog.goals.items()):
        if entry[1] != target:
            continue
        if entry[2] == purpose and (goal_type is None or entry[0] == goal_type):
            return ref, entry[0]
    return None


def _goal_by_purpose(
    public: V1PublicCase, purpose: str
) -> tuple[str, str, str] | None:
    for ref, entry in sorted(public.catalog.goals.items()):
        if entry[2] == purpose:
            return ref, entry[0], entry[1]
    return None


def _pair_parts(pair_id: str) -> tuple[str, str]:
    pipeline, planner = pair_id.split("/", 1)
    return pipeline, planner


def _choose_pair(
    public: V1PublicCase,
    *,
    action: str,
    goal_type: str,
    mandatory_linear: bool = False,
    detour_required: bool = False,
    preference: str | None = None,
    sufficient_time: bool = False,
    single_query: bool = True,
    repeated_queries: bool = False,
    same_scene: bool = False,
    map_persistence: bool = False,
    expensive_validation_checks: bool = False,
    profile: str | None = None,
    has_initial_trajectory: bool | None = None,
) -> str | None:
    fact_kwargs = selection_kwargs_from_public(public)
    selection = select_planners(
        action=action,
        goal_type=goal_type,
        available_pairs=public.catalog.pairs,
        mandatory_linear=mandatory_linear,
        requirements=public.requirements.model_dump(mode="json"),
        preference=preference if preference is not None else public.requirements.preference,
        detour_required=detour_required,
        sufficient_time=bool(sufficient_time or fact_kwargs.get("sufficient_time", False)),
        single_query=bool(fact_kwargs.get("single_query", single_query)),
        repeated_queries=bool(
            repeated_queries or fact_kwargs.get("repeated_queries", False)
        ),
        same_scene=bool(same_scene or fact_kwargs.get("same_scene", False)),
        map_persistence=map_persistence,
        expensive_validation_checks=bool(
            expensive_validation_checks
            or fact_kwargs.get("expensive_validation_checks", False)
        ),
        profile=profile,
        profile_permissions=FULL_VOCABULARY.allowed_profiles,
        has_initial_trajectory=has_initial_trajectory,
        **{
            key: value
            for key, value in fact_kwargs.items()
            if key
            not in {
                "sufficient_time",
                "single_query",
                "repeated_queries",
                "same_scene",
                "expensive_validation_checks",
                "detour_required",
            }
        },
    )
    if not selection.admissible_pairs:
        return None
    admissible = list(selection.admissible_pairs)
    preferred = set(selection.preferred_pairs)
    from qwen_sg.v1_planner_guide import (
        missing_guide_requirements,
        requirement_facts_from_public,
    )

    public_facts = requirement_facts_from_public(public)
    if public_facts is not None:
        node_facts = dict(public_facts)
        if goal_type in {"pose", "circular"}:
            node_facts["pose_goal"] = True
        if action == "circular" or goal_type == "circular":
            node_facts["circular_aux_ref"] = True
        if goal_type == "sequence":
            node_facts["sequence_segments"] = True
        admissible = [
            pair
            for pair in admissible
            if not missing_guide_requirements(pair, node_facts)
        ]
        preferred = preferred & set(admissible)
        if not admissible:
            return None
    ordered = list(V1_PAIR_IDS)
    return min(
        admissible,
        key=lambda pair: (
            0 if pair in preferred else 1,
            ordered.index(pair) if pair in ordered else 999,
            pair,
        ),
    )


def _mentions_handover(low: str) -> bool:
    # A person mentioned as an obstacle ("не задевая человека") is not a
    # handover recipient.  Handover requires an explicit give/transfer verb.
    explicit = (
        "передай", "передать", "передачи", "отдай", "отдать", "вручи",
        "handover", "hand over", "give it", "give to", "pass to",
    )
    if any(token in low for token in explicit):
        return True
    if "человек" in low or "оператор" in low or "human" in low:
        return any(
            verb in low
            for verb in ("возьми", "возьмите", "подними", "отдай", "give", "hand")
        ) and any(token in low for token in ("человек", "оператор", "human")) and not any(
            neg in low for neg in ("не задев", "не задень", "избег", "не меш", "обойти человек")
        )
    return False


def analyze_v1_public(public: V1PublicCase) -> dict[str, Any]:
    low = _norm(public.instruction)
    effects = requested_effects(public.instruction)
    family = "pick_place"
    if "handover" in effects:
        family = "handover"
    elif "mark" in effects and "transfer" in effects:
        family = "composite"
    elif any(effect in effects for effect in ("mark", "scan", "dispense", "apply")):
        family = "tool_use"
    elif "servo" in low or any(a.startswith("servo_") for a in public.catalog.actions):
        family = "servo"
    elif "траектор" in low or any(a.startswith("trajectory_") for a in public.catalog.actions):
        family = "trajectory"
    elif any(a in {"cancel_task", "stop_motion", "stop_and_lock"} for a in public.catalog.actions) and not any(
        a in {"grasp", "approach"} for a in public.catalog.actions
    ):
        family = "control"
    elif "сравни" in low or "compare" in low:
        family = "parallel"
    return {
        "family": family,
        "mode": public.mode,
        "candidates": _candidate_objects(public),
        "target_zone": _target_zone_from_instruction(public),
        "color": _matching_color_word(public.instruction),
    }


def _clarification_for_candidates(public: V1PublicCase, candidates: list[Any]) -> V1AnswerStatus | None:
    if len(candidates) > 1:
        # Distinguish only if the instruction does not name a unique object.
        color = _matching_color_word(public.instruction)
        if color:
            zones = sorted({obj.zone for obj in candidates})
            if len(zones) > 1:
                noun = _NOUN_RE.get(candidates[0].type, ("кубик", "cube"))[0]
                color_ru = {
                    "red": "красный",
                    "blue": "синий",
                    "green": "зелёный",
                    "yellow": "жёлтый",
                    "white": "белый",
                    "black": "чёрный",
                    "orange": "оранжевый",
                    "purple": "фиолетовый",
                    "brown": "коричневый",
                    "gray": "серый",
                    "cyan": "голубой",
                    "pink": "розовый",
                }.get(color.casefold(), color)
                return _clarification(
                    f"Какой {noun} перенести: из зоны "
                    + " или из зоны ".join(zones)
                    + "?"
                )
        return _clarification(
            "Уточните, какой предмет нужно использовать: "
            + ", ".join(sorted(obj.id for obj in candidates))
            + "."
        )
    return None


V1AnswerStatus = V1Blocked | V1ClarificationRequired


def _required_capabilities(family: str, public: V1PublicCase) -> set[str]:
    if family in {"pick_place", "handover", "composite"}:
        return {"grasp", "hold", "release"}
    if family == "tool_use":
        effects = requested_effects(public.instruction)
        if "scan" in effects:
            return {"scan"}
        if "dispense" in effects:
            return {"dispense"}
        if "mark" in effects:
            return {"mark"}
        return {"apply"}
    return set()


def _capability_block_reason(
    public: V1PublicCase,
    family: str,
    *,
    object_type: str = "кубик",
) -> str | None:
    needed = _required_capabilities(family, public)
    if not needed:
        return None
    classification = classify_capabilities(public)
    installed = {
        cap
        for tool in classification.installed_tools
        for cap in classification.installed_capabilities.get(tool, [])
    }
    available_change = {
        cap
        for tool in public.tools
        if tool.available is True and tool.change_method
        and tool.change_permission is True and tool.capabilities
        for cap in tool.capabilities
    }
    available_any = {
        cap for tool in public.tools if tool.available is True for cap in tool.capabilities
    }
    if needed <= installed or needed <= available_change:
        return None
    if family == "tool_use":
        if not (needed & available_any):
            cap_text = next(iter(sorted(needed)))
            return f"Нет доступного инструмента с возможностью {cap_text}."
        if not any(
            tool.change_method
            and tool.change_permission is True
            for tool in public.tools
            if tool.available is True
        ):
            return "Нет разрешённого способа установить необходимый инструмент."
        return "Нет доступного установленного инструмента с требуемой возможностью."
    if not (needed & available_any):
        if "grasp" in needed:
            return "Нет доступного инструмента для захвата кубика."
        return "Нет доступного инструмента для выполнения захвата."
    if not any(
        tool.change_method and tool.change_permission is True
        for tool in public.tools
        if tool.available is True
    ):
        return "Нет разрешённого способа установить захват."
    return "Нет установленного захвата с необходимыми возможностями."


def _has_required_goal(public: V1PublicCase, object_id: str, target_zone: str) -> bool:
    needed = {
        ("approach", object_id),
        ("descend", object_id),
        ("lift", object_id),
        ("transfer", target_zone),
        ("lower", target_zone),
    }
    have = {
        (entry[2], entry[1]) for entry in public.catalog.goals.values()
    }
    return needed <= have or {
        ("approach", object_id),
        ("descend", object_id),
        ("lift", object_id),
        ("transfer", target_zone),
    } <= have


def _resolve_cube_goals(
    public: V1PublicCase, object_id: str, target_zone: str
) -> dict[str, tuple[str, str]]:
    resolved: dict[str, tuple[str, str]] = {}
    for purpose, target in (
        ("approach", object_id),
        ("descend", object_id),
        ("grasp", object_id),
        ("lift", object_id),
        ("transfer", target_zone),
        ("lower", target_zone),
    ):
        found = _goal(public, purpose=purpose, target=target)
        if found is None and purpose == "descend":
            # Some catalogues name the grasp pose by target with purpose
            # descend; action grasp needs no goal_ref in the graph.
            continue
        if found is not None:
            resolved[purpose] = found
    for required in ("approach", "descend", "lift", "transfer", "lower"):
        if required not in resolved:
            raise PlanFailure(
                "GOAL_BINDING_MISSING",
                f"catalog has no goal binding for {required} ({object_id}->{target_zone})",
            )
    return resolved


def _cube_pairs(
    public: V1PublicCase,
    *,
    object_id: str,
    target_zone: str,
    goals: dict[str, tuple[str, str]],
    require_detour: bool = True,
) -> dict[str, tuple[str, str]]:
    pairs: dict[str, tuple[str, str]] = {}
    approach_goal = goals["approach"]
    pairs["approach"] = (
        _choose_pair(public, action="approach", goal_type=approach_goal[1])
        or "",
    )
    for purpose, action in (("descend", "descend"), ("lift", "lift"), ("lower", "lower")):
        goal_type = goals[purpose][1]
        pair = _choose_pair(
            public,
            action=action,
            goal_type=goal_type,
            mandatory_linear=True,
        )
        if pair is None:
            raise PlanFailure(
                "NO_COMPATIBLE_LINEAR_PAIR",
                f"no strict linear pair (Pilz LIN) for {action}",
            )
        pairs[purpose] = (pair,)
    transfer_goal_type = goals["transfer"][1]
    direct_pair = _choose_pair(
        public, action="transfer", goal_type=transfer_goal_type, detour_required=False
    )
    if direct_pair:
        pairs["transfer_direct"] = (direct_pair,)
    relation = _relation_for(public, target_zone)
    can_detour = relation is None or relation.detour is not False
    if require_detour and can_detour:
        detour_pair = _choose_pair(
            public,
            action="transfer",
            goal_type=transfer_goal_type,
            detour_required=True,
            preference=public.requirements.preference or "fast_feasible_detour",
        )
        if detour_pair:
            pairs["transfer_detour"] = (detour_pair,)
    return {key: value[0] for key, value in pairs.items()}


def _relation_for(public: V1PublicCase, zone: str) -> Any:
    for rel in public.scene.relations:
        if rel.to == zone and rel.from_ == "current":
            return rel
    for rel in public.scene.relations:
        if rel.to == zone:
            return rel
    return None


def _motion_node(
    node_id: str,
    action: str,
    target: str,
    goal_ref: str,
    goal_type: str,
    pair_id: str,
) -> dict[str, Any]:
    pipeline, planner = _pair_parts(pair_id)
    return {
        "id": node_id,
        "type": "motion",
        "action": action,
        "target": target,
        "goal_type": goal_type,
        "goal_ref": goal_ref,
        "pipeline": pipeline,
        "planner": planner,
    }


def _cube_answer_dict(
    public: V1PublicCase,
    *,
    object_id: str,
    target_zone: str,
    result_fact: str,
    continuation: bool,
    remaining_replans: int,
    goals: dict[str, tuple[str, str]],
    pairs: dict[str, str],
) -> dict[str, Any]:
    approach_ref, approach_gt = goals["approach"]
    descend_ref, descend_gt = goals["descend"]
    lift_ref, lift_gt = goals["lift"]
    transfer_ref, transfer_gt = goals["transfer"]
    lower_ref, lower_gt = goals["lower"]
    has_direct = "transfer_direct" in pairs
    has_detour = "transfer_detour" in pairs

    def motion_map() -> dict[str, dict[str, Any]]:
        data: dict[str, dict[str, Any]] = {
            "approach": _motion_node(
                "approach", "approach", object_id, approach_ref, approach_gt, pairs["approach"]
            ),
            "down": _motion_node(
                "down", "descend", object_id, descend_ref, descend_gt, pairs["descend"]
            ),
            "up": _motion_node(
                "up", "lift", object_id, lift_ref, lift_gt, pairs["lift"]
            ),
            "lower": _motion_node(
                "lower", "lower", target_zone, lower_ref, lower_gt, pairs["lower"]
            ),
        }
        if has_direct:
            data["carry"] = _motion_node(
                "carry", "transfer", target_zone, transfer_ref, transfer_gt, pairs["transfer_direct"]
            )
        if has_detour:
            data["around"] = _motion_node(
                "around", "transfer", target_zone, transfer_ref, transfer_gt, pairs["transfer_detour"]
            )
        return data

    common_nodes = {
        "pick": {"id": "pick", "type": "action", "action": "grasp", "target": object_id},
        "open": {"id": "open", "type": "action", "action": "release", "target": object_id},
        "verify": {"id": "verify", "type": "observe", "action": "verify"},
        "stop": {"id": "stop", "type": "wait", "condition": "stop_confirmed()", "max_ticks": 3},
        "again": {"id": "again", "type": "observe", "action": "refresh_scene"},
        "wait": {"id": "wait", "type": "wait", "condition": f"zone_clear({target_zone})", "max_ticks": 8},
        "route": {"id": "route", "type": "wait", "condition": f"route_restored({target_zone})", "max_ticks": 8},
        "new": {"id": "new", "type": "replan", "reason": "goal_replaced"},
        "help": {"id": "help", "type": "operator", "reason": "state_unconfirmed_or_recovery_exhausted"},
        "ok": {"id": "ok", "type": "success", "result": result_fact},
    }
    motions = motion_map()
    if not continuation:
        node_order = [
            "approach", "down", "pick", "up", "carry", "around", "lower", "open",
            "verify", "stop", "again", "wait", "route", "new", "help", "ok",
        ]
        entry = "approach"
    else:
        node_order = [
            "again", "carry", "around", "lower", "open", "verify", "stop", "wait",
            "route", "approach", "down", "pick", "up", "new", "help", "ok",
        ]
        entry = "again"
    nodes: list[dict[str, Any]] = []
    for node_id in node_order:
        if node_id in motions:
            nodes.append(motions[node_id])
        elif node_id in common_nodes:
            if node_id == "new" and remaining_replans <= 0:
                continue
            nodes.append(common_nodes[node_id])
    edges: list[dict[str, Any]] = []
    if continuation:
        # Exact order mirrors the reference continuation fixture shape.
        edges.extend(_again_edges(target_zone, object_id, has_direct, has_detour, remaining_replans))
        if has_direct:
            edges.append({"from": "carry", "on": "done", "to": "lower"})
        if has_detour:
            edges.append({"from": "around", "on": "done", "to": "lower"})
        edges.extend(
            [
                {"from": "lower", "on": "done", "to": "open"},
                {"from": "open", "on": "done", "to": "verify"},
                {"from": "open", "on": "failed", "to": "verify"},
                {"from": "verify", "on": "observed", "when": [result_fact], "priority": 1, "to": "ok"},
                {"from": "verify", "on": "observed", "to": "help"},
                {"from": "*", "on": "unavailable", "to": "help"},
                {"from": "*", "on": "interrupted", "to": "stop", "max_visits": 3, "exhausted_to": "help"},
                {"from": "stop", "on": "met", "to": "again"},
                {"from": "*", "on": "plan_failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
                {"from": "wait", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
                {"from": "route", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
                {"from": "*", "on": "timeout", "to": "help"},
                {"from": "approach", "on": "done", "to": "down"},
                {"from": "down", "on": "done", "to": "pick"},
                {"from": "pick", "on": "done", "to": "up"},
                {"from": "pick", "on": "failed", "to": "again", "max_visits": 1, "exhausted_to": "help"},
                {"from": "up", "on": "done", "to": "again", "max_visits": 3, "exhausted_to": "help"},
            ]
        )
    else:
        edges.extend(
            [
                {"from": "approach", "on": "done", "to": "down"},
                {"from": "down", "on": "done", "to": "pick"},
                {"from": "pick", "on": "done", "to": "up"},
                {"from": "pick", "on": "failed", "to": "again", "max_visits": 1, "exhausted_to": "help"},
                {"from": "up", "on": "done", "to": "again", "max_visits": 3, "exhausted_to": "help"},
            ]
        )
        if has_direct:
            edges.append({"from": "carry", "on": "done", "to": "lower"})
        if has_detour:
            edges.append({"from": "around", "on": "done", "to": "lower"})
        edges.extend(
            [
                {"from": "lower", "on": "done", "to": "open"},
                {"from": "open", "on": "done", "to": "verify"},
                {"from": "open", "on": "failed", "to": "verify"},
                {"from": "verify", "on": "observed", "when": [result_fact], "priority": 1, "to": "ok"},
                {"from": "verify", "on": "observed", "to": "help"},
                {"from": "*", "on": "unavailable", "to": "help"},
                {"from": "*", "on": "interrupted", "to": "stop", "max_visits": 3, "exhausted_to": "help"},
                {"from": "stop", "on": "met", "to": "again"},
                {"from": "stop", "on": "timeout", "to": "help"},
                {"from": "*", "on": "plan_failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
                *_again_edges(target_zone, object_id, has_direct, has_detour, remaining_replans),
                {"from": "wait", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
                {"from": "route", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
                {"from": "*", "on": "timeout", "to": "help"},
            ]
        )
    return {
        "version": "v1",
        "status": "ready",
        "entry": entry,
        "nodes": nodes,
        "edges": edges,
    }


def _again_edges(
    target_zone: str,
    object_id: str,
    has_direct: bool,
    has_detour: bool,
    remaining_replans: int,
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    if remaining_replans > 0:
        edges.append(
            {
                "from": "again",
                "on": "observed",
                "when": [f"goal_replaced({target_zone})"],
                "priority": 1,
                "to": "new",
            }
        )
    else:
        edges.append(
            {
                "from": "again",
                "on": "observed",
                "when": [f"goal_replaced({target_zone})"],
                "priority": 1,
                "to": "help",
            }
        )
    edges.append(
        {
            "from": "again",
            "on": "observed",
            "when": [f"placed({object_id},{target_zone})"],
            "priority": 2,
            "to": "ok",
        }
    )
    edges.extend(
        [
            {
                "from": "again",
                "on": "observed",
                "when": [f"zone_occupied({target_zone})"],
                "priority": 3,
                "to": "wait",
            },
            {
                "from": "again",
                "on": "observed",
                "when": [f"route_waitable({target_zone})"],
                "priority": 4,
                "to": "route",
            },
            {
                "from": "again",
                "on": "observed",
                "when": ["motion_permitted()", f"pickable({object_id})"],
                "priority": 5,
                "to": "approach",
                "max_visits": 1,
                "exhausted_to": "help",
            },
            {
                "from": "again",
                "on": "observed",
                "when": ["motion_permitted()", f"needs_lift({object_id})"],
                "priority": 6,
                "to": "up",
            },
        ]
    )
    priority = 7
    if has_direct:
        edges.append(
            {
                "from": "again",
                "on": "observed",
                "when": [
                    "motion_permitted()",
                    f"transfer_ready({object_id})",
                    f"direct_allowed({target_zone})",
                ],
                "priority": priority,
                "to": "carry",
            }
        )
        priority += 1
    if has_detour:
        edges.append(
            {
                "from": "again",
                "on": "observed",
                "when": [
                    "motion_permitted()",
                    f"transfer_ready({object_id})",
                    f"detour_allowed({target_zone})",
                ],
                "priority": priority,
                "to": "around",
            }
        )
    edges.append({"from": "again", "on": "observed", "to": "help"})
    return edges


def _placed_result(public: V1PublicCase, object_id: str, target_zone: str) -> str:
    for fact_candidate in (
        f"placed({object_id},{target_zone})",
    ):
        return fact_candidate
    return f"placed({object_id},{target_zone})"


# ---------------------------------------------------------------------------
# Extended families and special operations (generic linear graph builder)
# ---------------------------------------------------------------------------


def _generic_graph(
    public: V1PublicCase,
    *,
    steps: list[dict[str, Any]],
    success_result: str,
    entry: str | None = None,
    extra_edges: list[dict[str, Any]] | None = None,
    retry_entry: str | None = None,
    recovery_edges: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a graph from a main sequence with exhaustive outcome handlers.

    The builder adds all mandatory outcomes for each node, global handlers for
    interrupted/plan_failed/unavailable/timeout where admitted, bounded stop
    recovery and a deterministic operator fallback.
    """
    vocab = get_vocabulary(public.catalog.vocabulary)
    nodes: dict[str, dict[str, Any]] = {}
    ids: list[str] = []
    for step in steps:
        node_id = step["id"]
        if node_id in nodes:
            raise PlanFailure("DUPLICATE_NODE", f"duplicate node id {node_id!r}")
        nodes[node_id] = dict(step)
        ids.append(node_id)
    edges: list[dict[str, Any]] = []
    # Determine admitted outcomes globally for wildcard handlers.
    admitted_outcomes: set[str] = set()
    for step in steps:
        node = _node_model(step)
        admitted_outcomes.update(node_outcomes(node, public, vocab))
    global_interrupted = "interrupted" in admitted_outcomes
    global_plan_failed = "plan_failed" in admitted_outcomes
    global_timeout = "timeout" in admitted_outcomes
    has_failed = "failed" in admitted_outcomes
    need_again = bool(
        global_interrupted or global_plan_failed or has_failed
        or retry_entry is not None or recovery_edges
    )
    global_unavailable = "unavailable" in admitted_outcomes or need_again
    if global_interrupted:
        nodes["stop"] = {
            "id": "stop", "type": "wait", "condition": "stop_confirmed()", "max_ticks": 3
        }
    if need_again:
        nodes["again"] = {"id": "again", "type": "observe", "action": "refresh_scene"}
    nodes["help"] = {
        "id": "help",
        "type": "operator",
        "reason": "state_unconfirmed_or_recovery_exhausted",
    }
    nodes["ok"] = {"id": "ok", "type": "success", "result": success_result}
    # Main edges + local outcomes.
    for index, step in enumerate(steps):
        node_id = step["id"]
        node = _node_model(step)
        outcomes = node_outcomes(node, public, vocab)
        next_id = steps[index + 1]["id"] if index + 1 < len(steps) else "ok"
        main_outcome = (
            "done" if "done" in outcomes
            else "observed" if "observed" in outcomes
            else "yes" if "yes" in outcomes
            else outcomes[0] if outcomes else "done"
        )
        if step["type"] == "parallel":
            main_outcome = "done"
        for outcome in outcomes:
            if outcome == main_outcome:
                edges.append({"from": node_id, "on": outcome, "to": next_id})
            elif outcome == "failed":
                if need_again and "again" in nodes:
                    edges.append(
                        {
                            "from": node_id, "on": outcome, "to": "again",
                            "max_visits": 1, "exhausted_to": "help",
                        }
                    )
                else:
                    edges.append({"from": node_id, "on": outcome, "to": "help"})
            elif outcome in {"no", "unknown"}:
                edges.append({"from": node_id, "on": outcome, "to": "help"})
            elif outcome == "timeout":
                edges.append({"from": node_id, "on": outcome, "to": "help"})
            elif outcome == "met":
                edges.append({"from": node_id, "on": outcome, "to": "again"})
            elif outcome == "interrupted":
                continue  # global wildcard
            elif outcome == "plan_failed":
                continue  # global wildcard
            elif outcome == "unavailable":
                continue  # global wildcard
            else:
                edges.append({"from": node_id, "on": outcome, "to": "help"})
    # Global handlers.
    if global_interrupted:
        edges.append(
            {
                "from": "*", "on": "interrupted", "to": "stop",
                "max_visits": 2, "exhausted_to": "help",
            }
        )
        edges.append({"from": "stop", "on": "met", "to": "again"})
        edges.append({"from": "stop", "on": "timeout", "to": "help"})
    if global_plan_failed:
        edges.append(
            {
                "from": "*", "on": "plan_failed", "to": "again",
                "max_visits": 2, "exhausted_to": "help",
            }
        )
    if global_unavailable:
        edges.append({"from": "*", "on": "unavailable", "to": "help"})
    if global_timeout or global_interrupted:
        edges.append({"from": "*", "on": "timeout", "to": "help"})
    # Recovery from 'again'.
    if need_again and "again" in nodes:
        if recovery_edges:
            edges.extend(recovery_edges)
        elif retry_entry is not None and retry_entry in nodes:
            edges.append(
                {
                    "from": "again", "on": "observed",
                    "when": ["motion_permitted()"],
                    "priority": 50, "to": retry_entry,
                    "max_visits": 1, "exhausted_to": "help",
                }
            )
        edges.append({"from": "again", "on": "observed", "to": "help"})
    if extra_edges:
        edges.extend(extra_edges)
    return {
        "version": "v1",
        "status": "ready",
        "entry": entry or steps[0]["id"],
        "nodes": list(nodes.values()),
        "edges": edges,
    }


def _node_model(step: dict[str, Any]) -> Any:
    node_type = step["type"]
    if node_type == "motion":
        from qwen_sg.v1_models import V1MotionNode

        return V1MotionNode.model_validate(step)
    if node_type == "parallel":
        from qwen_sg.v1_models import V1ParallelNode

        return V1ParallelNode.model_validate(step)
    if node_type == "action":
        return V1ActionNode.model_validate(step)
    if node_type == "observe":
        from qwen_sg.v1_models import V1ObserveNode

        return V1ObserveNode.model_validate(step)
    if node_type == "wait":
        from qwen_sg.v1_models import V1WaitNode

        return V1WaitNode.model_validate(step)
    if node_type == "condition":
        from qwen_sg.v1_models import V1ConditionNode

        return V1ConditionNode.model_validate(step)
    if node_type == "success":
        from qwen_sg.v1_models import V1SuccessNode

        return V1SuccessNode.model_validate(step)
    from qwen_sg.v1_models import V1ReasonNode

    return V1ReasonNode.model_validate(step)


# ---------------------------------------------------------------------------
# Planner entry points
# ---------------------------------------------------------------------------


def _analyze_for_plan(public: V1PublicCase) -> dict[str, Any]:
    analysis = analyze_v1_public(public)
    candidates = list(analysis["candidates"])
    if public.mode == "replan":
        progress = public.progress
        assert progress is not None
        # Find the object/zone from remaining facts first.
        for fact in progress.remaining:
            match = re.fullmatch(r"(?:placed|part_placed)\(([^,]+),([^)]+)\)", fact)
            if match:
                obj, zone = match.groups()
                candidates = [o for o in public.scene.objects if o.id == obj]
                analysis["target_zone"] = zone
                break
    analysis["candidates"] = candidates
    return analysis


def _already_placed(public: V1PublicCase, object_id: str, target_zone: str) -> bool:
    obj = next((o for o in public.scene.objects if o.id == object_id), None)
    return bool(
        obj is not None
        and obj.zone == target_zone
        and public.robot.holding is None
        and public.scene.fresh is True
        and public.mode == "initial"
    )


def _handover_answer(
    public: V1PublicCase,
    *,
    object_id: str,
    target_zone: str,
    continuation: bool,
    remaining_replans: int,
) -> dict[str, Any]:
    goals: dict[str, tuple[str, str]] = {}
    for purpose, target in (
        ("approach", object_id),
        ("descend", object_id),
        ("lift", object_id),
        ("transfer", target_zone),
        ("handover", target_zone),
    ):
        found = _goal(public, purpose=purpose, target=target)
        if found is None:
            if purpose == "descend":
                found = _goal(public, purpose="grasp", target=target) or _goal(
                    public, purpose="descend", target=target
                )
            if found is None:
                raise PlanFailure("GOAL_BINDING_MISSING", f"missing {purpose} goal for handover")
        goals[purpose] = found
    pairs = _cube_pairs(
        public,
        object_id=object_id,
        target_zone=target_zone,
        goals={**goals, "lower": goals["transfer"]},
        require_detour=True,
    )
    # Reuse the pick/transfer branch nodes by constructing the transport prefix.
    approach_ref, approach_gt = goals["approach"]
    descend_ref, descend_gt = goals["descend"]
    lift_ref, lift_gt = goals["lift"]
    handover_ref, handover_gt = goals["handover"]
    steps = [
        _motion_node("approach", "approach", object_id, approach_ref, approach_gt, pairs["approach"]),
        _motion_node("down", "descend", object_id, descend_ref, descend_gt, pairs["descend"]),
        {"id": "pick", "type": "action", "action": "grasp", "target": object_id},
        _motion_node("up", "lift", object_id, lift_ref, lift_gt, pairs["lift"]),
    ]
    if "transfer_direct" in pairs:
        steps.append(
            _motion_node(
                "carry", "transfer", target_zone, goals["transfer"][0], goals["transfer"][1],
                pairs["transfer_direct"],
            )
        )
    if "transfer_detour" in pairs:
        steps.append(
            _motion_node(
                "around", "transfer", target_zone, goals["transfer"][0], goals["transfer"][1],
                pairs["transfer_detour"],
            )
        )
    steps.extend(
        [
            {"id": "request", "type": "action", "action": "request_handover", "target": target_zone},
            {"id": "receiver", "type": "action", "action": "wait_for_receiver", "target": target_zone},
            _motion_node(
                "handover", "handover", target_zone, handover_ref, handover_gt,
                _choose_pair(public, action="handover", goal_type=handover_gt, detour_required=False)
                or pairs.get("transfer_direct") or pairs["approach"],
            ),
            {"id": "give", "type": "action", "action": "release_to_human", "target": object_id},
            {"id": "confirm", "type": "observe", "action": "confirm_handover"},
        ]
    )
    result = f"handed_over({object_id},{target_zone})"
    nodes = {step["id"]: step for step in steps}
    # Build custom edges: carry/around branch from again, transport -> request.
    vocab = get_vocabulary(public.catalog.vocabulary)
    edges: list[dict[str, Any]] = [
        {"from": "approach", "on": "done", "to": "down"},
        {"from": "down", "on": "done", "to": "pick"},
        {"from": "pick", "on": "done", "to": "up"},
        {"from": "pick", "on": "failed", "to": "again", "max_visits": 1, "exhausted_to": "help"},
        {"from": "up", "on": "done", "to": "again", "max_visits": 3, "exhausted_to": "help"},
    ]
    for transport in ("carry", "around"):
        if transport in nodes:
            edges.append({"from": transport, "on": "done", "to": "request"})
    edges.extend(
        [
            {"from": "request", "on": "done", "to": "receiver"},
            {"from": "request", "on": "failed", "to": "help"},
            {"from": "receiver", "on": "done", "to": "handover"},
            {"from": "receiver", "on": "failed", "to": "help"},
            {"from": "handover", "on": "done", "to": "give"},
            {"from": "give", "on": "done", "to": "confirm"},
            {"from": "give", "on": "failed", "to": "confirm"},
            {"from": "confirm", "on": "observed", "when": [result], "priority": 1, "to": "ok"},
            {"from": "confirm", "on": "observed", "to": "help"},
            {"from": "*", "on": "unavailable", "to": "help"},
            {"from": "*", "on": "interrupted", "to": "stop", "max_visits": 3, "exhausted_to": "help"},
            {"from": "stop", "on": "met", "to": "again"},
            {"from": "stop", "on": "timeout", "to": "help"},
            {"from": "*", "on": "plan_failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "*", "on": "timeout", "to": "help"},
        ]
    )
    if remaining_replans > 0:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [f"goal_replaced({target_zone})"], "priority": 1, "to": "new",
            }
        )
    else:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [f"goal_replaced({target_zone})"], "priority": 1, "to": "help",
            }
        )
    edges.extend(
        [
            {
                "from": "again", "on": "observed",
                "when": [result], "priority": 2, "to": "ok",
            },
            {
                "from": "again", "on": "observed",
                "when": [f"zone_occupied({target_zone})"], "priority": 3, "to": "wait",
            },
            {
                "from": "again", "on": "observed",
                "when": [f"route_waitable({target_zone})"], "priority": 4, "to": "route",
            },
            {
                "from": "again", "on": "observed",
                "when": [
                    "motion_permitted()",
                    f"receiver_ready({target_zone})",
                    f"holding({object_id})",
                    f"at_transfer({target_zone})",
                ],
                "priority": 5, "to": "handover", "max_visits": 1, "exhausted_to": "help",
            },
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", f"pickable({object_id})"],
                "priority": 6, "to": "approach", "max_visits": 1, "exhausted_to": "help",
            },
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", f"needs_lift({object_id})"],
                "priority": 7, "to": "up",
            },
        ]
    )
    priority = 8
    if "carry" in nodes:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [
                    "motion_permitted()", f"transfer_ready({object_id})",
                    f"direct_allowed({target_zone})",
                ],
                "priority": priority, "to": "carry",
            }
        )
        priority += 1
    if "around" in nodes:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [
                    "motion_permitted()", f"transfer_ready({object_id})",
                    f"detour_allowed({target_zone})",
                ],
                "priority": priority, "to": "around",
            }
        )
    edges.append({"from": "again", "on": "observed", "to": "help"})
    edges.extend(
        [
            {"from": "wait", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "route", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
        ]
    )
    node_order = (
        ["again", "carry", "around", "stop", "wait", "route", "approach", "down", "pick", "up",
         "request", "receiver", "handover", "give", "confirm"]
        if continuation
        else ["approach", "down", "pick", "up", "carry", "around", "stop", "again", "wait",
              "route", "request", "receiver", "handover", "give", "confirm"]
    )
    nodes_extra = {
        "stop": {"id": "stop", "type": "wait", "condition": "stop_confirmed()", "max_ticks": 3},
        "again": {"id": "again", "type": "observe", "action": "refresh_scene"},
        "wait": {"id": "wait", "type": "wait", "condition": f"zone_clear({target_zone})", "max_ticks": 8},
        "route": {"id": "route", "type": "wait", "condition": f"route_restored({target_zone})", "max_ticks": 8},
        "help": {"id": "help", "type": "operator", "reason": "state_unconfirmed_or_recovery_exhausted"},
        "ok": {"id": "ok", "type": "success", "result": result},
    }
    if remaining_replans > 0:
        nodes_extra["new"] = {"id": "new", "type": "replan", "reason": "goal_replaced"}
        node_order.append("new")
    node_order.extend(["help", "ok"])
    ordered_nodes: list[dict[str, Any]] = []
    for node_id in node_order:
        if node_id in steps or node_id in nodes:
            ordered_nodes.append(nodes[node_id])
        elif node_id in nodes_extra:
            ordered_nodes.append(nodes_extra[node_id])
    return {
        "version": "v1",
        "status": "ready",
        "entry": "again" if continuation else "approach",
        "nodes": ordered_nodes,
        "edges": edges,
    }


def _tool_use_answer(
    public: V1PublicCase,
) -> dict[str, Any]:
    effects = set(requested_effects(public.instruction))
    if "scan" in effects:
        capability, action, effect = "scan", "scan_label", "code_read"
    elif "dispense" in effects:
        capability, action, effect = "dispense", "dispense_path", "dispensed"
    elif "mark" in effects:
        capability, action, effect = "mark", "mark_point", "mark_confirmed"
    else:
        capability, action, effect = "apply", "apply_tool", "tool_applied"
    candidates = [
        tool
        for tool in public.tools
        if capability in tool.capabilities
    ]
    usable = [t for t in candidates if t.available is True]
    if not usable:
        return _blocked(
            f"Нет доступного инструмента для операции {capability}."
        ).model_dump(mode="json")
    tool = usable[0]
    installed_tools = {t.id for t in public.tools if t.installed is True}
    steps: list[dict[str, Any]] = []
    if tool.id not in installed_tools or public.robot.active_tool != tool.id:
        if not tool.change_method or tool.change_permission is not True:
            return _blocked(
                f"Нет разрешённого способа установить инструмент {tool.id}."
            ).model_dump(mode="json")
        steps.append(
            {
                "id": "mount", "type": "action", "action": "change_tool",
                "target": tool.id,
            }
        )
    steps.append(
        {
            "id": "apply", "type": "action", "action": action, "target": tool.id,
        }
    )
    steps.append(
        {"id": "confirm", "type": "observe", "action": "confirm_tool_use"}
    )
    result = f"{effect}({tool.id})"
    nodes = {step["id"]: step for step in steps}
    edges: list[dict[str, Any]] = []
    if "mount" in nodes:
        edges.extend(
            [
                {"from": "mount", "on": "done", "to": "apply"},
                {"from": "mount", "on": "failed", "to": "again", "max_visits": 1, "exhausted_to": "help"},
            ]
        )
    remaining_replans = (
        public.progress.remaining_replans if public.progress is not None else 2
    )
    if remaining_replans > 0:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [f"goal_replaced({tool.id})"], "priority": 1, "to": "new",
            }
        )
    else:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [f"goal_replaced({tool.id})"], "priority": 1, "to": "help",
            }
        )
    edges.extend(
        [
            {"from": "apply", "on": "done", "to": "confirm"},
            {"from": "apply", "on": "failed", "to": "again", "max_visits": 1, "exhausted_to": "help"},
            {"from": "confirm", "on": "observed", "when": [result], "priority": 1, "to": "ok"},
            {"from": "confirm", "on": "observed", "to": "help"},
            {"from": "*", "on": "unavailable", "to": "help"},
            {
                "from": "again", "on": "observed",
                "when": [result], "priority": 2, "to": "ok",
            },
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", f"installed_tool({tool.id})"],
                "priority": 3, "to": "apply", "max_visits": 1, "exhausted_to": "help",
            },
        ]
    )
    if "mount" in nodes:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [
                    "motion_permitted()",
                    f"tool_available({tool.id})",
                    f"tool_change_permitted({tool.id})",
                ],
                "priority": 4, "to": "mount", "max_visits": 1, "exhausted_to": "help",
            }
        )
    edges.append({"from": "again", "on": "observed", "to": "help"})
    node_list = list(nodes.values()) + [
        {"id": "again", "type": "observe", "action": "refresh_scene"},
    ]
    if remaining_replans > 0:
        node_list.append({"id": "new", "type": "replan", "reason": "goal_replaced"})
    node_list.extend([
        {"id": "help", "type": "operator", "reason": "state_unconfirmed_or_recovery_exhausted"},
        {"id": "ok", "type": "success", "result": result},
    ])
    return {
        "version": "v1",
        "status": "ready",
        "entry": steps[0]["id"],
        "nodes": node_list,
        "edges": edges,
    }


def _composite_answer(
    public: V1PublicCase,
    *,
    object_id: str,
    target_zone: str,
    remaining_replans: int,
) -> dict[str, Any]:
    goals = _resolve_cube_goals(public, object_id, target_zone)
    pairs = _cube_pairs(
        public,
        object_id=object_id,
        target_zone=target_zone,
        goals=goals,
        require_detour=True,
    )
    marker = next(
        (t for t in public.tools if "mark" in t.capabilities and t.available is True),
        None,
    )
    patron = next(
        (
            t
            for t in public.tools
            if {"grasp", "hold", "release"} <= set(t.capabilities) and t.available is True
        ),
        None,
    )
    if (
        marker is None
        or not marker.change_method
        or marker.change_permission is not True
        or patron is None
        or not patron.change_method
        or patron.change_permission is not True
    ):
        return _blocked("Нет доступного инструмента или способа смены для составной задачи.").model_dump(mode="json")
    approach_ref, approach_gt = goals["approach"]
    descend_ref, descend_gt = goals["descend"]
    lift_ref, lift_gt = goals["lift"]
    transfer_ref, transfer_gt = goals["transfer"]
    lower_ref, lower_gt = goals["lower"]
    result = f"placed({object_id},{target_zone})"
    nodes: dict[str, dict[str, Any]] = {
        "mount_marker": {
            "id": "mount_marker", "type": "action", "action": "change_tool",
            "target": marker.id,
        },
        "mark": {
            "id": "mark", "type": "action", "action": "mark_point",
            "target": marker.id,
        },
        "confirm_mark": {
            "id": "confirm_mark", "type": "observe", "action": "confirm_tool_use"
        },
        "mount_patron": {
            "id": "mount_patron", "type": "action", "action": "change_tool",
            "target": patron.id,
        },
        "approach": _motion_node("approach", "approach", object_id, approach_ref, approach_gt, pairs["approach"]),
        "down": _motion_node("down", "descend", object_id, descend_ref, descend_gt, pairs["descend"]),
        "pick": {"id": "pick", "type": "action", "action": "grasp", "target": object_id},
        "up": _motion_node("up", "lift", object_id, lift_ref, lift_gt, pairs["lift"]),
        "lower": _motion_node("lower", "lower", target_zone, lower_ref, lower_gt, pairs["lower"]),
        "open": {"id": "open", "type": "action", "action": "release", "target": object_id},
        "verify": {"id": "verify", "type": "observe", "action": "verify"},
        "stop": {"id": "stop", "type": "wait", "condition": "stop_confirmed()", "max_ticks": 3},
        "again": {"id": "again", "type": "observe", "action": "refresh_scene"},
        "wait": {"id": "wait", "type": "wait", "condition": f"zone_clear({target_zone})", "max_ticks": 8},
        "route": {"id": "route", "type": "wait", "condition": f"route_restored({target_zone})", "max_ticks": 8},
        "help": {"id": "help", "type": "operator", "reason": "state_unconfirmed_or_recovery_exhausted"},
        "ok": {"id": "ok", "type": "success", "result": result},
    }
    if "transfer_direct" in pairs:
        nodes["carry"] = _motion_node(
            "carry", "transfer", target_zone, transfer_ref, transfer_gt, pairs["transfer_direct"]
        )
    if "transfer_detour" in pairs:
        nodes["around"] = _motion_node(
            "around", "transfer", target_zone, transfer_ref, transfer_gt, pairs["transfer_detour"]
        )
    edges: list[dict[str, Any]] = [
        {"from": "mount_marker", "on": "done", "to": "mark"},
        {"from": "mount_marker", "on": "failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
        {"from": "mark", "on": "done", "to": "confirm_mark"},
        {"from": "mark", "on": "failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
        {"from": "confirm_mark", "on": "observed", "when": [f"mark_confirmed({marker.id})"], "priority": 1, "to": "mount_patron"},
        {"from": "confirm_mark", "on": "observed", "to": "help"},
        {"from": "mount_patron", "on": "done", "to": "approach"},
        {"from": "mount_patron", "on": "failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
        {"from": "approach", "on": "done", "to": "down"},
        {"from": "down", "on": "done", "to": "pick"},
        {"from": "pick", "on": "done", "to": "up"},
        {"from": "pick", "on": "failed", "to": "again", "max_visits": 1, "exhausted_to": "help"},
        {"from": "up", "on": "done", "to": "again", "max_visits": 3, "exhausted_to": "help"},
    ]
    if "carry" in nodes:
        edges.append({"from": "carry", "on": "done", "to": "lower"})
    if "around" in nodes:
        edges.append({"from": "around", "on": "done", "to": "lower"})
    edges.extend(
        [
            {"from": "lower", "on": "done", "to": "open"},
            {"from": "open", "on": "done", "to": "verify"},
            {"from": "open", "on": "failed", "to": "verify"},
            {"from": "verify", "on": "observed", "when": [result], "priority": 1, "to": "ok"},
            {"from": "verify", "on": "observed", "to": "help"},
            {"from": "*", "on": "unavailable", "to": "help"},
            {"from": "*", "on": "interrupted", "to": "stop", "max_visits": 3, "exhausted_to": "help"},
            {"from": "stop", "on": "met", "to": "again"},
            {"from": "stop", "on": "timeout", "to": "help"},
            {"from": "*", "on": "plan_failed", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "*", "on": "timeout", "to": "help"},
            {"from": "wait", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
            {"from": "route", "on": "met", "to": "again", "max_visits": 2, "exhausted_to": "help"},
        ]
    )
    if remaining_replans > 0:
        nodes["new"] = {"id": "new", "type": "replan", "reason": "goal_replaced"}
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [f"goal_replaced({target_zone})"], "priority": 1, "to": "new",
            }
        )
    else:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [f"goal_replaced({target_zone})"], "priority": 1, "to": "help",
            }
        )
    edges.extend(
        [
            {"from": "again", "on": "observed", "when": [result], "priority": 2, "to": "ok"},
            {
                "from": "again", "on": "observed",
                "when": [
                    f"mark_confirmed({marker.id})",
                    f"installed_tool({marker.id})",
                ],
                "priority": 3, "to": "mount_patron",
            },
            {"from": "again", "on": "observed", "when": [f"zone_occupied({target_zone})"], "priority": 4, "to": "wait"},
            {"from": "again", "on": "observed", "when": [f"route_waitable({target_zone})"], "priority": 5, "to": "route"},
            {
                "from": "again", "on": "observed",
                "when": ["motion_permitted()", f"installed_tool({marker.id})"],
                "priority": 6, "to": "mark", "max_visits": 2, "exhausted_to": "help",
            },
            {
                "from": "again", "on": "observed",
                "when": [
                    f"mark_confirmed({marker.id})",
                    "motion_permitted()",
                    f"pickable({object_id})",
                ],
                "priority": 8, "to": "approach", "max_visits": 1, "exhausted_to": "help",
            },
            {
                "from": "again", "on": "observed",
                "when": [
                    f"mark_confirmed({marker.id})",
                    "motion_permitted()",
                    f"needs_lift({object_id})",
                ],
                "priority": 9, "to": "up",
            },
        ]
    )
    priority = 10
    if "carry" in nodes:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [
                    f"mark_confirmed({marker.id})",
                    "motion_permitted()", f"transfer_ready({object_id})",
                    f"direct_allowed({target_zone})",
                ],
                "priority": priority, "to": "carry",
            }
        )
        priority += 1
    if "around" in nodes:
        edges.append(
            {
                "from": "again", "on": "observed",
                "when": [
                    f"mark_confirmed({marker.id})",
                    "motion_permitted()", f"transfer_ready({object_id})",
                    f"detour_allowed({target_zone})",
                ],
                "priority": priority, "to": "around",
            }
        )
    edges.append({"from": "again", "on": "observed", "to": "help"})
    return {
        "version": "v1",
        "status": "ready",
        "entry": "mount_marker",
        "nodes": list(nodes.values()),
        "edges": edges,
    }


def _special_operation_answer(public: V1PublicCase, family: str) -> dict[str, Any] | None:
    vocab = get_vocabulary(public.catalog.vocabulary)
    actions = [motion for motion in public.catalog.actions if motion in vocab.operations]
    if family == "servo":
        order = ["servo_start", "servo_command", "servo_stop"]
        present = [a for a in order if a in actions]
        if not present:
            return None
        target = next(
            (o.id for o in public.scene.objects if o.type == "servo_profile"),
            None,
        )
        if target is None:
            # fall back to any goal target used by servo_start
            found = _goal_by_purpose(public, "servo_start")
            target = found[2] if found else None
        if target is None:
            return _blocked("Не задан профиль Servo.").model_dump(mode="json")  # type: ignore[return-value]
        steps = [
            {"id": a.replace("_", "-"), "type": "action", "action": a, "target": target}
            for a in present
        ]
        result = f"servo_stopped({target})" if "servo_stop" in present else "observed()"
        return _generic_graph(
            public,
            steps=steps,
            success_result=result,
            retry_entry=steps[0]["id"],
        )
    if family == "trajectory":
        order = [
            "trajectory_import", "trajectory_validate", "trajectory_transform",
            "trajectory_revalidate", "trajectory_execute",
        ]
        present = [a for a in order if a in actions]
        if not present:
            return None
        target = next(
            (o.id for o in public.scene.objects if o.type == "trajectory"), None
        )
        if target is None:
            found = _goal_by_purpose(public, present[0])
            target = found[2] if found else None
        if target is None:
            return _blocked("Не задана траектория для исполнения.").model_dump(mode="json")  # type: ignore[return-value]
        if "trajectory_transform" in present and "trajectory_revalidate" not in present:
            present.append("trajectory_revalidate")
        steps = [
            {"id": a.replace("_", "-"), "type": "action", "action": a, "target": target}
            for a in present
        ]
        result = "observed()" if "trajectory_execute" not in present else f"trajectory_executed({target})"
        return _generic_graph(
            public,
            steps=steps,
            success_result=result,
            retry_entry=steps[0]["id"],
        )
    if family == "control":
        order = ["task_status", "cancel_task", "stop_motion", "stop_and_lock"]
        present = [a for a in order if a in actions]
        if not present:
            return None
        target = next(
            (o.id for o in public.scene.objects if o.type in {"task", "robot"}),
            "robot",
        )
        steps = []
        for action in present:
            if action == "task_status":
                steps.append({"id": "task_status", "type": "observe", "action": "task_status"})
            else:
                steps.append({"id": action, "type": "action", "action": action, "target": target})
        result = "observed()"
        if "stop_and_lock" in present:
            result = "motion_locked()"
        elif "stop_motion" in present:
            result = "stop_requested()"
        elif "cancel_task" in present:
            result = "task_canceled()"
        return _generic_graph(
            public,
            steps=steps,
            success_result=result,
            retry_entry=steps[0]["id"],
        )
    if family == "parallel":
        # Find joints/pose/named goal and at least two compatible pairs.
        goal_ref = None
        goal_type = None
        for ref, entry in sorted(public.catalog.goals.items()):
            if entry[0] in {"joints", "pose", "named"}:
                goal_ref, goal_type = ref, entry[0]
                break
        if goal_ref is None:
            return None
        compatible = [
            pair
            for pair in public.catalog.pairs
            if pair in V1_PAIR_SET
            and any(
                pair in record.pair_id
                for record in [PAIR_REGISTRY[pair]]
                if goal_type in record.supported_goals
            )
        ]
        if len(compatible) < 2:
            return _blocked("Недостаточно совместимых пар для сравнения.").model_dump(mode="json")  # type: ignore[return-value]
        step = {
            "id": "compare",
            "type": "parallel",
            "goal_ref": goal_ref,
            "planners": sorted(compatible)[:4],
        }
        return _generic_graph(public, steps=[step], success_result="observed()", retry_entry="compare")
    return None


def plan_answer_v1(public: V1PublicCase | Mapping[str, Any] | str) -> Any:
    """Build a strict v1 answer purely from public input."""
    case = parse_v1_public(public) if not isinstance(public, V1PublicCase) else public
    try:
        vocab = get_vocabulary(case.catalog.vocabulary)
    except KeyError:
        return _blocked(f"Неизвестный словарь каталога {case.catalog.vocabulary!r}.")
    analysis = _analyze_for_plan(case)
    family = analysis["family"]
    candidates = list(analysis["candidates"])
    if family not in {"parallel", "servo", "trajectory", "control"}:
        clarification = _clarification_for_candidates(case, candidates)
        if clarification is not None:
            return clarification
    if family in {"tool_use", "composite"} and case.catalog.mark_points:
        points = list(case.catalog.mark_points)
        if len(points) > 1:
            return _clarification(
                "Уточните точку нанесения отметки: "
                + ", ".join(sorted(point.id for point in points))
                + "."
            )
    if not candidates and family in {"pick_place", "handover", "composite"}:
        if family == "tool_use":
            pass
        else:
            return _clarification("Уточните, какой предмет нужно использовать.")
    # Special operations have no object requirement.
    special = _special_operation_answer(case, family) if family in {"servo", "trajectory", "control", "parallel"} else None
    if special is not None:
        if isinstance(special, dict) and special.get("status") == "ready":
            return V1Ready.model_validate(special)
        if isinstance(special, dict):
            return parse_v1_answer_obj(special)
    if family == "tool_use":
        block = _capability_block_reason(case, family)
        if block:
            return _blocked(block)
        raw = _tool_use_answer(case)
        if raw.get("status") == "blocked":
            return parse_v1_answer_obj(raw)
        return V1Ready.model_validate(raw)
    block = _capability_block_reason(case, family)
    if block:
        return _blocked(block)
    if not candidates:
        return _blocked("Нет доступного предмета для выполнения задачи.")
    obj = candidates[0]
    if family == "handover":
        target_zone = analysis.get("target_zone")
        if target_zone is None:
            human = next((o for o in case.scene.objects if o.type == "human"), None)
            if human is not None:
                human_zone = next((z for z in case.scene.zones if z.id == human.zone), None)
                target_zone = human.zone if human_zone else None
        if target_zone is None:
            return _clarification("Уточните зону передачи предмета человеку.")
        goals_check = {_goal(case, purpose=p, target=t) for p, t in (
            ("approach", obj.id), ("descend", obj.id), ("lift", obj.id),
            ("transfer", target_zone), ("handover", target_zone),
        )}
        if any(item is None for item in goals_check):
            return _clarification("Уточните цель передачи: каталог не содержит нужных привязок.")
        remaining_replans = (
            case.progress.remaining_replans if case.progress is not None else 2
        )
        raw = _handover_answer(
            case,
            object_id=obj.id,
            target_zone=target_zone,
            continuation=case.mode == "replan",
            remaining_replans=remaining_replans,
        )
        return V1Ready.model_validate(raw)
    if family == "composite":
        target_zone = analysis.get("target_zone")
        if target_zone is None:
            return _clarification("Уточните зону укладки детали.")
        if not _has_required_goal(case, obj.id, target_zone):
            return _clarification(
                f"Уточните цель для зоны {target_zone}: каталог не содержит всех привязок."
            )
        remaining_replans = (
            case.progress.remaining_replans if case.progress is not None else 2
        )
        if case.mode == "replan":
            goals = _resolve_cube_goals(case, obj.id, target_zone)
            pairs = _cube_pairs(
                case,
                object_id=obj.id,
                target_zone=target_zone,
                goals=goals,
                require_detour=True,
            )
            result_fact = (
                case.progress.remaining[0]
                if case.progress is not None and case.progress.remaining
                else f"placed({obj.id},{target_zone})"
            )
            raw = _cube_answer_dict(
                case,
                object_id=obj.id,
                target_zone=target_zone,
                result_fact=result_fact,
                continuation=True,
                remaining_replans=remaining_replans,
                goals=goals,
                pairs=pairs,
            )
            return V1Ready.model_validate(raw)
        raw = _composite_answer(
            case,
            object_id=obj.id,
            target_zone=target_zone,
            remaining_replans=remaining_replans,
        )
        if raw.get("status") == "blocked":
            return parse_v1_answer_obj(raw)
        return V1Ready.model_validate(raw)
    # pick-place / transfer
    target_zone = analysis.get("target_zone")
    if target_zone is None:
        return _clarification("В какую зону положить предмет?")
    if target_zone not in {z.id for z in case.scene.zones}:
        return _clarification(
            f"Уточните новую цель: зона {target_zone} отсутствует в наблюдении."
        )
    if case.mode == "initial" and _already_placed(case, obj.id, target_zone):
        return V1Ready.model_validate(
            {
                "version": "v1",
                "status": "ready",
                "entry": "success",
                "nodes": [
                    {"id": "success", "type": "success", "result": f"placed({obj.id},{target_zone})"}
                ],
                "edges": [],
            }
        )
    if not _has_required_goal(case, obj.id, target_zone):
        return _clarification(
            f"Уточните цель для зоны {target_zone}: каталог не содержит привязки цели."
        )
    goals = _resolve_cube_goals(case, obj.id, target_zone)
    # Check strict linear / tool availability.
    try:
        pairs = _cube_pairs(
            case,
            object_id=obj.id,
            target_zone=target_zone,
            goals=goals,
            require_detour=True,
        )
    except PlanFailure as exc:
        if exc.code == "NO_COMPATIBLE_LINEAR_PAIR":
            return _blocked("Нет доступной совместимой пары для обязательного прямолинейного движения.")
        return _clarification(exc.message)
    if "transfer_direct" not in pairs and "transfer_detour" not in pairs:
        return _blocked("Нет доступной совместимой пары для переноса.")
    result_fact = f"placed({obj.id},{target_zone})"
    if case.mode == "replan" and case.progress is not None and case.progress.remaining:
        result_fact = case.progress.remaining[0]
    remaining_replans = (
        case.progress.remaining_replans if case.progress is not None else 2
    )
    # In continuation, if holding is unknown/lost, still build the full graph:
    # 'again' refresh branches to pickable/needs_lift/transfer/direct/detour or
    # operator if state cannot be established.
    raw = _cube_answer_dict(
        case,
        object_id=obj.id,
        target_zone=target_zone,
        result_fact=result_fact,
        continuation=case.mode == "replan",
        remaining_replans=remaining_replans,
        goals=goals,
        pairs=pairs,
    )
    return V1Ready.model_validate(raw)


def parse_v1_answer_obj(raw: dict[str, Any]) -> Any:
    from qwen_sg.v1_models import validate_v1_data

    return validate_v1_data(raw)


# ---------------------------------------------------------------------------
# Offline task / checks / rationale helpers
# ---------------------------------------------------------------------------


def generate_task_v1(fields: Mapping[str, Any]) -> dict[str, str]:
    scene = fields.get("scene") or {}
    objects = list(scene.get("objects") or [])
    zones = list(scene.get("zones") or [])
    tools = list(fields.get("tools") or [])
    family = str(fields.get("allowed_goal_family") or "pick_place")
    language = str(fields.get("language") or "ru")

    def zone_target() -> str:
        zone_ids = {
            str(zone.get("id"))
            for zone in zones
            if isinstance(zone, dict) and zone.get("id") is not None
        }
        goals: dict[str, Any] = {}
        for container in (fields.get("goal"), fields.get("catalog")):
            if isinstance(container, dict) and isinstance(container.get("goals"), dict):
                goals.update(container["goals"])
        goal_zones = sorted(
            {
                str(entry[1])
                for entry in goals.values()
                if isinstance(entry, list)
                and len(entry) == 3
                and entry[2] in {"transfer", "lower", "place_part", "handover"}
                and str(entry[1]) in zone_ids
            }
        )
        if len(goal_zones) == 1:
            return goal_zones[0]
        free = [
            z for z in zones
            if isinstance(z, dict) and z.get("occupied") is False
        ]
        if free:
            return str(free[0].get("id"))
        return str(zones[0].get("id")) if zones else "B"

    candidate = next(
        (
            o
            for o in objects
            if isinstance(o, dict)
            and o.get("type") not in {"human", "servo_profile", "trajectory"}
        ),
        None,
    )
    color = str(candidate.get("color") or "") if candidate else ""
    obj_type = str(candidate.get("type") or "cube") if candidate else "cube"
    color_ru = {
        "red": "красный", "blue": "синий", "green": "зелёный",
        "yellow": "жёлтый", "white": "белый", "black": "чёрный",
    }.get(color.casefold(), color)
    color_en = color.casefold() or ""
    noun_ru = _NOUN_RE.get(obj_type, ("кубик", "cube"))[0]
    noun_en = _NOUN_RE.get(obj_type, ("кубик", "cube"))[1]
    if family == "handover":
        if language == "en":
            return {"instruction": f"Pick up the {color_en} {noun_en} and hand it to the person."}
        return {"instruction": f"Возьми {color_ru} {noun_ru} и передай человеку."}
    if family == "tool_use":
        caps = {
            str(cap)
            for tool in tools
            if isinstance(tool, dict)
            for cap in (tool.get("capabilities") or [])
        }
        if "scan" in caps:
            text = "Scan the part label." if language == "en" else "Сканируй метку на детали."
        elif "dispense" in caps:
            text = "Dispense material along the path." if language == "en" else "Нанеси материал дозатором."
        elif "mark" in caps:
            text = "Mark the part point." if language == "en" else "Отметь точку на детали маркером."
        else:
            text = "Mark the part point." if language == "en" else "Отметь точку на детали."
        return {"instruction": text}
    target = zone_target()
    if family == "composite":
        if language == "en":
            return {"instruction": f"Mark the part and place it into zone {target}."}
        return {"instruction": f"Отметь {noun_ru} маркером и положи в зону {target}."}
    if language == "en":
        return {"instruction": f"Move the {color_en} {noun_en} to zone {target}."}
    return {"instruction": f"Перенеси {color_ru} {noun_ru} в зону {target}."}


def _issue(code: str, evidence: str, node_id: str | None = None) -> dict[str, Any]:
    return {"code": code, "evidence": evidence, "node_id": node_id}


def parse_check_result(raw: str | Mapping[str, Any]) -> dict[str, Any]:
    """Strictly parse the shared ``{accept, issues}`` checker contract."""
    import json

    if isinstance(raw, str):
        data = json.loads(raw)
    else:
        data = dict(raw)
    if not isinstance(data, dict) or set(data) != {"accept", "issues"}:
        raise ValueError("checker result must be exactly {accept, issues}")
    if not isinstance(data["accept"], bool):
        raise ValueError("accept must be boolean")
    issues = data["issues"]
    if not isinstance(issues, list):
        raise ValueError("issues must be an array")
    parsed: list[dict[str, Any]] = []
    for index, item in enumerate(issues):
        if not isinstance(item, dict) or set(item) != {"code", "evidence", "node_id"}:
            raise ValueError(f"issue[{index}] must have code/evidence/node_id")
        if not isinstance(item["code"], str) or not item["code"].strip():
            raise ValueError(f"issue[{index}].code must be non-empty")
        if not isinstance(item["evidence"], str) or not item["evidence"].strip():
            raise ValueError(f"issue[{index}].evidence must be non-empty")
        if item["node_id"] is not None and not isinstance(item["node_id"], str):
            raise ValueError(f"issue[{index}].node_id must be string or null")
        parsed.append(dict(item))
    if data["accept"] and parsed:
        raise ValueError("issues must be empty when accept is true")
    if not data["accept"] and not parsed:
        raise ValueError("accept:false requires non-empty issues")
    return {"accept": data["accept"], "issues": parsed}


def reconstruct_task_check_v1(
    task: str,
    fields: Mapping[str, Any],
) -> dict[str, Any]:
    instruction = task.strip() if isinstance(task, str) else ""
    issues: list[dict[str, Any]] = []
    if not instruction:
        issues.append(_issue("empty_task", "instruction is blank"))
    low = _norm(instruction)
    if any(token in low for token in ("ompl", "rrtconnect", "ptp", "lin", "planner", "pipeline")):
        issues.append(_issue("algorithm_leak", "instruction names an internal planner/algorithm"))
    if any(token in low for token in ("v1", "ня", "node_", "replan", "timeout")):
        issues.append(_issue("internal_leak", "instruction mentions internal format/event names"))
    # Do not require exact wording; preserve intentional ambiguity and goal.
    return {"accept": not issues, "issues": issues}


def program_check_result_v1(
    public_input: Mapping[str, Any] | V1PublicCase,
    candidate: Mapping[str, Any] | V1Ready,
    *,
    capability_rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        public = (
            public_input
            if isinstance(public_input, V1PublicCase)
            else parse_v1_public(dict(public_input))
        )
    except Exception as exc:  # noqa: BLE001
        return {"accept": False, "issues": [_issue("invalid_public_input", str(exc))]}
    try:
        if isinstance(candidate, V1Ready):
            answer = candidate
        else:
            from qwen_sg.v1_models import validate_v1_data

            answer = validate_v1_data(dict(candidate))
    except Exception as exc:  # noqa: BLE001
        return {"accept": False, "issues": [_issue("invalid_answer", str(exc))]}
    issues: list[dict[str, Any]] = []
    if isinstance(answer, V1Ready):
        report = validate_graph(answer, public)
        for item in report.issues:
            issues.append(_issue(item.code, item.message, item.node_id))
    elif isinstance(answer, V1Blocked):
        # Verify from the public data that the task cannot be planned with
        # an autonomous graph (missing tool/capability or required pair).
        planned = plan_answer_v1(public)
        if not isinstance(planned, V1Blocked):
            issues.append(
                _issue(
                    "blocked_without_necessity",
                    f"public input is plannable as {planned.status}",
                )
            )
    return {"accept": not issues, "issues": issues}


def _answer_data(answer: Any) -> dict[str, Any]:
    return answer.model_dump(mode="json") if hasattr(answer, "model_dump") else dict(answer)


def _rationale_public(public: Any) -> Any:
    if public is None:
        return None
    if isinstance(public, V1PublicCase):
        return public
    try:
        return parse_v1_public(dict(public))
    except Exception:  # noqa: BLE001
        return None


def _selection_for_rationale_node(public: V1PublicCase, node: Mapping[str, Any]) -> Any:
    facts = selection_kwargs_from_public(public)
    return select_planners(
        action=str(node.get("action") or ""),
        goal_type=str(node.get("goal_type") or ""),
        available_pairs=public.catalog.pairs,
        requirements=public.requirements.model_dump(mode="json"),
        detour_required=(
            node.get("action") in {"transfer", "handover"}
            and node.get("pipeline") in {"ompl", "chomp", "stomp"}
        ),
        preference=public.requirements.preference,
        mandatory_linear=(
            node.get("action") in set(public.requirements.linear)
            or node.get("action") in {"descend", "lift", "lower"}
        ),
        **{key: value for key, value in facts.items() if key != "detour_required"},
    )


def generate_rationale_v1(
    answer: Any,
    *,
    public: V1PublicCase | Mapping[str, Any] | None = None,
    max_tokens: int = 256,
) -> str:
    data = _answer_data(answer)
    status = data.get("status")
    if status == "blocked":
        return f"Запрос заблокирован: {data.get('reason', '')}."
    if status == "clarification_required":
        return f"Нужно уточнение: {data.get('question', '')}."
    public_obj = _rationale_public(public)
    nodes = [n for n in list(data.get("nodes") or []) if isinstance(n, dict)]
    actions: list[str] = []
    planners: list[str] = []
    motion_nodes: list[dict[str, Any]] = []
    results: list[str] = []
    node_types: set[str] = set()
    for node in nodes:
        node_types.add(str(node.get("type") or ""))
        if node.get("action") and node["action"] not in actions:
            actions.append(str(node["action"]))
        if node.get("pipeline") and node.get("planner"):
            pair = f"{node['pipeline']}/{node['planner']}"
            if pair not in planners:
                planners.append(pair)
        if node.get("type") == "motion":
            motion_nodes.append(node)
        if node.get("type") == "success" and node.get("result"):
            results.append(str(node["result"]))
    parts: list[str] = []
    if public_obj is not None and public_obj.progress is not None:
        progress = public_obj.progress
        if progress.changes:
            changes = ", ".join(
                f"{change.from_} -> {change.to} ({change.type}, {change.source})"
                for change in progress.changes
                if change.from_ and change.to
            )
            if changes:
                parts.append(f"Подтверждено изменение цели: {changes}")
        if progress.completed:
            parts.append("Сохранённые подтверждённые факты: " + ", ".join(progress.completed))
        if progress.remaining:
            parts.append(
                "Текущая цель: "
                + ", ".join(progress.remaining)
                + f"; осталось перепланирований: {progress.remaining_replans}"
            )
        elif progress.original_goal:
            parts.append(f"Исходная цель: {progress.original_goal}")
    elif public_obj is not None:
        parts.append("Цель определяется публичным входом и каталогом")
    else:
        parts.append("Граф проверяет наблюдаемые факты и выбирает действия из каталога")
    if actions:
        parts.append("действия: " + ", ".join(actions[:12]))
    if motion_nodes:
        if planners:
            parts.append("выбранные пары планировщиков: " + ", ".join(planners[:8]))
        if public_obj is not None:
            mandatory_actions = set(public_obj.requirements.linear or []) | {
                "descend", "lift", "lower"
            }
            mandatory_lin = [
                str(node.get("action") or "")
                for node in motion_nodes
                if str(node.get("action") or "") in mandatory_actions
                and f"{node.get('pipeline')}/{node.get('planner')}" == f"{PILZ}/LIN"
            ]
            if mandatory_lin:
                parts.append(
                    "обязательные прямолинейные участки "
                    + ",".join(dict.fromkeys(mandatory_lin))
                    + " выполняет LIN"
                )
            section_bits: list[str] = []
            seen_actions: set[tuple[str, str]] = set()
            for node in motion_nodes:
                action = str(node.get("action") or "")
                pair = f"{node.get('pipeline')}/{node.get('planner')}"
                goal_type = str(node.get("goal_type") or "")
                if action in mandatory_actions and pair == f"{PILZ}/LIN":
                    continue
                if (action, pair) in seen_actions:
                    continue
                seen_actions.add((action, pair))
                try:
                    selection = _selection_for_rationale_node(public_obj, node)
                except Exception:  # noqa: BLE001
                    selection = None
                if selection is not None and (
                    selection.preference_determined
                    and pair in selection.preferred_pairs
                ):
                    rule = ",".join(selection.matched_rules) or "rule"
                    section_bits.append(f"{action}: {pair} ({rule})")
                elif selection is not None and selection.preference_determined:
                    section_bits.append(f"{action}: допустим {pair}")
                else:
                    section_bits.append(
                        f"{action}: предпочтение не задано, допустим {pair}"
                    )
            if section_bits:
                parts.append(
                    "факты участков: " + "; ".join(section_bits[:5])
                )
        if public_obj is not None:
            target_zones = sorted(
                {
                    str(node.get("target"))
                    for node in motion_nodes
                    if node.get("target")
                }
            )
            relation_bits: list[str] = []
            for zone in target_zones:
                rel = next(
                    (
                        item
                        for item in public_obj.scene.relations
                        if item.to == zone and item.from_ == "current"
                    ),
                    next(
                        (item for item in public_obj.scene.relations if item.to == zone),
                        None,
                    ),
                )
                if rel is not None:
                    relation_bits.append(
                        f"{zone}: прямой={'да' if rel.direct is True else 'нет'}, "
                        f"обход={'да' if rel.detour is True else 'нет'}"
                    )
            if relation_bits:
                parts.append("условия маршрута: " + "; ".join(relation_bits))
        direct_nodes = [
            node for node in motion_nodes
            if node.get("action") == "transfer"
            and node.get("pipeline") == "pilz_industrial_motion_planner"
        ]
        detour_nodes = [
            node for node in motion_nodes
            if node.get("action") == "transfer"
            and node.get("pipeline") in {"ompl", "chomp", "stomp"}
        ]
        if direct_nodes and detour_nodes:
            parts.append(
                "в графе есть и прямой, и обходной варианты; выбранный переход зависит от доступности прохода, свежести и разрешения движения"
            )
        elif detour_nodes:
            parts.append("используется обходной маршрут, совместимый с требованием прохода")
        else:
            parts.append("маршрут выбран по типу цели и обязательной форме движения")
    elif node_types and "parallel" not in node_types:
        parts.append("движение в этом графе не планируется")
    if public_obj is not None and public_obj.progress is not None:
        for change in public_obj.progress.changes:
            if change.from_ and change.to and change.from_ != change.to:
                parts.append(
                    f"замена привязки {change.from_} на {change.to} требует новой проверки и не подтверждает установку сама по себе"
                    if "tool" in public_obj.catalog.actions or "change_tool" in public_obj.catalog.actions
                    else f"новая привязка {change.to} заменяет {change.from_}"
                )
    if "change_tool" in actions:
        parts.append(
            "смена инструмента требует явного разрешения и подтверждённой установки; выбор замены не равен установке"
        )
    if any(action in actions for action in ("confirm_tool_use", "verify", "confirm_handover", "confirm_placement")):
        parts.append("результат действия подтверждается только независимым наблюдением")
    if results:
        parts.append("успех подтверждается фактом " + ", ".join(results[:3]))
    if "wait" in node_types:
        parts.append("ожидание цели ограничено числом тактов")
    if "stop" in {str(node.get("id")) for node in nodes} or any(
        node.get("type") == "wait" and str(node.get("condition", "")).startswith("stop_confirmed")
        for node in nodes
    ):
        parts.append("после прерывания требуется подтверждение останова и обновление сцены")
    if "operator" in node_types:
        parts.append("при отказе, недоступном наблюдении или исчерпании повторов предусмотрен ограниченный переход к оператору")
    if "replan" in node_types:
        parts.append("при новой цели вне каталога предусмотрен переход replan")
    if public_obj is not None and public_obj.catalog.mark_points and "mark_point" in actions:
        parts.append("точка отметки задана символической ссылкой детали и профиля; физическая траектория не проверяется")
    text = "; ".join(parts) + "."
    if len(text) > 1800:
        text = text[:1797] + "..."
    return text


def validate_rationale_v1_local(
    rationale: str,
    answer: Any,
    public: V1PublicCase | Mapping[str, Any] | None = None,
    *,
    max_tokens: int = 256,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if not isinstance(rationale, str) or not rationale.strip():
        issues.append(_issue("empty_rationale", "rationale must be non-empty"))
        return issues
    if len(rationale) > 4000:
        issues.append(_issue("rationale_too_long", "rationale exceeds length bound"))
    low = _norm(rationale)
    forbidden = [
        ("hidden_event_claim", ("будущ событ", "скрыт трасс", "hidden event", "следующ событ")),
        ("geometry_claim", ("координат", "миллиметр", "градус", "geometry")),
        ("unverified_superiority", (
            "лучше всех", "быстрее всех", "гарантированно быстрее", "превосход",
            "гарантир", "никогда", "всегда", "100%", "guaranteed", "always",
            "оптимальн", "оптимум", "лучший путь", "максимально быстр",
            "измеренн", "бенчмарк", "benchmark",
        )),
        ("execution_claim", ("робот выполнил", "исполнено на роботе", "уже выполнен", "robot executed")),
        ("embedded_json", ("{", "}", "```", "<think>")),
    ]
    for code, tokens in forbidden:
        if any(token in low for token in tokens):
            issues.append(_issue(code, f"rationale contains forbidden claim {tokens}"))
    data = _answer_data(answer)
    public_obj = _rationale_public(public)
    status = data.get("status")
    if status == "blocked":
        if "заблок" not in low and "blocked" not in low and "нет доступ" not in low:
            issues.append(_issue("missing_missing_fact", "blocked rationale must name the missing capability"))
        return issues
    if status == "clarification_required":
        if "уточн" not in low and "clarif" not in low and "?" not in rationale:
            issues.append(_issue("missing_missing_fact", "clarification rationale must name the missing fact"))
        return issues
    if status != "ready":
        return issues
    nodes = [n for n in list(data.get("nodes") or []) if isinstance(n, dict)]
    actions = {str(n.get("action")) for n in nodes if n.get("action")}
    motion_nodes = [n for n in nodes if n.get("type") == "motion"]
    results = [
        str(n.get("result")) for n in nodes
        if n.get("type") == "success" and n.get("result")
    ]
    # Route claims in a graph without motion are irrelevant/contradictory to
    # the actual plan (for example a manual marker swap).  Match word roots at
    # token boundaries so "необходимые" is not mistaken for "обход".
    route_words = ("обход", "маршрут", "прямой проход", "планировщик", "planner", "pipeline")
    if not motion_nodes and any(
        re.search(rf"(?<![а-яёa-z]){re.escape(token)}", low)
        for token in route_words
    ):
        issues.append(_issue("route_claim_without_motion", "rationale discusses routing but graph has no motion nodes"))
    if motion_nodes:
        planner_words = ("маршрут", "планировщик", "pair", "ptp", "lin", "rrt", "ompl", "pilz", "обход", "прям")
        if not any(token in low for token in planner_words) and not any(
            str(n.get("planner") or "").casefold() in low for n in motion_nodes
        ):
            issues.append(_issue("missing_planner_rationale", "rationale does not justify motion/planner choice"))
        transfer_direct = any(
            n.get("action") == "transfer" and n.get("pipeline") == "pilz_industrial_motion_planner"
            for n in motion_nodes
        )
        transfer_detour = any(
            n.get("action") == "transfer" and n.get("pipeline") in {"ompl", "chomp", "stomp"}
            for n in motion_nodes
        )
        if transfer_direct and transfer_detour and not any(
            token in low for token in ("прям", "обход", "direct", "detour")
        ):
            issues.append(_issue("missing_alternatives_rationale", "rationale must explain direct vs detour alternatives"))
        if public_obj is not None:
            mandatory_actions = set(public_obj.requirements.linear or []) | {
                "descend", "lift", "lower"
            }
            for node in motion_nodes:
                action = str(node.get("action") or "")
                pair = f"{node.get('pipeline')}/{node.get('planner')}"
                if action in mandatory_actions:
                    if pair != f"{PILZ}/LIN":
                        issues.append(_issue(
                            "mandatory_linear_choice_violation",
                            f"action {action!r} requires strict linear LIN, got {pair!r}",
                        ))
                    elif not any(
                        token in low
                        for token in ("прям", "lin", "линейн", "pilz")
                    ):
                        issues.append(_issue(
                            "missing_mandatory_linear_rationale",
                            f"rationale does not explain strict linear choice for {action!r}",
                        ))
                selection = _selection_for_rationale_node(public_obj, node)
                if pair not in selection.admissible_pairs:
                    issues.append(_issue(
                        "unsupported_planner_choice",
                        f"pair {pair!r} is not admissible for {action!r}/{node.get('goal_type')!r}",
                    ))
                if selection.preference_determined and pair not in selection.preferred_pairs:
                    if any(
                        token in low
                        for token in ("безусловно предпочт", "единственно правильн", "предпочтительнее всех")
                    ):
                        issues.append(_issue(
                            "contradicts_preference_fact",
                            "rationale overstates preference for a non-preferred admissible pair",
                        ))
                elif not selection.preference_determined and any(
                    token in low
                    for token in ("гарантированная экономия", "явно предпочтительн", "однозначно предпочт")
                ):
                    issues.append(_issue(
                        "contradicts_preference_absence",
                        "rationale claims preference when public facts do not determine one",
                    ))
    if results:
        result_names = {_norm(r.split("(", 1)[0]) for r in results}
        result_args = {
            arg.casefold()
            for r in results
            for arg in (r[r.find("(") + 1 : -1].split(",") if "(" in r else [])
        }
        if not any(name in low for name in result_names) and not any(
            arg and arg in low for arg in result_args
        ) and not any(token in low for token in ("успех", "подтвержд", "уклад", "передан", "метк", "марк")):
            issues.append(_issue("missing_success_condition", "rationale does not state the confirmed success condition"))
    if public_obj is not None:
        progress = public_obj.progress
        if progress is not None:
            new_targets = [
                change.to for change in progress.changes
                if change.to
            ] + [
                fact[fact.find("(") + 1 : fact.find(")")]
                for fact in progress.remaining
                if "(" in fact
            ]
            new_tokens = [
                token for value in new_targets for token in value.split(",") if token.strip()
            ]
            if new_tokens and not any(token.strip().casefold() in low for token in new_tokens):
                issues.append(_issue("missing_current_goal", "rationale does not mention the current replan target"))
            if any(fact.startswith("holding(") for fact in progress.completed) and any(
                token in low for token in (
                    "нужно захватить", "необходимо захватить", "захват не подтвержд",
                    "предмет не удерживается", "повторно захвати",
                )
            ):
                issues.append(_issue("contradicts_saved_effects", "rationale contradicts confirmed holding effect"))
        # Contradictions with public route/zone facts.
        for rel in public_obj.scene.relations:
            if rel.direct is False and re.search(
                r"прям\w*[^.;]{0,35}(разреш|доступ|свобод|возмож)", low
            ):
                issues.append(_issue(
                    "contradicts_route_fact",
                    f"rationale claims direct route is available but relation to {rel.to} has direct=false",
                ))
                break
        for rel in public_obj.scene.relations:
            if rel.detour is True and re.search(
                r"обход\w*[^.;]{0,35}(запрещ|недоступ|невозмож)", low
            ):
                issues.append(_issue(
                    "contradicts_route_fact",
                    f"rationale claims detour is unavailable but relation to {rel.to} has detour=true",
                ))
                break
        target_zone = next(
            (
                change.to for change in (progress.changes if progress else [])
                if change.to in {z.id for z in public_obj.scene.zones}
            ),
            None,
        )
        if target_zone is None:
            target_zone = _target_zone_from_instruction(public_obj)
        if target_zone is not None:
            zone = next((z for z in public_obj.scene.zones if z.id == target_zone), None)
            if zone is not None and zone.occupied is not False and re.search(
                rf"{re.escape(target_zone.casefold())}[^.;]{{0,25}}свобод|цель свободн", low
            ):
                issues.append(_issue(
                    "contradicts_zone_fact",
                    f"rationale claims {target_zone} is free but occupancy is {zone.occupied!r}",
                ))
        if "change_tool" in actions and any(
            change.from_ and change.to and change.from_ != change.to
            for change in (progress.changes if progress else [])
        ):
            if not any(token in low for token in ("установ", "смен", "замен", "change_tool")):
                issues.append(_issue(
                    "missing_tool_change_explanation",
                    "rationale does not explain tool replacement/installation",
                ))
    if public_obj is not None and public_obj.catalog.planning_capabilities is not None:
        caps = public_obj.catalog.planning_capabilities
        capability_checks = (
            (
                caps.projection_available is not True,
                r"проекц\w*[^.;]{0,25}(доступ|есть|использ|примен)",
                "projection_available",
            ),
            (
                caps.state_space_metric is not True,
                r"метрик\w*[^.;]{0,25}(доступ|есть|использ|примен)",
                "state_space_metric",
            ),
            (
                caps.cost_function_available is not True,
                r"функци\w* стоимости[^.;]{0,25}(доступ|есть|использ|задан)",
                "cost_function_available",
            ),
            (
                caps.map_persistence_available is not True,
                r"карт\w*[^.;]{0,25}(сохран|переиспольз)",
                "map_persistence_available",
            ),
            (
                caps.initial_trajectory_available is not True,
                r"начальн\w* траектор\w*[^.;]{0,25}(доступ|есть|использ|задан)",
                "initial_trajectory_available",
            ),
        )
        for unavailable, pattern, name in capability_checks:
            if not unavailable:
                continue
            flagged = False
            for match in re.finditer(pattern, low):
                prefix = low[max(0, match.start() - 30) : match.start()]
                if any(
                    neg in prefix
                    for neg in ("не ", "нет ", "недоступ", "отсутств", "не подтвержд")
                ):
                    continue
                if any(
                    neg in low
                    for neg in ("недоступ", "отсутств", "не подтвержд", "неизвестн")
                ):
                    continue
                flagged = True
                break
            if flagged:
                issues.append(_issue(
                    "unconfirmed_capability_claim",
                    f"rationale claims capability {name} not confirmed by public facts",
                ))
    return issues


def rationale_check_result_v1(
    answer: Any,
    rationale: str,
    *,
    public: V1PublicCase | Mapping[str, Any] | None = None,
    max_tokens: int = 256,
) -> dict[str, Any]:
    issues = validate_rationale_v1_local(
        rationale, answer, public, max_tokens=max_tokens
    )
    return {"accept": not issues, "issues": issues}


validate_task_v1 = reconstruct_task_check_v1
analyze_task_v1 = analyze_v1_public


__all__ = [
    "PlanFailure",
    "analyze_task_v1",
    "validate_task_v1",
    "analyze_v1_public",
    "generate_rationale_v1",
    "generate_task_v1",
    "parse_check_result",
    "plan_answer_v1",
    "program_check_result_v1",
    "rationale_check_result_v1",
    "reconstruct_task_check_v1",
    "validate_rationale_v1_local",
]
