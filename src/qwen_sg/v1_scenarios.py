"""Deterministic v1 scenario library, contrast variants and closed events.

Pilot breakdown (60 public inputs): splits 36/12/12; in every 12-case block
there are four linked ``initial:ready -> replan:ready`` pairs (transfer,
handover, tool use, composite), two standalone ready cases (a contrast group),
one blocked case and one clarification case.  Across five blocks this gives
50 ready, 5 blocked and 5 clarification_required inputs.  Public inputs never
contain group ids, answers, hidden traces or expected terminals.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import Field, model_validator

from qwen_sg.models import StrictModel
from qwen_sg.v1_assurance import V1OpenEvent, build_open_simulations
from qwen_sg.v1_models import (
    V1Progress,
    V1PublicCase,
    V1Ready,
    load_cube_example,
    parse_v1_public,
)
from qwen_sg.v1_planner import plan_answer_v1
from qwen_sg.v1_planner_guide import CatalogRestriction
from qwen_sg.v1_registry import V1_PAIR_IDS
from qwen_sg.v1_runtime import SymbolicExecutor
from qwen_sg.v1_traces import (
    make_event_source,
    progress_from_parent_trace,
)

Family = Literal[
    "transfer", "handover", "tool_use", "composite", "simple_placement",
    "servo", "trajectory", "control", "parallel",
]
Status = Literal["ready", "blocked", "clarification_required"]

_BLOCK_TARGETS = ("B", "D", "E", "F", "G")
_BLOCK_COLORS = (
    "red", "blue", "green", "yellow", "white", "black",
    "orange", "purple", "brown", "gray", "cyan", "pink",
)


def _block_target(block: int) -> str:
    if 0 <= block < len(_BLOCK_TARGETS):
        return _BLOCK_TARGETS[block]
    return f"Z{block + 1}"


def _block_color(block: int) -> str:
    return _BLOCK_COLORS[max(0, int(block)) % len(_BLOCK_COLORS)]


_DECOY_TYPES = ("cube", "bracket", "plate")


def _decoy_combinations() -> tuple[tuple[int, ...], ...]:
    from itertools import combinations

    total = len(_DECOY_TYPES) * (len(_BLOCK_COLORS) - 1)
    return tuple(combinations(range(total), 4))


_DECOY_COMBINATIONS = _decoy_combinations()


def _apply_block_variation(
    raw: dict[str, Any],
    block: int,
    *,
    vary_route: bool = True,
    decoy_namespace: int = 0,
) -> None:
    """Keep blocks 0..4 unchanged; later blocks vary real public facts.

    Variations use supported object colours, route topology and combinations
    of extra public objects in another observed zone.  No artificial
    ``properties.variant`` or fabricated ``colorN`` values are created.
    """
    if block < 5:
        return
    target_color = _block_color(block)
    color_choices = [color for color in _BLOCK_COLORS if color != target_color]
    profile = block // len(_BLOCK_COLORS)
    actions = set(raw.get("catalog", {}).get("actions") or [])
    if vary_route and "transfer" in actions and raw.get("scene", {}).get("relations"):
        route_bit = profile % 2
        relation = raw["scene"]["relations"][0]
        relation["direct"] = route_bit == 0
        relation["detour"] = True
    combos = _DECOY_COMBINATIONS
    half = len(combos) // 2
    if decoy_namespace == 0:
        digit_index = profile % half
    else:
        digit_index = half + (profile % (len(combos) - half))
    digits = combos[digit_index]
    choices = len(color_choices)
    objects = raw.setdefault("scene", {}).setdefault("objects", [])
    existing_ids = {str(obj.get("id")) for obj in objects}
    for index, digit in enumerate(digits):
        obj_type = _DECOY_TYPES[digit // choices]
        color = color_choices[digit % choices]
        object_id = f"decoy_{block}_{index}"
        while object_id in existing_ids:
            object_id += "_x"
        existing_ids.add(object_id)
        objects.append(
            {
                "id": object_id,
                "type": obj_type,
                "color": color,
                "zone": "C",
                "graspable": True,
            }
        )


_COLOR_RU = {
    "red": "красный", "blue": "синий", "green": "зелёный",
    "yellow": "жёлтый", "white": "белый", "black": "чёрный",
    "orange": "оранжевый", "purple": "фиолетовый",
    "brown": "коричневый", "gray": "серый",
    "cyan": "голубой", "pink": "розовый",
}


class V1ClosedEvent(StrictModel):
    id: str
    event: str
    anchor_action: str | None = None
    anchor_target: str | None = None
    after: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    expected_terminal: str | None = None
    continuation: bool = False
    description: str | None = None


class V1Scenario(StrictModel):
    id: str
    group_id: str
    episode_id: str
    parent_case_id: str | None = None
    source_trace_id: str | None = None
    family: Family
    operation: str = "pick_place"
    status: Status
    mode: Literal["initial", "replan"]
    public: V1PublicCase
    closed_events: list[V1ClosedEvent] = Field(default_factory=list)
    open_events: list[V1OpenEvent] | None = None
    patterns: list[str] = Field(default_factory=list)
    test_only: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)
    expected_reason: str | None = None
    expected_question: str | None = None
    catalog_restriction: CatalogRestriction | None = None

    @model_validator(mode="after")
    def _derive_open_events(self) -> "V1Scenario":
        if self.open_events is None:
            self.open_events = build_open_simulations(self.public)
        return self

    def public_dict(self) -> dict[str, Any]:
        return self.public.public_dict()


def _full_pairs() -> list[str]:
    return list(V1_PAIR_IDS)


def _default_capabilities() -> dict[str, Any]:
    return {
        "version": "v1-planning-capabilities-1",
        "projection_available": True,
        "state_space_metric": True,
        "cost_function_available": True,
        "initial_trajectory_available": True,
        "map_persistence_available": True,
        "path_shortening_support": True,
        "sampling_batch_budget": True,
        "reverse_goal_available": True,
        "iteration_budget_available": True,
        "lazy_validation_allowed": True,
        # Synthetic profile/installation facts; never inferred from a chosen
        # planner pair or model output.
        "configured_pilz_pipeline": True,
        "configured_ompl_pipeline": True,
        "configured_chomp_pipeline": True,
        "configured_stomp_pipeline": True,
        "cartesian_limits": True,
        "source": "simulation_condition",
    }


def _default_section_facts(raw: dict[str, Any]) -> dict[str, Any]:
    relations = list(raw.get("scene", {}).get("relations") or [])
    if relations:
        detour_allowed: bool | str = any(
            relation.get("detour") is True for relation in relations
        )
        detour_required: bool | str = any(
            relation.get("direct") is False and relation.get("detour") is True
            for relation in relations
        )
    else:
        detour_allowed = "unknown"
        detour_required = "unknown"
    return {
        "version": "v1-section-facts-1",
        "path_shape": "free",
        "sufficient_time": False,
        "single_query": True,
        "repeated_queries": False,
        "same_scene": False,
        "expensive_validation_checks": False,
        "detour_allowed": detour_allowed,
        "detour_required": detour_required,
        "zero_start_velocity": True,
        "source": "simulation_condition",
    }


def _base_raw() -> dict[str, Any]:
    example = load_cube_example()
    return example.initial.public.public_dict()


def _parse(
    raw: dict[str, Any],
    *,
    planning_capabilities: dict[str, Any] | None = None,
    planning_facts: dict[str, Any] | None = None,
) -> V1PublicCase:
    data = copy.deepcopy(raw)
    data.setdefault("requirements", {})
    data.setdefault("catalog", {})
    if data["catalog"].get("planning_capabilities") is None:
        data["catalog"]["planning_capabilities"] = (
            copy.deepcopy(planning_capabilities)
            if planning_capabilities is not None
            else _default_capabilities()
        )
    if data["requirements"].get("planning_facts") is None:
        data["requirements"]["planning_facts"] = (
            copy.deepcopy(planning_facts)
            if planning_facts is not None
            else _default_section_facts(data)
        )
    return parse_v1_public(data)


def _restricted_catalog(
    raw: dict[str, Any],
    *,
    keep_pairs: list[str],
    restriction_id: str,
    reason: str,
    reason_text: str,
    evidence: str,
    required_pair: str | None = None,
) -> CatalogRestriction:
    removed = [pair for pair in V1_PAIR_IDS if pair not in set(keep_pairs)]
    restriction = CatalogRestriction(
        id=restriction_id,
        reason=reason,  # type: ignore[arg-type]
        reason_text=reason_text,
        evidence=evidence,
        removed_pairs=removed,
        required_pair=required_pair,
    )
    raw["catalog"]["pairs"] = list(keep_pairs)
    return restriction


def _sync_zone_occupancy_from_objects(raw: dict[str, Any]) -> None:
    scene = raw.get("scene") or {}
    objects = list(scene.get("objects") or [])
    occupied = {
        obj.get("zone")
        for obj in objects
        if obj.get("zone") not in {None, "held", "unknown"}
    }
    for zone in scene.get("zones") or []:
        if zone.get("occupied") == "unknown":
            continue
        zone["occupied"] = zone.get("id") in occupied


def _set_zone_scene(
    raw: dict[str, Any],
    *,
    source_zone: str,
    target_zone: str,
    human_zone: str = "C",
) -> None:
    raw["scene"]["zones"] = [
        {"id": source_zone, "occupied": True},
        {"id": target_zone, "occupied": False},
        {"id": human_zone, "occupied": True},
    ]
    _sync_zone_occupancy_from_objects(raw)


def _set_transfer_scene(
    raw: dict[str, Any],
    *,
    object_id: str,
    color: str,
    target_zone: str,
    relation_direct: bool | str = True,
    relation_detour: bool | str = True,
) -> None:
    raw["scene"]["objects"] = [
        {
            "id": object_id,
            "type": "cube",
            "color": color,
            "zone": "A",
            "graspable": True,
        },
        {"id": "worker", "type": "human", "zone": "C"},
    ]
    _set_zone_scene(raw, source_zone="A", target_zone=target_zone)
    raw["scene"]["relations"] = [
        {
            "from": "A",
            "to": target_zone,
            "direct": relation_direct,
            "detour": relation_detour,
            "shared": True,
            "clearance": "normal",
        }
    ]
    raw["scene"]["revision"] = 1
    raw["scene"]["fresh"] = True
    raw["instruction"] = (
        f"Перенеси {_COLOR_RU.get(color, color)} кубик в зону {target_zone}."
    )
    raw["catalog"]["vocabulary"] = "pick-place-1"
    raw["catalog"]["pairs"] = _full_pairs()
    raw["catalog"]["actions"] = [
        "approach", "descend", "grasp", "lift", "transfer", "lower",
        "release", "verify", "refresh_scene",
    ]
    raw["catalog"]["goals"] = {
        f"{object_id}.above": ["pose", object_id, "approach"],
        f"{object_id}.grasp": ["pose", object_id, "descend"],
        f"{object_id}.up": ["pose", object_id, "lift"],
        f"{target_zone}.above": ["pose", target_zone, "transfer"],
        f"{target_zone}.place": ["pose", target_zone, "lower"],
    }
    raw["robot"] = {
        "state": "ready",
        "active_tool": "patron",
        "holding": None,
        "motion_permitted": True,
    }
    raw["tools"] = [
        {
            "id": "patron",
            "available": True,
            "installed": True,
            "capabilities": ["grasp", "hold", "release"],
        }
    ]
    raw["requirements"] = {
        "linear": ["descend", "lift", "lower"],
        "preference": "fast_feasible_detour",
    }
    raw["mode"] = "initial"
    raw.pop("progress", None)


def _to_replan_raw(
    raw: dict[str, Any],
    *,
    object_id: str,
    old_zone: str,
    new_zone: str,
    progress: V1Progress,
) -> dict[str, Any]:
    cont = copy.deepcopy(raw)
    cont["mode"] = "replan"
    cont["scene"]["revision"] = int(raw["scene"]["revision"]) + 1
    cont["scene"]["fresh"] = True
    for obj in cont["scene"]["objects"]:
        if obj["id"] == object_id:
            obj["zone"] = "held"
    cont["scene"]["zones"] = [
        {"id": "A", "occupied": False},
        {"id": new_zone, "occupied": False},
        {"id": "C", "occupied": True},
    ]
    _sync_zone_occupancy_from_objects(cont)
    cont["scene"]["relations"] = [
        {
            "from": "current",
            "to": new_zone,
            "direct": False,
            "detour": True,
            "shared": True,
            "clearance": "normal",
        }
    ]
    planning_facts = cont.get("requirements", {}).get("planning_facts")
    if isinstance(planning_facts, dict):
        planning_facts["detour_allowed"] = True
        planning_facts["detour_required"] = True
    cont["robot"]["state"] = "stopped"
    cont["robot"]["holding"] = object_id
    cont["robot"]["motion_permitted"] = True
    goals: dict[str, Any] = {}
    for ref, entry in cont["catalog"]["goals"].items():
        if entry[1] == old_zone:
            goals[ref.replace(f"{old_zone}.", f"{new_zone}.")] = [
                entry[0], new_zone, entry[2]
            ]
        else:
            goals[ref] = entry
    cont["catalog"]["goals"] = goals
    cont["progress"] = progress.model_dump(mode="json", exclude_none=False, by_alias=True)
    return cont


def _anchor_node_id(answer: V1Ready, *, action: str, target: str | None = None) -> str:
    for node in answer.nodes:
        if getattr(node, "action", None) != action:
            continue
        if target is not None and getattr(node, "target", None) != target:
            continue
        return node.id
    raise ValueError(f"no node {action!r} target={target!r}")


def _find_replacement_anchor(
    answer: V1Ready, event: V1ClosedEvent
) -> str:
    if event.after:
        return event.after.split(".", 1)[0]
    action = event.anchor_action or {
        "grasp_failed_once": "grasp",
        "direct_plan_failed": "transfer",
        "confirmed_replacement": "transfer",
    }.get(event.event, "transfer")
    return _anchor_node_id(answer, action=action, target=event.anchor_target)


def _trace_for_closed_event(
    answer: V1Ready,
    public: V1PublicCase,
    event: V1ClosedEvent,
    *,
    new_zone: str | None = None,
    destination_zone: str | None = None,
):
    try:
        anchor = _find_replacement_anchor(answer, event)
    except ValueError:
        if event.event != "nominal":
            raise
        anchor = answer.entry
    source = make_event_source(
        answer,
        event=event.event,
        after=anchor,
        destination_zone=destination_zone,
        new_zone=new_zone,
        overrides=event.overrides,
    )
    executor = SymbolicExecutor(answer, public, event_source=source)
    return executor.run()


_EVENT_DESCRIPTIONS = {
    "nominal": "штатная трасса без скрытых возмущений",
    "human_blocks_direct_only": "человек перекрывает прямой коридор, обход свободен",
    "no_stop_confirmation": "подтверждение останова не приходит",
    "destination_occupied_then_clear": "цель временно занята и освобождается",
    "grasp_failed_once": "первый захват не подтверждён",
    "lost_and_located": "удержание потеряно, предмет снова найден и доступен",
    "direct_plan_failed": "прямой план не построен, доступен обход",
    "confirmed_replacement": "подтверждена новая цель вне прежней привязки",
    "route_blocked_then_restored": "маршрут временно перекрыт и затем восстановлен",
    "persistent_plan_failure": "планирование движения или действие повторно не удаётся",
    "zone_occupancy_unknown": "после прерывания занятость цели неизвестна",
    "release_failed_then_unknown_zone": "отпускание не подтверждено, затем занятость цели неизвестна",
    "observation_unavailable": "независимое наблюдение результата недоступно",
    "tool_change_unconfirmed": "установка инструмента не подтверждена",
    "receiver_failed": "ожидание готовности получателя завершилось неудачей",
}


def _events_for(
    *,
    family: str,
    continuation: bool = False,
    target_zone: str | None = None,
    object_id: str = "cube_1",
    tool_id: str | None = None,
    new_zone: str | None = None,
    catalog_pairs: list[str] | None = None,
) -> list[V1ClosedEvent]:
    def event(
        event_id: str,
        event_name: str,
        *,
        action: str | None = None,
        target: str | None = None,
        expected: str = "success",
        overrides: dict[str, Any] | None = None,
        is_continuation: bool = False,
    ) -> V1ClosedEvent:
        return V1ClosedEvent(
            id=event_id,
            event=event_name,
            anchor_action=action,
            anchor_target=target,
            overrides=dict(overrides or {}),
            expected_terminal=expected,
            continuation=is_continuation,
            description=_EVENT_DESCRIPTIONS.get(event_name, event_name),
        )

    if family == "tool_use":
        assert tool_id is not None
        replacement = f"{tool_id}_alt2" if continuation else f"{tool_id}_alt"
        return [
            event("nominal", "nominal", action="mark_point", target=tool_id),
            event(
                "tool_change_unconfirmed", "tool_change_unconfirmed",
                action="change_tool", target=tool_id, expected="operator",
            ),
            event(
                "persistent_plan_failure", "persistent_plan_failure",
                action="mark_point", target=tool_id, expected="operator",
            ),
            event(
                "observation_unavailable", "observation_unavailable",
                action="confirm_tool_use", expected="operator",
            ),
            event(
                "confirmed_replacement", "confirmed_replacement",
                action="mark_point", target=tool_id,
                overrides={"new_zone": replacement}, expected="replan",
                is_continuation=True,
            ),
        ]

    assert target_zone is not None
    public_pairs = list(catalog_pairs or [])
    events: list[V1ClosedEvent] = [
        event("nominal", "nominal", action="transfer", target=target_zone),
    ]
    release_action = "release_to_human" if family == "handover" else "release"
    if continuation:
        events.extend(
            [
                event(
                    "human_blocks_direct_only", "human_blocks_direct_only",
                    action="transfer", target=target_zone,
                ),
                event(
                    "direct_plan_failed", "direct_plan_failed",
                    action="transfer", target=target_zone,
                    expected=(
                        "success"
                        if any(
                            pair.startswith(("ompl/", "chomp/", "stomp/"))
                            for pair in public_pairs
                        )
                        else "operator"
                    ),
                ),
                event(
                    "route_blocked_then_restored", "route_blocked_then_restored",
                    action="transfer", target=target_zone,
                ),
                event(
                    "destination_occupied_then_clear", "destination_occupied_then_clear",
                    action="transfer", target=target_zone,
                ),
                event(
                    "no_stop_confirmation", "no_stop_confirmation",
                    action="transfer", target=target_zone, expected="operator",
                ),
                event(
                    "lost_and_located", "lost_and_located",
                    action="transfer", target=target_zone,
                ),
                event(
                    "persistent_plan_failure", "persistent_plan_failure",
                    action="transfer", target=target_zone, expected="operator",
                ),
                event(
                    "zone_occupancy_unknown", "zone_occupancy_unknown",
                    action="transfer", target=target_zone, expected="operator",
                ),
                event(
                    "release_failed_then_unknown_zone", "release_failed_then_unknown_zone",
                    action=release_action, target=object_id, expected="operator",
                ),
            ]
        )
        if family == "handover":
            events.extend(
                [
                    event(
                        "receiver_failed", "receiver_failed",
                        action="wait_for_receiver", target=target_zone,
                        expected="operator",
                    ),
                    event(
                        "observation_unavailable", "observation_unavailable",
                        action="confirm_handover", expected="operator",
                    ),
                ]
            )
        else:
            events.append(
                event(
                    "observation_unavailable", "observation_unavailable",
                    action="verify", expected="operator",
                )
            )
        events.append(
            event(
                "confirmed_replacement", "confirmed_replacement",
                action="transfer", target=target_zone,
                overrides={"new_zone": new_zone or f"{target_zone}2"},
                expected="replan", is_continuation=True,
            )
        )
        return events

    events.extend(
        [
            event(
                "human_blocks_direct_only", "human_blocks_direct_only",
                action="transfer", target=target_zone,
                expected=(
                    "success"
                    if any(
                        pair.startswith(("ompl/", "chomp/", "stomp/"))
                        for pair in public_pairs
                    )
                    else "operator"
                ),
            ),
            event(
                "no_stop_confirmation", "no_stop_confirmation",
                action="transfer", target=target_zone, expected="operator",
            ),
            event(
                "destination_occupied_then_clear", "destination_occupied_then_clear",
                action="transfer", target=target_zone,
            ),
            event(
                "grasp_failed_once", "grasp_failed_once",
                action="grasp", target=object_id,
            ),
            event(
                "lost_and_located", "lost_and_located",
                action="transfer", target=target_zone,
            ),
            event(
                "direct_plan_failed", "direct_plan_failed",
                action="transfer", target=target_zone,
                expected=(
                    "success"
                    if any(
                        pair.startswith(("ompl/", "chomp/", "stomp/"))
                        for pair in public_pairs
                    )
                    else "operator"
                ),
            ),
            event(
                "persistent_plan_failure", "persistent_plan_failure",
                action="transfer", target=target_zone, expected="operator",
            ),
            event(
                "route_blocked_then_restored", "route_blocked_then_restored",
                action="transfer", target=target_zone,
            ),
            event(
                "zone_occupancy_unknown", "zone_occupancy_unknown",
                action="transfer", target=target_zone, expected="operator",
            ),
            event(
                "release_failed_then_unknown_zone", "release_failed_then_unknown_zone",
                action=release_action, target=object_id, expected="operator",
            ),
        ]
    )
    if family == "handover":
        events.extend(
            [
                event(
                    "receiver_failed", "receiver_failed",
                    action="wait_for_receiver", target=target_zone,
                    expected="operator",
                ),
                event(
                    "observation_unavailable", "observation_unavailable",
                    action="confirm_handover", expected="operator",
                ),
            ]
        )
    elif family == "composite":
        events.extend(
            [
                event(
                    "tool_change_unconfirmed", "tool_change_unconfirmed",
                    action="change_tool", target=tool_id or "marker",
                    expected="operator",
                ),
                event(
                    "observation_unavailable_mark", "observation_unavailable",
                    action="confirm_tool_use", expected="operator",
                ),
                event(
                    "observation_unavailable", "observation_unavailable",
                    action="verify", expected="operator",
                ),
            ]
        )
    else:
        events.append(
            event(
                "observation_unavailable", "observation_unavailable",
                action="verify", expected="operator",
            )
        )
    events.append(
        event(
            "confirmed_replacement", "confirmed_replacement",
            action="transfer", target=target_zone,
            overrides={"new_zone": new_zone or f"{target_zone}2"},
            expected="replan", is_continuation=True,
        )
    )
    return events


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------


def _build_transfer_pair(block: int) -> list[V1Scenario]:
    target = _block_target(block)
    new_zone = f"{target}2"
    color = _block_color(block)
    object_id = "cube_1"
    raw = _base_raw()
    _set_transfer_scene(
        raw, object_id=object_id, color=color, target_zone=target
    )
    _apply_block_variation(raw, block)
    public = _parse(raw)
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    events = _events_for(
        family="transfer", target_zone=target, object_id=object_id,
        catalog_pairs=list(raw["catalog"]["pairs"]),
    )
    replacement_event = next(e for e in events if e.event == "confirmed_replacement")
    trace = _trace_for_closed_event(
        answer,
        public,
        replacement_event,
        new_zone=new_zone,
        destination_zone=target,
    )
    progress = progress_from_parent_trace(
        answer,
        public,
        trace,
        original_goal=f"placed({object_id},{target})",
        remaining=[f"placed({object_id},{new_zone})"],
        remaining_replans=1,
        changes=[
            {
                "type": "confirmed_replacement",
                "from": target,
                "to": new_zone,
                "source": "operator",
            }
        ],
    )
    cont_raw = _to_replan_raw(
        raw,
        object_id=object_id,
        old_zone=target,
        new_zone=new_zone,
        progress=progress,
    )
    cont_public = _parse(cont_raw)
    group_id = f"v1-pair-transfer-b{block}"
    episode_id = f"episode-transfer-b{block}"
    parent_id = f"v1-transfer-b{block}-parent"
    child_id = f"v1-transfer-b{block}-continuation"
    parent = V1Scenario(
        id=parent_id,
        group_id=group_id,
        episode_id=episode_id,
        family="transfer",
        operation="pick_place",
        status="ready",
        mode="initial",
        public=public,
        closed_events=events,
        patterns=["paired", "interruption", "planner_switch", "replan"],
        meta={"block": block, "target_zone": target, "object_id": object_id},
    )
    child = V1Scenario(
        id=child_id,
        group_id=group_id,
        episode_id=episode_id,
        parent_case_id=parent_id,
        source_trace_id="confirmed_replacement",
        family="transfer",
        operation="pick_place",
        status="ready",
        mode="replan",
        public=cont_public,
        closed_events=_events_for(
            family="transfer", continuation=True,
            target_zone=new_zone, object_id=object_id,
            new_zone=f"{new_zone}2",
            catalog_pairs=list(raw["catalog"]["pairs"]),
        ),
        patterns=["paired", "continuation"],
        meta={
            "block": block,
            "target_zone": new_zone,
            "object_id": object_id,
            "parent_group": group_id,
        },
    )
    return [parent, child]


def _build_handover_pair(block: int) -> list[V1Scenario]:
    target = f"H{block + 1}"
    new_zone = f"{target}X"
    color = _block_color(block)
    object_id = "cube_1"
    raw = _base_raw()
    _set_transfer_scene(raw, object_id=object_id, color=color, target_zone=target)
    raw["instruction"] = (
        f"Возьми {_COLOR_RU.get(color, color)} кубик и передай человеку."
    )
    raw["requirements"] = {
        "linear": ["descend", "lift"],
        "preference": "fast_feasible_detour",
    }
    raw["catalog"]["vocabulary"] = "v1-families-1"
    raw["catalog"]["actions"] = [
        "approach", "descend", "grasp", "lift", "transfer", "verify",
        "refresh_scene", "request_handover", "wait_for_receiver", "handover",
        "release_to_human", "confirm_handover",
    ]
    raw["catalog"]["goals"] = {
        f"{object_id}.above": ["pose", object_id, "approach"],
        f"{object_id}.grasp": ["pose", object_id, "descend"],
        f"{object_id}.up": ["pose", object_id, "lift"],
        f"{target}.above": ["pose", target, "transfer"],
        f"{target}.handover": ["pose", target, "handover"],
    }
    _apply_block_variation(raw, block)
    public = _parse(raw)
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    events = _events_for(
        family="handover", target_zone=target, object_id=object_id,
        new_zone=new_zone, catalog_pairs=list(raw["catalog"]["pairs"]),
    )
    replacement = next(e for e in events if e.event == "confirmed_replacement")
    trace = _trace_for_closed_event(
        answer, public, replacement, new_zone=new_zone, destination_zone=target
    )
    progress = progress_from_parent_trace(
        answer,
        public,
        trace,
        original_goal=f"handed_over({object_id},{target})",
        remaining=[f"handed_over({object_id},{new_zone})"],
        remaining_replans=1,
        changes=[
            {
                "type": "confirmed_replacement",
                "from": target,
                "to": new_zone,
                "source": "operator",
            }
        ],
    )
    cont_raw = _to_replan_raw(
        raw,
        object_id=object_id,
        old_zone=target,
        new_zone=new_zone,
        progress=progress,
    )
    cont_raw["catalog"]["vocabulary"] = "v1-families-1"
    cont_raw["catalog"]["actions"] = list(raw["catalog"]["actions"])
    cont_public = _parse(cont_raw)
    group_id = f"v1-pair-handover-b{block}"
    parent_id = f"v1-handover-b{block}-parent"
    child_id = f"v1-handover-b{block}-continuation"
    return [
        V1Scenario(
            id=parent_id,
            group_id=group_id,
            episode_id=f"episode-handover-b{block}",
            family="handover",
            operation="handover",
            status="ready",
            mode="initial",
            public=public,
            closed_events=events,
            patterns=["paired", "handover", "interruption", "replan"],
            meta={"block": block, "target_zone": target, "object_id": object_id},
        ),
        V1Scenario(
            id=child_id,
            group_id=group_id,
            episode_id=f"episode-handover-b{block}",
            parent_case_id=parent_id,
            source_trace_id="confirmed_replacement",
            family="handover",
            operation="handover",
            status="ready",
            mode="replan",
            public=cont_public,
            closed_events=_events_for(
                family="handover", continuation=True,
                target_zone=new_zone, object_id=object_id, new_zone=f"{new_zone}2",
                catalog_pairs=list(raw["catalog"]["pairs"]),
            ),
            patterns=["paired", "handover", "continuation"],
            meta={
                "block": block,
                "target_zone": new_zone,
                "object_id": object_id,
            },
        ),
    ]


def _build_tool_pair(block: int) -> list[V1Scenario]:
    marker = f"marker_{block}"
    marker_alt = f"{marker}_alt"
    color = _block_color(block)
    raw = _base_raw()
    raw["scene"]["objects"] = [
        {
            "id": "part_1",
            "type": "part",
            "color": color,
            "zone": "A",
            "graspable": True,
        }
    ]
    _set_zone_scene(raw, source_zone="A", target_zone="B")
    raw["scene"]["relations"] = [
        {
            "from": "A", "to": "B", "direct": True, "detour": True,
            "shared": True, "clearance": "normal",
        }
    ]
    raw["scene"]["revision"] = 1
    raw["scene"]["fresh"] = True
    raw["instruction"] = "Отметь точку на детали маркером."
    raw["catalog"]["vocabulary"] = "v1-families-1"
    raw["catalog"]["pairs"] = _full_pairs()
    raw["catalog"]["actions"] = [
        "change_tool", "mark_point", "confirm_tool_use", "refresh_scene",
    ]
    raw["catalog"]["goals"] = {}
    raw["catalog"]["mark_points"] = [
        {
            "id": "part_1.point", "detail": "part_1",
            "point": "point_1", "frame": "part_1",
        }
    ]
    raw["robot"] = {
        "state": "ready", "active_tool": "patron", "holding": None,
        "motion_permitted": True,
    }
    raw["tools"] = [
        {
            "id": "patron", "available": True, "installed": True,
            "capabilities": ["grasp", "hold", "release"],
            "change_method": "manual_swap", "change_permission": True,
        },
        {
            "id": marker, "available": True, "installed": False,
            "capabilities": ["mark"], "change_method": "manual_swap",
            "change_permission": True,
        },
        {
            "id": marker_alt, "available": True, "installed": False,
            "capabilities": ["mark"], "change_method": "manual_swap",
            "change_permission": True,
        },
    ]
    raw["requirements"] = {"preference": "fast"}
    _apply_block_variation(raw, block)
    public = _parse(raw)
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    events = _events_for(
        family="tool_use", tool_id=marker, catalog_pairs=list(raw["catalog"]["pairs"])
    )
    replacement = next(e for e in events if e.event == "confirmed_replacement")
    trace = _trace_for_closed_event(
        answer, public, replacement, new_zone=marker_alt, destination_zone=None
    )
    progress = progress_from_parent_trace(
        answer,
        public,
        trace,
        original_goal=f"mark_confirmed({marker})",
        remaining=[f"mark_confirmed({marker_alt})"],
        remaining_replans=1,
        changes=[
            {
                "type": "confirmed_replacement",
                "from": marker,
                "to": marker_alt,
                "source": "operator",
            }
        ],
    )
    cont_raw = copy.deepcopy(raw)
    cont_raw["mode"] = "replan"
    cont_raw["scene"]["revision"] = 2
    cont_raw["scene"]["fresh"] = True
    cont_raw["robot"] = {
        "state": "stopped", "active_tool": None, "holding": None,
        "motion_permitted": True,
    }
    cont_raw["tools"] = [
        {
            **raw["tools"][0],
            "installed": False,
        },
        {
            "id": marker_alt, "available": True, "installed": False,
            "capabilities": ["mark"], "change_method": "manual_swap",
            "change_permission": True,
        },
    ]
    cont_raw["progress"] = progress.model_dump(
        mode="json", exclude_none=False, by_alias=True
    )
    cont_public = _parse(cont_raw)
    group_id = f"v1-pair-tool-b{block}"
    parent_id = f"v1-tool-b{block}-parent"
    child_id = f"v1-tool-b{block}-continuation"
    return [
        V1Scenario(
            id=parent_id,
            group_id=group_id,
            episode_id=f"episode-tool-b{block}",
            family="tool_use",
            operation="tool_change",
            status="ready",
            mode="initial",
            public=public,
            closed_events=events,
            patterns=["paired", "tool_use", "interruption", "replan"],
            meta={"block": block, "tool_id": marker},
        ),
        V1Scenario(
            id=child_id,
            group_id=group_id,
            episode_id=f"episode-tool-b{block}",
            parent_case_id=parent_id,
            source_trace_id="confirmed_replacement",
            family="tool_use",
            operation="tool_use",
            status="ready",
            mode="replan",
            public=cont_public,
            closed_events=_events_for(
                family="tool_use", continuation=True, tool_id=marker_alt,
                catalog_pairs=list(raw["catalog"]["pairs"]),
            ),
            patterns=["paired", "tool_use", "continuation"],
            meta={"block": block, "tool_id": marker_alt},
        ),
    ]


def _build_composite_pair(block: int) -> list[V1Scenario]:
    target = f"S{block + 1}"
    new_zone = f"{target}X"
    color = _block_color(block)
    object_id = "part_1"
    raw = _base_raw()
    _set_transfer_scene(raw, object_id=object_id, color=color, target_zone=target)
    raw["scene"]["objects"][0]["type"] = "part"
    raw["instruction"] = (
        f"Отметь {_COLOR_RU.get(color, color)} деталь маркером и положи в зону {target}."
    )
    raw["catalog"]["vocabulary"] = "v1-families-1"
    raw["catalog"]["actions"] = [
        "approach", "descend", "grasp", "lift", "transfer", "lower",
        "release", "verify", "refresh_scene", "change_tool", "mark_point",
        "confirm_tool_use",
    ]
    raw["catalog"]["mark_points"] = [
        {
            "id": f"{object_id}.point", "detail": object_id,
            "point": "point_1", "frame": object_id,
        }
    ]
    raw["tools"] = [
        {
            "id": "patron", "available": True, "installed": True,
            "capabilities": ["grasp", "hold", "release"],
            "change_method": "manual_swap", "change_permission": True,
        },
        {
            "id": "marker", "available": True, "installed": False,
            "capabilities": ["mark"], "change_method": "manual_swap",
            "change_permission": True,
        },
    ]
    _apply_block_variation(raw, block)
    public = _parse(raw)
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    events = _events_for(
        family="composite", target_zone=target, object_id=object_id,
        tool_id="marker", new_zone=new_zone,
        catalog_pairs=list(raw["catalog"]["pairs"]),
    )
    replacement = next(e for e in events if e.event == "confirmed_replacement")
    trace = _trace_for_closed_event(
        answer, public, replacement, new_zone=new_zone, destination_zone=target
    )
    progress = progress_from_parent_trace(
        answer,
        public,
        trace,
        original_goal=f"placed({object_id},{target})",
        remaining=[f"placed({object_id},{new_zone})"],
        remaining_replans=1,
        changes=[
            {
                "type": "confirmed_replacement",
                "from": target,
                "to": new_zone,
                "source": "operator",
            }
        ],
    )
    cont_raw = _to_replan_raw(
        raw,
        object_id=object_id,
        old_zone=target,
        new_zone=new_zone,
        progress=progress,
    )
    cont_raw["catalog"]["vocabulary"] = "v1-families-1"
    cont_raw["catalog"]["actions"] = list(raw["catalog"]["actions"])
    cont_raw["tools"] = copy.deepcopy(raw["tools"])
    cont_public = _parse(cont_raw)
    group_id = f"v1-pair-composite-b{block}"
    parent_id = f"v1-composite-b{block}-parent"
    child_id = f"v1-composite-b{block}-continuation"
    return [
        V1Scenario(
            id=parent_id,
            group_id=group_id,
            episode_id=f"episode-composite-b{block}",
            family="composite",
            operation="composite",
            status="ready",
            mode="initial",
            public=public,
            closed_events=events,
            patterns=["paired", "composite", "tool_change", "replan"],
            meta={"block": block, "target_zone": target, "object_id": object_id},
        ),
        V1Scenario(
            id=child_id,
            group_id=group_id,
            episode_id=f"episode-composite-b{block}",
            parent_case_id=parent_id,
            source_trace_id="confirmed_replacement",
            family="composite",
            operation="composite",
            status="ready",
            mode="replan",
            public=cont_public,
            closed_events=_events_for(
                family="composite", continuation=True,
                target_zone=new_zone, object_id=object_id,
                tool_id="marker", new_zone=f"{new_zone}2",
                catalog_pairs=list(raw["catalog"]["pairs"]),
            ),
            patterns=["paired", "composite", "continuation"],
            meta={"block": block, "target_zone": new_zone, "object_id": object_id},
        ),
    ]


def _build_contrast_pair(block: int) -> list[V1Scenario]:
    target = _block_target(block)
    color = _block_color(block)
    raw = _base_raw()
    _set_transfer_scene(
        raw,
        object_id="cube_1",
        color=color,
        target_zone=target,
        relation_direct=False,
        relation_detour=True,
    )
    _apply_block_variation(raw, block, vary_route=False, decoy_namespace=1)
    public_a = _parse(raw)
    restriction_b: CatalogRestriction | None = None
    if block % 2 == 0:
        raw_b = copy.deepcopy(raw)
        raw_b["scene"]["objects"][0]["zone"] = target
        raw_b["scene"]["zones"] = [
            {"id": "A", "occupied": True},
            {"id": target, "occupied": False},
            {"id": "C", "occupied": True},
        ]
        _sync_zone_occupancy_from_objects(raw_b)
        # Public source consistency: the object is already in the target zone,
        # so the scene does not demand a transfer from A to B or a mandatory
        # detour / linear placement motion.
        if raw_b.get("scene", {}).get("relations"):
            raw_b["scene"]["relations"][0]["direct"] = True
            raw_b["scene"]["relations"][0]["detour"] = False
        requirements = raw_b.setdefault("requirements", {})
        requirements["linear"] = []
        requirements.pop("planning_facts", None)
        public_b = _parse(raw_b)
        pattern_b = "contrast_already_placed"
    else:
        raw_b = copy.deepcopy(raw)
        raw_b["scene"]["relations"][0]["direct"] = True
        raw_b["scene"]["relations"][0]["detour"] = False
        restriction_b = _restricted_catalog(
            raw_b,
            keep_pairs=[
                "pilz_industrial_motion_planner/PTP",
                "pilz_industrial_motion_planner/LIN",
            ],
            restriction_id=f"contrast-pair-unavailable-b{block}",
            reason="explicit_control_counterexample",
            reason_text="Явно ограниченный контрольный вход: доступны только две Pilz-пары.",
            evidence="Контрпример contrast_pair_unavailable: catalog.pairs содержит только PTP и LIN.",
        )
        public_b = _parse(raw_b)
        pattern_b = "contrast_pair_unavailable"
    group_id = f"v1-contrast-transfer-b{block}"
    events_a = _events_for(
        family="transfer", target_zone=target, object_id="cube_1",
        new_zone=f"{target}2", catalog_pairs=list(raw["catalog"]["pairs"]),
    )
    events_b = (
        [
            V1ClosedEvent(
                id="nominal", event="nominal", anchor_action="transfer",
                anchor_target=target, expected_terminal="success",
                description=_EVENT_DESCRIPTIONS["nominal"],
            )
        ]
        if block % 2 == 0
        else _events_for(
            family="transfer", target_zone=target, object_id="cube_1",
            new_zone=f"{target}2", catalog_pairs=list(raw_b["catalog"]["pairs"]),
        )
    )
    return [
        V1Scenario(
            id=f"v1-standalone-detour-b{block}",
            group_id=group_id,
            episode_id=f"episode-contrast-b{block}",
            family="transfer",
            operation="pick_place",
            status="ready",
            mode="initial",
            public=public_a,
            closed_events=events_a,
            patterns=["contrast_free", "detour_only"],
            meta={"block": block, "target_zone": target, "variant": "detour_only"},
        ),
        V1Scenario(
            id=f"v1-standalone-{pattern_b}-b{block}",
            group_id=group_id,
            episode_id=f"episode-contrast-b{block}",
            family="transfer",
            operation="pick_place",
            status="ready",
            mode="initial",
            public=public_b,
            closed_events=events_b,
            patterns=["contrast", pattern_b],
            meta={"block": block, "target_zone": target, "variant": pattern_b},
            catalog_restriction=restriction_b,
        ),
    ]


def _build_blocked(block: int) -> V1Scenario:
    target = _block_target(block)
    color = _block_color(block)
    raw = _base_raw()
    _set_transfer_scene(raw, object_id="cube_1", color=color, target_zone=target)
    family: Family = "transfer"
    operation = "pick_place"
    reason: str | None = None
    restriction: CatalogRestriction | None = None
    if block == 0:
        raw["tools"] = []
        raw["robot"]["active_tool"] = None
        reason = "Нет доступного инструмента для захвата кубика."
    elif block == 1:
        raw["tools"] = [
            {
                "id": "patron", "available": False, "installed": False,
                "capabilities": ["grasp", "hold", "release"],
            }
        ]
        raw["robot"]["active_tool"] = None
        reason = "Нет доступного инструмента для захвата кубика."
    elif block == 2:
        raw["tools"] = [
            {
                "id": "patron", "available": True, "installed": True,
                "capabilities": ["grasp", "hold"],
            }
        ]
        reason = "Нет разрешённого способа установить захват."
    elif block == 3:
        restriction = _restricted_catalog(
            raw,
            keep_pairs=[
                "pilz_industrial_motion_planner/PTP",
                "ompl/RRTConnect",
            ],
            restriction_id="blocked-mandatory-linear-b3",
            reason="required_planner_unavailable",
            reason_text="Контрпример: обязательный прямолинейный спуск недоступен без LIN.",
            evidence="catalog.pairs явно ограничен PTP и RRTConnect; обязательный LIN удалён.",
            required_pair="pilz_industrial_motion_planner/LIN",
        )
        reason = "Нет доступной совместимой пары для обязательного прямолинейного движения."
    else:
        family = "tool_use"
        operation = "apply_tool"
        raw["scene"]["objects"] = [
            {
                "id": "part_1", "type": "part", "color": color,
                "zone": "A", "graspable": True,
            }
        ]
        _set_zone_scene(raw, source_zone="A", target_zone=target)
        raw["instruction"] = "Отметь точку на детали маркером."
        raw["catalog"]["vocabulary"] = "v1-families-1"
        raw["catalog"]["actions"] = [
            "change_tool", "mark_point", "confirm_tool_use", "refresh_scene",
        ]
        raw["catalog"]["goals"] = {}
        raw["requirements"] = {"linear": [], "preference": "fast"}
        raw["tools"] = [
            {
                "id": "patron", "available": True, "installed": True,
                "capabilities": ["grasp", "hold", "release"],
            }
        ]
        reason = "Нет доступного инструмента с возможностью mark."
    _apply_block_variation(raw, block)
    public = _parse(raw)
    return V1Scenario(
        id=f"v1-blocked-b{block}",
        group_id=f"v1-blocked-b{block}",
        episode_id=f"episode-blocked-b{block}",
        family=family,
        operation=operation,
        status="blocked",
        mode="initial",
        public=public,
        closed_events=[],
        patterns=["blocked"],
        meta={"block": block, "variant": block},
        expected_reason=reason,
        catalog_restriction=restriction,
    )


def _build_clarification(block: int) -> V1Scenario:
    target = _block_target(block)
    color = _block_color(block)
    raw = _base_raw()
    _set_transfer_scene(raw, object_id="cube_1", color=color, target_zone=target)
    raw["scene"]["objects"] = [
        {
            "id": "cube_1", "type": "cube", "color": color,
            "zone": "A", "graspable": True,
        },
        {
            "id": "cube_2", "type": "cube", "color": color,
            "zone": "C", "graspable": True,
        },
        {"id": "worker", "type": "human", "zone": "C"},
    ]
    _apply_block_variation(raw, block)
    public = _parse(raw)
    return V1Scenario(
        id=f"v1-clarification-b{block}",
        group_id=f"v1-clarification-b{block}",
        episode_id=f"episode-clarification-b{block}",
        family="transfer",
        operation="pick_place",
        status="clarification_required",
        mode="initial",
        public=public,
        closed_events=[],
        patterns=["clarification", "ambiguous_target"],
        meta={"block": block},
        expected_question="Какой кубик перенести: из зоны A или из зоны C?",
    )


def build_v1_pilot_scenarios(seed: int = 42) -> list[V1Scenario]:
    """Build the 60-input v1 pilot set in deterministic order.

    ``seed`` is accepted for API symmetry; scenario content is deterministic
    and split assignment applies the seed.
    """
    del seed
    scenarios: list[V1Scenario] = []
    for block in range(5):
        # Four linked pairs (8 ready inputs) per block.
        scenarios.extend(_build_transfer_pair(block))
        scenarios.extend(_build_handover_pair(block))
        scenarios.extend(_build_tool_pair(block))
        scenarios.extend(_build_composite_pair(block))
        # Two standalone contrast ready inputs.
        scenarios.extend(_build_contrast_pair(block))
        # One blocked and one clarification input.
        scenarios.append(_build_blocked(block))
        scenarios.append(_build_clarification(block))
    return scenarios


def build_v1_block(block: int) -> list[V1Scenario]:
    """Build one deterministic 12-case block for arbitrary block index."""
    scenarios: list[V1Scenario] = []
    scenarios.extend(_build_transfer_pair(block))
    scenarios.extend(_build_handover_pair(block))
    scenarios.extend(_build_tool_pair(block))
    scenarios.extend(_build_composite_pair(block))
    scenarios.extend(_build_contrast_pair(block))
    scenarios.append(_build_blocked(block))
    scenarios.append(_build_clarification(block))
    return scenarios


def iter_v1_accumulation_scenarios(seed: int = 42):
    """Infinite deterministic stream of unique candidate scenarios."""
    del seed
    block = 0
    while True:
        for scenario in build_v1_block(block):
            scenario.meta["accumulation_block"] = block
            yield scenario
        block += 1


def build_v1_accumulation_scenarios(
    count: int, *, seed: int = 42
) -> list[V1Scenario]:
    """Return ``count`` deterministic candidates for accumulation mode."""
    out: list[V1Scenario] = []
    for scenario in iter_v1_accumulation_scenarios(seed):
        out.append(scenario)
        if len(out) >= count:
            break
    return out


# ---------------------------------------------------------------------------
# Special operation-matrix scenarios (for release coverage / symbolic traces)
# ---------------------------------------------------------------------------


def build_special_operation_scenarios() -> list[V1Scenario]:
    """Public contexts for servo, trajectory, control and planner compare."""
    base = _base_raw()
    result: list[V1Scenario] = []

    def base_for(objects: list[dict[str, Any]], actions: list[str], instruction: str, goals: dict[str, Any]) -> dict[str, Any]:
        raw = copy.deepcopy(base)
        raw["scene"]["objects"] = objects
        raw["scene"]["zones"] = [
            {"id": "A", "occupied": False},
            {"id": "B", "occupied": False},
            {"id": "C", "occupied": True},
        ]
        raw["scene"]["relations"] = [
            {
                "from": "A", "to": "B", "direct": True, "detour": True,
                "shared": True, "clearance": "normal",
            }
        ]
        raw["scene"]["revision"] = 1
        raw["scene"]["fresh"] = True
        raw["instruction"] = instruction
        raw["catalog"]["vocabulary"] = "v1-families-1"
        raw["catalog"]["pairs"] = _full_pairs()
        raw["catalog"]["actions"] = actions
        raw["catalog"]["goals"] = goals
        raw["robot"] = {
            "state": "ready", "active_tool": "patron", "holding": None,
            "motion_permitted": True,
        }
        raw["tools"] = [
            {
                "id": "patron", "available": True, "installed": True,
                "capabilities": ["grasp", "hold", "release"],
            }
        ]
        raw["requirements"] = {"linear": [], "preference": "fast_feasible_detour"}
        raw["mode"] = "initial"
        raw.pop("progress", None)
        return raw

    servo_raw = base_for(
        [
            {
                "id": "servo_1", "type": "servo_profile", "zone": "A",
            }
        ],
        ["servo_start", "servo_command", "servo_stop", "refresh_scene"],
        "Выполни Servo движение по профилю.",
        {"servo.profile": ["named", "servo_1", "servo_start"]},
    )
    result.append(
        V1Scenario(
            id="v1-special-servo",
            group_id="v1-special-servo",
            episode_id="episode-special-servo",
            family="servo",
            operation="servo",
            status="ready",
            mode="initial",
            public=_parse(servo_raw),
            patterns=["special_mode", "servo"],
            meta={"expect_operation": "servo"},
        )
    )
    trajectory_raw = base_for(
        [
            {
                "id": "traj_1", "type": "trajectory", "zone": "A",
            }
        ],
        [
            "trajectory_import", "trajectory_validate", "trajectory_transform",
            "trajectory_revalidate", "trajectory_execute", "trajectory_delete",
            "refresh_scene",
        ],
        "Обработай сохранённую траекторию и исполни её.",
        {"traj.ref": ["named", "traj_1", "trajectory_import"]},
    )
    result.append(
        V1Scenario(
            id="v1-special-trajectory",
            group_id="v1-special-trajectory",
            episode_id="episode-special-trajectory",
            family="trajectory",
            operation="trajectory",
            status="ready",
            mode="initial",
            public=_parse(trajectory_raw),
            patterns=["special_mode", "trajectory"],
            meta={"expect_operation": "trajectory"},
        )
    )
    control_raw = base_for(
        [
            {"id": "robot_state", "type": "task", "zone": "A"},
        ],
        ["task_status", "cancel_task", "stop_motion", "stop_and_lock", "refresh_scene"],
        "Отмени задачу и останови движение.",
        {},
    )
    result.append(
        V1Scenario(
            id="v1-special-control",
            group_id="v1-special-control",
            episode_id="episode-special-control",
            family="control",
            operation="control",
            status="ready",
            mode="initial",
            public=_parse(control_raw),
            patterns=["special_mode", "cancel_stop"],
            meta={"expect_operation": "control"},
        )
    )
    parallel_raw = base_for(
        [
            {"id": "cube_1", "type": "cube", "color": "red", "zone": "A", "graspable": True}
        ],
        ["approach", "refresh_scene"],
        "Сравни варианты планировщика для подвода.",
        {
            "cube_1.above": ["pose", "cube_1", "approach"],
            "B.above": ["pose", "B", "transfer"],
        },
    )
    result.append(
        V1Scenario(
            id="v1-special-parallel",
            group_id="v1-special-parallel",
            episode_id="episode-special-parallel",
            family="parallel",
            operation="parallel",
            status="ready",
            mode="initial",
            public=_parse(parallel_raw),
            patterns=["special_mode", "parallel"],
            meta={"expect_operation": "parallel"},
        )
    )
    return result


__all__ = [
    "V1ClosedEvent",
    "V1OpenEvent",
    "V1Scenario",
    "build_v1_accumulation_scenarios",
    "build_v1_block",
    "build_v1_pilot_scenarios",
    "build_special_operation_scenarios",
    "iter_v1_accumulation_scenarios",
]
