"""Deterministic symbolic executor for v1 graphs.

The executor consumes events from a closed trace (never a real robot), keeps a
journal with attempt ids, scene revision/binding versions and fact changes,
enforces freshness/preconditions/stop-confirmation, bounded edge visits,
waiting limits, the 512-node execution limit and the replan continuation
boundary.  Physical feasibility is never inferred: traces are symbolic.
"""

from __future__ import annotations

import copy
import re
from collections import defaultdict
from typing import Any, Literal

from pydantic import Field

from qwen_sg.models import StrictModel
from qwen_sg.v1_catalog import (
    FULL_VOCABULARY,
    Vocabulary,
    get_vocabulary,
    parse_fact_text,
    validate_action_allowed,
)
from qwen_sg.v1_destination import (
    resolve_instruction_destination,
    target_zone_for_instruction,
)
from qwen_sg.v1_task_semantics import requested_effects
from qwen_sg.v1_graph import (
    TERMINAL_TYPES,
    node_outcomes,
    validate_graph,
)
from qwen_sg.v1_models import (
    V1ActionNode,
    V1ConditionNode,
    V1Edge,
    V1MotionNode,
    V1Node,
    V1ObserveNode,
    V1ParallelNode,
    V1PublicCase,
    V1Ready,
    V1ReasonNode,
    V1SuccessNode,
    V1WaitNode,
    canonical_v1_json,
)

MAX_NODE_VISITS = 512
DEFAULT_EDGE_PRIORITY = 100


class V1RuntimeError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        node_id: str | None = None,
        path: list[str | int] | None = None,
        trace: "V1Trace | None" = None,
    ) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.node_id = node_id
        self.path = list(path or [])
        self.trace = trace


class V1JournalRecord(StrictModel):
    seq: int
    node_id: str
    node_type: str
    action: str | None = None
    outcome: str
    chosen_edge: dict[str, Any] | None = None
    attempt_id: int
    binding_version: int
    state_before: dict[str, Any] = Field(default_factory=dict)
    state_after: dict[str, Any] = Field(default_factory=dict)
    changes: list[str] = Field(default_factory=list)
    facts: dict[str, Any] = Field(default_factory=dict)
    event: str | None = None


class V1Trace(StrictModel):
    version: str = "v1-trace-2"
    case_id: str | None = None
    graph_version: str = "v1"
    terminal: Literal["success", "failure", "operator", "replan", "error"]
    terminal_node: str | None = None
    reason: str | None = None
    path: list[str] = Field(default_factory=list)
    records: list[V1JournalRecord] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)
    visited_edges: list[str] = Field(default_factory=list)
    edge_counts: dict[str, int] = Field(default_factory=dict)
    node_visits: int = 0
    replan_calls: int = 0
    model_calls: int = 0
    state_violations: list[str] = Field(default_factory=list)
    late_results_ignored: int = 0
    ignored_results: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @property
    def passed_success(self) -> bool:
        return self.terminal == "success"

    def edge_key(self, edge_index: int) -> str:
        return f"edge:{edge_index}"


class V1EventSource:
    """Base closed-trace event provider.

    Subclasses implement deterministic closed events anchored to operations
    and state, never to reference node names.  Default confirmations are
    explicit: waits are not considered met merely because an expression is
    syntactically true; the trace provider has to confirm them on a tick.
    """

    auto_confirm_waits: bool = False

    def on_node_enter(
        self,
        node: V1Node,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> dict[str, Any] | None:
        return None

    def on_tick(
        self,
        node: V1WaitNode,
        tick: int,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> dict[str, Any] | None:
        return None

    def before_wait_confirm(
        self,
        node: V1WaitNode,
        tick: int,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> bool:
        if node.condition.startswith("stop_confirmed("):
            return state.get("stop_confirmed") is True
        return self.auto_confirm_waits

    def on_observe(
        self,
        node: V1ObserveNode,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> dict[str, Any] | None:
        return None

    def stale_result(
        self,
        node_id: str,
        outcome: str,
        *,
        attempt_id: int,
        binding_version: int,
    ) -> dict[str, Any] | None:
        return None


# ---------------------------------------------------------------------------
# State initialization and snapshots
# ---------------------------------------------------------------------------


def _relation_dict(rel: Any) -> dict[str, Any]:
    return {
        "from": rel.from_,
        "to": rel.to,
        "direct": rel.direct,
        "detour": rel.detour,
        "shared": rel.shared,
        "clearance": rel.clearance,
        "obstacle": rel.obstacle,
        "fresh": rel.fresh,
        "temporary_reason": rel.temporary_reason,
    }


def initial_state(public: V1PublicCase) -> dict[str, Any]:
    state: dict[str, Any] = {
        "mode": public.mode,
        "revision": public.scene.revision,
        "fresh": public.scene.fresh,
        "objects": {
            obj.id: {
                "id": obj.id,
                "type": obj.type,
                "zone": obj.zone,
                "color": obj.color,
                "available": True if obj.available is None else obj.available,
                "graspable": True if obj.graspable is None else obj.graspable,
                "installed": obj.installed,
                "held": obj.held,
            }
            for obj in public.scene.objects
        },
        "zones": {
            zone.id: {
                "id": zone.id,
                "occupied": zone.occupied if zone.occupied != "unknown" else "unknown",
                "clear": zone.clear,
            }
            for zone in public.scene.zones
        },
        "relations": [_relation_dict(rel) for rel in public.scene.relations],
        "robot": {
            "state": public.robot.state,
            "holding": public.robot.holding,
            "active_tool": public.robot.active_tool,
            "motion_permitted": public.robot.motion_permitted,
        },
        "tools": {
            tool.id: {
                "id": tool.id,
                "available": tool.available,
                "installed": tool.installed,
                "capabilities": list(tool.capabilities),
                "change_method": tool.change_method,
                "change_permission": tool.change_permission,
                "shared_mount": tool.shared_mount,
            }
            for tool in public.tools
        },
        "catalog": public.catalog.model_dump(mode="json", exclude_none=True),
        "requirements": public.requirements.model_dump(mode="json", exclude_none=True),
        "progress": public.progress.model_dump(mode="json", exclude_none=True)
        if public.progress is not None
        else None,
        "approached": [],
        "at_grasp": [],
        "lifted": [],
        "transfer_ready": [],
        "at_transfer_zone": None,
        "at_placement": [],
        "placement_zone": {},
        "pending_verify": [],
        "released": [],
        "replaced_zones": [],
        "replacement_map": {},
        "explicit_facts": {},
        "exhausted": [],
        "stop_confirmed": False,
        "stop_will_confirm": True,
        "interruption_pending_stop": False,
        "prohibited": False,
        "temporary_block_reason": None,
        "temporary_permission_reason": None,
        "route_restored_signals": [],
        "at_handover_zone": None,
        "actual_verified": [],
        "pending_verify_targets": {},
        "pending_mark": None,
        "pending_observation": None,
        "confirmed_marks": {},
        "release_unconfirmed": False,
        "handover_request_canceled": [],
        "servo": {},
        "trajectories": {},
        "tool_bindings": {},
        "provenance": {
            "group_id": None,
            "episode_id": None,
            "parent_case_id": None,
            "source_trace_id": None,
        },
    }
    for obj in public.scene.objects:
        if obj.type == "servo_profile":
            state["servo"][obj.id] = {"active": False, "expired": False, "ttl": 1}
        if obj.type == "trajectory":
            state["trajectories"][obj.id] = {
                "trajectory_loaded": False,
                "trajectory_validated": False,
                "trajectory_deleted": False,
                "version": 0,
            }
    if public.robot.active_tool and public.robot.active_tool in state["tools"]:
        state["tools"][public.robot.active_tool]["installed"] = True
    # Explicit shared mount is the only case where several tools may be
    # installed simultaneously; single-mount consistency is derived from
    # robot.active_tool, not from a stale installed flag.
    state["mount_inconsistent"] = bool(
        (public.robot.active_tool is None and any(
            tool.installed is True for tool in public.tools
        ))
        or (
            public.robot.active_tool is not None
            and any(
                tool.installed is True
                and tool.id != public.robot.active_tool
                and not (
                    state["tools"].get(public.robot.active_tool, {}).get("shared_mount") is True
                    and tool.shared_mount is True
                )
                for tool in public.tools
            )
        )
    )
    if public.progress is not None:
        progress = public.progress
        state["holding_from_progress"] = progress.holding
        if progress.holding not in (None, "unknown"):
            state["robot"]["holding"] = progress.holding
            if progress.holding in state["objects"]:
                state["objects"][progress.holding]["zone"] = "held"
        state["stop_confirmed"] = bool(progress.stop_confirmed)
        state["interruption_pending_stop"] = False
        for fact in progress.completed:
            name, args = parse_fact_text(fact)
            if name == "holding" and len(args) == 1:
                state["robot"]["holding"] = args[0]
            elif name == "transfer_ready" and len(args) == 1:
                state["transfer_ready"].append(args[0])
                state["lifted"].append(args[0])
            elif name == "lifted" and len(args) == 1:
                state["lifted"].append(args[0])
            elif name == "approached" and len(args) == 1:
                state["approached"].append(args[0])
            elif name == "at_grasp" and len(args) == 1:
                state["at_grasp"].append(args[0])
            elif name == "placed" and len(args) == 2:
                state["explicit_facts"][fact] = True
            elif name in {
                "mark_confirmed", "tool_applied", "dispensed", "code_read",
                "part_placed", "handed_over", "receiver_ready", "receiver_requested",
                "tool_switched",
            }:
                state["explicit_facts"][fact] = True
                if name == "mark_confirmed" and len(args) == 1:
                    point = (
                        public.catalog.mark_points[0]
                        if public.catalog.mark_points and len(public.catalog.mark_points) == 1
                        else None
                    )
                    state.setdefault("confirmed_marks", {})[args[0]] = {
                        "detail": point.detail if point else None,
                        "point": point.point if point else None,
                        "frame": point.frame if point else None,
                        "attempt_id": None,
                        "revision": public.scene.revision,
                    }
            elif name == "mark_applied" and len(args) == 1:
                state["explicit_facts"][fact] = True
        for change in progress.changes:
            if change.type in {"confirmed_replacement", "goal_replaced"}:
                if change.from_:
                    state["replaced_zones"].append(change.from_)
                    if change.to:
                        state["replacement_map"][change.from_] = change.to
        for exhausted in progress.exhausted:
            state["exhausted"].append(exhausted.model_dump(mode="json", exclude_none=True))
        state["progress_attempts"] = [
            attempt.model_dump(mode="json", exclude_none=True) for attempt in progress.attempts
        ]
        state["original_goal"] = progress.original_goal
        state["remaining"] = list(progress.remaining)
        state["remaining_replans"] = progress.remaining_replans
    else:
        state["remaining_replans"] = 2
    for obj_id in list(state["objects"]):
        if state["robot"]["holding"] == obj_id:
            state["objects"][obj_id]["zone"] = "held"
    return state


def snapshot_state(state: dict[str, Any]) -> dict[str, Any]:
    """Small deterministic snapshot used in journal records."""
    return copy.deepcopy(
        {
            "revision": state.get("revision"),
            "fresh": state.get("fresh"),
            "objects": state.get("objects"),
            "zones": state.get("zones"),
            "relations": state.get("relations"),
            "robot": state.get("robot"),
            "tools": state.get("tools"),
            "stop_confirmed": state.get("stop_confirmed"),
            "replaced_zones": state.get("replaced_zones"),
            "replacement_map": state.get("replacement_map"),
            "approached": sorted(set(state.get("approached", []))),
            "at_grasp": sorted(set(state.get("at_grasp", []))),
            "lifted": sorted(set(state.get("lifted", []))),
            "transfer_ready": sorted(set(state.get("transfer_ready", []))),
            "at_transfer_zone": state.get("at_transfer_zone"),
            "at_handover_zone": state.get("at_handover_zone"),
            "at_placement": sorted(set(state.get("at_placement", []))),
            "placement_zone": state.get("placement_zone"),
            "pending_verify": sorted(set(state.get("pending_verify", []))),
            "pending_verify_targets": state.get("pending_verify_targets"),
            "pending_mark": state.get("pending_mark"),
            "pending_observation": state.get("pending_observation"),
            "confirmed_marks": state.get("confirmed_marks"),
            "explicit_facts": state.get("explicit_facts"),
            "actual_verified": sorted(set(state.get("actual_verified", []))),
            "released": sorted(set(state.get("released", []))),
            "tool_bindings": state.get("tool_bindings"),
            "servo": state.get("servo"),
            "trajectories": state.get("trajectories"),
            "route_restored_signals": state.get("route_restored_signals"),
            "exhausted": state.get("exhausted"),
        }
    )


# ---------------------------------------------------------------------------
# Predicate evaluation
# ---------------------------------------------------------------------------


def _tri_true(value: Any) -> bool:
    return value is True


def _resolve_relation(state: dict[str, Any], zone: str) -> dict[str, Any] | None:
    relations = state.get("relations", [])
    preferred = [rel for rel in relations if rel.get("to") == zone and rel.get("from") == "current"]
    if preferred:
        return preferred[0]
    candidates = [rel for rel in relations if rel.get("to") == zone]
    if not candidates:
        return None
    # Prefer fresh relations and deterministic first declaration.
    fresh = [rel for rel in candidates if rel.get("fresh") is not False]
    return (fresh or candidates)[0]


def _installed_tool_ids(state: dict[str, Any]) -> list[str]:
    """Active confirmed tool(s) only.

    Single-mount configured profiles have exactly one active tool.  A stale
    ``installed=True`` flag without matching ``active_tool`` never grants a
    capability.  Several tools are considered installed simultaneously only
    for an explicitly configured shared mount.
    """
    active = state["robot"].get("active_tool")
    tools = state.get("tools", {})
    if not isinstance(active, str) or active not in tools:
        return []
    out = [active]
    active_tool = tools.get(active, {})
    if active_tool.get("shared_mount") is True:
        for tool_id, tool in sorted(tools.items()):
            if tool_id == active:
                continue
            if tool.get("installed") is True and tool.get("shared_mount") is True:
                out.append(tool_id)
    return out


def _installed_capabilities(state: dict[str, Any]) -> set[str]:
    caps: set[str] = set()
    for tool_id in _installed_tool_ids(state):
        caps.update(state["tools"][tool_id].get("capabilities", []))
    return caps


def _mount_inconsistent(state: dict[str, Any]) -> str | None:
    robot = state.get("robot", {})
    tools = state.get("tools", {})
    active = robot.get("active_tool")
    if active is None or active == "unknown":
        stale = sorted(tid for tid, tool in tools.items() if tool.get("installed") is True)
        if stale:
            return "active_tool_missing_but_installed:" + ",".join(stale)
        return None
    if active not in tools:
        return f"active_tool_unknown:{active}"
    active_tool = tools[active]
    if active_tool.get("shared_mount") is not True:
        extra = sorted(
            tid
            for tid, tool in tools.items()
            if tid != active and tool.get("installed") is True
        )
        if extra:
            return "multiple_installed_on_single_mount:" + ",".join([active, *extra])
    elif active_tool.get("installed") is not True:
        return f"active_tool_not_installed:{active}"
    return None


def _exhausted_category(entry: dict[str, Any]) -> str:
    method = str(entry.get("method") or entry.get("strategy") or "").lower()
    if method in {"direct", "ptp"}:
        return "direct"
    if method in {"detour", "ompl", "rrtconnect", "alternative"}:
        return "detour"
    planner = str(entry.get("planner") or "")
    pipeline = str(entry.get("pipeline") or "")
    if planner in {"PTP", "LIN", "CIRC", "SEQUENCE"} and pipeline in {
        "pilz_industrial_motion_planner",
        "pilz",
    }:
        return "direct"
    if pipeline in {"ompl", "chomp", "stomp"}:
        return "detour"
    return method or "any"


def _conditions_hold_for_exhausted(
    conditions: list[str],
    state: dict[str, Any],
) -> bool:
    for condition in conditions:
        value = evaluate_predicate(condition, state)
        if condition.startswith(("direct_blocked(", "detour_blocked(", "route_blocked(")):
            # Internal failure-reason facts used in progress.exhausted.
            target = condition[condition.find("(") + 1 : -1]
            if condition.startswith("direct_blocked("):
                ok = not _corridor_allowed(state, target, "direct", ignore_exhausted=True)
            elif condition.startswith("detour_blocked("):
                ok = not _corridor_allowed(state, target, "detour", ignore_exhausted=True)
            else:
                ok = not _corridor_allowed(state, target, "direct", ignore_exhausted=True) and not _corridor_allowed(
                    state, target, "detour", ignore_exhausted=True
                )
            if not ok:
                return False
            continue
        if value is not True:
            return False
    return True


def _is_exhausted(
    state: dict[str, Any],
    *,
    action: str,
    target: str,
    category: str,
    goal_ref: str | None = None,
) -> bool:
    for entry in state.get("exhausted", []):
        if entry.get("action") != action or entry.get("target") != target:
            continue
        if goal_ref is not None and entry.get("goal_ref") not in (None, goal_ref):
            continue
        entry_category = _exhausted_category(entry)
        if entry_category not in {category, "any"}:
            continue
        if _conditions_hold_for_exhausted(list(entry.get("conditions") or []), state):
            return True
    return False


def _zone_clear_value(state: dict[str, Any], zone_id: str) -> bool | str:
    zone = state.get("zones", {}).get(zone_id)
    if zone is None:
        return False
    occupied = zone.get("occupied")
    if occupied is True:
        return False
    if occupied is False:
        return True
    return "unknown"


def _corridor_allowed(
    state: dict[str, Any],
    zone_id: str,
    category: str,
    *,
    ignore_exhausted: bool = False,
) -> bool:
    if not _tri_true(state.get("fresh")):
        return False
    zone = state.get("zones", {}).get(zone_id)
    if zone is None:
        return False
    occupied = zone.get("occupied")
    if occupied is not False:
        return False
    relation = _resolve_relation(state, zone_id)
    if relation is None:
        return False
    if relation.get("fresh") is False:
        return False
    if category == "direct":
        if relation.get("direct") is not True:
            return False
    else:
        if relation.get("detour") is not True:
            return False
    if not ignore_exhausted and _is_exhausted(
        state, action="transfer", target=zone_id, category=category
    ):
        return False
    return True


def _placed_value(state: dict[str, Any], obj_id: str, zone_id: str) -> bool:
    obj = state.get("objects", {}).get(obj_id)
    if obj is None:
        return False
    if state["robot"].get("holding") is not None:
        return False
    if not _tri_true(state.get("fresh")):
        return False
    if obj_id in state.get("pending_verify", []):
        return False
    zone = state.get("zones", {}).get(zone_id)
    if zone is None:
        return False
    from qwen_sg.v1_placement import target_zone_accepts_placed_object

    if not target_zone_accepts_placed_object(
        zone_id, zone, obj_id, state.get("objects", {})
    ):
        return False
    return obj.get("zone") == zone_id and obj.get("zone") not in {"held", "unknown"}


def _command_preconditions_ok(state: dict[str, Any], action: str) -> bool:
    # Tool requirement helper used by action nodes.
    capabilities = {
        "grasp": {"grasp"},
        "release": {"release"},
        "release_to_human": {"release"},
        "lift": {"hold"},
        "transfer": {"hold"},
        "lower": {"hold"},
        "handover": {"hold"},
        "place_part": {"hold", "release"},
        "apply_tool": {"apply"},
        "dispense_path": {"dispense"},
        "mark_point": {"mark"},
        "scan_label": {"scan"},
    }
    needed = capabilities.get(action)
    if not needed:
        return True
    installed = _installed_tool_ids(state)
    if not installed:
        return False
    return needed <= _installed_capabilities(state)


def evaluate_predicate(
    fact: str,
    state: dict[str, Any],
    *,
    node: V1Node | None = None,
) -> bool | str:
    """Evaluate a registered or internal predicate over symbolic state.

    Returns ``True``, ``False`` or ``"unknown"``.  Unknown never satisfies a
    condition or grants permission.
    """
    try:
        name, args = parse_fact_text(fact)
    except ValueError:
        return "unknown"
    explicit = state.get("explicit_facts", {})
    if fact in explicit:
        return explicit[fact]
    if not args and name in explicit:
        return explicit[name]
    if name == "scene_fresh":
        return state.get("fresh") is True
    if name == "stop_confirmed" and not args:
        return state.get("stop_confirmed") is True
    if name == "goal_replaced" and len(args) == 1:
        return args[0] in state.get("replaced_zones", [])
    if name == "zone_clear" and len(args) == 1:
        return _zone_clear_value(state, args[0])
    if name == "zone_occupied" and len(args) == 1:
        value = _zone_clear_value(state, args[0])
        if value == "unknown":
            return "unknown"
        return value is False
    if name == "motion_permitted" and not args:
        if state["robot"].get("motion_permitted") is not True:
            return False
        if not _tri_true(state.get("fresh")):
            return False
        if state.get("prohibited"):
            return False
        if state.get("interruption_pending_stop") and state.get("stop_confirmed") is not True:
            return False
        # stale goal replacement disables motion until new goal is bound
        if state.get("replaced_zones") and state.get("active_goal_replaced"):
            return False
        return True
    if name == "holding" and len(args) == 1:
        return state["robot"].get("holding") == args[0]
    if name == "pickable" and len(args) == 1:
        obj_id = args[0]
        obj = state.get("objects", {}).get(obj_id)
        if obj is None or state["robot"].get("holding") is not None:
            return False
        if not _tri_true(state.get("fresh")):
            return False
        if obj.get("available") in {False, "unknown"} or obj.get("graspable") in {
            False,
            "unknown",
        }:
            return False
        if obj.get("zone") in {"unknown", "held"}:
            return False
        # Already placed in a destination zone is not pickable.
        goal_zones = {
            entry[1]
            for entry in state.get("catalog", {}).get("goals", {}).values()
            if isinstance(entry, list) and len(entry) == 3 and entry[2] in {"transfer", "lower"}
        }
        if obj.get("zone") in goal_zones and obj_id not in state.get("pending_verify", []):
            if state.get("mode") == "replan" and obj_id in state.get("progress", {}).get("remaining", []):
                pass
            # If already at destination and goal satisfied, don't pick again.
            if state.get("remaining"):
                if any(
                    isinstance(rem, str)
                    and rem.startswith("placed(")
                    and obj_id in rem
                    and obj.get("zone") in rem
                    for rem in state.get("remaining", [])
                ):
                    return False
        if _is_exhausted(state, action="approach", target=obj_id, category="direct"):
            return False
        # Need a local direct approach: fresh relation to object zone is not
        # required in pick-place-1, but unavailable/unknown availability is.
        if obj.get("available") is False:
            return False
        return True
    if name == "needs_lift" and len(args) == 1:
        obj_id = args[0]
        if not (
            state["robot"].get("holding") == obj_id
            and obj_id not in state.get("transfer_ready", [])
        ):
            return False
        # If the only compatible lift reference is already exhausted without
        # an observable condition change, another lift cannot be planned.
        return evaluate_predicate(f"lift_reference_available({obj_id})", state) is True
    if name == "transfer_ready" and len(args) == 1:
        obj_id = args[0]
        return (
            state["robot"].get("holding") == obj_id
            and obj_id in state.get("transfer_ready", [])
        )
    if name == "direct_allowed" and len(args) == 1:
        return _corridor_allowed(state, args[0], "direct")
    if name == "detour_allowed" and len(args) == 1:
        return _corridor_allowed(state, args[0], "detour")
    if name == "route_waitable" and len(args) == 1:
        zone_id = args[0]
        if not _tri_true(state.get("fresh")) or state.get("prohibited"):
            return False
        zone = state.get("zones", {}).get(zone_id)
        if zone is None or zone.get("occupied") is True:
            return False
        if _corridor_allowed(state, zone_id, "direct") or _corridor_allowed(
            state, zone_id, "detour"
        ):
            return False
        relation = _resolve_relation(state, zone_id)
        if state.get("temporary_block_reason"):
            return True
        if relation is not None and relation.get("temporary_reason"):
            return True
        if state["robot"].get("motion_permitted") is not True and state.get(
            "temporary_permission_reason"
        ):
            return True
        return False
    if name == "route_restored" and len(args) == 1:
        return args[0] in state.get("route_restored_signals", [])
    if name == "placed" and len(args) == 2:
        return _placed_value(state, args[0], args[1])
    if name == "grip_empty" and not args:
        return state["robot"].get("holding") is None
    if name == "approached" and len(args) == 1:
        return args[0] in state.get("approached", [])
    if name == "at_grasp" and len(args) == 1:
        return args[0] in state.get("at_grasp", [])
    if name == "lifted" and len(args) == 1:
        return args[0] in state.get("lifted", [])
    if name == "at_transfer" and len(args) == 1:
        return state.get("at_transfer_zone") == args[0]
    if name == "at_placement" and len(args) == 1:
        arg = args[0]
        return arg in state.get("at_placement", []) or arg in state.get(
            "placement_zone", {}
        )
    if name == "released" and len(args) == 1:
        return args[0] in state.get("released", [])
    if name == "installed_tool" and len(args) == 1:
        arg = args[0]
        if arg in state.get("tools", {}):
            return arg in _installed_tool_ids(state)
        # Capability shorthand used in operation preconditions.
        return arg in _installed_capabilities(state)
    if name == "tool_available" and len(args) == 1:
        tool = state.get("tools", {}).get(args[0])
        return bool(tool and tool.get("available") is True)
    if name == "tool_capability" and len(args) == 1:
        return args[0] in _installed_capabilities(state)
    if name == "tool_change_permitted" and len(args) == 1:
        tool = state.get("tools", {}).get(args[0])
        if not tool:
            return False
        # A non-empty change_method string is not an external permission.
        return bool(
            tool.get("available") is True
            and tool.get("change_method")
            and tool.get("change_permission") is True
        )
    if name == "lift_reference_available" and len(args) == 1:
        target = args[0]
        goals = state.get("catalog", {}).get("goals", {})
        if not any(
            isinstance(entry, list)
            and len(entry) == 3
            and entry[1] == target
            and entry[2] == "lift"
            for entry in goals.values()
        ):
            return False
        return not _is_exhausted(state, action="lift", target=target, category="direct")
    if name == "tcp_binding":
        return bool(state.get("tool_bindings"))
    if name in {"observed", "observed_scene"}:
        return state.get("fresh") is True
    if name == "servo_profile_valid":
        return args[0] in state.get("servo", {})
    if name == "servo_active" and len(args) == 1:
        return bool(state.get("servo", {}).get(args[0], {}).get("active"))
    if name == "servo_ttl_valid" and len(args) == 1:
        srv = state.get("servo", {}).get(args[0], {})
        return bool(srv.get("active") and not srv.get("expired"))
    if name.startswith("trajectory_"):
        return bool(state.get("trajectories", {}).get(args[0] if args else "", {}).get(name))
    if name == "handed_over" and len(args) == 2:
        obj_id = args[0]
        return (
            state.get("explicit_facts", {}).get(fact) is True
            and obj_id not in state.get("pending_verify", [])
            and state["robot"].get("holding") is None
        )
    if name in {"receiver_ready", "receiver_requested", "at_handover", "receiver_request_cleared"}:
        return state.get("explicit_facts", {}).get(fact) is True
    if name in {"part_placed", "tool_applied", "dispensed", "mark_confirmed", "mark_applied",
                "code_read", "tool_switched", "task_state_observed", "task_canceled",
                "stop_requested", "motion_locked", "servo_stopped", "scene_fresh",
                "goal_achieved"}:
        return state.get("explicit_facts", {}).get(fact) is True
    if name in {"task_canceled", "stop_requested", "motion_locked"}:
        return bool(state.get("explicit_facts", {}).get(fact))
    return "unknown"


def _fact_true(fact: str, state: dict[str, Any]) -> bool:
    return evaluate_predicate(fact, state) is True


def _substitute(precondition: str, node: V1Node, state: dict[str, Any]) -> str:
    target = str(getattr(node, "target", "") or "")
    holding = state["robot"].get("holding")
    held = holding if isinstance(holding, str) and holding != "unknown" else ""
    return precondition.replace("$target", target).replace("$held", held)


# ---------------------------------------------------------------------------
# Preconditions, effects, events
# ---------------------------------------------------------------------------


def _release_recipient(state: dict[str, Any]) -> str | None:
    recipient = state.get("at_handover_zone")
    if isinstance(recipient, str) and recipient:
        return recipient
    return None


def _precondition_errors(
    node: V1Node,
    state: dict[str, Any],
    public: V1PublicCase,
    vocab: Vocabulary,
    *,
    after_some_effect: bool = False,
) -> list[str]:
    errors: list[str] = []
    if isinstance(node, (V1ObserveNode,)):
        return errors
    if isinstance(node, (V1ReasonNode, V1SuccessNode, V1ParallelNode)):
        return errors
    if not _tri_true(state.get("fresh")):
        errors.append("STALE_FACTS")
    target = getattr(node, "target", None)
    if target and target in state.get("replaced_zones", []):
        errors.append(f"STALE_GOAL_BINDING:{target}")
    held = state["robot"].get("holding")
    held_id = held if isinstance(held, str) and held not in {"unknown"} else ""
    mount_issue = _mount_inconsistent(state)
    tool_actions = {
        "grasp", "lift", "transfer", "lower", "release", "release_to_human",
        "handover", "place_part", "apply_tool", "dispense_path", "mark_point",
        "scan_label", "mount_tool", "dismount_tool", "change_tool",
    }
    if isinstance(node, V1ActionNode) and node.action in tool_actions and mount_issue:
        errors.append(f"MOUNT_STATE_INCONSISTENT:{mount_issue}")
    if isinstance(node, V1MotionNode):
        permitted = evaluate_predicate("motion_permitted()", state)
        if permitted is not True:
            errors.append("MOTION_NOT_PERMITTED")
        planner = node.planner
        pipeline = node.pipeline
        pair_id = f"{pipeline}/{planner}"
        if pair_id not in public.catalog.pairs:
            errors.append(f"PAIR_UNAVAILABLE:{pair_id}")
        if node.action == "transfer":
            if not held_id:
                errors.append("TRANSFER_WITHOUT_HOLDING")
            else:
                if evaluate_predicate(f"transfer_ready({held_id})", state) is not True:
                    errors.append("TRANSFER_NOT_READY")
                zone = node.target
                if zone in state.get("zones", {}):
                    rel = _resolve_relation(state, zone)
                    if rel is None or _zone_clear_value(state, zone) is not True:
                        errors.append("TRANSFER_ROUTE_UNAVAILABLE")
                    elif planner in {"PTP", "LIN", "CIRC", "SEQUENCE"}:
                        if not _corridor_allowed(state, zone, "direct"):
                            errors.append("DIRECT_CORRIDOR_UNAVAILABLE")
                    elif pipeline in {"ompl", "chomp", "stomp"}:
                        if not _corridor_allowed(state, zone, "detour"):
                            errors.append("DETOUR_CORRIDOR_UNAVAILABLE")
                if state.get("release_unconfirmed"):
                    errors.append("RELEASE_STATE_UNCONFIRMED")
        if node.action == "lower":
            zone = node.target
            if not held_id:
                errors.append("LOWER_WITHOUT_HOLDING")
            else:
                if zone in state.get("zones", {}):
                    if _zone_clear_value(state, zone) is not True:
                        errors.append(f"PLACEMENT_ZONE_NOT_CLEAR:{zone}")
                    if (
                        held_id in state.get("at_placement", [])
                        and state.get("placement_zone", {}).get(held_id) == zone
                    ):
                        errors.append(f"REPEATED_COMPLETED_ACTION:lower:{zone}")
                if state.get("release_unconfirmed"):
                    errors.append("RELEASE_STATE_UNCONFIRMED")
    if isinstance(node, V1ActionNode):
        op = vocab.operations.get(node.action)
        if op is not None and not op.autonomous_execution_allowed:
            errors.append("EXTERNAL_OR_UNSUPPORTED_ACTION")
        if node.action == "grasp":
            if state["robot"].get("holding") is not None:
                errors.append("REPEATED_GRASP_WHILE_HOLDING")
        if node.action in {"release", "release_to_human"}:
            if state["robot"].get("holding") != node.target:
                errors.append("RELEASE_WITHOUT_HOLDING")
            if node.action == "release_to_human":
                recipient = _release_recipient(state)
                if recipient is None:
                    errors.append("HANDOVER_POSITION_MISSING")
                else:
                    requested = state.get("explicit_facts", {}).get(
                        f"receiver_requested({recipient})"
                    ) is True
                    ready = state.get("explicit_facts", {}).get(
                        f"receiver_ready({recipient})"
                    ) is True
                    if not requested or not ready:
                        errors.append(f"RECEIVER_NOT_READY:{recipient}")
            else:
                dest = state.get("placement_zone", {}).get(held_id) if held_id else None
                if not dest or held_id not in state.get("at_placement", []):
                    errors.append("RELEASE_BEFORE_PLACEMENT")
                elif dest in state.get("zones", {}):
                    if _zone_clear_value(state, dest) is not True:
                        errors.append(f"RELEASE_ZONE_NOT_CLEAR:{dest}")
                if dest and _placed_value(state, held_id, str(dest)):
                    errors.append(f"REPEATED_COMPLETED_ACTION:release:{held_id}")
        if node.action in {"mark_point", "apply_tool", "dispense_path", "scan_label"}:
            effect_map = {
                "mark_point": "mark_confirmed",
                "apply_tool": "tool_applied",
                "dispense_path": "dispensed",
                "scan_label": "code_read",
            }
            effect_name = effect_map[node.action]
            if node.action == "mark_point":
                if public.catalog.mark_points and len(public.catalog.mark_points) > 1:
                    errors.append("MARK_POINT_AMBIGUOUS")
                if state.get("explicit_facts", {}).get(
                    f"{effect_name}({node.target})"
                ) is True:
                    errors.append(f"REPEATED_COMPLETED_ACTION:{node.action}:{node.target}")
            elif state.get("explicit_facts", {}).get(f"{effect_name}({node.target})") is True:
                errors.append(f"REPEATED_COMPLETED_ACTION:{node.action}:{node.target}")
            pending = state.get("pending_observation")
            if isinstance(pending, dict) and (
                pending.get("action") == node.action
                and pending.get("target") == node.target
                and pending.get("status") == "pending"
            ):
                errors.append(f"ACTION_RESULT_NOT_OBSERVED:{node.action}:{node.target}")
        if node.action == "request_handover":
            target_name = str(node.target)
            facts = state.get("explicit_facts", {})
            if (
                facts.get(f"receiver_requested({target_name})") is True
                and facts.get(f"receiver_ready({target_name})") is not True
            ):
                errors.append(f"REQUEST_ALREADY_PENDING:{target_name}")
        if node.action in {"mount_tool", "dismount_tool", "change_tool"}:
            if node.action in {"mount_tool", "change_tool"}:
                tool = state.get("tools", {}).get(str(node.target))
                if not tool or evaluate_predicate(
                    f"tool_change_permitted({node.target})", state
                ) is not True:
                    errors.append(f"TOOL_CHANGE_NOT_PERMITTED:{node.target}")
    op = None
    if isinstance(node, (V1ActionNode, V1MotionNode, V1ObserveNode)):
        op = vocab.operations.get(node.action)
    if op is not None:
        for precondition in op.preconditions:
            fact = _substitute(precondition, node, state)
            if not fact or "$" in fact:
                continue
            value = evaluate_predicate(fact, state, node=node)
            if value is not True:
                errors.append(f"PRECONDITION_FAILED:{fact}")
    out: list[str] = []
    for item in errors:
        if item not in out:
            out.append(item)
    return out

def _add_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def _refresh_zone_occupancy_from_objects(
    state: dict[str, Any], zone_ids: list[str]
) -> None:
    zones = state.get("zones", {})
    objects = state.get("objects", {})
    for zone_id in zone_ids:
        zone = zones.get(zone_id)
        if zone is None or zone.get("occupied") == "unknown":
            continue
        occupied = any(
            obj.get("zone") == zone_id for obj in objects.values()
        )
        zone["occupied"] = occupied


def _apply_effects(
    node: V1Node,
    state: dict[str, Any],
    vocab: Vocabulary,
    public: V1PublicCase,
    changes: list[str],
    *,
    attempt_id: int | None = None,
    binding_version: int | None = None,
) -> None:
    if not isinstance(node, (V1ActionNode, V1MotionNode, V1ObserveNode)):
        return
    op = vocab.operations.get(node.action)
    target = getattr(node, "target", None)
    held = state["robot"].get("holding")
    held_id = held if isinstance(held, str) and held != "unknown" else ""
    if isinstance(node, V1ObserveNode):
        if node.action == "refresh_scene":
            state["fresh"] = True
            state["release_unconfirmed"] = False
            for zone in list(state.get("route_restored_signals", [])):
                state["route_restored_signals"].remove(zone)
                state["temporary_block_reason"] = None
                rel = _resolve_relation(state, zone)
                if rel is not None:
                    rel["direct"] = True if rel.get("direct") is not False else rel.get("direct")
            # Observations do not apply effects to actions; pending results stay
            # pending until an explicit independent confirmation.
            changes.append("scene_refreshed")
        elif node.action in {"verify", "confirm_placement"}:
            for obj_id in list(state.get("pending_verify", [])):
                obj = state.get("objects", {}).get(obj_id)
                dest = state.get("pending_verify_targets", {}).get(obj_id) or (
                    obj.get("zone") if obj else None
                )
                zone = state.get("zones", {}).get(dest) if dest else None
                confirmed = bool(
                    obj is not None
                    and dest is not None
                    and obj.get("zone") == dest
                    and obj.get("zone") not in {"held", "unknown"}
                    and state["robot"].get("holding") is None
                    and _tri_true(state.get("fresh"))
                    and zone is not None
                    and zone.get("occupied") is False
                )
                if confirmed:
                    state["pending_verify"].remove(obj_id)
                    state.setdefault("pending_verify_targets", {}).pop(obj_id, None)
                    _add_unique(state["actual_verified"], obj_id)
                    changes.append(f"verified_placement:{obj_id}")
                else:
                    changes.append(f"placement_not_confirmed:{obj_id}")
            if node.action == "confirm_placement":
                changes.append("observed:confirm_placement")
        elif node.action == "confirm_handover":
            for obj_id in list(state.get("pending_verify", [])):
                obj = state.get("objects", {}).get(obj_id)
                dest = state.get("pending_verify_targets", {}).get(obj_id) or (
                    obj.get("zone") if obj else None
                )
                zone = state.get("zones", {}).get(dest) if dest else None
                confirmed = bool(
                    obj is not None
                    and dest is not None
                    and obj.get("zone") == dest
                    and obj.get("zone") not in {"held", "unknown"}
                    and state["robot"].get("holding") is None
                    and _tri_true(state.get("fresh"))
                    and zone is not None
                    and zone.get("occupied") is False
                )
                if confirmed:
                    state["pending_verify"].remove(obj_id)
                    state.setdefault("pending_verify_targets", {}).pop(obj_id, None)
                    _add_unique(state["actual_verified"], obj_id)
                    state["explicit_facts"][f"handed_over({obj_id},{dest})"] = True
                    changes.append(f"verified_handover:{obj_id}")
                else:
                    changes.append(f"handover_not_confirmed:{obj_id}")
        elif node.action == "confirm_tool_use":
            pending = state.get("pending_observation")
            if isinstance(pending, dict) and pending.get("status") == "pending":
                tool_id = pending.get("tool") or pending.get("target")
                current_tools = _installed_tool_ids(state)
                consistent = _mount_inconsistent(state) is None
                same_revision = (
                    binding_version is None
                    or int(pending.get("binding_version", binding_version)) == int(binding_version)
                )
                if (
                    tool_id in current_tools
                    and consistent
                    and same_revision
                    and _tri_true(state.get("fresh"))
                ):
                    action = pending.get("action")
                    effect_map = {
                        "mark_point": "mark_confirmed",
                        "apply_tool": "tool_applied",
                        "dispense_path": "dispensed",
                        "scan_label": "code_read",
                    }
                    effect_name = effect_map.get(str(action))
                    if effect_name:
                        fact = f"{effect_name}({tool_id})"
                        state["explicit_facts"][fact] = True
                        if action == "mark_point":
                            state.setdefault("confirmed_marks", {})[str(tool_id)] = {
                                "detail": pending.get("detail"),
                                "point": pending.get("point"),
                                "frame": pending.get("frame"),
                                "attempt_id": pending.get("attempt_id"),
                                "revision": binding_version,
                            }
                        pending["status"] = "confirmed"
                        changes.append(f"observed_result:{fact}")
                    else:
                        changes.append("observed_result_unmapped")
                else:
                    pending["status"] = "stale_or_unconfirmed"
                    changes.append("observed_result_unconfirmed")
            else:
                changes.append("observed_no_pending_tool_result")
            changes.append("observed:confirm_tool_use")
        state["explicit_facts"]["observed"] = True
        state["explicit_facts"]["observed_scene"] = True
        return
    effective_target = target
    if node.action == "grasp" and target:
        source_zone = None
        if target in state["objects"]:
            source_zone = state["objects"][target].get("zone")
        state["robot"]["holding"] = target
        if target in state["objects"]:
            state["objects"][target]["zone"] = "held"
        if isinstance(source_zone, str) and source_zone not in {"held", "unknown"}:
            _refresh_zone_occupancy_from_objects(state, [source_zone])
        state["transfer_ready"] = [x for x in state.get("transfer_ready", []) if x != target]
        state["lifted"] = [x for x in state.get("lifted", []) if x != target]
        changes.append(f"holding:{target}")
    if node.action == "release" and held_id:
        dest = state.get("placement_zone", {}).get(held_id)
        if dest and held_id in state["objects"]:
            state["objects"][held_id]["zone"] = dest
            _add_unique(state["pending_verify"], held_id)
            state.setdefault("pending_verify_targets", {})[held_id] = dest
        state["at_placement"] = [x for x in state.get("at_placement", []) if x != held_id]
        state["robot"]["holding"] = None
        _add_unique(state["released"], held_id)
        state["release_unconfirmed"] = False
        changes.append(f"released:{held_id}")
    if node.action == "release_to_human" and held_id:
        dest = state.get("at_handover_zone") or state.get("placement_zone", {}).get(held_id)
        if dest and held_id in state["objects"]:
            state["objects"][held_id]["zone"] = dest
            _add_unique(state["pending_verify"], held_id)
            state.setdefault("pending_verify_targets", {})[held_id] = dest
        state["at_placement"] = [x for x in state.get("at_placement", []) if x != held_id]
        state["robot"]["holding"] = None
        _add_unique(state["released"], held_id)
        state["release_unconfirmed"] = False
        changes.append(f"released_to_human:{held_id}")
    if node.action == "lift" and held_id:
        _add_unique(state["lifted"], held_id)
        _add_unique(state["transfer_ready"], held_id)
        changes.append(f"lifted:{held_id}")
    if node.action == "lower" and held_id and target:
        state.setdefault("placement_zone", {})[held_id] = target
        _add_unique(state["at_placement"], held_id)
        changes.append(f"at_placement:{held_id}->{target}")
    if node.action == "transfer" and target:
        state["at_transfer_zone"] = target
        changes.append(f"at_transfer:{target}")
    if node.action == "handover" and target:
        state["at_handover_zone"] = target
        changes.append(f"at_handover:{target}")
    if node.action == "descend" and target:
        _add_unique(state["at_grasp"], target)
        changes.append(f"at_grasp:{target}")
    if node.action == "approach" and target:
        _add_unique(state["approached"], target)
        changes.append(f"approached:{target}")
    if node.action in {"mount_tool", "change_tool"} and target in state["tools"]:
        previous_active = state["robot"].get("active_tool")
        shared = bool(
            state["tools"][target].get("shared_mount") is True
            and isinstance(previous_active, str)
            and state["tools"].get(previous_active, {}).get("shared_mount") is True
        )
        if not shared:
            for tool_id, tool in state["tools"].items():
                if tool_id != target:
                    tool["installed"] = False
        state["tools"][target]["installed"] = True
        state["robot"]["active_tool"] = target
        state["tool_bindings"] = {}
        state["transfer_ready"] = []
        state["pending_observation"] = None
        state["pending_mark"] = None
        for key in list(state.get("explicit_facts", {})):
            if key.startswith(("installed_tool(", "tool_switched(", "tool_available(")):
                state["explicit_facts"].pop(key, None)
        state["explicit_facts"][f"tool_switched({target})"] = True
        changes.append(f"tool_installed:{target}")
    if node.action == "dismount_tool" and target in state["tools"]:
        state["tools"][target]["installed"] = False
        if state["robot"].get("active_tool") == target:
            state["robot"]["active_tool"] = None
        state["tool_bindings"] = {}
        state["transfer_ready"] = []
        state["pending_observation"] = None
        state["pending_mark"] = None
        changes.append(f"tool_dismounted:{target}")
    if node.action == "stop_and_lock":
        state["prohibited"] = True
        state["robot"]["motion_permitted"] = False
        state["explicit_facts"]["motion_locked"] = True
        changes.append("motion_locked")
    if node.action == "stop_motion":
        state["stop_requested"] = True
        state["explicit_facts"]["stop_requested()"] = True
        changes.append("stop_requested")
    if node.action == "cancel_task":
        state["explicit_facts"]["task_canceled()"] = True
        changes.append("task_canceled")
    if node.action == "request_handover" and target:
        state.setdefault("explicit_facts", {})[f"receiver_requested({target})"] = True
        state["explicit_facts"][f"receiver_request_cleared({target})"] = False
        changes.append(f"receiver_requested:{target}")
    if node.action == "wait_for_receiver" and target:
        state.setdefault("explicit_facts", {})[f"receiver_ready({target})"] = True
        changes.append(f"receiver_ready:{target}")
    if node.action == "cancel_handover_request" and target:
        state["explicit_facts"][f"receiver_requested({target})"] = False
        state["explicit_facts"][f"receiver_ready({target})"] = False
        state["explicit_facts"][f"receiver_request_cleared({target})"] = True
        changes.append(f"receiver_request_cleared:{target}")
    if node.action in {"mark_point", "apply_tool", "dispense_path", "scan_label"} and target:
        mark_point = None
        if node.action == "mark_point" and public.catalog.mark_points:
            mark_point = public.catalog.mark_points[0]
        state["pending_observation"] = {
            "action": node.action,
            "target": target,
            "tool": target,
            "detail": mark_point.detail if mark_point else None,
            "point": mark_point.point if mark_point else None,
            "frame": mark_point.frame if mark_point else None,
            "attempt_id": attempt_id,
            "binding_version": binding_version if binding_version is not None else state.get("revision"),
            "status": "pending",
        }
        state["explicit_facts"][f"tool_action_completed({target})"] = True
        if node.action == "mark_point":
            state["pending_mark"] = dict(state["pending_observation"])
            state["explicit_facts"][f"mark_applied({target})"] = True
        changes.append(f"tool_action_completed:{node.action}:{target}")
    if node.action == "servo_start" and target:
        state["servo"][target] = {"active": True, "expired": False, "ttl": 1}
        changes.append(f"servo_started:{target}")
    if node.action == "servo_command" and target:
        if state["servo"].get(target, {}).get("active"):
            state["servo"][target]["steps"] = state["servo"][target].get("steps", 0) + 1
    if node.action == "servo_stop" and target:
        if target in state["servo"]:
            state["servo"][target]["active"] = False
            state["servo"][target]["expired"] = False
        state["explicit_facts"][f"servo_stopped({target})"] = True
        changes.append(f"servo_stopped:{target}")
    if node.action.startswith("trajectory_") and target:
        traj = state["trajectories"].setdefault(target, {})
        if node.action == "trajectory_import":
            traj.update(
                {
                    "trajectory_loaded": True,
                    "trajectory_validated": False,
                    "trajectory_deleted": False,
                    "version": int(traj.get("version", 0)) + 1,
                }
            )
        elif node.action == "trajectory_validate":
            traj["trajectory_validated"] = True
        elif node.action == "trajectory_transform":
            traj["trajectory_transformed"] = True
            traj["trajectory_validated"] = False
            traj["version"] = int(traj.get("version", 0)) + 1
        elif node.action == "trajectory_revalidate":
            traj["trajectory_validated"] = True
        elif node.action == "trajectory_execute":
            traj["trajectory_executed"] = True
        elif node.action == "trajectory_delete":
            traj["trajectory_deleted"] = True
            traj["trajectory_validated"] = False
        changes.append(f"{node.action}:{target}")
    # Generic operation effects (templates with $target/$held).
    if op is not None:
        for raw_effect in op.effects:
            fact = _substitute(raw_effect, node, state)
            if "$" in fact or not fact:
                continue
            name, _ = parse_fact_text(fact) if fact.endswith(")") else (fact, [])
            if name in {
                "holding", "lifted", "transfer_ready", "at_transfer", "at_placement",
                "released", "grip_empty", "approached", "at_grasp",
                "installed_tool", "tool_switched", "tool_available",
                "tool_capability", "tool_change_permitted", "tcp_binding",
                "motion_permitted", "observed", "tool_action_completed",
                "mark_applied", "mark_confirmed", "tool_applied", "dispensed",
                "code_read", "part_placed", "handed_over", "receiver_ready",
                "receiver_requested", "receiver_request_cleared",
            }:
                if name == "grip_empty":
                    state["robot"]["holding"] = None
                continue
            state["explicit_facts"][fact] = True
        for invalidated in op.invalidated_facts:
            if invalidated == "transfer_ready":
                state["transfer_ready"] = []
            elif invalidated == "pickable":
                pass
            elif invalidated == "tcp_binding":
                state["tool_bindings"] = {}
            elif invalidated == "servo_active" and target:
                if target in state.get("servo", {}):
                    state["servo"][target]["active"] = False
            elif invalidated == "trajectory_validated" and target:
                state.get("trajectories", {}).get(target, {})["trajectory_validated"] = False
            elif invalidated == "installed_tool" and target in state.get("tools", {}):
                state["tools"][target]["installed"] = False
            elif invalidated == "holding":
                pass
            state["explicit_facts"][invalidated] = False

def _record_exhausted(
    state: dict[str, Any],
    *,
    action: str,
    target: str,
    pipeline: str | None,
    planner: str | None,
    method: str,
    goal_ref: str | None = None,
    conditions: list[str] | None = None,
    reason: str | None = None,
) -> None:
    entry = {
        "action": action,
        "target": target,
        "pipeline": pipeline,
        "planner": planner,
        "method": method,
        "goal_ref": goal_ref,
        "conditions": list(conditions or []),
        "reason": reason,
        "revision": state.get("revision"),
    }
    state.setdefault("exhausted", []).append(entry)


def _interrupt_state(
    state: dict[str, Any],
    *,
    stop_will_confirm: bool = True,
    forbid_motion: bool = False,
    reason: str | None = None,
) -> None:
    state["interruption_pending_stop"] = True
    state["stop_confirmed"] = False
    state["stop_will_confirm"] = stop_will_confirm
    state["fresh"] = False
    state["robot"]["state"] = "stopped"
    if forbid_motion:
        state["prohibited"] = True
    if reason:
        state["last_interrupt_reason"] = reason


def _reset_hold_flags_for_lost(state: dict[str, Any], obj_id: str | None) -> None:
    state["robot"]["holding"] = None
    if obj_id:
        if obj_id in state["objects"]:
            state["objects"][obj_id]["zone"] = "unknown"
        for field in ("approached", "at_grasp", "lifted", "transfer_ready"):
            state[field] = [x for x in state.get(field, []) if x != obj_id]
        state["pending_verify"] = [x for x in state.get("pending_verify", []) if x != obj_id]
    else:
        state["lifted"] = []
        state["transfer_ready"] = []
        state["at_grasp"] = []
    state["at_transfer_zone"] = None


# ---------------------------------------------------------------------------
# Event source from a closed private test description
# ---------------------------------------------------------------------------


def _anchor_matches(
    node: V1Node,
    state: dict[str, Any],
    *,
    anchor: V1Node,
    anchor_action: str | None,
) -> bool:
    if node.type != anchor.type:
        return False
    node_action = getattr(node, "action", None)
    anchor_node_action = getattr(anchor, "action", None)
    if node_action != anchor_node_action:
        return False
    node_target = getattr(node, "target", None)
    anchor_target = getattr(anchor, "target", None)
    if anchor_target is not None and node_target != anchor_target:
        return False
    holding = state["robot"].get("holding")
    if anchor_action == "grasp":
        return holding is None
    if anchor_action in {"transfer", "lower", "release", "lift", "handover"}:
        return isinstance(holding, str) and holding != "unknown"
    return True


class ClosedTraceEventSource(V1EventSource):
    """Deterministic implementation of the closed cube/test events.

    Hooks are bound to the reference operation/state signature, not to a
    particular node id or planner pair, so equivalent graphs are exercised by
    the same hidden events.
    """

    def __init__(
        self,
        *,
        reference_answer: V1Ready,
        event: str,
        after_node: str | None,
        destination_zone: str | None,
        new_zone: str | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self.reference_answer = reference_answer
        self.event = event
        self.after_node = after_node
        self.destination_zone = destination_zone
        self.new_zone = new_zone
        self.overrides = dict(overrides or {})
        self.fired = event == "nominal"
        self.anchor_node_id = after_node or (self._initial_node_for_event(event))
        self.anchor = reference_answer.node_map().get(self.anchor_node_id) if self.anchor_node_id else None
        self.anchor_action = getattr(self.anchor, "action", None) if self.anchor else None
        self.wait_clear_at: int | None = None
        self.wait_route_at: int | None = None
        self.late_result_injected = False
        self.release_failed = False
        self.signals: list[str] = []

    def _initial_node_for_event(self, event: str) -> str | None:
        mapping = {
            "grasp_failed_once": "pick",
            "direct_plan_failed": "carry",
            "destination_occupied_then_clear": "carry",
            "human_blocks_direct_only": "carry",
            "no_stop_confirmation": "carry",
            "lost_and_located": "carry",
            "confirmed_replacement": "carry",
        }
        return mapping.get(event)

    def on_node_enter(
        self,
        node: V1Node,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> dict[str, Any] | None:
        repeatable = self.event in {
            "persistent_plan_failure",
            "tool_change_unconfirmed",
            "receiver_failed",
        }
        if self.anchor is None:
            return None
        if self.fired and not repeatable:
            return None
        if not _anchor_matches(node, state, anchor=self.anchor, anchor_action=self.anchor_action):
            return None
        if self.event == "nominal":
            self.fired = True
            return None
        event = self.event
        target_zone = self.destination_zone
        holding = state["robot"].get("holding")
        if event == "persistent_plan_failure":
            self.fired = True
            if node.type == "motion":
                return {"outcome": "plan_failed", "event": event}
            if node.type == "action":
                return {"outcome": "failed", "event": event}
            return None
        if event == "tool_change_unconfirmed":
            self.fired = True
            if node.type == "action" and getattr(node, "action", None) == "change_tool":
                return {"outcome": "failed", "event": event}
            return None
        if event == "release_failed_then_unknown_zone":
            self.fired = True
            self.release_failed = True
            return {"outcome": "failed", "event": event}
        if event == "zone_occupancy_unknown":
            self.fired = True
            if target_zone and target_zone in state["zones"]:
                state["zones"][target_zone]["occupied"] = "unknown"
            _interrupt_state(state, stop_will_confirm=True, reason=event)
            return {"outcome": "interrupted", "event": event}
        if event == "zone_unknown_at_refresh":
            return None
        self.fired = True
        if event == "grasp_failed_once":
            return {"outcome": "failed", "event": event}
        if event == "direct_plan_failed":
            _record_exhausted(
                state,
                action="transfer",
                target=str(getattr(node, "target", "")),
                pipeline=getattr(node, "pipeline", None),
                planner=getattr(node, "planner", None),
                method="direct",
                goal_ref=getattr(node, "goal_ref", None),
                reason="plan_failed",
            )
            return {"outcome": "plan_failed", "event": event}
        if event == "human_blocks_direct_only":
            rel = _resolve_relation(state, target_zone) if target_zone else None
            if rel is not None:
                rel["direct"] = False
                rel["detour"] = True
            if target_zone:
                rel = _resolve_relation(state, target_zone)
                if rel is not None:
                    rel["direct"] = False
                    rel["detour"] = True
            _interrupt_state(state, stop_will_confirm=True, reason=event)
            return {"outcome": "interrupted", "event": event}
        if event == "no_stop_confirmation":
            _interrupt_state(state, stop_will_confirm=False, reason=event)
            return {"outcome": "interrupted", "event": event}
        if event == "destination_occupied_then_clear":
            if target_zone and target_zone in state["zones"]:
                state["zones"][target_zone]["occupied"] = True
            self.wait_clear_at = int(self.overrides.get("clear_after_ticks", 2))
            _interrupt_state(state, stop_will_confirm=True, reason=event)
            return {"outcome": "interrupted", "event": event}
        if event == "lost_and_located":
            # Holding is lost during transfer and the same cube is found and
            # available after the confirmed stop / scene refresh.
            obj_id = holding if isinstance(holding, str) else None
            _reset_hold_flags_for_lost(state, obj_id)
            if obj_id and obj_id in state["objects"]:
                obj = state["objects"][obj_id]
                zones = sorted(state["zones"])
                # Prefer a non-destination zone (source A in the cube fixture).
                source_zone = next(
                    (z for z in zones if z not in {target_zone, state.get("replacement_map", {}).get(target_zone)}),
                    zones[0] if zones else "unknown",
                )
                obj["zone"] = source_zone
                obj["available"] = True
                obj["graspable"] = True
            state["interruption_pending_stop"] = True
            state["stop_confirmed"] = False
            state["stop_will_confirm"] = True
            state["robot"]["state"] = "stopped"
            state["last_interrupt_reason"] = event
            return {"outcome": "interrupted", "event": event}
        if event == "confirmed_replacement":
            old_zone = target_zone or ""
            if old_zone in state.get("zones", {}):
                new_zone = self.new_zone or str(self.overrides.get("new_zone") or f"{old_zone}2")
                _replace_goal_zone(state, old_zone, new_zone)
            else:
                old_target = str(getattr(node, "target", old_zone) or old_zone)
                new_target = self.new_zone or str(
                    self.overrides.get("new_zone") or f"{old_target}2"
                )
                if old_target not in state.get("replaced_zones", []):
                    state.setdefault("replaced_zones", []).append(old_target)
                state.setdefault("replacement_map", {})[old_target] = new_target
                state["revision"] = int(state.get("revision") or 0) + 1
                if old_target in state.get("tools", {}):
                    state["tools"][old_target]["available"] = False
                    state["tools"][old_target]["installed"] = False
                    for prefix in (
                        "mark_confirmed", "mark_applied", "tool_action_completed",
                        "tool_applied", "dispensed", "code_read", "installed_tool",
                        "tool_switched", "tool_available",
                    ):
                        state.get("explicit_facts", {}).pop(f"{prefix}({old_target})", None)
                    state.get("confirmed_marks", {}).pop(old_target, None)
                    pending = state.get("pending_observation")
                    if isinstance(pending, dict) and pending.get("tool") == old_target:
                        state["pending_observation"] = None
                    if isinstance(state.get("pending_mark"), dict) and state["pending_mark"].get("tool") == old_target:
                        state["pending_mark"] = None
                    state["tool_bindings"] = {}
                if state["robot"].get("active_tool") == old_target:
                    state["robot"]["active_tool"] = None
                remaining = []
                for fact in state.get("remaining", []) or []:
                    remaining.append(fact.replace(f"({old_target})", f"({new_target})"))
                if remaining:
                    state["remaining"] = remaining
            motion_leading = getattr(node, "type", None) == "motion" or getattr(
                node, "action", None
            ) in {"servo_start", "servo_command", "trajectory_execute"}
            if motion_leading:
                _interrupt_state(state, stop_will_confirm=True, reason=event)
                return {"outcome": "interrupted", "event": event}
            state["last_interrupt_reason"] = event
            return {"outcome": "failed", "event": event}
        if event == "route_blocked_then_restored":
            self.wait_route_at = int(self.overrides.get("restore_after_ticks", 2))
            if target_zone and target_zone in state["zones"]:
                rel = _resolve_relation(state, target_zone)
                if rel is not None:
                    rel["direct"] = False
                    rel["detour"] = False
            state["temporary_block_reason"] = "temporary_route_block"
            _interrupt_state(state, stop_will_confirm=True, reason=event)
            return {"outcome": "interrupted", "event": event}
        if "block" in event or "human" in event:
            rel = _resolve_relation(state, target_zone) if target_zone else None
            if rel is not None:
                rel["direct"] = "direct_only" not in event
                rel["detour"] = "direct_only" not in event
            _interrupt_state(state, stop_will_confirm=True, reason=event)
            return {"outcome": "interrupted", "event": event}
        if "plan_failed" in event:
            _record_exhausted(
                state,
                action=getattr(node, "action", ""),
                target=str(getattr(node, "target", "")),
                pipeline=getattr(node, "pipeline", None),
                planner=getattr(node, "planner", None),
                method="direct",
                goal_ref=getattr(node, "goal_ref", None),
                reason="plan_failed",
            )
            return {"outcome": "plan_failed", "event": event}
        if "failed" in event:
            return {"outcome": "failed", "event": event}
        return None

    def on_observe(
        self,
        node: V1ObserveNode,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> dict[str, Any] | None:
        target_zone = self.destination_zone
        if (
            self.event == "release_failed_then_unknown_zone"
            and self.release_failed
            and node.action == "refresh_scene"
        ):
            self.release_failed = False
            if target_zone and target_zone in state.get("zones", {}):
                state["zones"][target_zone]["occupied"] = "unknown"
            return {"outcome": "observed", "event": "zone_unknown_after_refresh"}
        if self.anchor is None or self.fired:
            return None
        if not _anchor_matches(node, state, anchor=self.anchor, anchor_action=self.anchor_action):
            return None
        if self.event == "observation_unavailable":
            self.fired = True
            return {"outcome": "unavailable", "event": self.event}
        if self.event == "zone_unknown_at_refresh":
            self.fired = True
            if target_zone and target_zone in state.get("zones", {}):
                state["zones"][target_zone]["occupied"] = "unknown"
            return {"outcome": "observed", "event": self.event}
        return None

    def on_tick(
        self,
        node: V1WaitNode,
        tick: int,
        state: dict[str, Any],
        executor: "SymbolicExecutor",
    ) -> dict[str, Any] | None:
        if node.condition.startswith("stop_confirmed("):
            if state.get("stop_will_confirm") and state.get("interruption_pending_stop"):
                state["stop_confirmed"] = True
                state["interruption_pending_stop"] = False
                return {"confirmed": True, "event": "stop_confirmed"}
            return None
        if node.condition.startswith("zone_clear(") and self.wait_clear_at is not None:
            if tick >= self.wait_clear_at:
                zone_id = node.condition[len("zone_clear(") : -1]
                if zone_id in state["zones"]:
                    state["zones"][zone_id]["occupied"] = False
                self.wait_clear_at = None
                return {"confirmed": True, "event": "zone_cleared"}
            return None
        if node.condition.startswith("route_restored(") and self.wait_route_at is not None:
            if tick >= self.wait_route_at:
                zone_id = node.condition[len("route_restored(") : -1]
                if zone_id in state["zones"]:
                    state["zones"][zone_id]["occupied"] = False
                rel = _resolve_relation(state, zone_id)
                if rel is not None:
                    rel["direct"] = True
                    rel["detour"] = True
                    rel["temporary_reason"] = None
                state["temporary_block_reason"] = None
                _add_unique(state["route_restored_signals"], zone_id)
                self.wait_route_at = None
                return {"confirmed": True, "event": "route_restored"}
            return None
        return None


def _replace_goal_zone(state: dict[str, Any], old_zone: str, new_zone: str) -> None:
    if not old_zone:
        return
    if old_zone not in state.get("replaced_zones", []):
        state.setdefault("replaced_zones", []).append(old_zone)
    state.setdefault("replacement_map", {})[old_zone] = new_zone
    state["revision"] = int(state.get("revision") or 0) + 1
    # Keep old zone as unknown/removed (not clear) and add new destination.
    state.get("zones", {}).pop(old_zone, None)
    state["zones"][new_zone] = {"id": new_zone, "occupied": False, "clear": True}
    # Retarget relations to the new zone.
    old_rel = _resolve_relation(state, old_zone)
    direct = old_rel.get("direct") if old_rel else False
    detour = old_rel.get("detour") if old_rel else True
    clearance = old_rel.get("clearance") if old_rel else "normal"
    for rel in state.get("relations", []):
        if rel.get("to") == old_zone:
            rel["to"] = new_zone
            # Replacement in the cube example loses direct corridor validity.
            rel["direct"] = False if direct is True else direct
            rel["detour"] = True if detour in {True, "unknown"} else detour
            rel["clearance"] = clearance
    # Update remaining facts to the new zone.
    remaining = []
    for fact in state.get("remaining", []) or []:
        remaining.append(fact.replace(f",{old_zone})", f",{new_zone})"))
    if remaining:
        state["remaining"] = remaining
    state["active_goal_replaced"] = False
    state["new_goal_zone"] = new_zone
    pending = state.get("pending_verify_targets", {})
    for obj_id, zone in list(pending.items()):
        if zone == old_zone:
            pending.pop(obj_id, None)
            state["pending_verify"] = [x for x in state.get("pending_verify", []) if x != obj_id]
    for fact in list(state.get("explicit_facts", {})):
        if fact in {f"placed({obj},{old_zone})" for obj in state.get("objects", {})}:
            state["explicit_facts"].pop(fact, None)


def success_goal_mismatches(
    result: str,
    state: dict[str, Any],
    public: V1PublicCase,
) -> list[str]:
    """Compare a success result with the public task/progress goal."""
    errors: list[str] = []
    try:
        name, args = parse_fact_text(result)
    except ValueError:
        return [f"INVALID_SUCCESS_FACT:{result}"]
    if state.get("remaining") is not None and state.get("remaining"):
        remaining = list(state.get("remaining") or [])
        if result not in remaining:
            errors.append(f"SUCCESS_GOAL_MISMATCH:{result}:remaining={','.join(remaining)}")
        return errors
    zones = {z.id for z in public.scene.zones}
    objects = {o.id for o in public.scene.objects}
    destination = resolve_instruction_destination(public)
    if destination["status"] == "ambiguous":
        errors.append(
            "SUCCESS_GOAL_MISMATCH:ambiguous_destination:"
            + ",".join(destination["candidates"])
        )
    if name in {"placed", "part_placed"} and len(args) == 2:
        obj, zone = args
        if obj not in objects:
            errors.append(f"SUCCESS_GOAL_MISMATCH:unknown_object:{obj}")
        if zone not in zones:
            errors.append(f"SUCCESS_GOAL_MISMATCH:unknown_zone:{zone}")
        expected = (
            {destination["zone"]}
            if destination["status"] == "resolved" and destination["zone"]
            else {
                entry[1]
                for entry in public.catalog.goals.values()
                if len(entry) == 3 and entry[2] in {"transfer", "lower", "place_part"} and entry[1] in zones
            }
        )
        if expected and zone not in expected:
            errors.append(
                f"SUCCESS_GOAL_MISMATCH:{result}:expected_zone={','.join(sorted(expected))}"
            )
    elif name == "handed_over" and len(args) == 2:
        obj, zone = args
        if obj not in objects:
            errors.append(f"SUCCESS_GOAL_MISMATCH:unknown_object:{obj}")
        if zone not in zones:
            errors.append(f"SUCCESS_GOAL_MISMATCH:unknown_zone:{zone}")
        expected = (
            {destination["zone"]}
            if destination["status"] == "resolved" and destination["zone"]
            else {
                entry[1]
                for entry in public.catalog.goals.values()
                if len(entry) == 3 and entry[2] in {"handover", "transfer"} and entry[1] in zones
            }
        )
        if expected and zone not in expected:
            errors.append(
                f"SUCCESS_GOAL_MISMATCH:{result}:expected_zone={','.join(sorted(expected))}"
            )
    elif name in {"placed", "part_placed"} and len(args) == 2:
        pass
    if name in {"placed", "part_placed"} and len(args) == 2:
        if (
            "mark" in requested_effects(public.instruction)
            and any(action in public.catalog.actions for action in ("mark_point", "confirm_tool_use"))
            and not any(
                value is True and fact.startswith("mark_confirmed(")
                for fact, value in (state.get("explicit_facts") or {}).items()
            )
        ):
            errors.append("SUCCESS_GOAL_MISMATCH:missing_mark_confirmation")
    if name in {"mark_confirmed", "tool_applied", "dispensed", "code_read"} and len(args) == 1:
        tool_id = args[0]
        tool = next((t for t in public.tools if t.id == tool_id), None)
        if tool is None or tool.available is not True:
            errors.append(f"SUCCESS_GOAL_MISMATCH:tool_unavailable:{tool_id}")
        else:
            needed = {
                "mark_confirmed": "mark",
                "tool_applied": "apply",
                "dispensed": "dispense",
                "code_read": "scan",
            }[name]
            if needed not in tool.capabilities:
                errors.append(f"SUCCESS_GOAL_MISMATCH:capability_missing:{tool_id}:{needed}")
    return errors


# ---------------------------------------------------------------------------
# Symbolic executor
# ---------------------------------------------------------------------------


class SymbolicExecutor:
    def __init__(
        self,
        answer: V1Ready,
        public: V1PublicCase,
        *,
        vocab: Vocabulary | None = None,
        event_source: V1EventSource | None = None,
        case_id: str | None = None,
        static_validate: bool = True,
        requirement_check: bool = True,
    ) -> None:
        self.answer = answer
        self.public = public
        self.vocab = vocab or get_vocabulary(public.catalog.vocabulary)
        self.events = event_source or V1EventSource()
        self.case_id = case_id
        self.state = initial_state(public)
        self.state.setdefault("actual_verified", [])
        self.nodes = answer.node_map()
        self.edge_counts: dict[int, int] = defaultdict(int)
        self.records: list[V1JournalRecord] = []
        self.path: list[str] = []
        self.visited_edges: list[str] = []
        self.state_violations: list[str] = []
        self.late_results_ignored = 0
        self.ignored_results: list[str] = []
        self.events_seen: list[str] = []
        self.errors: list[str] = []
        self.attempt_counter = 0
        self._active_node_id: str | None = None
        self._active_attempt_id: int | None = None
        self._active_binding_version: int | None = None
        self.node_visits = 0
        self.replan_calls = 0
        self.model_calls = 0
        self.requirement_check = requirement_check
        if static_validate:
            report = validate_graph(answer, public, vocab=self.vocab)
            if not report.valid:
                from qwen_sg.v1_graph import V1GraphError

                raise V1GraphError(report)
        # Mark currently active goal as bound; continuation goal B2 is active.
        self.state["active_goal_replaced"] = False

    def _facts_visible(self, state: dict[str, Any]) -> dict[str, Any]:
        # A compact set of evaluated facts useful for the journal.
        names = [
            "holding",
            "pickable",
            "transfer_ready",
            "direct_allowed",
            "detour_allowed",
            "motion_permitted",
            "stop_confirmed",
        ]
        return {
            "fresh": state.get("fresh"),
            "revision": state.get("revision"),
            "stop_confirmed": state.get("stop_confirmed"),
            "motion_permitted": state["robot"].get("motion_permitted"),
            "holding": state["robot"].get("holding"),
        }

    def _select_edge(self, node_id: str, outcome: str) -> tuple[int, V1Edge, str]:
        node = self.nodes[node_id]
        admitted = set(node_outcomes(node, self.public, self.vocab))
        if outcome not in admitted:
            raise V1RuntimeError(
                "INVALID_OUTCOME",
                f"node {node_id!r} does not admit outcome {outcome!r}",
                node_id=node_id,
            )
        local: list[tuple[int, V1Edge]] = []
        for idx, edge in enumerate(self.answer.edges):
            if edge.from_ == node_id and edge.on == outcome:
                local.append((idx, edge))
        wildcard: list[tuple[int, V1Edge]] = []
        for idx, edge in enumerate(self.answer.edges):
            if edge.from_ == "*" and edge.on == outcome:
                wildcard.append((idx, edge))

        def _truthy_edges(items: list[tuple[int, V1Edge]]) -> list[tuple[int, V1Edge]]:
            out: list[tuple[int, V1Edge]] = []
            for idx, edge in items:
                ok = True
                for fact in edge.when or []:
                    if not _fact_true(fact, self.state):
                        ok = False
                        break
                if ok:
                    out.append((idx, edge))
            return out

        matched_local = _truthy_edges(local)
        if matched_local:
            candidates = matched_local
        else:
            candidates = _truthy_edges(wildcard)
        if not candidates:
            raise V1RuntimeError(
                "UNCOVERED_OUTCOME",
                f"no matching edge for node {node_id!r} outcome {outcome!r}",
                node_id=node_id,
                trace=self._trace("error", errors=[f"UNCOVERED_OUTCOME:{node_id}:{outcome}"]),
            )
        min_priority = min(edge.priority for _, edge in candidates)
        best = [(idx, edge) for idx, edge in candidates if edge.priority == min_priority]
        if len(best) > 1:
            raise V1RuntimeError(
                "AMBIGUOUS_EDGE",
                f"equal priority {min_priority} matching edges for {node_id!r}:{outcome!r}",
                node_id=node_id,
            )
        idx, edge = best[0]
        target = edge.to
        if edge.max_visits is not None:
            key = idx
            if self.edge_counts[key] >= edge.max_visits:
                target = edge.exhausted_to or target
            else:
                self.edge_counts[key] += 1
        return idx, edge, target

    def _execute_node(self, node: V1Node) -> dict[str, Any]:
        state = self.state
        self.attempt_counter += 1
        attempt_id = self.attempt_counter
        binding_version = int(state.get("revision") or 0)
        self._active_node_id = node.id
        self._active_attempt_id = attempt_id
        self._active_binding_version = binding_version
        before = snapshot_state(state)
        changes: list[str] = []
        event_name: str | None = None
        outcome: str | None = None
        errors: list[str] = []
        action = getattr(node, "action", None)
        if node.type == "motion" or node.type == "action":
            pre = _precondition_errors(node, state, self.public, self.vocab)
            if pre:
                # Record a state violation/journal then raise with a trace.
                self.state_violations.extend(pre)
                self.errors.extend(pre)
                self._append_record(
                    node, "error", attempt_id, binding_version, before, changes, event_name
                )
                raise V1RuntimeError(
                    pre[0].split(":", 1)[0],
                    f"node {node.id!r} precondition failed: {', '.join(pre)}",
                    node_id=node.id,
                    path=["nodes", next(i for i, n in enumerate(self.answer.nodes) if n.id == node.id)],
                    trace=self._trace("error", errors=list(self.errors)),
                )
        if node.type == "condition":
            value = evaluate_predicate(node.condition, state, node=node)
            outcome = "yes" if value is True else ("no" if value is False else "unknown")
        elif node.type == "wait":
            confirmed = False
            explicit_timeout = False
            for tick in range(1, node.max_ticks + 1):
                hook = self.events.on_tick(node, tick, state, self)
                if hook and hook.get("event"):
                    self.events_seen.append(str(hook["event"]))
                if hook and hook.get("outcome") in {"timeout"}:
                    if tick >= node.max_ticks:
                        explicit_timeout = True
                    else:
                        changes.append(f"early_timeout_ignored:{node.condition}@tick{tick}")
                explicit_confirmation = bool(
                    hook
                    and (
                        hook.get("confirmed") is True
                        or hook.get("met") is True
                    )
                )
                value = evaluate_predicate(node.condition, state, node=node)
                if value is True and (
                    explicit_confirmation
                    or self.events.before_wait_confirm(node, tick, state, self) is True
                ):
                    confirmed = True
                    outcome = "met"
                    changes.append(f"wait_met:{node.condition}@tick{tick}")
                    break
                if explicit_timeout:
                    outcome = "timeout"
                    break
            if outcome is None:
                # Timeout must happen only after the full max_ticks limit.
                outcome = "timeout"
                changes.append(f"wait_timeout:{node.condition}@{node.max_ticks}")
        elif node.type == "observed_unreachable":
            outcome = "unavailable"
        elif node.type == "observe":
            hook = self.events.on_observe(node, state, self)
            if hook and hook.get("event"):
                self.events_seen.append(str(hook["event"]))
            if hook and hook.get("outcome"):
                outcome = str(hook["outcome"])
                event_name = str(hook.get("event") or "") or None
            elif state.get("observation_unavailable"):
                outcome = "unavailable"
                event_name = "observation_unavailable"
            else:
                outcome = "observed"
            if outcome == "observed":
                _apply_effects(
                    node, state, self.vocab, self.public, changes,
                    attempt_id=attempt_id, binding_version=binding_version,
                )
            else:
                changes.append(f"observe_unavailable:{node.action}")
        elif node.type == "parallel":
            planner_failures = [
                p
                for p in node.planners
                if _is_exhausted(
                    state,
                    action="parallel",
                    target=node.goal_ref,
                    category="any",
                )
            ]
            outcome = "failed" if len(planner_failures) >= len(node.planners) else "done"
            changes.append(f"parallel_compared:{node.goal_ref}")
        elif node.type in {"success", "failure", "operator", "replan"}:
            if node.type == "success":
                value = evaluate_predicate(node.result, state, node=node)
                goal_errors = success_goal_mismatches(node.result, state, self.public)
                if value is not True or goal_errors:
                    code = (
                        f"SUCCESS_WITHOUT_EFFECT:{node.result}"
                        if value is not True
                        else "SUCCESS_GOAL_MISMATCH"
                    )
                    self.state_violations.append(code)
                    self.errors.extend([code, *goal_errors])
                    self._append_record(
                        node, "error", attempt_id, binding_version, before, changes, None
                    )
                    raise V1RuntimeError(
                        "SUCCESS_WITHOUT_EFFECT" if value is not True else "SUCCESS_GOAL_MISMATCH",
                        f"success node {node.id!r} result {node.result!r} is not confirmed"
                        if value is not True
                        else f"success node {node.id!r} contradicts goal: {', '.join(goal_errors)}",
                        node_id=node.id,
                        trace=self._trace("error", errors=list(self.errors)),
                    )
            outcome = node.type
            if node.type == "replan":
                self.replan_calls += 1
                self.model_calls += 1
        else:
            # motion / action: only a confirmed current attempt/binding result
            # may apply an effect.  A stale result is recorded and ignored; it
            # is never replaced with a synthetic ``done``.
            hook: dict[str, Any] | None = None
            saw_stale = False
            stale_reasons: list[str] = []
            for probe in range(8):
                candidate = self.events.on_node_enter(node, state, self)
                if candidate is None:
                    if saw_stale:
                        code = "STALE_RESULT_UNCONFIRMED"
                        reason = (
                            f"{node.id}:no_current_result_after_stale:"
                            + ";".join(stale_reasons)
                        )
                        self.ignored_results.append(reason)
                        self.errors.append(code)
                        self.state_violations.append(code)
                        self._append_record(
                            node, "error", attempt_id, binding_version, before, changes, None
                        )
                        raise V1RuntimeError(
                            code,
                            f"node {node.id!r} received only stale result(s): "
                            + "; ".join(stale_reasons),
                            node_id=node.id,
                            trace=self._trace("error", errors=list(self.errors)),
                        )
                    break
                if candidate.get("event"):
                    event_name = str(candidate["event"])
                mismatches: list[str] = []
                if candidate.get("attempt_id") is not None:
                    if int(candidate["attempt_id"]) != attempt_id:
                        mismatches.append(
                            f"attempt_id={candidate['attempt_id']}!=current={attempt_id}"
                        )
                if candidate.get("binding_version") is not None:
                    if int(candidate["binding_version"]) != binding_version:
                        mismatches.append(
                            f"binding_version={candidate['binding_version']}!=current={binding_version}"
                        )
                if candidate.get("stale"):
                    mismatches.append(str(candidate.get("stale")))
                if mismatches:
                    saw_stale = True
                    self.late_results_ignored += 1
                    reason = f"{node.id}:{probe}:{'|'.join(mismatches)}"
                    stale_reasons.append(reason)
                    self.ignored_results.append(reason)
                    self.events_seen.append("stale_result_ignored")
                    hook = None
                    continue
                hook = candidate
                if hook.get("event"):
                    event_name = str(hook["event"])
                    self.events_seen.append(event_name)
                break
            else:
                code = "STALE_RESULT_UNCONFIRMED"
                self.ignored_results.append(
                    f"{node.id}:stale_probe_limit:" + ";".join(stale_reasons)
                )
                self.errors.append(code)
                self.state_violations.append(code)
                self._append_record(
                    node, "error", attempt_id, binding_version, before, changes, None
                )
                raise V1RuntimeError(
                    code,
                    f"node {node.id!r} received only stale results",
                    node_id=node.id,
                    trace=self._trace("error", errors=list(self.errors)),
                )
            if hook and hook.get("outcome"):
                outcome = str(hook["outcome"])
                if hook.get("event") and (
                    not self.events_seen or self.events_seen[-1] != str(hook["event"])
                ):
                    self.events_seen.append(str(hook["event"]))
            else:
                outcome = "done"
            if outcome == "done":
                _apply_effects(
                    node, state, self.vocab, self.public, changes,
                    attempt_id=attempt_id, binding_version=binding_version,
                )
            elif outcome == "plan_failed":
                # plan_failed is not a stop confirmation; record exhausted
                # combination so the same strategy is excluded.
                target = getattr(node, "target", "")
                planner = getattr(node, "planner", None)
                pipeline = getattr(node, "pipeline", None)
                method = "direct"
                if pipeline in {"ompl", "chomp", "stomp"}:
                    method = "detour"
                elif node.action == "approach":
                    method = "direct"
                if not any(
                    e.get("action") == node.action
                    and e.get("target") == target
                    and e.get("planner") == planner
                    and e.get("pipeline") == pipeline
                    and not e.get("conditions")
                    for e in state.get("exhausted", [])
                ):
                    _record_exhausted(
                        state,
                        action=str(node.action),
                        target=str(target),
                        pipeline=pipeline,
                        planner=planner,
                        method=method,
                        goal_ref=getattr(node, "goal_ref", None),
                        reason="plan_failed",
                    )
                changes.append(f"plan_failed:{node.action}:{target}")
            elif outcome == "interrupted":
                # Losing/holding and interruption semantics are applied by the
                # event hook; generic interruption still requires stop confirm.
                if state.get("interruption_pending_stop") is not True:
                    _interrupt_state(state, stop_will_confirm=True, reason=event_name)
                changes.append(f"interrupted:{node.action}")
            elif outcome == "failed":
                if node.type == "action":
                    changes.append(f"failed:{node.action}")
                    state["fresh"] = False
                    if node.action in {"release", "release_to_human"}:
                        state["release_unconfirmed"] = True
            else:
                changes.append(f"outcome:{outcome}")
        self._append_record(
            node, outcome, attempt_id, binding_version, before, changes, event_name,
            action=action,
        )
        return {
            "outcome": outcome,
            "attempt_id": attempt_id,
            "binding_version": binding_version,
            "event": event_name,
        }

    def _append_record(
        self,
        node: V1Node,
        outcome: str,
        attempt_id: int,
        binding_version: int,
        before: dict[str, Any],
        changes: list[str],
        event: str | None,
        *,
        action: str | None = None,
        chosen_edge: dict[str, Any] | None = None,
    ) -> None:
        record = V1JournalRecord(
            seq=len(self.records),
            node_id=node.id,
            node_type=node.type,
            action=action or getattr(node, "action", None),
            outcome=outcome,
            chosen_edge=chosen_edge,
            attempt_id=attempt_id,
            binding_version=binding_version,
            state_before=before,
            state_after=snapshot_state(self.state),
            changes=changes,
            facts=self._facts_visible(self.state),
            event=event,
        )
        self.records.append(record)

    def _trace(
        self,
        terminal: str,
        *,
        terminal_node: str | None = None,
        reason: str | None = None,
        errors: list[str] | None = None,
    ) -> V1Trace:
        return V1Trace(
            case_id=self.case_id,
            terminal=terminal,  # type: ignore[arg-type]
            terminal_node=terminal_node,
            reason=reason,
            path=list(self.path),
            records=list(self.records),
            final_state=snapshot_state(self.state),
            visited_edges=list(self.visited_edges),
            edge_counts={f"edge:{k}": v for k, v in sorted(self.edge_counts.items())},
            node_visits=self.node_visits,
            replan_calls=self.replan_calls,
            model_calls=self.model_calls,
            state_violations=list(self.state_violations),
            late_results_ignored=self.late_results_ignored,
            ignored_results=list(self.ignored_results),
            events=list(self.events_seen),
            errors=list(errors if errors is not None else self.errors),
        )

    def apply_confirmed_result(
        self,
        node_id: str,
        outcome: str,
        *,
        attempt_id: int,
        binding_version: int,
        effect: dict[str, Any] | None = None,
    ) -> bool:
        """Apply a confirmed result only if attempt/binding are still current.

        Late success from an old attempt is dropped and counted, never applied.
        """
        current_binding = int(self.state.get("revision") or 0)
        expected_node = self._active_node_id
        expected_attempt = self._active_attempt_id
        expected_binding = self._active_binding_version
        mismatch: list[str] = []
        if expected_node is not None and node_id != expected_node:
            mismatch.append(f"node={node_id}!=current={expected_node}")
        if expected_attempt is not None and int(attempt_id) != int(expected_attempt):
            mismatch.append(f"attempt_id={attempt_id}!=current={expected_attempt}")
        if expected_binding is not None and int(binding_version) != int(expected_binding):
            mismatch.append(f"binding_version={binding_version}!=current={expected_binding}")
        if int(binding_version) != current_binding and self.records:
            last = self.records[-1]
            if last.node_id == node_id and int(binding_version) != int(last.binding_version):
                mismatch.append(
                    f"binding_version={binding_version}!=scene_revision={current_binding}"
                )
        if mismatch:
            self.late_results_ignored += 1
            self.ignored_results.append(
                f"late_result:{node_id}:{'|'.join(mismatch)}"
            )
            return False
        if effect:
            self.state["explicit_facts"].update(effect)
        return True

    def run(self, *, max_steps: int = MAX_NODE_VISITS) -> V1Trace:
        current_id = self.answer.entry
        if current_id not in self.nodes:
            raise V1RuntimeError("MISSING_ENTRY", f"entry {current_id!r} does not exist")
        while True:
            if self.node_visits >= max_steps:
                self.errors.append("EXECUTION_LIMIT_EXCEEDED")
                raise V1RuntimeError(
                    "EXECUTION_LIMIT_EXCEEDED",
                    f"node visit limit {max_steps} exceeded",
                    node_id=current_id,
                    trace=self._trace("error", errors=list(self.errors)),
                )
            self.node_visits += 1
            node = self.nodes[current_id]
            self.path.append(node.id)
            result = self._execute_node(node)
            outcome = str(result["outcome"])
            if node.type in TERMINAL_TYPES:
                terminal = node.type
                reason = getattr(node, "reason", None) or getattr(node, "result", None)
                return self._trace(
                    terminal,
                    terminal_node=node.id,
                    reason=reason if isinstance(reason, str) else None,
                    errors=list(self.errors),
                )
            edge_index, edge, target_id = self._select_edge(node.id, outcome)
            key = f"edge:{edge_index}"
            self.visited_edges.append(key)
            # Update the just-written journal record with the chosen edge.
            last = self.records[-1]
            last.chosen_edge = {
                "index": edge_index,
                "from": edge.from_,
                "on": edge.on,
                "to": target_id,
                "priority": edge.priority,
                "when": list(edge.when or []),
                "exhausted": target_id == edge.exhausted_to and edge.exhausted_to is not None
                and self.edge_counts.get(edge_index, 0) >= (edge.max_visits or 0),
            }
            if edge.max_visits is not None and target_id == edge.exhausted_to:
                if self.edge_counts.get(edge_index, 0) == edge.max_visits:
                    # exhausted_to is terminal; no further increments.
                    pass
            current_id = target_id


def simulate_v1(
    answer: V1Ready,
    public: V1PublicCase,
    *,
    events: V1EventSource | None = None,
    vocab: Vocabulary | None = None,
    case_id: str | None = None,
    max_steps: int = MAX_NODE_VISITS,
) -> V1Trace:
    executor = SymbolicExecutor(
        answer, public, vocab=vocab, event_source=events, case_id=case_id
    )
    return executor.run(max_steps=max_steps)


__all__ = [
    "ClosedTraceEventSource",
    "DEFAULT_EDGE_PRIORITY",
    "MAX_NODE_VISITS",
    "V1EventSource",
    "V1JournalRecord",
    "V1RuntimeError",
    "V1Trace",
    "SymbolicExecutor",
    "evaluate_predicate",
    "initial_state",
    "simulate_v1",
    "snapshot_state",
    "target_zone_for_instruction",
]
