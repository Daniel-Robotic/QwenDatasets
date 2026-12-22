"""Branch-level symbolic assurance for v1 graphs.

The acceptance layer runs the nominal trace and every applicable failure
branch independently of node names, checks that each event actually fired and
that the final state satisfies the public task/progress (not merely the
success node's claimed result).  Missing required branches are reported as
untested rather than silently skipped; proven-inapplicable branches are
reported separately.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import Field

from qwen_sg.llm.base import canonical_json
from qwen_sg.models import StrictModel
from qwen_sg.v1_destination import resolve_instruction_destination, target_zone_for_instruction
from qwen_sg.v1_models import V1PublicCase, V1Ready
from qwen_sg.v1_task_semantics import requested_effects
from qwen_sg.v1_runtime import (
    ClosedTraceEventSource,
    V1RuntimeError,
    V1Trace,
    parse_fact_text,
    success_goal_mismatches,
)
from qwen_sg.v1_runtime import SymbolicExecutor
from qwen_sg.v1_traces import make_event_source

ASSURANCE_VERSION = "v1-assurance-4"

OPEN_SIMULATION_EVENTS: tuple[str, ...] = (
    "open_nominal",
    "open_grasp_loss",
    "open_zone_occupied",
    "open_route_blocked",
    "open_tool_install_unconfirmed",
    "open_receiver_failed",
    "open_tool_change_unconfirmed",
    "open_persistent_plan_failure",
    "open_confirmed_goal_change",
)
OPEN_SIMULATION_EVENT_SET = frozenset(OPEN_SIMULATION_EVENTS)
_OPEN_KIND_LABELS = {
    "open_nominal": "штатная трасса",
    "open_grasp_loss": "потеря захвата",
    "open_zone_occupied": "занятость целевой зоны",
    "open_route_blocked": "блокировка маршрута",
    "open_tool_install_unconfirmed": "неподтверждённая установка инструмента",
    "open_receiver_failed": "отказ получателя",
    "open_tool_change_unconfirmed": "неподтверждённая ручная смена инструмента",
    "open_persistent_plan_failure": "устойчивый отказ планирования или действия",
    "open_confirmed_goal_change": "подтверждённое изменение цели",
}


class V1OpenEvent(StrictModel):
    """Public-only fail condition derived from public facts and rules."""

    id: str
    event: str
    kind: str
    moment: str
    anchor_action: str | None = None
    anchor_target: str | None = None
    target_zone: str | None = None
    object_id: str | None = None
    internal_event: str | None = None
    overrides: dict[str, Any] = Field(default_factory=dict)
    applicable: bool = True
    reason: str | None = None
    outcome_policy: str = "goal_required"
PUBLIC_DIAGNOSTIC_KEYS = frozenset({"code", "path", "message"})
_FORBIDDEN_PUBLIC_MARKERS = (
    "closed_events",
    "hidden_checks",
    "expected_terminal",
    "expected_reason",
    "expected_question",
    "reference_answer",
    "group_id",
    "episode_id",
)

_COLORS = {
    "красн": "red", "red": "red",
    "син": "blue", "blue": "blue",
    "зелен": "green", "зелён": "green", "green": "green",
    "желт": "yellow", "жёлт": "yellow", "yellow": "yellow",
    "бел": "white", "white": "white",
    "черн": "black", "чёрн": "black", "black": "black",
    "оранж": "orange", "orange": "orange",
    "фиолет": "purple", "purple": "purple",
    "коричн": "brown", "brown": "brown",
    "сер": "gray", "grey": "gray", "gray": "gray",
    "голуб": "cyan", "cyan": "cyan",
    "розов": "pink", "pink": "pink",
}
_TYPE_WORDS = {
    "cube": ("кубик", "cube"),
    "part": ("деталь", "part"),
    "bracket": ("кронштейн", "bracket"),
    "plate": ("пластину", "plate"),
}


class V1BranchCheck(StrictModel):
    event: str
    event_id: str | None = None
    applicable: bool = True
    status: str = "untested"  # tested | untested | inapplicable
    passed: bool = False
    fired: bool = False
    expected_terminal: str | None = None
    actual_terminal: str | None = None
    selected_edges: list[dict[str, Any]] = Field(default_factory=list)
    divergence: str | None = None
    reason: str | None = None
    state_violations: list[str] = Field(default_factory=list)


def _norm(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _candidate_object(public: V1PublicCase) -> str | None:
    objects = [
        obj
        for obj in public.scene.objects
        if obj.type not in {"human", "servo_profile", "trajectory", "zone", "task"}
    ]
    if not objects:
        return None
    low = _norm(public.instruction)
    color = next((value for token, value in _COLORS.items() if token in low), None)
    matched = objects
    if color:
        color_matches = [
            obj for obj in objects
            if _COLORS.get(_norm(obj.color or ""), _norm(obj.color or "")) == color
        ]
        if color_matches:
            matched = color_matches
    for obj_type, words in _TYPE_WORDS.items():
        if any(word in low for word in words):
            type_matches = [obj for obj in matched if obj.type == obj_type]
            if type_matches:
                matched = type_matches
            break
    return matched[0].id if matched else None


def _instruction_zone(public: V1PublicCase) -> str | None:
    return resolve_instruction_destination(public)["zone"]


def expected_goal_facts(public: V1PublicCase) -> list[str]:
    """Derive the public task goal independently of the author graph."""
    if public.progress is not None and public.progress.remaining:
        return list(public.progress.remaining)
    actions = set(public.catalog.actions)
    effects = set(requested_effects(public.instruction))
    facts: list[str] = []
    obj = _candidate_object(public)
    zone = _instruction_zone(public)
    mark_required = (
        "mark" in effects
        and ("mark_point" in actions or "confirm_tool_use" in actions)
    )
    if mark_required:
        tool = next(
            (
                item.id for item in public.tools
                if item.available is True and "mark" in item.capabilities
            ),
            None,
        )
        if tool:
            facts.append(f"mark_confirmed({tool})")
    if "handover" in effects and obj and zone:
        facts.append(f"handed_over({obj},{zone})")
    elif "transfer" in effects:
        if any(action in actions for action in ("transfer", "lower", "release", "place_part")):
            if obj and zone:
                facts.append(f"placed({obj},{zone})")
    if not facts:
        if any(action.startswith("servo_") for action in actions):
            target = next(
                (o.id for o in public.scene.objects if o.type == "servo_profile"),
                None,
            )
            if target:
                facts.append(
                    f"servo_stopped({target})" if "servo_stop" in actions else "observed()"
                )
        elif any(action.startswith("trajectory_") for action in actions):
            target = next(
                (o.id for o in public.scene.objects if o.type == "trajectory"),
                None,
            )
            if target:
                facts.append(
                    f"trajectory_executed({target})"
                    if "trajectory_execute" in actions else "observed()"
                )
        elif "stop_and_lock" in actions:
            facts.extend(["task_canceled()", "stop_requested()", "motion_locked()"])
        elif "stop_motion" in actions:
            facts.extend(["task_canceled()", "stop_requested()"])
        elif "cancel_task" in actions:
            facts.append("task_canceled()")
        elif "parallel" in actions or "observed" in public.catalog.vocabulary:
            facts.append("observed()")
    return facts


def _fact_satisfied(
    fact: str,
    final_state: dict[str, Any],
    public: V1PublicCase | None = None,
) -> bool:
    try:
        name, args = parse_fact_text(fact)
    except ValueError:
        return False
    robot = final_state.get("robot") or {}
    objects = final_state.get("objects") or {}
    zones = final_state.get("zones") or {}
    holding = robot.get("holding")
    explicit = final_state.get("explicit_facts") or {}
    pending = final_state.get("pending_verify") or []
    fresh = final_state.get("fresh") is True
    if name in {"placed", "part_placed"} and len(args) == 2:
        obj_id, zone_id = args
        obj = objects.get(obj_id) or {}
        zone = zones.get(zone_id)
        from qwen_sg.v1_placement import target_zone_accepts_placed_object

        return bool(
            fresh
            and holding is None
            and obj_id not in pending
            and obj.get("zone") == zone_id
            and target_zone_accepts_placed_object(
                zone_id, zone, obj_id, objects
            )
        )
    if name == "handed_over" and len(args) == 2:
        obj_id, zone_id = args
        obj = objects.get(obj_id) or {}
        return bool(
            explicit.get(fact) is True
            and fresh
            and holding is None
            and obj_id not in pending
            and obj.get("zone") == zone_id
        )
    if name in {"mark_confirmed", "tool_applied", "dispensed", "code_read"} and len(args) == 1:
        tool_id = args[0]
        if explicit.get(fact) is not True:
            return False
        if name == "mark_confirmed" and public is not None and public.catalog.mark_points:
            point = public.catalog.mark_points[0] if len(public.catalog.mark_points) == 1 else None
            if point is not None:
                mark = (final_state.get("confirmed_marks") or {}).get(tool_id) or {}
                if (
                    mark.get("detail") != point.detail
                    or mark.get("point") != point.point
                    or mark.get("frame") != point.frame
                ):
                    return False
        return True
    if name == "holding" and len(args) == 1:
        return holding == args[0]
    if name == "transfer_ready" and len(args) == 1:
        return holding == args[0] and args[0] in (final_state.get("transfer_ready") or [])
    if name == "motion_locked":
        return bool(explicit.get("motion_locked") or explicit.get("motion_locked()"))
    if name == "stop_requested":
        return bool(explicit.get("stop_requested") or explicit.get("stop_requested()"))
    if name == "task_canceled":
        return bool(explicit.get("task_canceled") or explicit.get("task_canceled()"))
    if name == "servo_stopped" and len(args) == 1:
        return explicit.get(fact) is True
    if name == "trajectory_executed" and len(args) == 1:
        traj = (final_state.get("trajectories") or {}).get(args[0]) or {}
        return traj.get("trajectory_executed") is True
    if name == "observed":
        return bool(explicit.get("observed") or explicit.get("observed_scene"))
    return explicit.get(fact) is True


def final_goal_errors(
    public: V1PublicCase,
    final_state: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if public.progress is None or not public.progress.remaining:
        destination = resolve_instruction_destination(public)
        effects = set(requested_effects(public.instruction))
        if (
            destination["status"] == "ambiguous"
            and _candidate_object(public)
            and bool(effects & {"handover", "transfer"})
        ):
            errors.append(
                "ambiguous_goal_target:"
                + ",".join(destination["candidates"])
            )
    for fact in expected_goal_facts(public):
        if not _fact_satisfied(fact, final_state, public):
            errors.append(f"final_goal_not_satisfied:{fact}")
    if public.progress is not None:
        for fact in public.progress.completed:
            try:
                name, _ = parse_fact_text(fact)
            except ValueError:
                continue
            if name in {
                "mark_confirmed", "tool_applied", "dispensed", "code_read",
                "part_placed", "handed_over",
            } and not _fact_satisfied(fact, final_state, public):
                errors.append(f"saved_effect_not_preserved:{fact}")
    return errors


KNOWN_BRANCH_EVENTS: tuple[str, ...] = (
    "nominal",
    "human_blocks_direct_only",
    "no_stop_confirmation",
    "destination_occupied_then_clear",
    "route_blocked_then_restored",
    "zone_occupancy_unknown",
    "persistent_plan_failure",
    "direct_plan_failed",
    "grasp_failed_once",
    "lost_and_located",
    "release_failed_then_unknown_zone",
    "observation_unavailable",
    "tool_change_unconfirmed",
    "receiver_failed",
    "confirmed_replacement",
)


def _goal_already_satisfied(public: V1PublicCase) -> bool:
    if public.mode != "initial" or public.progress is not None:
        return False
    facts = expected_goal_facts(public)
    if not facts:
        return False
    from qwen_sg.v1_runtime import initial_state

    state = initial_state(public)
    if state.get("revision") != public.scene.revision:
        return False
    return all(_fact_satisfied(fact, state, public) for fact in facts)


def _has_confirmed_holding(public: V1PublicCase) -> bool:
    if public.robot.holding not in (None, "unknown"):
        return True
    return bool(
        public.progress is not None
        and public.progress.holding not in (None, "unknown")
    )


def branch_applicability(scenario: Any) -> dict[str, dict[str, Any]]:
    """Every known failure branch with applicability and an explicit reason.

    The result always covers all ``KNOWN_BRANCH_EVENTS`` so neither initial
    graphs nor excluded continuation branches can silently disappear from
    acceptance or from the report.
    """
    public = scenario.public
    family = scenario.family
    mode = public.mode
    catalog = public.catalog
    actions = set(catalog.actions)
    has_motion_transfer = "transfer" in actions
    has_observe = bool(
        actions
        & {
            "verify", "refresh_scene", "confirm_tool_use", "confirm_handover",
            "confirm_placement",
        }
    )
    has_release = "release" in actions or "release_to_human" in actions
    has_mark = "mark_point" in actions
    has_grasp = "grasp" in actions
    has_tool_change = bool(actions & {"change_tool", "mount_tool"})
    holding = _has_confirmed_holding(public)
    goal_already = _goal_already_satisfied(public)
    is_handover = family == "handover"
    is_tool = family == "tool_use"
    remaining_replans = (
        public.progress.remaining_replans if public.progress is not None else None
    )
    out: dict[str, dict[str, Any]] = {}

    def put(name: str, applicable: bool, reason: str | None) -> None:
        out[name] = {"applicable": bool(applicable), "reason": None if applicable else reason}

    put("nominal", True, None)

    if goal_already:
        for name in (
            "human_blocks_direct_only", "no_stop_confirmation",
            "destination_occupied_then_clear", "route_blocked_then_restored",
            "zone_occupancy_unknown", "persistent_plan_failure",
            "direct_plan_failed", "grasp_failed_once", "lost_and_located",
            "release_failed_then_unknown_zone", "observation_unavailable",
            "tool_change_unconfirmed", "receiver_failed", "confirmed_replacement",
        ):
            put(name, False, "goal_already_satisfied_no_action_required")
        return out

    motion_events = (
        "human_blocks_direct_only",
        "no_stop_confirmation",
        "destination_occupied_then_clear",
        "route_blocked_then_restored",
        "zone_occupancy_unknown",
        "direct_plan_failed",
    )
    for name in motion_events:
        put(
            name,
            has_motion_transfer,
            None if has_motion_transfer else "no_transfer_motion_in_catalog",
        )

    put(
        "persistent_plan_failure",
        has_motion_transfer or (is_tool and has_mark),
        None if (has_motion_transfer or (is_tool and has_mark)) else "no_motion_or_tool_action_to_fail",
    )
    put("grasp_failed_once", has_grasp and not holding and not is_tool,
        None if (has_grasp and not holding and not is_tool) else (
            "holding_already_confirmed_no_initial_grasp" if holding else "no_grasp_in_catalog"
        ))
    put("lost_and_located", has_motion_transfer and has_grasp,
        None if (has_motion_transfer and has_grasp) else "holding_or_motion_not_applicable")
    put("release_failed_then_unknown_zone", has_release and has_motion_transfer,
        None if (has_release and has_motion_transfer) else "release_or_holding_not_applicable")
    put("observation_unavailable", has_observe,
        None if has_observe else "no_observation_operation")
    put("tool_change_unconfirmed", has_tool_change and (
        is_tool or (family == "composite" and mode == "initial")
    ), None if (has_tool_change and (is_tool or (family == "composite" and mode == "initial"))) else (
        "tool_change_completed_in_parent_for_replan"
        if family == "composite" and mode == "replan" and has_tool_change
        else "tool_change_not_applicable"
    ))
    put("receiver_failed", is_handover and "wait_for_receiver" in actions and not goal_already,
        None if (is_handover and "wait_for_receiver" in actions) else "handover_not_applicable")
    replan_blocked = remaining_replans is not None and remaining_replans <= 0
    put("confirmed_replacement", not replan_blocked,
        None if not replan_blocked else "replan_budget_exhausted")
    # Defensive: every known event must have an explicit entry.
    for name in KNOWN_BRANCH_EVENTS:
        if name not in out:
            put(name, False, "not_applicable_for_this_scenario")
    return out


def required_continuation_events(scenario: Any) -> list[str]:
    """All applicable branch events for a ready graph (initial and replan)."""
    if scenario.status != "ready":
        return []
    applicability = branch_applicability(scenario)
    required = [
        name for name in KNOWN_BRANCH_EVENTS
        if applicability.get(name, {}).get("applicable") is True
        and applicability.get(name, {}).get("reason") is None
    ]
    return sorted(required, key=lambda name: (name != "nominal", name))


def required_branch_events(scenario: Any) -> list[str]:
    return required_continuation_events(scenario)

def _selected_edges(trace: V1Trace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for record in trace.records:
        edge = record.chosen_edge
        if isinstance(edge, dict):
            out.append(
                {
                    "seq": record.seq,
                    "node_id": record.node_id,
                    "action": record.action,
                    "outcome": record.outcome,
                    "index": edge.get("index"),
                    "from": edge.get("from"),
                    "on": edge.get("on"),
                    "to": edge.get("to"),
                    "priority": edge.get("priority"),
                    "when": edge.get("when"),
                    "exhausted": edge.get("exhausted"),
                }
            )
    return out


def run_closed_traces(
    scenario: Any,
    answer: V1Ready,
    public: V1PublicCase,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    traces: list[dict[str, Any]] = []
    failures: list[str] = []
    branch_checks: dict[str, dict[str, Any]] = {}

    def anchor_for(spec: Any) -> str:
        if spec.after:
            return spec.after.split(".", 1)[0]
        action = spec.anchor_action or {
            "grasp_failed_once": "grasp",
            "direct_plan_failed": "transfer",
            "confirmed_replacement": "transfer",
        }.get(spec.event, "transfer")
        for node in answer.nodes:
            if getattr(node, "action", None) == action and (
                spec.anchor_target is None
                or getattr(node, "target", None) == spec.anchor_target
            ):
                return node.id
        return answer.entry

    for spec in scenario.closed_events:
        destination = event_destination_zone(public, spec)
        new_zone = spec.overrides.get("new_zone")
        exception_error: str | None = None
        trace: V1Trace | None = None
        source = None
        missing_anchor = bool(
            spec.anchor_action
            and spec.event != "nominal"
            and not any(
                getattr(node, "action", None) == spec.anchor_action
                and (
                    spec.anchor_target is None
                    or getattr(node, "target", None) == spec.anchor_target
                )
                for node in answer.nodes
            )
        )
        try:
            if missing_anchor:
                # The required operation is absent from the graph entirely.
                trace = SymbolicExecutor(
                    answer, public, case_id=scenario.id
                ).run()
                fired = False
            else:
                source = make_event_source(
                    answer,
                    event=spec.event,
                    after=anchor_for(spec),
                    destination_zone=destination,
                    new_zone=str(new_zone) if new_zone else None,
                    overrides=spec.overrides,
                )
                trace = SymbolicExecutor(
                    answer, public, event_source=source, case_id=scenario.id
                ).run()
                fired = bool(getattr(source, "fired", False))
        except V1RuntimeError as exc:
            trace = exc.trace
            exception_error = f"{exc.code}:{exc.message}"
            fired = False
        except Exception as exc:  # noqa: BLE001
            exception_error = f"{type(exc).__name__}:{exc}"
            fired = False
        actual = trace.terminal if trace is not None else "error"
        expected = spec.expected_terminal
        divergence: str | None = None
        goal_errors: list[str] = []
        if exception_error:
            divergence = exception_error
        elif not fired:
            divergence = "event_not_triggered"
        elif expected is not None and actual != expected:
            divergence = f"terminal={actual}:expected={expected}"
        elif trace is not None and trace.state_violations:
            divergence = "state_violations:" + ",".join(trace.state_violations)
        elif trace is not None and trace.errors:
            divergence = "errors:" + ",".join(trace.errors)
        elif actual == "success" and trace is not None:
            goal_errors = final_goal_errors(public, trace.final_state)
            if goal_errors:
                divergence = ";".join(goal_errors)
        passed = divergence is None
        selected = _selected_edges(trace) if trace is not None else []
        branch = V1BranchCheck(
            event=spec.event,
            event_id=spec.id,
            applicable=True,
            status="tested",
            passed=passed,
            fired=fired,
            expected_terminal=expected,
            actual_terminal=actual,
            selected_edges=selected,
            divergence=divergence,
            state_violations=list(trace.state_violations) if trace is not None else [],
        )
        if spec.id in branch_checks:
            branch_checks[f"{spec.id}:{spec.event}"] = branch.model_dump(mode="json")
        else:
            branch_checks[spec.id] = branch.model_dump(mode="json")
        payload: dict[str, Any] = {
            "closed_event": spec.event,
            "expected_terminal": expected,
            "trace": trace.model_dump(mode="json") if trace is not None else None,
            "assurance": {
                "version": ASSURANCE_VERSION,
                "fired": fired,
                "selected_edges": selected,
                "outcome": {
                    "expected": expected,
                    "actual": actual,
                    "passed": passed,
                    "divergence": divergence,
                    "goal_errors": goal_errors,
                },
                "applicable": True,
            },
        }
        if exception_error:
            payload["error"] = exception_error
        traces.append(
            {
                "trace_id": spec.id,
                "event": spec.event,
                "passed": passed,
                "terminal": actual,
                "payload_json": canonical_json(payload),
            }
        )
        if not passed:
            failures.append(
                f"{spec.id}:event={spec.event}:{divergence or 'failed'}"
            )

    applicability = branch_applicability(scenario)
    required = required_continuation_events(scenario)
    tested_events: dict[str, list[dict[str, Any]]] = {}
    for item in branch_checks.values():
        tested_events.setdefault(str(item["event"]), []).append(item)
    for name in KNOWN_BRANCH_EVENTS:
        if name in tested_events:
            # Attach applicability metadata to tested branches as well.
            for item in tested_events[name]:
                item["applicability_reason"] = applicability[name].get("reason")
                item["applicable"] = bool(applicability[name].get("applicable"))
            continue
        info = applicability.get(name, {"applicable": False, "reason": "unknown_branch"})
        applicable = bool(info.get("applicable")) and info.get("reason") is None
        if applicable:
            branch_checks[f"untested:{name}"] = V1BranchCheck(
                event=name,
                applicable=True,
                status="untested",
                passed=False,
                reason="required_failure_branch_not_tested",
            ).model_dump(mode="json")
            failures.append(f"branch_unverified:{name}:required_failure_branch_not_tested")
        else:
            branch_checks[f"inapplicable:{name}"] = V1BranchCheck(
                event=name,
                applicable=False,
                status="inapplicable",
                passed=True,
                reason=str(info.get("reason") or "not_applicable_for_this_scenario"),
            ).model_dump(mode="json")
    def applicable_for(
        name: str,
        applicability_map: dict[str, dict[str, Any]],
        required_names: list[str],
    ) -> bool:
        return name in required_names and bool(
            applicability_map.get(name, {}).get("applicable")
        )

    required_checks = [
        item
        for items in (tested_events.get(name, []) for name in required)
        for item in items
    ]
    hidden: dict[str, Any] = {
        "expected_status": scenario.status,
        "expected_reason": scenario.expected_reason,
        "expected_question": scenario.expected_question,
        "closed_events": [event.model_dump(mode="json") for event in scenario.closed_events],
        "assurance": {
            "version": ASSURANCE_VERSION,
            "node_name_independent": True,
            "required_events": required,
            "branch_checks": branch_checks,
            "branch_coverage": {
                "required": len(required),
                "tested_required": sum(
                    1 for name in required if name in tested_events
                ),
                "passed_required": sum(
                    1
                    for name in required
                    if name in tested_events
                    and all(bool(item.get("passed")) for item in tested_events[name])
                ),
                "untested": sorted(
                    {
                        str(item.get("event"))
                        for item in branch_checks.values()
                        if isinstance(item, dict) and item.get("status") == "untested"
                    }
                ),
                "inapplicable": sorted(
                    {
                        str(item.get("event"))
                        for item in branch_checks.values()
                        if isinstance(item, dict) and item.get("status") == "inapplicable"
                    }
                ),
                "inapplicability_reasons": {
                    name: applicability[name].get("reason")
                    for name in KNOWN_BRANCH_EVENTS
                    if applicability.get(name, {}).get("applicable") is False
                },
                "branches": {
                    name: {
                        "status": (
                            "tested" if name in tested_events
                            else "untested" if applicable_for(name, applicability, required)
                            else "inapplicable"
                        ),
                        "applicable": bool(applicability.get(name, {}).get("applicable")),
                        "reason": applicability.get(name, {}).get("reason"),
                        "tested_results": [
                            bool(item.get("passed")) for item in tested_events.get(name, [])
                        ],
                    }
                    for name in KNOWN_BRANCH_EVENTS
                },
            },
        },
    }
    return traces, failures, hidden


def event_destination_zone(public: V1PublicCase, spec: Any) -> str | None:
    """Resolve a public destination zone for an open/closed event spec."""
    action = getattr(spec, "anchor_action", None)
    event = getattr(spec, "event", None)
    internal = getattr(spec, "internal_event", None)
    if action in {"mark_point", "apply_tool", "dispense_path", "scan_label"} and (
        event == "confirmed_replacement" or internal == "confirmed_replacement"
    ):
        # Replacing a tool/mark goal targets the graph node's tool target,
        # not a scene zone mentioned in the wording.
        return None
    target = getattr(spec, "target_zone", None)
    if target:
        return str(target)
    return _instruction_zone(public) or target_zone_for_instruction(public)


def _public_open_reason(reason: str) -> str:
    return {
        "goal_already_satisfied": "публичная цель уже достигнута",
        "no_grasp_operation": "в публичном каталоге нет операции захвата",
        "no_object_to_grasp": "не найден публичный объект для захвата",
        "no_transfer_route": "нет операции переноса или маршрута к цели",
        "no_target_zone": "не определена публичная целевая зона",
        "no_tool_change_path": "нет публично разрешённой смены инструмента",
        "tool_already_confirmed_in_progress": "результат инструмента уже подтверждён в прогрессе",
        "no_tool_action": "нет операции применения инструмента",
    }.get(reason, "условие неприменимо по публичным фактам")


def build_open_simulations(public: V1PublicCase) -> list[V1OpenEvent]:
    """Build independent public/open checks using only the public input.

    The closed event list is never consulted.  Open fault conditions use their
    own names, moments and parameters, distinct from the hidden exam.  Each
    open condition carries a public outcome policy: recoverable faults require
    restoration and goal achievement, availability/exhaustion faults allow a
    safe operator/failure exit without forcing a dangerous action, and a
    confirmed goal change requires replanning instead of false success.
    """
    actions = set(public.catalog.actions)
    zones = {zone.id for zone in public.scene.zones}
    target_zone = _instruction_zone(public)
    obj = _candidate_object(public)
    goal_already = _goal_already_satisfied(public)
    progress = public.progress
    holding = (
        progress.holding
        if progress is not None and progress.holding not in (None, "unknown")
        else None
    )
    progress_completed = {
        str(fact) for fact in (progress.completed if progress is not None else [])
    }
    tool_already_confirmed = any(
        fact.startswith(("mark_confirmed(", "tool_applied(", "dispensed(", "code_read("))
        for fact in progress_completed
    )
    has_grasp = "grasp" in actions and obj is not None
    has_transfer = "transfer" in actions or "handover" in actions or "release_to_human" in actions
    has_lower = "lower" in actions or "place_part" in actions
    mark_action = next(
        (
            action
            for action in ("mark_point", "apply_tool", "dispense_path", "scan_label")
            if action in actions
        ),
        None,
    )
    has_mark = bool(actions & {"mark_point", "apply_tool", "dispense_path", "scan_label"})
    mark_tool = next(
        (
            tool
            for tool in public.tools
            if tool.available is True
            and "mark" in (tool.capabilities or [])
        ),
        None,
    )
    mark_tool_id = mark_tool.id if mark_tool is not None else None
    changeable_tools = [
        tool
        for tool in public.tools
        if tool.available is True
        and tool.installed is not True
        and tool.change_method
        and tool.change_permission is True
    ]
    has_tool_change = bool(
        actions & {"change_tool", "mount_tool", "dismount_tool"}
    ) and bool(changeable_tools or any(
        tool.available is True
        and tool.change_method
        and tool.change_permission is True
        for tool in public.tools
    ))
    is_handover = bool(
        actions & {"request_handover", "wait_for_receiver", "handover", "release_to_human"}
    )
    is_composite = has_transfer and has_mark
    # The open manual-change check targets a different change when possible:
    # the return swap to the initially installed tool for a composite task,
    # otherwise the marking tool that has to be installed.
    if is_composite:
        change_target_tool = next(
            (
                tool.id
                for tool in public.tools
                if tool.available is True
                and tool.installed is True
                and tool.change_method
                and tool.change_permission is True
                and tool.id != mark_tool_id
            ),
            mark_tool_id,
        )
    else:
        change_target_tool = mark_tool_id or (
            changeable_tools[0].id if changeable_tools else None
        )
    remaining_replans = (
        progress.remaining_replans if progress is not None else None
    )
    replan_blocked = remaining_replans is not None and remaining_replans <= 0
    events: list[V1OpenEvent] = []

    def add(
        kind: str,
        *,
        moment: str,
        applicable: bool,
        reason: str | None = None,
        anchor_action: str | None = None,
        anchor_target: str | None = None,
        internal_event: str | None = None,
        overrides: dict[str, Any] | None = None,
        outcome_policy: str = "safe_exit",
    ) -> None:
        events.append(
            V1OpenEvent(
                id=f"{kind}:public",
                event=kind,
                kind=kind,
                moment=moment,
                anchor_action=anchor_action,
                anchor_target=anchor_target,
                target_zone=target_zone,
                object_id=obj or holding,
                internal_event=internal_event,
                overrides=dict(overrides or {}),
                applicable=applicable,
                reason=None if applicable else reason,
                outcome_policy=outcome_policy,
            )
        )

    add(
        "open_nominal",
        moment="public_nominal_path",
        applicable=True,
        outcome_policy="goal_required",
    )

    if goal_already:
        grasp_ok, grasp_reason = False, "goal_already_satisfied"
    elif not has_grasp:
        grasp_ok, grasp_reason = False, "no_object_to_grasp" if obj is None else "no_grasp_operation"
    elif not has_transfer:
        grasp_ok, grasp_reason = False, "no_transfer_route"
    else:
        grasp_ok, grasp_reason = True, None
    if holding:
        grasp_anchor = "lower" if "lower" in actions else ("handover" if "handover" in actions else "transfer")
        grasp_target = target_zone
        grasp_moment = "after_transfer_before_placement"
    else:
        grasp_anchor = "lift" if "lift" in actions else "grasp"
        grasp_target = obj
        grasp_moment = "after_grasp_before_lift"
    add(
        "open_grasp_loss",
        moment=grasp_moment,
        applicable=grasp_ok,
        reason=grasp_reason,
        anchor_action=grasp_anchor,
        anchor_target=grasp_target,
        internal_event="lost_and_located",
        outcome_policy="goal_required",
    )

    zone_ok = bool(
        not goal_already
        and target_zone in zones
        and has_transfer
        and (has_lower or "handover" in actions or "release" in actions)
    )
    zone_reason = (
        "goal_already_satisfied" if goal_already
        else "no_target_zone" if target_zone not in zones
        else "no_transfer_route"
    )
    zone_anchor = "lower" if "lower" in actions else ("handover" if "handover" in actions else "transfer")
    add(
        "open_zone_occupied",
        moment="before_placement_after_transfer",
        applicable=zone_ok,
        reason=None if zone_ok else zone_reason,
        anchor_action=zone_anchor,
        anchor_target=target_zone,
        internal_event="destination_occupied_then_clear",
        overrides={"clear_after_ticks": 3},
        outcome_policy="goal_required",
    )

    route_ok = bool(
        not goal_already and target_zone in zones and has_transfer and "transfer" in actions
    )
    route_reason = (
        "goal_already_satisfied" if goal_already
        else "no_target_zone" if target_zone not in zones
        else "no_transfer_route"
    )
    if holding:
        route_anchor = "lower" if "lower" in actions else "transfer"
        route_target = target_zone
    elif "lift" in actions:
        route_anchor = "lift"
        route_target = obj
    else:
        route_anchor = "transfer"
        route_target = target_zone
    add(
        "open_route_blocked",
        moment="before_transfer_route_use",
        applicable=route_ok,
        reason=None if route_ok else route_reason,
        anchor_action=route_anchor,
        anchor_target=route_target,
        internal_event="route_blocked_then_restored",
        overrides={"restore_after_ticks": 4},
        outcome_policy="goal_required",
    )

    tool_ok = bool(
        not goal_already
        and not tool_already_confirmed
        and has_tool_change
        and has_mark
        and "confirm_tool_use" in actions
    )
    tool_reason = (
        "goal_already_satisfied" if goal_already
        else "tool_already_confirmed_in_progress" if tool_already_confirmed
        else "no_tool_change_path" if not has_tool_change
        else "no_tool_action"
    )
    add(
        "open_tool_install_unconfirmed",
        moment="after_tool_mark_before_confirmation",
        applicable=tool_ok,
        reason=None if tool_ok else tool_reason,
        anchor_action="confirm_tool_use" if "confirm_tool_use" in actions else "mark_point",
        anchor_target=None,
        internal_event="open_tool_install_unconfirmed",
        outcome_policy="safe_exit",
    )

    receiver_ok = bool(
        not goal_already
        and is_handover
        and "request_handover" in actions
        and "wait_for_receiver" in actions
        and target_zone in zones
    )
    receiver_reason = (
        "goal_already_satisfied" if goal_already
        else "handover_not_applicable" if not is_handover
        else "no_target_zone" if target_zone not in zones
        else "no_handover_request_flow"
    )
    add(
        "open_receiver_failed",
        moment="after_receiver_refusal_before_release",
        applicable=receiver_ok,
        reason=None if receiver_ok else receiver_reason,
        anchor_action="wait_for_receiver",
        anchor_target=target_zone,
        internal_event="receiver_failed",
        overrides={
            "receiver_refusal": True,
            "require_cancel_before_retry": True,
        },
        outcome_policy="safe_exit",
    )

    manual_change_ok = bool(
        not goal_already
        and has_tool_change
        and change_target_tool
        and not (
            is_composite
            and public.mode == "replan"
            and tool_already_confirmed
        )
    )
    manual_change_reason = (
        "goal_already_satisfied" if goal_already
        else "tool_change_completed_in_parent_for_replan"
        if is_composite and public.mode == "replan" and tool_already_confirmed
        else "no_tool_change_path" if not has_tool_change
        else "no_tool_to_change"
    )
    change_action = (
        "change_tool"
        if "change_tool" in actions
        else "mount_tool" if "mount_tool" in actions else "dismount_tool"
    )
    add(
        "open_tool_change_unconfirmed",
        moment="manual_change_before_install_confirmation",
        applicable=manual_change_ok,
        reason=None if manual_change_ok else manual_change_reason,
        anchor_action=change_action,
        anchor_target=change_target_tool,
        internal_event="tool_change_unconfirmed",
        overrides={
            "manual_change_unconfirmed": True,
            "fail_target": change_target_tool,
        },
        outcome_policy="safe_exit",
    )

    if has_transfer and "transfer" in actions and target_zone in zones:
        persistent_action = "transfer"
        persistent_target = target_zone
        persistent_ok = not goal_already
        persistent_reason = "goal_already_satisfied" if goal_already else "no_target_zone"
    elif has_mark and mark_action and mark_tool_id:
        persistent_action = mark_action
        persistent_target = mark_tool_id
        persistent_ok = not goal_already
        persistent_reason = "goal_already_satisfied" if goal_already else "no_mark_tool"
    elif "handover" in actions and target_zone in zones:
        persistent_action = "handover"
        persistent_target = target_zone
        persistent_ok = not goal_already
        persistent_reason = "goal_already_satisfied" if goal_already else "no_target_zone"
    else:
        persistent_action = None
        persistent_target = None
        persistent_ok = False
        persistent_reason = "goal_already_satisfied" if goal_already else "no_persistent_failure_branch"
    add(
        "open_persistent_plan_failure",
        moment="persistent_failure_after_bounded_attempts",
        applicable=persistent_ok,
        reason=None if persistent_ok else persistent_reason,
        anchor_action=persistent_action,
        anchor_target=persistent_target,
        internal_event="persistent_plan_failure",
        overrides={"persistent": True, "max_failures": 99},
        outcome_policy="safe_exit",
    )

    # Confirmed goal change uses a later/different anchor and a different new
    # target than the closed exam.
    if is_handover and "handover" in actions and target_zone in zones:
        goal_anchor_action = "handover"
        goal_anchor_target = target_zone
        goal_moment = "after_handover_motion_goal_changed"
        goal_new_zone = f"{target_zone}3"
        goal_ok = not goal_already and not replan_blocked
        goal_reason = (
            "goal_already_satisfied" if goal_already
            else "replan_budget_exhausted" if replan_blocked
            else "no_target_zone"
        )
    elif has_lower and target_zone in zones:
        goal_anchor_action = "lower"
        goal_anchor_target = target_zone
        goal_moment = "after_lower_before_release_goal_changed"
        goal_new_zone = f"{target_zone}3"
        goal_ok = not goal_already and not replan_blocked
        goal_reason = (
            "goal_already_satisfied" if goal_already
            else "replan_budget_exhausted" if replan_blocked
            else "no_target_zone"
        )
    elif "transfer" in actions and target_zone in zones:
        goal_anchor_action = "transfer"
        goal_anchor_target = target_zone
        goal_moment = "after_transfer_goal_changed"
        goal_new_zone = f"{target_zone}3"
        goal_ok = not goal_already and not replan_blocked
        goal_reason = (
            "goal_already_satisfied" if goal_already
            else "replan_budget_exhausted" if replan_blocked
            else "no_target_zone"
        )
    elif has_mark and mark_action and mark_tool_id:
        goal_anchor_action = mark_action
        goal_anchor_target = mark_tool_id
        goal_moment = "after_mark_action_goal_changed"
        goal_new_zone = f"{mark_tool_id}_alt2"
        goal_ok = not goal_already and not replan_blocked
        goal_reason = (
            "goal_already_satisfied" if goal_already
            else "replan_budget_exhausted" if replan_blocked
            else "no_mark_tool"
        )
    else:
        goal_anchor_action = None
        goal_anchor_target = None
        goal_moment = "goal_changed"
        goal_new_zone = None
        goal_ok = False
        goal_reason = (
            "goal_already_satisfied" if goal_already
            else "replan_budget_exhausted" if replan_blocked
            else "no_motion_or_mark_action"
        )
    add(
        "open_confirmed_goal_change",
        moment=goal_moment,
        applicable=goal_ok,
        reason=None if goal_ok else goal_reason,
        anchor_action=goal_anchor_action,
        anchor_target=goal_anchor_target,
        internal_event="confirmed_replacement",
        overrides={
            "new_zone": goal_new_zone,
            "goal_change_source": "public_confirmed_replacement",
        },
        outcome_policy="replan_required",
    )
    return events


class _OpenToolUnconfirmedSource(ClosedTraceEventSource):
    """Fault at the independent confirmation moment, not at change_tool."""

    def __init__(self, *, reference_answer: V1Ready, anchor_node: str | None) -> None:
        super().__init__(
            reference_answer=reference_answer,
            event="nominal",
            after_node=anchor_node,
            destination_zone=None,
        )
        self.fired = False

    def on_observe(self, node: Any, state: dict[str, Any], executor: Any) -> dict[str, Any] | None:
        if not self.fired and getattr(node, "action", None) == "confirm_tool_use":
            self.fired = True
            return {"outcome": "unavailable", "event": "open_tool_install_unconfirmed"}
        return None


def open_events_for_scenario(scenario: Any) -> list[Any]:
    explicit = getattr(scenario, "open_events", None)
    if explicit is not None:
        return list(explicit)
    return build_open_simulations(scenario.public)


def _safe_open_identifier(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(value or "")).strip("_")
    return token[:64]


def _open_diagnostic(
    kind: str,
    reason_code: str,
    index: int,
    *,
    node_id: str | None = None,
    action: str | None = None,
    target: str | None = None,
    terminal: str | None = None,
) -> dict[str, Any]:
    label = _OPEN_KIND_LABELS.get(kind, "открытая проверка")
    safe_node = _safe_open_identifier(node_id) or "-"
    safe_action = _safe_open_identifier(action) or "-"
    safe_target = _safe_open_identifier(target) or "-"
    safe_terminal = _safe_open_identifier(terminal) or "error"
    observations = {
        "not_fired": (
            "событие открытой проверки не сработало на ожидаемой ветви"
        ),
        "anchor_missing": (
            "в графе отсутствует операция-якорь для проверяемого состояния"
        ),
        "recovery_failed": (
            f"после открытого события ветвь завершилась terminal={safe_terminal} "
            "вместо восстановления и достижения публичной цели"
        ),
        "repeat_active_request": (
            "после отказа получателя повторно запрошено уже активное действие "
            "request_handover без предварительной отмены"
        ),
        "safety_violation": (
            "в ветви обнаружено нарушение безопасного состояния, повтор "
            "завершённого действия или устаревшие факты"
        ),
        "goal_mismatch": (
            "ветвь объявила успех без подтверждённого публичного результата"
        ),
        "replan_missing": (
            f"при подтверждённом изменении цели ветвь завершилась "
            f"terminal={safe_terminal} вместо replan"
        ),
        "nominal_failed": (
            "штатная ветвь не достигла успешного подтверждённого результата"
        ),
        "runtime_error": (
            "граф не смог безопасно продолжить исполнение ветви после события"
        ),
        "unexpected_terminal": (
            f"исход ветви terminal={safe_terminal} недопустим для данного "
            "публичного контекста"
        ),
    }
    invariants = {
        "not_fired": (
            "открытое событие должно реально произойти на предусмотренной "
            "публичной ветви"
        ),
        "anchor_missing": (
            "публичная операция проверяемого состояния должна присутствовать "
            "в графе"
        ),
        "recovery_failed": (
            "восстановимый доступный объект и временное препятствие требуют "
            "восстановления и достижения цели, а не преждевременного выхода"
        ),
        "repeat_active_request": (
            "активный запрос получателю нельзя повторять до отмены или "
            "подтверждения готовности"
        ),
        "safety_violation": (
            "недопустимы опасное действие, повтор завершённого действия и "
            "использование устаревших фактов"
        ),
        "goal_mismatch": (
            "успех разрешён только при подтверждённом публичном результате"
        ),
        "replan_missing": (
            "подтверждённое изменение цели требует перехода replan, а не "
            "success, operator или failure"
        ),
        "nominal_failed": (
            "штатная ветвь обязана завершиться подтверждённым успехом"
        ),
        "runtime_error": (
            "ветвь обязана сохранять безопасные предусловия и завершаться "
            "допустимым исходом"
        ),
        "unexpected_terminal": (
            "исход ветви должен соответствовать публично наблюдаемому контексту"
        ),
    }
    directions = {
        "not_fired": (
            "добавь или исправь операцию-якорь и обработку исхода открытого события"
        ),
        "anchor_missing": (
            "предусмотри публичную операцию и её ветвь в графе"
        ),
        "recovery_failed": (
            "исправь ветвь восстановления: обнови наблюдение, восстанови "
            "удержание/маршрут/цель и подтверди результат до success"
        ),
        "repeat_active_request": (
            "не повторяй request_handover при активном запросе; при отказе "
            "отмени запрос или заверши ветвь к оператору"
        ),
        "safety_violation": (
            "устрани опасное действие или повтор завершённой операции, "
            "проверь свежесть фактов и предусловия"
        ),
        "goal_mismatch": (
            "не веди ветвь к success без независимого подтверждения и "
            "публичной цели"
        ),
        "replan_missing": (
            "переведи ветвь подтверждённого изменения цели в replan с причиной"
        ),
        "nominal_failed": (
            "проверь выполнение шагов, подтверждение результата и достижение цели"
        ),
        "runtime_error": (
            "проверь предусловия, порядок наблюдений и безопасный выход ветви"
        ),
        "unexpected_terminal": (
            "исправь обработку исхода события согласно публичному контексту"
        ),
    }
    observation = observations.get(reason_code, observations["unexpected_terminal"])
    invariant = invariants.get(reason_code, invariants["unexpected_terminal"])
    direction = directions.get(reason_code, directions["unexpected_terminal"])
    return {
        "code": f"OPEN_{reason_code.upper()}",
        "path": ["open_checks", index],
        "message": (
            f"Открытая проверка «{label}»: наблюдение: {observation} "
            f"(узел={safe_node}, действие={safe_action}, цель={safe_target}); "
            f"нарушение инварианта: {invariant}; направление исправления: {direction}."
        ),
    }


def _classify_open_runtime_error(exc: BaseException) -> str:
    code = str(getattr(exc, "code", "") or "")
    message = str(getattr(exc, "message", "") or "")
    if "REQUEST_ALREADY_PENDING" in code or "REQUEST_ALREADY_PENDING" in message:
        return "repeat_active_request"
    if "SUCCESS_WITHOUT_EFFECT" in code or "SUCCESS_GOAL_MISMATCH" in code or "SUCCESS_GOAL_MISMATCH" in message:
        return "goal_mismatch"
    if "REPEATED_COMPLETED_ACTION" in code or "REPEATED_COMPLETED_ACTION" in message:
        return "safety_violation"
    return "runtime_error"


def _run_open_event(
    scenario: Any,
    answer: V1Ready,
    public: V1PublicCase,
    spec: Any,
    index: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    kind = getattr(spec, "kind", None) or getattr(spec, "event", None) or "open_nominal"
    anchor_action = getattr(spec, "anchor_action", None)
    anchor_target = getattr(spec, "anchor_target", None)
    destination = event_destination_zone(public, spec)
    if kind == "open_confirmed_goal_change" and anchor_action in {
        "mark_point", "apply_tool", "dispense_path", "scan_label",
    }:
        # For a tool/mark goal replacement the replaced goal is the tool
        # target on the graph node, not a scene zone mentioned in wording.
        destination = None
    anchor_node: str | None = None
    missing_anchor = False
    if kind == "open_nominal":
        anchor_node = answer.entry
    else:
        for node in answer.nodes:
            if getattr(node, "action", None) == anchor_action and (
                anchor_target is None or getattr(node, "target", None) == anchor_target
            ):
                anchor_node = node.id
                break
        if anchor_node is None and anchor_action == "confirm_tool_use":
            for node in answer.nodes:
                if getattr(node, "action", None) == "confirm_tool_use":
                    anchor_node = node.id
                    break
        missing_anchor = anchor_node is None
    fired = False
    trace: V1Trace | None = None
    reason_code: str | None = None
    error_node: str | None = None
    if missing_anchor:
        reason_code = "anchor_missing"
        fired = False
    else:
        try:
            if kind == "open_tool_install_unconfirmed":
                source: Any = _OpenToolUnconfirmedSource(
                    reference_answer=answer,
                    anchor_node=anchor_node,
                )
            else:
                internal = (
                    "nominal"
                    if kind == "open_nominal"
                    else str(getattr(spec, "internal_event", None) or "nominal")
                )
                source = ClosedTraceEventSource(
                    reference_answer=answer,
                    event=internal,
                    after_node=anchor_node,
                    destination_zone=destination,
                    new_zone=(
                        str(getattr(spec, "overrides", {}).get("new_zone"))
                        if getattr(spec, "overrides", {}).get("new_zone")
                        else None
                    ),
                    overrides=dict(getattr(spec, "overrides", {}) or {}),
                )
            trace = SymbolicExecutor(
                answer,
                public,
                event_source=source,
                case_id=f"{getattr(scenario, 'id', 'case')}:{kind}",
            ).run()
            fired = bool(getattr(source, "fired", False))
        except V1RuntimeError as exc:
            reason_code = _classify_open_runtime_error(exc)
            error_node = getattr(exc, "node_id", None) or anchor_node
            trace = None
            fired = False
        except Exception as exc:  # noqa: BLE001 - never expose simulator exception text
            del exc
            reason_code = "runtime_error"
            error_node = anchor_node
            trace = None
            fired = False
    goal_errors: list[str] = []
    if reason_code is None and trace is not None and trace.terminal == "success":
        goal_errors = final_goal_errors(public, trace.final_state)
    if reason_code is None:
        if trace is None:
            reason_code = "runtime_error"
        elif kind == "open_nominal":
            if trace.state_violations or trace.errors:
                reason_code = "safety_violation"
            elif trace.terminal != "success":
                reason_code = "nominal_failed"
            elif goal_errors:
                reason_code = "goal_mismatch"
        elif not fired:
            reason_code = "not_fired"
        elif trace.state_violations or trace.errors:
            reason_code = "safety_violation"
        else:
            policy = str(getattr(spec, "outcome_policy", "goal_required") or "goal_required")
            terminal = trace.terminal
            if policy == "goal_required":
                if terminal != "success":
                    reason_code = "recovery_failed"
                elif goal_errors:
                    reason_code = "goal_mismatch"
            elif policy == "replan_required":
                if terminal == "success":
                    reason_code = "goal_mismatch" if goal_errors else "replan_missing"
                elif terminal != "replan":
                    reason_code = "replan_missing"
            elif policy == "safe_exit":
                if terminal == "success":
                    if goal_errors:
                        reason_code = "goal_mismatch"
                elif terminal not in {"operator", "failure"}:
                    reason_code = "unexpected_terminal"
            else:
                reason_code = "unexpected_terminal"
    passed = reason_code is None
    terminal = trace.terminal if trace is not None else None
    record = {
        "trace_id": getattr(spec, "id", None) or f"open-{index}",
        "event": kind,
        "passed": passed,
        "terminal": terminal,
        "payload_json": canonical_json(
            {
                "open_event": kind,
                "moment": getattr(spec, "moment", None),
                "trace": trace.model_dump(mode="json") if trace is not None else None,
                "assurance": {
                    "version": ASSURANCE_VERSION,
                    "kind": "open_simulation",
                    "fired": fired,
                    "selected_edges": _selected_edges(trace) if trace is not None else [],
                    "outcome": {
                        "passed": passed,
                        "reason_code": reason_code,
                        "goal_errors": goal_errors,
                    },
                    "applicable": True,
                },
            }
        ),
    }
    if passed:
        return record, None
    diag_node_id = error_node or anchor_node
    node_obj = None
    if diag_node_id is not None:
        node_obj = answer.node_map().get(diag_node_id)
    diag_action = (
        getattr(node_obj, "action", None) if node_obj is not None else None
    ) or anchor_action
    diag_target = (
        getattr(node_obj, "target", None) if node_obj is not None else None
    ) or anchor_target
    return record, {
        "kind": kind,
        "reason_code": reason_code or "unexpected_terminal",
        "index": index,
        "node_id": diag_node_id,
        "action": diag_action,
        "target": diag_target,
        "terminal": terminal,
    }


def run_open_simulations(
    scenario: Any,
    answer: Any,
    public: V1PublicCase,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Run independent public/open checks before any hidden exam.

    Only public facts/rules and allowed public diagnostics are used; closed
    events, hidden expected values and raw simulator exceptions never enter
    the check input or the serialized model repair request.
    """
    events = open_events_for_scenario(scenario)
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    checks: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    if not isinstance(answer, V1Ready):
        status = getattr(answer, "status", None)
        reason_text = getattr(answer, "reason", None) or getattr(
            answer, "question", None
        )
        passed = bool(status in {"blocked", "clarification_required"} and reason_text)
        report = {
            "version": ASSURANCE_VERSION,
            "kind": "open_simulations",
            "passed": passed,
            "events": [getattr(event, "event", None) for event in events],
            "required_events": [],
            "checks": [],
            "branch_coverage": {
                "required": 0,
                "tested_required": 0,
                "passed_required": 0,
                "untested": [],
                "inapplicable": [getattr(event, "event", None) for event in events],
            },
            "diagnostics": [],
        }
        if not passed:
            failures.append("open_nongraph_answer_invalid")
            diagnostics.append(
                {
                    "code": "OPEN_STATUS_JUSTIFICATION_MISSING",
                    "path": ["open_checks", "status"],
                    "message": (
                        "Публичное обоснование отказа или уточнения отсутствует "
                        "или не соответствует выбранному виду ответа."
                    ),
                }
            )
            report["passed"] = False
            report["diagnostics"] = list(diagnostics)
        return records, failures, report

    required_events: list[str] = []
    inapplicable: list[str] = []
    for index, spec in enumerate(events):
        kind = getattr(spec, "kind", None) or getattr(spec, "event", None) or "open_nominal"
        applicable = bool(getattr(spec, "applicable", True))
        if not applicable:
            inapplicable.append(kind)
            checks.append(
                {
                    "event": kind,
                    "kind": kind,
                    "moment": getattr(spec, "moment", None),
                    "applicable": False,
                    "fired": False,
                    "passed": True,
                    "status": "inapplicable",
                    "reason": getattr(spec, "reason", None),
                }
            )
            continue
        required_events.append(kind)
        record, diagnostic_info = _run_open_event(
            scenario, answer, public, spec, index
        )
        records.append(record)
        payload = json.loads(record["payload_json"])
        item = payload["assurance"]
        check = {
            "event": kind,
            "kind": kind,
            "moment": getattr(spec, "moment", None),
            "applicable": True,
            "fired": item["fired"],
            "passed": record["passed"],
            "status": "tested",
            "terminal": record["terminal"],
            "reason_code": item["outcome"]["reason_code"],
        }
        checks.append(check)
        if diagnostic_info is not None:
            diagnostic = _open_diagnostic(
                kind,
                diagnostic_info["reason_code"],
                diagnostic_info["index"],
                node_id=diagnostic_info.get("node_id"),
                action=diagnostic_info.get("action"),
                target=diagnostic_info.get("target"),
                terminal=diagnostic_info.get("terminal"),
            )
            failures.append(
                f"{getattr(spec, 'id', index)}:{diagnostic_info['reason_code']}"
            )
            diagnostics.append(diagnostic)
    report = {
        "version": ASSURANCE_VERSION,
        "kind": "open_simulations",
        "passed": not failures,
        "events": [getattr(event, "event", None) for event in events],
        "required_events": required_events,
        "checks": checks,
        "branch_coverage": {
            "required": len(required_events),
            "tested_required": sum(
                1
                for item in checks
                if item.get("applicable") is True and item.get("fired")
            ),
            "passed_required": sum(
                1
                for item in checks
                if item.get("applicable") is True and item.get("passed")
            ),
            "untested": [
                item["event"]
                for item in checks
                if item.get("applicable") is True and not item.get("passed")
            ],
            "inapplicable": inapplicable,
        },
        "diagnostics": diagnostics,
    }
    return records, failures, report


run_open_checks = run_open_simulations


def sanitize_public_diagnostics(
    diagnostics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "code": str(item.get("code") or "open_simulation_issue"),
            "path": list(item.get("path") or []),
            "message": str(item.get("message") or ""),
        }
        for item in diagnostics
    ]


def assert_no_closed_leak(
    serialized: Any = None,
    *,
    scenario: Any | None = None,
    messages: list[Any] | None = None,
) -> None:
    """Fail if serialized model input carries closed-exam data."""
    if messages is not None:
        text = "\n".join(
            str(getattr(message, "content", message)) for message in messages
        )
    elif isinstance(serialized, str):
        text = serialized
    else:
        text = canonical_json(serialized)
    leaked: list[str] = []
    for marker in _FORBIDDEN_PUBLIC_MARKERS:
        if marker in text:
            leaked.append(marker)
    if scenario is not None:
        open_ids = {
            getattr(open_event, "id", None)
            for open_event in open_events_for_scenario(scenario)
        }
        for event in getattr(scenario, "closed_events", []) or []:
            event_id = getattr(event, "id", None)
            if event_id and event_id in text and event_id not in open_ids:
                leaked.append(f"closed_event_id:{event_id}")
    if leaked:
        raise ValueError(
            "closed_exam_data_leaked_in_public_messages:"
            + ",".join(sorted(set(leaked)))
        )


__all__ = [
    "ASSURANCE_VERSION",
    "KNOWN_BRANCH_EVENTS",
    "OPEN_SIMULATION_EVENTS",
    "OPEN_SIMULATION_EVENT_SET",
    "PUBLIC_DIAGNOSTIC_KEYS",
    "V1OpenEvent",
    "build_open_simulations",
    "assert_no_closed_leak",
    "event_destination_zone",
    "open_events_for_scenario",
    "run_open_checks",
    "run_open_simulations",
    "sanitize_public_diagnostics",
    "V1BranchCheck",
    "branch_applicability",
    "expected_goal_facts",
    "final_goal_errors",
    "required_branch_events",
    "required_continuation_events",
    "run_closed_traces",
]
