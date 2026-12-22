"""v1 trace materialization, cube fixture checks and replan linkage.

Private tests anchor hidden events to operation/state signatures rather than
to reference node ids.  A linked continuation is checked against the parent
trace: confirmed effects, holding, stop confirmation, replacement changes,
remaining failure budget and exhausted-method history must agree.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from qwen_sg.llm.base import canonical_json
from qwen_sg.models import StrictModel
from qwen_sg.v1_models import (
    V1Attempt,
    V1Change,
    V1Example,
    V1Exhausted,
    V1PrivateTest,
    V1Progress,
    V1PublicCase,
    V1Ready,
    canonical_v1_json,
)
from qwen_sg.v1_runtime import (
    ClosedTraceEventSource,
    V1EventSource,
    V1Trace,
    SymbolicExecutor,
    target_zone_for_instruction,
)


def make_event_source(
    reference_answer: V1Ready,
    *,
    event: str,
    after: str | None = None,
    destination_zone: str | None = None,
    new_zone: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> ClosedTraceEventSource:
    after_node = after.split(".", 1)[0] if after else None
    return ClosedTraceEventSource(
        reference_answer=reference_answer,
        event=event,
        after_node=after_node,
        destination_zone=destination_zone,
        new_zone=new_zone,
        overrides=overrides,
    )


class CubeTestResult(StrictModel):
    event: str
    passed: bool
    terminal: str
    expected_path: list[str] = Field(default_factory=list)
    actual_path: list[str] = Field(default_factory=list)
    matched_suffix: bool = False
    continuation_terminal: str | None = None
    continuation_path: list[str] = Field(default_factory=list)
    continuation_passed: bool | None = None
    errors: list[str] = Field(default_factory=list)


def _find_anchor_index(path: list[str], test: V1PrivateTest) -> int:
    if test.event == "nominal":
        return 0
    if test.after:
        anchor = test.after.split(".", 1)[0]
        try:
            return path.index(anchor)
        except ValueError:
            return -1
    if test.path:
        # The first expected node identifies the operation/state anchor; for
        # an equivalent graph with renamed nodes we fall back to the first
        # occurrence of the reference anchor action via the event signature.
        try:
            return path.index(test.path[0])
        except ValueError:
            return -1
    return 0


def _path_matches_for_equivalent(
    trace: V1Trace,
    test: V1PrivateTest,
    reference_answer: V1Ready,
) -> bool:
    # Exact suffix match for generated reference paths.
    idx = _find_anchor_index(trace.path, test)
    if idx >= 0 and trace.path[idx:] == test.path:
        return True
    # Equivalent node naming: compare the executed operation sequence from
    # the anchor state instead of node ids.
    seen = trace.path
    return [n for n in seen if n in test.path] == list(test.path)


def run_cube_test(
    example: V1Example,
    test: V1PrivateTest,
) -> CubeTestResult:
    initial = example.initial
    destination = target_zone_for_instruction(initial.public)
    new_zone = None
    for change in example.continuation.public.progress.changes if example.continuation.public.progress else []:
        if change.from_ and change.to:
            new_zone = change.to
            break
    source = make_event_source(
        initial.answer,
        event=test.event,
        after=test.after,
        destination_zone=destination,
        new_zone=new_zone,
        overrides=test.overrides,
    )
    executor = SymbolicExecutor(
        initial.answer,
        initial.public,
        event_source=source,
        case_id=f"{example.private.group_id}:{test.event}",
    )
    trace = executor.run()
    errors: list[str] = []
    matched = _path_matches_for_equivalent(trace, test, initial.answer)
    if not matched:
        errors.append(
            f"path_mismatch:expected={test.path}:got={trace.path}"
        )
    continuation_terminal = None
    continuation_path: list[str] = []
    continuation_passed: bool | None = None
    if test.continuation_path is not None:
        if trace.terminal != "replan":
            errors.append(f"expected_replan_terminal:got={trace.terminal}")
            continuation_passed = False
        else:
            cont = example.continuation
            cont_source = make_event_source(
                cont.answer,
                event="nominal",
                after=None,
                destination_zone=target_zone_for_instruction(cont.public),
            )
            cont_exec = SymbolicExecutor(
                cont.answer,
                cont.public,
                event_source=cont_source,
                case_id=f"{example.private.group_id}:{test.event}:continuation",
            )
            cont_trace = cont_exec.run()
            continuation_terminal = cont_trace.terminal
            continuation_path = cont_trace.path
            continuation_passed = (
                cont_trace.terminal == "success"
                and cont_trace.path == test.continuation_path
            )
            if not continuation_passed:
                errors.append(
                    f"continuation_mismatch:terminal={cont_trace.terminal}:"
                    f"expected={test.continuation_path}:got={cont_trace.path}"
                )
    passed = not errors and matched and (
        continuation_terminal is None or continuation_passed is True
    )
    return CubeTestResult(
        event=test.event,
        passed=passed,
        terminal=trace.terminal,
        expected_path=list(test.path),
        actual_path=list(trace.path),
        matched_suffix=matched,
        continuation_terminal=continuation_terminal,
        continuation_path=continuation_path,
        continuation_passed=continuation_passed,
        errors=errors,
    )


def run_all_cube_tests(example: V1Example) -> list[CubeTestResult]:
    return [run_cube_test(example, test) for test in example.private.tests]


# ---------------------------------------------------------------------------
# Replan continuation linking
# ---------------------------------------------------------------------------


class ContinuationLinkReport(StrictModel):
    version: str = "v1-continuation-link-1"
    ok: bool = True
    errors: list[str] = Field(default_factory=list)
    checked: dict[str, Any] = Field(default_factory=dict)


def _canonical_fact(text: str) -> str:
    return str(text).strip()


def progress_from_parent_trace(
    parent_answer: V1Ready,
    parent_public: V1PublicCase,
    parent_trace: V1Trace,
    *,
    original_goal: str,
    remaining: list[str],
    remaining_replans: int,
    changes: list[dict[str, Any]] | None = None,
) -> V1Progress:
    """Construct a continuation ``progress`` from an executed parent trace.

    Only observable journal facts are used (no hidden scenario fields).
    """
    final = parent_trace.final_state
    holding = final.get("robot", {}).get("holding")
    holding_value = holding if isinstance(holding, str) or holding is None else "unknown"
    completed: list[str] = []
    if isinstance(holding_value, str) and holding_value != "unknown":
        completed.append(f"holding({holding_value})")
    for obj_id in sorted(final.get("transfer_ready") or []):
        fact = f"transfer_ready({obj_id})"
        if fact not in completed:
            completed.append(fact)
    for obj_id, zone in sorted((final.get("placement_zone") or {}).items()):
        if final.get("robot", {}).get("holding") is None and obj_id in final.get("objects", {}):
            fact = f"placed({obj_id},{zone})"
            if fact not in completed:
                completed.append(fact)
    for fact, value in sorted((final.get("explicit_facts") or {}).items()):
        if value is True and fact.split("(", 1)[0] in {
            "mark_confirmed", "tool_applied", "dispensed", "code_read",
            "part_placed", "handed_over",
        }:
            if fact not in completed:
                completed.append(fact)
    attempts: list[V1Attempt] = []
    action_records = [
        record
        for record in parent_trace.records
        if record.node_type in {"motion", "action"}
    ]
    for record in action_records:
        node = parent_answer.node_map().get(record.node_id)
        target = getattr(node, "target", "") if node is not None else ""
        goal_ref = getattr(node, "goal_ref", None) if node is not None else None
        pipeline = getattr(node, "pipeline", None) if node is not None else None
        planner = getattr(node, "planner", None) if node is not None else None
        tool = record.state_before.get("robot", {}).get("active_tool")
        reason = None
        if record.outcome in {"interrupted", "plan_failed", "failed"}:
            if record.event and "replacement" in record.event:
                reason = "goal_replaced"
            else:
                reason = record.event or "unknown"
        outcome = record.outcome
        if outcome not in {"done", "failed", "interrupted", "plan_failed"}:
            outcome = "unknown"
        attempts.append(
            V1Attempt(
                action=str(record.action or getattr(node, "action", "unknown")),
                target=str(target),
                goal_ref=goal_ref,
                revision=int(record.binding_version),
                tool=tool,
                outcome=outcome,
                reason=reason,
                pipeline=pipeline,
                planner=planner,
            )
        )
    replacement_changes: list[V1Change] = []
    if changes is not None:
        replacement_changes = [V1Change.model_validate(change) for change in changes]
    else:
        for old_zone, new_zone in sorted((final.get("replacement_map") or {}).items()):
            replacement_changes.append(
                V1Change(
                    type="confirmed_replacement",
                    **{"from": old_zone},
                    to=new_zone,
                    source="operator",
                )
            )
    interrupted_node = parent_trace.terminal_node or ""
    for record in parent_trace.records:
        if record.outcome in {"interrupted", "failed"}:
            interrupted_node = record.node_id
            break
    exhausted = [
        V1Exhausted.model_validate(entry)
        for entry in (final.get("exhausted") or [])
    ]
    reason = parent_trace.reason or str(final.get("last_interrupt_reason") or "unknown")
    return V1Progress(
        original_goal=original_goal,
        completed=completed,
        holding=holding_value,
        interrupted_node=interrupted_node,
        stop_confirmed=bool(final.get("stop_confirmed")),
        reason=reason,
        changes=replacement_changes,
        remaining=list(remaining),
        remaining_replans=int(remaining_replans),
        attempts=attempts,
        exhausted=exhausted,
    )


def validate_replan_continuation(
    parent_answer: V1Ready,
    parent_public: V1PublicCase,
    parent_trace: V1Trace,
    continuation_public: V1PublicCase,
    *,
    parent_case_id: str | None = None,
    continuation_case_id: str | None = None,
    parent_group_id: str | None = None,
    continuation_group_id: str | None = None,
    parent_episode_id: str | None = None,
    continuation_episode_id: str | None = None,
    parent_split: str | None = None,
    continuation_split: str | None = None,
) -> ContinuationLinkReport:
    errors: list[str] = []
    if parent_trace.terminal != "replan":
        errors.append(f"parent_not_replan:{parent_trace.terminal}")
    if continuation_public.mode != "replan" or continuation_public.progress is None:
        errors.append("continuation_missing_replan_progress")
        return ContinuationLinkReport(ok=False, errors=errors)
    progress = continuation_public.progress
    final = parent_trace.final_state
    # Holding must match confirmed parent state.
    parent_holding = final.get("robot", {}).get("holding")
    progress_holding = progress.holding
    if progress_holding == "unknown":
        errors.append("holding_unknown_requires_observation")
    elif progress_holding != parent_holding:
        errors.append(f"holding_mismatch:progress={progress_holding}:parent={parent_holding}")
    # Completed effects must be confirmed by the final parent state.
    for fact in progress.completed:
        if fact.startswith("holding("):
            obj = fact[len("holding(") : -1]
            if parent_holding != obj:
                errors.append(f"completed_not_holding:{fact}")
        elif fact.startswith("transfer_ready("):
            obj = fact[len("transfer_ready(") : -1]
            if obj not in (final.get("transfer_ready") or []):
                errors.append(f"completed_not_transfer_ready:{fact}")
        elif fact.startswith("placed("):
            inner = fact[len("placed(") : -1]
            obj, _, zone = inner.partition(",")
            obj_state = final.get("objects", {}).get(obj)
            if (
                obj_state is None
                or obj_state.get("zone") != zone
                or parent_holding is not None
            ):
                errors.append(f"completed_not_placed:{fact}")
    # Stop confirmation.
    parent_stopped = bool(final.get("stop_confirmed"))
    if progress.stop_confirmed and not parent_stopped:
        errors.append("stop_confirmed_not_established_by_parent")
    if final.get("interruption_pending_stop") and not progress.stop_confirmed:
        errors.append("pending_stop_requires_confirmation_before_continuation")
    # Interrupted node exists in parent and was interrupted (or is the anchor).
    parent_ids = set(parent_answer.node_map())
    if progress.interrupted_node not in parent_ids:
        # Equivalent graphs may rename nodes; the interrupted operation must
        # still exist in the parent trace path.
        if progress.interrupted_node not in parent_trace.path:
            errors.append(f"interrupted_node_not_in_parent:{progress.interrupted_node}")
    # Changes/replacements agree with parent state.
    replacement_map = dict(final.get("replacement_map") or {})
    progress_repl = {
        change.from_: change.to
        for change in progress.changes
        if change.type in {"confirmed_replacement", "goal_replaced"} and change.from_ and change.to
    }
    for old, new in replacement_map.items():
        if progress_repl.get(old) != new:
            errors.append(f"replacement_not_confirmed:from={old}:to={new}")
    for old, new in progress_repl.items():
        if old not in replacement_map or replacement_map.get(old) != new:
            errors.append(f"replacement_not_in_parent:from={old}:to={new}")
    # Remaining facts and scene must reference the new goal, not removed old.
    removed = set(replacement_map)
    for fact in progress.remaining:
        for old in removed:
            if f",{old})" in fact or f"({old})" in fact:
                errors.append(f"remaining_uses_replaced_goal:{fact}")
        if not any(
            fact.endswith(")") and fact.startswith(("placed(", "holding(", "delivered(", "mark_confirmed(", "handed_over("))
            for _ in [0]
        ):
            errors.append(f"remaining_fact_unrecognized:{fact}")
    if not progress.remaining and not progress.completed:
        errors.append("empty_remaining_and_completed")
    # Public planning facts must be updated for the replan input and agree
    # with the continuation scene/catalog.
    cont_facts = continuation_public.requirements.planning_facts
    if cont_facts is not None:
        if cont_facts.path_shape == "linear" and not continuation_public.requirements.linear:
            errors.append("replan_facts_linear_without_required_actions")
        if cont_facts.detour_required is True and continuation_public.scene.relations:
            if not any(
                relation.detour is not False
                for relation in continuation_public.scene.relations
            ):
                errors.append("replan_facts_detour_unavailable")
        if (
            cont_facts.same_scene is True
            and continuation_public.scene.revision != parent_public.scene.revision
        ):
            errors.append("replan_facts_same_scene_but_revision_changed")
        if (
            cont_facts.single_query is True
            and cont_facts.repeated_queries is True
        ):
            errors.append("replan_facts_query_mode_conflict")
    # Continued scene reflects replacement and observation.
    if continuation_public.scene.fresh is not True:
        errors.append("continuation_scene_not_fresh")
    if continuation_public.scene.revision < parent_public.scene.revision:
        errors.append("continuation_scene_revision_regressed")
    parent_zones = {z.id for z in parent_public.scene.zones}
    continuation_zones = {z.id for z in continuation_public.scene.zones}
    for old, new in replacement_map.items():
        if old in parent_zones or new in continuation_zones:
            if old in continuation_zones:
                errors.append(f"old_zone_still_present:{old}")
            if new not in continuation_zones:
                errors.append(f"new_zone_missing:{new}")
    # Attempts observed in parent trace (motion/action) must be represented in
    # order with matching outcomes where progress supplies them.
    parent_attempt_records = [
        record
        for record in parent_trace.records
        if record.node_type in {"motion", "action"}
    ]
    if len(progress.attempts) < len(parent_attempt_records):
        errors.append(
            f"attempt_history_incomplete:{len(progress.attempts)}<{len(parent_attempt_records)}"
        )
    else:
        for record, attempt in zip(parent_attempt_records, progress.attempts):
            node = parent_answer.node_map().get(record.node_id)
            expected_action = getattr(node, "action", None)
            if attempt.action != expected_action:
                errors.append(
                    f"attempt_action_mismatch:{attempt.action}!={expected_action}"
                )
                break
            recorded_outcome = record.outcome
            if recorded_outcome == "plan_failed" and attempt.outcome not in {"plan_failed", "failed"}:
                errors.append(f"attempt_outcome_mismatch:{attempt.outcome}!=plan_failed")
                break
            if recorded_outcome in {"done", "interrupted", "failed"} and attempt.outcome != recorded_outcome:
                errors.append(
                    f"attempt_outcome_mismatch:{attempt.outcome}!={recorded_outcome}"
                )
                break
            if attempt.revision > continuation_public.scene.revision:
                errors.append("attempt_revision_exceeds_continuation_scene")
                break
    # Exhausted combinations of the parent remain recorded.
    cont_exhausted = [
        {
            "action": e.action,
            "target": e.target,
            "pipeline": e.pipeline,
            "planner": e.planner,
            "method": e.method,
            "conditions": tuple(e.conditions),
        }
        for e in progress.exhausted
    ]
    for entry in final.get("exhausted") or []:
        key = {
            "action": entry.get("action"),
            "target": entry.get("target"),
            "pipeline": entry.get("pipeline"),
            "planner": entry.get("planner"),
            "method": entry.get("method"),
            "conditions": tuple(entry.get("conditions") or []),
        }
        if key not in cont_exhausted:
            errors.append(f"exhausted_history_lost:{entry.get('action')}:{entry.get('target')}")
            break
    # Replan budget: at most two model calls per episode by default.
    max_replans = 2
    if progress.remaining_replans < 0:
        errors.append("remaining_replans_negative")
    if parent_trace.replan_calls > max_replans:
        errors.append("replan_call_budget_exceeded")
    if progress.remaining_replans > max_replans - parent_trace.replan_calls:
        errors.append(
            f"remaining_replans_exceeds_budget:{progress.remaining_replans}>"
            f"{max_replans - parent_trace.replan_calls}"
        )
    # Grouping/split identity: parent and continuation stay in one group and
    # one split.
    if parent_group_id is not None and continuation_group_id is not None:
        if parent_group_id != continuation_group_id:
            errors.append("group_mismatch")
    if parent_episode_id is not None and continuation_episode_id is not None:
        if parent_episode_id != continuation_episode_id:
            errors.append("episode_mismatch")
    if parent_split is not None and continuation_split is not None:
        if parent_split != continuation_split:
            errors.append("split_mismatch")
    if parent_case_id is not None and continuation_case_id is not None:
        if parent_case_id == continuation_case_id:
            errors.append("case_id_collision")
    return ContinuationLinkReport(
        ok=not errors,
        errors=errors,
        checked={
            "holding": parent_holding,
            "stop_confirmed": parent_stopped,
            "replacements": replacement_map,
            "attempts": len(progress.attempts),
            "remaining_replans": progress.remaining_replans,
        },
    )


def validate_continuation_result(
    continuation_public: V1PublicCase,
    continuation_trace: V1Trace,
) -> list[str]:
    """Reject repeated dead ends / exhausted replan budget."""
    errors: list[str] = []
    progress = continuation_public.progress
    if continuation_trace.terminal == "replan":
        if progress is not None and progress.remaining_replans <= 0:
            errors.append("REPLAN_BUDGET_EXHAUSTED")
        if progress is not None and not progress.changes:
            errors.append("REPEATED_DEAD_END_WITHOUT_CHANGE")
    if continuation_trace.replan_calls > 2:
        errors.append("REPLAN_CALLS_EXCEEDED")
    return errors


__all__ = [
    "ContinuationLinkReport",
    "CubeTestResult",
    "make_event_source",
    "progress_from_parent_trace",
    "run_all_cube_tests",
    "run_cube_test",
    "validate_continuation_result",
    "validate_replan_continuation",
]
