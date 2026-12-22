from __future__ import annotations

from typing import Any

from sg2_support import (
    base_answer,
    base_public,
    catalog,
    parse_and_compile,
    plan_stage,
    standard_bindings,
)

from qwen_sg.sg2_compile import GoalBindings
from qwen_sg.sg2_runtime import (
    Sg2Event,
    Sg2Permissions,
    Sg2Scenario,
    Sg2TrajectoryCheck,
    Sg2TrajectoryState,
)


def compile_plan_only(
    steps: list[dict[str, Any]] | None = None,
    *,
    public: dict[str, Any] | None = None,
    bindings: GoalBindings | None = None,
    result: str | None = None,
    on_idle: dict[str, Any] | None = None,
    tasks: list[dict[str, Any]] | None = None,
):
    if result is None:
        answer = base_answer(steps=steps if steps is not None else [plan_stage()])
    else:
        answer = base_answer(
            steps=steps if steps is not None else [plan_stage()], result=result
        )
        answer["goals"] = [result]
    if on_idle is not None:
        answer["on_idle"] = on_idle
    if tasks is not None:
        answer["tasks"] = tasks
    public = public or base_public()
    return parse_and_compile(answer, public, bindings=bindings, cat=catalog())


def compile_plan_and_execute(
    steps: list[dict[str, Any]] | None = None,
    *,
    public: dict[str, Any] | None = None,
    bindings: GoalBindings | None = None,
    result: str | None = None,
    on_idle: dict[str, Any] | None = None,
    tasks: list[dict[str, Any]] | None = None,
):
    pub = base_public(
        permissions={
            "plan_only": True,
            "plan_and_execute": True,
            "execute_trajectory": False,
            "servo": False,
            "operator_reset": False,
            "stop_controls": True,
        }
    )
    if public is not None:
        pub["context"].update(public.get("context", {}))
    return compile_plan_only(
        steps,
        public=pub,
        bindings=bindings,
        result=result,
        on_idle=on_idle,
        tasks=tasks,
    )


def scenario(**overrides: Any) -> Sg2Scenario:
    data: dict[str, Any] = {
        "auto_simulate": False,
        "tick_seconds": 0.1,
    }
    data.update(overrides)
    return Sg2Scenario.model_validate(data)


def event(**data: Any) -> Sg2Event:
    return Sg2Event.model_validate(data)


def permissions(**overrides: Any) -> Sg2Permissions:
    data: dict[str, Any] = {}
    data.update(overrides)
    return Sg2Permissions.model_validate(data)


def sequence_motion(**segment_overrides: Any) -> dict[str, Any]:
    segs: list[dict[str, Any]] = [
        {"motion": "ptp", "goal_type": "joints", "goal_ref": "pre_work", "blend": "stop"},
        {"motion": "lin", "goal_type": "pose", "goal_ref": "entry", "blend": "stop"},
        {
            "motion": "circ",
            "goal_type": "pose",
            "goal_ref": "exit",
            "blend": "stop",
            "intermediate_ref": "arc_mid",
        },
    ]
    for index, overrides in segment_overrides.items():
        segs[int(index)] = {**segs[int(index)], **overrides}
    return {
        "kind": "plan",
        "goal_type": "sequence",
        "goal_ref": "approach_cycle",
        "pipeline": "pilz",
        "planner": "SEQUENCE",
        "profile": "normal",
        "when": [],
        "segments": segs,
    }


def sequence_bindings() -> GoalBindings:
    data = standard_bindings().model_dump(mode="python")
    targets = data["targets"]
    targets["exit"] = {
        **targets["exit"],
        "circular": {
            "start": {"x": 0.4, "y": 0.1, "z": 0.3, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "end": {"x": 0.4, "y": 0.2, "z": 0.3, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "intermediate": {
                "x": 0.45,
                "y": 0.15,
                "z": 0.3,
                "a": 0,
                "b": 0,
                "c": 0,
                "frame_id": "base_link",
            },
            "frame_id": "base_link",
        },
    }
    return GoalBindings.model_validate(data)


def trajectory_public(**context_overrides: Any) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for version in ("v1", "v2", "v3"):
        checks[version] = {
            "version": version,
            "structure_ok": True,
            "time_ok": True,
            "limits_ok": True,
            "collisions_free": True,
            "start_ok": True,
            "validated": True,
            "revision": 1,
            "epoch": 1,
            "tool_fingerprint": "gripper-fp-1",
            "motion_epoch": 2,
            "freshness_s": 0.0,
            "ttl_s": 1.0,
        }
    context: dict[str, Any] = {
        "trajectories": {"seam_path": {"version": "v1", "checks": checks}},
        "permissions": {
            "plan_only": True,
            "plan_and_execute": False,
            "execute_trajectory": True,
            "servo": False,
            "operator_reset": False,
            "stop_controls": True,
        },
    }
    for key, value in context_overrides.items():
        if key == "permissions":
            context["permissions"].update(value)
        else:
            context[key] = value
    return base_public(**context)


def trajectory_state(
    resource_id: str = "seam_path",
    *,
    version: str = "v1",
    trusted: bool = True,
    imported: bool = True,
    check: Sg2TrajectoryCheck | None = None,
    returned_versions: dict[str, str] | None = None,
    formats: list[str] | None = None,
) -> Sg2TrajectoryState:
    return Sg2TrajectoryState(
        resource_id=resource_id,
        version=version,
        trusted=trusted,
        imported=imported,
        formats=formats or ["json", "csv"],
        check=check,
        returned_versions=returned_versions or {},
    )


def fresh_trajectory_check(
    *,
    version: str = "v1",
    revision: int = 0,
    epoch: int = 1,
    motion_epoch: int = 0,
    tool_fingerprint: str = "tool-fp-1",
    freshness_s: float = 0.0,
    ttl_s: float = 1.0,
    **flags: bool,
) -> Sg2TrajectoryCheck:
    data: dict[str, Any] = {
        "version": version,
        "revision": revision,
        "epoch": epoch,
        "motion_epoch": motion_epoch,
        "tool_fingerprint": tool_fingerprint,
        "freshness_s": freshness_s,
        "ttl_s": ttl_s,
    }
    data.update(flags)
    return Sg2TrajectoryCheck.model_validate(data)


def handover_program(**overrides: Any):
    steps = [
        {"action": "wait_for_receiver", "target": "operator", "motion": None, "params": {}}
    ]
    return compile_plan_only(
        steps=steps,
        result="receiver_ready(operator)",
        on_idle=overrides.pop("on_idle", {"wait_ticks": 3, "then": "replan"}),
        tasks=overrides.pop("tasks", None),
        **overrides,
    )


def fixed_program(action: str, target: str, result: str, **overrides: Any):
    steps = [{"action": action, "target": target, "motion": None, "params": {}}]
    return compile_plan_only(
        steps=steps,
        result=result,
        on_idle=overrides.pop("on_idle", {"wait_ticks": 3, "then": "replan"}),
        **overrides,
    )
