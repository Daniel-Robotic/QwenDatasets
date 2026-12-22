"""Autonomous event-driven runtime for the sg-2 contract.

The runtime consumes a compiled :class:`~qwen_sg.sg2_compile.Sg2Program`
(including its typed intents) and synthetic events.  It does not talk to ROS,
MoveIt, Webots or any hardware and never derives physical feasibility: the
trace always carries ``physical_feasibility: not_evaluated``.

The model separates acceptance (HTTP-like ``202``), planning, saving a plan
version, execution and result confirmation.  ``plan_only`` plans never move
the robot or confirm assembly goals.  Stops, resets, Servo streams, trajectory
checks, scene/tool changes and link loss are handled as explicit typed
state-machine phases, with snapshots supporting safe resumption.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from qwen_sg.models import StrictModel
from qwen_sg.predicates import PredicateError, parse_predicate
from qwen_sg.sg2_compile import (
    MotionIntent,
    SegmentIntent,
    Sg2Program,
    Sg2StagePlan,
    Sg2TaskPlan,
    select_motion_branch,
)

_CONFIRMED_POSE = [0.4, 0.0, 0.5, 0.0, 0.0, 0.0]
_TERMINAL_TASK_STATUSES = {
    "completed",
    "planned",
    "suspended",
    "canceled",
    "blocked",
    "clarification_required",
    "failed",
    "uncertain",
    "stopped",
    "interrupted",
}


def _canonical_fact_name(name: str) -> str:
    text = str(name).strip()
    if not text:
        raise ValueError("fact name must not be empty")
    try:
        return parse_predicate(text).canonical()
    except PredicateError:
        pass
    if "(" in text:
        return text
    if text.replace("_", "").isalnum():
        return f"{text}()"
    return text


def _canonical_goal(text: str) -> str:
    try:
        return parse_predicate(text).canonical()
    except PredicateError:
        return text


def _pose_equal(a: list[float] | None, b: list[float] | None, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is b
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b, strict=True))


# ---------------------------------------------------------------------------
# Scenario and event inputs
# ---------------------------------------------------------------------------


class Sg2Permissions(StrictModel):
    plan_only: bool = True
    plan_and_execute: bool = False
    execute_trajectory: bool = False
    servo: bool = False
    operator_reset: bool = False
    stop_controls: bool = True


class Sg2Fact(StrictModel):
    name: str
    category: str = "state"
    value: bool | int | float | str = True
    source: str = "simulator"
    freshness_s: float = 0.0
    ttl_s: float = 1.0
    available: bool = True
    reliability: Literal["confirmed", "reported", "unverified"] = "confirmed"
    observed_at_s: float = 0.0

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return _canonical_fact_name(value)

    @model_validator(mode="after")
    def _non_negative(self) -> Sg2Fact:
        if self.freshness_s < 0 or self.ttl_s <= 0:
            raise ValueError("fact freshness/ttl must be non-negative and ttl positive")
        return self

    def age_at(self, now_s: float) -> float:
        return self.freshness_s + max(0.0, now_s - self.observed_at_s)

    def is_fresh(self, now_s: float) -> bool:
        return self.available and self.age_at(now_s) <= self.ttl_s


class Sg2ObjectState(StrictModel):
    id: str
    type: str | None = None
    attached_to: str | None = None
    binding_epoch: int = 1
    stale_binding: bool = False


class Sg2TrajectoryCheck(StrictModel):
    version: str = "v1"
    structure_ok: bool = True
    time_ok: bool = True
    limits_ok: bool = True
    collisions_free: bool = True
    start_ok: bool = True
    validated: bool = True
    revision: int = 0
    epoch: int = 1
    tool_fingerprint: str | None = "tool-fp-1"
    motion_epoch: int = 0
    freshness_s: float = 0.0
    ttl_s: float = 1.0

    @field_validator("version")
    @classmethod
    def _version(cls, value: str) -> str:
        if not value or not value.startswith("v"):
            raise ValueError("trajectory version must look like v1")
        return value

    @field_validator("freshness_s", "ttl_s")
    @classmethod
    def _bounds(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("non-finite trajectory freshness")
        return value


class Sg2TrajectoryState(StrictModel):
    resource_id: str
    version: str = "v1"
    trusted: bool = True
    imported: bool = True
    formats: list[str] = Field(default_factory=lambda: ["json", "csv"])
    check: Sg2TrajectoryCheck | None = None
    returned_versions: dict[str, str] = Field(default_factory=dict)
    check_updated_at_s: float = 0.0


class Sg2ServoState(StrictModel):
    active: bool = False
    stream_id: str | None = None
    last_sequence: int = 0
    last_update_tick: int = 0
    last_freshness_s: float = 0.0
    ttl_s: float = 0.5
    timeout_s: float = 0.5
    stop_requested: bool = False
    reconcile_required: bool = False


class Sg2World(StrictModel):
    world_epoch: int = 1
    revision: int = 0
    motion_epoch: int = 0
    robot_status: str = "IDLE"
    locked: bool = False
    fault: bool = False
    protective_stop: bool = False
    controllers_ok: bool = True
    at_rest: bool = True
    cause_cleared: bool = True
    tool: str | None = None
    tool_fingerprint: str | None = "tool-fp-1"
    holding: str | None = None
    measured_pose: list[float] | None = None
    commanded_pose: list[float] | None = None
    achieved: list[str] = Field(default_factory=list)
    delivered: list[str] = Field(default_factory=list)
    objects: dict[str, Sg2ObjectState] = Field(default_factory=dict)
    named_positions: dict[str, bool] = Field(default_factory=dict)
    facts: dict[str, Sg2Fact] = Field(default_factory=dict)
    trajectories: dict[str, Sg2TrajectoryState] = Field(default_factory=dict)
    sim_mode: Literal["running", "paused"] = "running"
    speed: float = 1.0
    camera_enabled: bool = True


class Sg2Scenario(StrictModel):
    auto_simulate: bool = True
    tick_seconds: float = 0.1
    facts: dict[str, Any] = Field(default_factory=dict)
    world_epoch: int = 1
    revision: int = 0
    motion_epoch: int = 0
    robot_status: str = "IDLE"
    locked: bool = False
    fault: bool = False
    controllers_ok: bool = True
    at_rest: bool = True
    cause_cleared: bool = True
    protective_stop: bool = False
    tool: str | None = None
    tool_fingerprint: str = "tool-fp-1"
    holding: str | None = None
    permissions: Sg2Permissions = Field(default_factory=Sg2Permissions)
    trajectories: dict[str, Sg2TrajectoryState] = Field(default_factory=dict)
    servo_stream_id: str | None = "stream_1"
    stage_goals: dict[str, Literal["plan", "compare", "move"]] = Field(default_factory=dict)
    comparison_failures: list[str] = Field(default_factory=list)
    planning_failures: list[str] = Field(default_factory=list)

    @field_validator("tick_seconds")
    @classmethod
    def _tick_seconds(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("tick_seconds must be positive")
        return value


class Sg2Event(StrictModel):
    at: int | str = 0
    kind: str
    task_id: str | None = None
    stage_index: int | None = None
    plan_id: str | None = None
    plan_version: int | None = None
    trajectory_id: str | None = None
    trajectory_version: str | None = None
    action: str | None = None
    target: str | None = None
    object_id: str | None = None
    attached_to: str | None = None
    success: bool | None = None
    granted: bool | None = None
    reason: str | None = None
    request_id: str | None = None
    stream_id: str | None = None
    sequence: int | None = None
    timeout_s: float | int | None = None
    ttl_s: float | int | None = None
    freshness_s: float | int | None = None
    revision: int | None = None
    epoch: int | None = None
    motion_epoch: int | None = None
    tool_fingerprint: str | None = None
    tool: str | None = None
    stop_confirmed: bool | None = None
    stop_phase: str | None = None
    robot_status: str | None = None
    locked: bool | None = None
    operator: bool | None = None
    cause_cleared: bool | None = None
    controllers_ok: bool | None = None
    at_rest: bool | None = None
    value: bool | int | float | str | None = None
    confirmed: bool | None = None
    measured_pose: list[float] | None = None
    commanded_pose: list[float] | None = None
    pose: list[float] | None = None
    consistent: bool | None = None
    source: str | None = None
    category: str | None = None
    fact_name: str | None = None
    enabled: bool | None = None
    speed: float | int | None = None
    available: bool | None = None
    structure_ok: bool | None = None
    time_ok: bool | None = None
    limits_ok: bool | None = None
    collisions_free: bool | None = None
    start_ok: bool | None = None
    validated: bool | None = None
    failed_candidates: list[str] = Field(default_factory=list)

    @field_validator("at")
    @classmethod
    def _at(cls, value: int | str) -> int | str:
        if isinstance(value, int) and not isinstance(value, bool):
            if value < 0:
                raise ValueError("event tick must be non-negative")
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError("event at must be a tick or a phase tag")
        return value

    @field_validator("kind")
    @classmethod
    def _kind(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("event kind must not be empty")
        return value

    @field_validator("measured_pose", "commanded_pose", "pose", mode="before")
    @classmethod
    def _pose(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return [float(v) for v in value]
        return value


# ---------------------------------------------------------------------------
# Runtime records, snapshots and trace models
# ---------------------------------------------------------------------------


class Sg2Acceptance(StrictModel):
    task_id: str
    accepted_code: int = 202
    accepted: bool = True


class Sg2TaskState(StrictModel):
    task_id: str
    priority: int = 0
    status: str = "new"
    accepted: bool = False
    acceptance_code: int = 0
    accepted_tick: int | None = None
    stage_index: int = 0
    attempts: int = 0
    reason: str | None = None
    plan_ids: list[str] = Field(default_factory=list)
    effects_confirmed: bool = False


class Sg2CandidateResult(StrictModel):
    pair_id: str
    status: Literal["succeeded", "failed"]
    length_m: float | None = None
    failure_reason: str | None = None


class Sg2PlanRecord(StrictModel):
    plan_id: str
    version: int = 1
    task_id: str
    stage_index: int
    action: str
    goal: str
    goal_type: str | None = None
    goal_ref: str | None = None
    pipeline: str | None = None
    planner: str | None = None
    planners: list[str] = Field(default_factory=list)
    profile: str | None = None
    segments: list[SegmentIntent] = Field(default_factory=list)
    candidates: list[Sg2CandidateResult] = Field(default_factory=list)
    comparison_complete: bool = False
    success_rate: float | None = None
    binding_status: str | None = None
    required_checks: list[str] = Field(default_factory=list)
    created_tick: int = 0
    revision: int = 0
    epoch: int = 1
    motion_epoch: int = 0
    tool_fingerprint: str | None = None
    trace_id: str = ""
    status: str = "valid"
    valid: bool = True
    trajectory_id: str | None = None
    trajectory_version: str | None = None


class Sg2Feedback(StrictModel):
    freshness_s: float
    ttl_s: float
    revision: int
    epoch: int
    motion_epoch: int
    tool_fingerprint: str | None
    measured_pose: list[float] | None = None
    commanded_pose: list[float] | None = None
    consistent: bool = True
    source: str = "measured"


class Sg2ExecutionState(StrictModel):
    task_id: str
    plan_id: str
    plan_version: int = 1
    trace_id: str = ""
    kind: str = "motion"
    trajectory_id: str | None = None
    trajectory_version: str | None = None
    sent_tick: int = 0
    revision: int = 0
    epoch: int = 1
    motion_epoch: int = 0
    tool_fingerprint: str | None = None
    state: str = "sent"
    result_success: bool | None = None
    result_received: bool = False
    feedback: Sg2Feedback | None = None


class Sg2StopRequest(StrictModel):
    request_id: str
    kind: Literal["cancel", "stop", "stop_and_lock", "servo_stop", "protective_stop"]
    reason: str
    target_task_id: str | None = None
    requested_tick: int = 0
    phase: str = "STOPPING"
    lock_required: bool = False
    reconcile_required: bool = False
    confirmed: bool = False

    @property
    def pending(self) -> bool:
        return not self.confirmed


class Sg2TraceRecord(StrictModel):
    tick: int
    time_s: float = 0.0
    trace_id: str = ""
    source: str = "runtime"
    kind: str
    decision: str | None = None
    phase: str | None = None
    task_id: str | None = None
    stage_index: int | None = None
    action: str | None = None
    planner: str | None = None
    accepted_code: int | None = None
    plan_id: str | None = None
    plan_version: int | None = None
    trajectory_id: str | None = None
    trajectory_version: str | None = None
    stream_id: str | None = None
    sequence: int | None = None
    revision: int = 0
    epoch: int = 1
    motion_epoch: int = 0
    tool_fingerprint: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class Sg2Snapshot(StrictModel):
    trace_id: str = "trace-1"
    generation: str = "trace-1"
    tick: int = 0
    time_s: float = 0.0
    world: Sg2World
    tasks: dict[str, Sg2TaskState] = Field(default_factory=dict)
    plans: list[Sg2PlanRecord] = Field(default_factory=list)
    executions: list[Sg2ExecutionState] = Field(default_factory=list)
    records: list[Sg2TraceRecord] = Field(default_factory=list)
    active_task_id: str | None = None
    active_plan_id: str | None = None
    active_plan: Sg2PlanRecord | None = None
    active_stage_index: int = 0
    stage_phase: str = "idle"
    pending_goal: str | None = None
    pending_branch: MotionIntent | None = None
    execution: Sg2ExecutionState | None = None
    stop_request: Sg2StopRequest | None = None
    stop_reason: str | None = None
    waiting_point: str | None = None
    waiting_reason: str | None = None
    servo: Sg2ServoState = Field(default_factory=Sg2ServoState)
    idle_ticks: int = 0
    replans: int = 0
    owner: str | None = None
    achieved: list[str] = Field(default_factory=list)
    revision: int = 0
    world_epoch: int = 1
    motion_epoch: int = 0
    tool: str | None = None
    tool_fingerprint: str | None = None
    plan_counter: int = 0
    stop_counter: int = 0


class Sg2Trace(StrictModel):
    version: Literal["sg-2"] = "sg-2"
    trace_id: str = "trace-1"
    ticks: int = 0
    terminal: str
    reason: str | None = None
    records: list[Sg2TraceRecord] = Field(default_factory=list)
    plans: list[Sg2PlanRecord] = Field(default_factory=list)
    executions: list[Sg2ExecutionState] = Field(default_factory=list)
    tasks: dict[str, Sg2TaskState] = Field(default_factory=dict)
    final_world: Sg2World
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


# ---------------------------------------------------------------------------
# Runtime state machine
# ---------------------------------------------------------------------------


class Sg2Runtime:
    def __init__(
        self,
        program: Sg2Program,
        scenario: Sg2Scenario | None = None,
        snapshot: Sg2Snapshot | None = None,
    ) -> None:
        self.program = program
        self.scenario = scenario or Sg2Scenario()
        self.trace_id = "trace-1"
        self.tick = 0
        self.now_s = 0.0
        self.terminal: str | None = None
        self.reason: str | None = None
        self.records: list[Sg2TraceRecord] = []
        self._events: list[Sg2Event] = []
        self._fired: list[bool] = []
        self.stage_index = 0
        self.stage_phase = "idle"
        self.active_plan: Sg2PlanRecord | None = None
        self._pending_goal: str | None = None
        self._pending_branch: MotionIntent | None = None
        self.execution: Sg2ExecutionState | None = None
        self.stop_request: Sg2StopRequest | None = None
        self.servo = Sg2ServoState()
        self.idle_ticks = 0
        self.replans = 0
        self.plan_counter = 0
        self.stop_counter = 0
        self.waiting_reason: str | None = None
        self.stop_reason: str | None = None

        if snapshot is not None:
            self._restore(snapshot)
        else:
            self.world = self._initial_world(program)
            self.tasks: dict[str, Sg2TaskState] = {
                task.id: Sg2TaskState(task_id=task.id, priority=task.priority)
                for task in program.tasks
            }
            self.task_order: list[str] = [task.id for task in program.tasks]
            self.active_task_id: str | None = None
            self.plans: list[Sg2PlanRecord] = []
            self.executions: list[Sg2ExecutionState] = []
            self.execution = None

    # ------------------------------------------------------------- init/state
    def _initial_world(self, program: Sg2Program) -> Sg2World:
        sc = self.scenario
        tool = sc.tool if sc.tool is not None else program.tool
        tool_fp = sc.tool_fingerprint
        if program.mode == "plan_and_execute" and sc.tool is None and program.tool is None:
            tool_fp = sc.tool_fingerprint
        objects = {
            getattr(obj, "id", str(obj)): Sg2ObjectState(
                id=getattr(obj, "id", str(obj)),
                type=getattr(obj, "type", None),
                binding_epoch=sc.world_epoch,
            )
            for obj in program.objects
        }
        facts: dict[str, Sg2Fact] = {}
        for raw_name, raw_value in sc.facts.items():
            name = _canonical_fact_name(raw_name)
            if isinstance(raw_value, Sg2Fact):
                fact = raw_value.model_copy(
                    update={"name": name, "observed_at_s": 0.0}
                )
            elif isinstance(raw_value, dict):
                data = dict(raw_value)
                data["name"] = name
                data.setdefault("observed_at_s", 0.0)
                fact = Sg2Fact.model_validate(data)
            else:
                fact = Sg2Fact(
                    name=name,
                    value=raw_value,
                    category=_infer_fact_category(name),
                    source="simulator",
                    observed_at_s=0.0,
                )
            facts[name] = fact
        trajectories = {
            key: value.model_copy(deep=True) if hasattr(value, "model_copy") else value
            for key, value in sc.trajectories.items()
        }
        return Sg2World(
            world_epoch=sc.world_epoch,
            revision=sc.revision,
            motion_epoch=sc.motion_epoch,
            robot_status=sc.robot_status,
            locked=sc.locked,
            fault=sc.fault,
            controllers_ok=sc.controllers_ok,
            at_rest=sc.at_rest,
            cause_cleared=sc.cause_cleared,
            protective_stop=sc.protective_stop,
            tool=tool,
            tool_fingerprint=tool_fp,
            holding=sc.holding if sc.holding is not None else program.holding,
            achieved=[],
            objects=objects,
            facts=facts,
            trajectories=trajectories,
        )

    # permissions are kept on the runtime so the serialisable world stays clean
    @property
    def permissions(self) -> Sg2Permissions:
        if not hasattr(self, "_permissions"):
            sc = self.scenario
            self._permissions = sc.permissions
            if "permissions" not in sc.model_fields_set and (
                self.program.mode == "plan_and_execute"
                and self.program.execution_authorized
            ):
                self._permissions = Sg2Permissions(
                    plan_only=False,
                    plan_and_execute=True,
                    stop_controls=True,
                )
        return self._permissions

    @permissions.setter
    def permissions(self, value: Sg2Permissions) -> None:
        self._permissions = value

    def _restore(self, snap: Sg2Snapshot) -> None:
        self.trace_id = snap.trace_id
        self.tick = snap.tick
        self.now_s = snap.time_s
        self.world = snap.world.model_copy(deep=True)
        self.tasks = {
            key: value.model_copy(deep=True) for key, value in snap.tasks.items()
        }
        self.task_order = [task.id for task in self.program.tasks]
        for task_id in self.tasks:
            if task_id not in self.task_order:
                self.task_order.append(task_id)
        self.plans = [p.model_copy(deep=True) for p in snap.plans]
        self.executions = [e.model_copy(deep=True) for e in snap.executions]
        self.records = [r.model_copy(deep=True) for r in snap.records]
        self.active_task_id = snap.active_task_id
        self.active_plan = None
        if snap.active_plan is not None:
            self.active_plan = snap.active_plan.model_copy(deep=True)
        elif snap.active_plan_id is not None:
            self.active_plan = next(
                (p for p in self.plans if p.plan_id == snap.active_plan_id), None
            )
        self.stage_index = snap.active_stage_index
        self.stage_phase = snap.stage_phase
        self._pending_goal = snap.pending_goal
        self._pending_branch = (
            snap.pending_branch.model_copy(deep=True)
            if snap.pending_branch is not None
            else None
        )
        self.execution = (
            snap.execution.model_copy(deep=True) if snap.execution is not None else None
        )
        self.stop_request = (
            snap.stop_request.model_copy(deep=True)
            if snap.stop_request is not None
            else None
        )
        self.stop_reason = snap.stop_reason
        self.waiting_reason = snap.waiting_reason
        self.servo = snap.servo.model_copy(deep=True)
        self.idle_ticks = snap.idle_ticks
        self.replans = snap.replans
        self.plan_counter = snap.plan_counter
        self.stop_counter = snap.stop_counter
        self.terminal = None
        self.reason = None
        self._permissions = self.scenario.permissions
        if "permissions" not in self.scenario.model_fields_set and (
            self.program.mode == "plan_and_execute" and self.program.execution_authorized
        ):
            self._permissions = Sg2Permissions(
                plan_only=False,
                plan_and_execute=True,
                stop_controls=True,
            )

    def enqueue_events(self, events: list[Sg2Event | dict[str, Any]]) -> None:
        for item in events:
            event = item if isinstance(item, Sg2Event) else Sg2Event.model_validate(item)
            self._events.append(event)
            self._fired.append(False)

    # --------------------------------------------------------------- helpers
    def _record(
        self,
        kind: str,
        *,
        decision: str | None = None,
        phase: str | None = None,
        task_id: str | None = None,
        stage_index: int | None = None,
        action: str | None = None,
        planner: str | None = None,
        accepted_code: int | None = None,
        plan_id: str | None = None,
        plan_version: int | None = None,
        trajectory_id: str | None = None,
        trajectory_version: str | None = None,
        stream_id: str | None = None,
        sequence: int | None = None,
        source: str = "runtime",
        details: dict[str, Any] | None = None,
        reason: str | None = None,
    ) -> Sg2TraceRecord:
        details_out = dict(details or {})
        if reason is not None and "reason" not in details_out:
            details_out["reason"] = reason
        rec = Sg2TraceRecord(
            tick=self.tick,
            time_s=self.now_s,
            trace_id=self.trace_id,
            source=source,
            kind=kind,
            decision=decision or kind,
            phase=phase if phase is not None else self.stage_phase,
            task_id=task_id if task_id is not None else self.active_task_id,
            stage_index=stage_index if stage_index is not None else self.stage_index,
            action=action,
            planner=planner,
            accepted_code=accepted_code,
            plan_id=plan_id,
            plan_version=plan_version,
            trajectory_id=trajectory_id,
            trajectory_version=trajectory_version,
            stream_id=stream_id,
            sequence=sequence,
            revision=self.world.revision,
            epoch=self.world.world_epoch,
            motion_epoch=self.world.motion_epoch,
            tool_fingerprint=self.world.tool_fingerprint,
            details=details_out,
        )
        self.records.append(rec)
        return rec

    def _emit(self, tag: str) -> None:
        self._fire_events(tag)

    def _fire_events(self, at_value: int | str) -> None:
        while True:
            idx = next(
                (
                    i
                    for i, ev in enumerate(self._events)
                    if not self._fired[i] and ev.at == at_value
                ),
                None,
            )
            if idx is None:
                return
            self._fired[idx] = True
            self._dispatch_event(self._events[idx])

    # current task/stage helpers
    @property
    def active_task(self) -> Sg2TaskPlan | None:
        if self.active_task_id is None:
            return None
        return next(
            (t for t in self.program.tasks if t.id == self.active_task_id), None
        )

    @property
    def active_task_state(self) -> Sg2TaskState | None:
        if self.active_task_id is None:
            return None
        return self.tasks.get(self.active_task_id)

    @property
    def active_stage(self) -> Sg2StagePlan | None:
        task = self.active_task
        if task is None:
            return None
        if self.stage_index < 0 or self.stage_index >= len(task.stages):
            return None
        return task.stages[self.stage_index]

    def final_goal_achieved(self, goal: str) -> bool:
        canonical = _canonical_goal(goal)
        return canonical in { _canonical_goal(g) for g in self.world.achieved }

    def truth(self, expression: str) -> bool | Literal["unknown"]:
        try:
            call = parse_predicate(expression)
            key = call.canonical()
        except PredicateError:
            call = None
            key = _canonical_fact_name(expression)
        if call is not None and call.name == "gripper_empty":
            if self.world.holding == "unknown":
                return "unknown"
            return self.world.holding is None
        if call is not None and call.name == "holding" and len(call.args) == 1:
            obj = call.args[0].value
            if self.world.holding == "unknown":
                return "unknown"
            return self.world.holding == obj
        fact = self.world.facts.get(key)
        if fact is None or not fact.is_fresh(self.now_s):
            return "unknown"
        if isinstance(fact.value, bool):
            return fact.value
        if fact.value in {"unknown", "ambiguous"}:
            return "unknown"
        if fact.value in {"true", "1"}:
            return True
        if fact.value in {"false", "0"}:
            return False
        return "unknown"

    def _all_true(self, expressions: list[str]) -> bool:
        return all(self.truth(expr) is True for expr in expressions)

    def _fact_truth(self, name: str) -> Literal["true", "false", "unknown", "ambiguous", "blocked"]:
        key = _canonical_fact_name(name)
        fact = self.world.facts.get(key)
        if fact is None:
            return "unknown"
        if not fact.available:
            return "blocked"
        if not fact.is_fresh(self.now_s):
            return "unknown"
        if isinstance(fact.value, bool):
            return "true" if fact.value else "false"
        if fact.value == "ambiguous":
            return "ambiguous"
        if fact.value == "unknown":
            return "unknown"
        if fact.value in {"true", "1"}:
            return "true"
        if fact.value in {"false", "0"}:
            return "false"
        return "unknown"

    def _set_fact(
        self,
        name: str,
        value: bool | float | str,
        *,
        category: str | None = None,
        source: str = "controller",
        freshness_s: float = 0.0,
        ttl_s: float = 1.0,
        available: bool = True,
        reliability: Literal["confirmed", "reported", "unverified"] = "confirmed",
    ) -> Sg2Fact:
        key = _canonical_fact_name(name)
        fact = Sg2Fact(
            name=key,
            category=category or _infer_fact_category(key),
            value=value,
            source=source,
            freshness_s=float(freshness_s),
            ttl_s=float(ttl_s),
            available=available,
            reliability=reliability,
            observed_at_s=self.now_s,
        )
        self.world.facts[key] = fact
        return fact

    def _stage_goal(self, task_id: str, stage_index: int, stage: Sg2StagePlan) -> str:
        override = self.scenario.stage_goals.get(f"{task_id}:{stage_index}")
        if override is not None:
            return override
        if stage.intent.mode == "compare" and stage.motion:
            return "compare"
        if stage.action == "plan" or stage.action.startswith("plan_"):
            return "plan"
        return "move"

    def _retry_forbidden(self, reason: str = "uncertain_reconciliation_pending") -> None:
        self._record(
            "retry_forbidden",
            reason=reason,
            details={"reason": reason},
        )

    # -------------------------------------------------------------- public API
    def accept_task(self, task_id: str) -> Sg2Acceptance:
        task_plan = next((t for t in self.program.tasks if t.id == task_id), None)
        if task_plan is None:
            raise ValueError(f"unknown task {task_id!r}")
        state = self.tasks.get(task_id)
        if state is None:
            state = Sg2TaskState(task_id=task_id, priority=task_plan.priority)
            self.tasks[task_id] = state
        if state.accepted:
            return Sg2Acceptance(task_id=task_id, accepted_code=state.acceptance_code)
        state.accepted = True
        state.acceptance_code = 202
        state.accepted_tick = self.tick
        state.status = "accepted"
        self._record(
            "task_accepted",
            task_id=task_id,
            stage_index=None,
            accepted_code=202,
            phase="accepted",
            details={"effects_applied": False},
        )
        return Sg2Acceptance(task_id=task_id, accepted_code=202)

    def _accept_new_tasks(self) -> None:
        for task in self.program.tasks:
            state = self.tasks.get(task.id)
            if state is not None and not state.accepted:
                self.accept_task(task.id)

    def tick_once(self) -> None:
        if self.terminal is not None:
            return
        self.tick += 1
        self.now_s = self.tick * self.scenario.tick_seconds
        self._accept_new_tasks()
        self._fire_events(self.tick)
        if self.terminal is not None:
            return
        self._check_servo_ttl()
        if self.terminal is not None:
            return
        if self.world.sim_mode == "paused":
            return
        if self.stop_request is not None and not self.stop_request.confirmed:
            return
        if self.execution is not None and self.execution.state == "uncertain":
            return
        if (self.servo.active or self.servo.reconcile_required) and not self._current_stage_is_servo():
            return
        self._step_loop()

    def _current_stage_is_servo(self) -> bool:
        if self.active_task_id is None:
            return False
        stage = self.active_stage
        return stage is not None and stage.category == "servo"

    def _step_loop(self) -> None:
        guard = 0
        while self.terminal is None and guard < 200:
            guard += 1
            if self.stop_request is not None and not self.stop_request.confirmed:
                return
            if self.execution is not None and self.execution.state == "uncertain":
                return
            if self.servo.active and not self._current_stage_is_servo():
                return
            if self.world.holding == "unknown":
                self._fail_task("ownership_unknown", status="operator_required")
                return
            if self.active_task_id is None:
                if not self._select_task():
                    self._finish_or_idle()
                continue
            progressed = self._advance_active_stage()
            if self.terminal is not None:
                return
            if not progressed:
                self._handle_idle()
                return

    def _select_task(self) -> bool:
        candidates: list[tuple[int, int, Sg2TaskPlan]] = []
        for order, task in enumerate(self.program.tasks):
            state = self.tasks.get(task.id)
            if state is None or state.status not in {"accepted"}:
                continue
            if state.status in _TERMINAL_TASK_STATUSES:
                continue
            if _canonical_goal(task.result) in {
                _canonical_goal(g) for g in self.world.achieved
            }:
                state.status = "completed"
                continue
            if any(
                dep not in self.tasks
                or self.tasks[dep].status not in {"completed", "planned"}
                for dep in task.after
            ):
                continue
            if not self._all_true(task.when):
                continue
            candidates.append((task.priority, order, task))
        if not candidates:
            return False
        candidates.sort(key=lambda item: (item[0], item[1]))
        task = candidates[0][2]
        state = self.tasks[task.id]
        state.status = "active"
        state.attempts += 1
        self.active_task_id = task.id
        self.stage_index = state.stage_index
        self.stage_phase = "stage_start"
        self._pending_goal = None
        self._pending_branch = None
        self.active_plan = None
        self.execution = None
        self.waiting_reason = None
        self.idle_ticks = 0
        self._record(
            "task_selected",
            task_id=task.id,
            stage_index=self.stage_index,
            details={"priority": task.priority, "attempt": state.attempts},
        )
        return True

    def _finish_or_idle(self) -> None:
        active_states = [
            st
            for st in self.tasks.values()
            if st.status not in _TERMINAL_TASK_STATUSES and st.status != "new"
        ]
        if not active_states:
            goals = {_canonical_goal(g) for g in self.program.goals}
            achieved = {_canonical_goal(g) for g in self.world.achieved}
            if goals.issubset(achieved):
                self.terminal = "completed"
                self.reason = "completed"
                self._record("run_completed", reason="completed")
                return
            if any(st.status == "planned" for st in self.tasks.values()):
                self.terminal = "planned"
                self.reason = "planned_only"
                self._record("run_planned", reason="planned_only")
                return
            if any(st.status == "suspended" for st in self.tasks.values()):
                reason = next(
                    (st.reason for st in self.tasks.values() if st.status == "suspended"),
                    "suspended",
                )
                self.terminal = "suspended"
                self.reason = reason
                return
            if any(st.status == "blocked" for st in self.tasks.values()):
                reason = next(
                    (st.reason for st in self.tasks.values() if st.status == "blocked"),
                    "blocked",
                )
                self.terminal = "blocked"
                self.reason = reason
                return
            if any(
                st.status == "clarification_required" for st in self.tasks.values()
            ):
                self.terminal = "clarification_required"
                self.reason = "clarification_required"
                return
            if self.tasks and all(st.status == "canceled" for st in self.tasks.values()):
                self.terminal = "canceled"
                self.reason = "canceled"
                return
        self._handle_idle()

    def _handle_idle(self) -> None:
        self.idle_ticks += 1
        waiting_reason = self.waiting_reason or self.stage_phase
        self._record(
            "waiting",
            phase=self.stage_phase,
            details={
                "waiting_reason": waiting_reason,
                "idle_ticks": self.idle_ticks,
                "wait_ticks": self.program.on_idle.wait_ticks,
            },
        )
        if self.idle_ticks >= self.program.on_idle.wait_ticks:
            self._record(
                "on_idle_applied",
                details={
                    "then": self.program.on_idle.then,
                    "wait_ticks": self.program.on_idle.wait_ticks,
                },
            )
            if self.active_task_id is not None:
                st = self.tasks.get(self.active_task_id)
                if st is not None and st.status not in _TERMINAL_TASK_STATUSES:
                    st.status = "interrupted"
                    st.reason = f"on_idle_{self.program.on_idle.then}"
            if self.program.on_idle.then == "replan":
                if self.replans >= 2:
                    self.terminal = "operator_required"
                    self.reason = "replan_limit"
                else:
                    self.replans += 1
                    self.terminal = "replan_required"
                    self.reason = "on_idle_replan"
            else:
                self.terminal = "operator_required"
                self.reason = "on_idle_operator"
            self.active_task_id = None
            self.stage_phase = "idle"

    # -------------------------------------------------------------- stages
    def _advance_active_stage(self) -> bool:
        if self.active_task_id is None:
            return False
        if self.stage_phase == "stage_start":
            return self._start_stage()
        if self.stage_phase == "planning" and self._pending_branch is not None:
            self._complete_planning(True)
            return True
        if self.stage_phase in {
            "waiting_execution",
            "executing",
            "waiting_confirmation",
            "waiting_uncertainty",
            "waiting_trajectory_check",
        }:
            if self.stage_phase == "waiting_execution":
                return self._maybe_auto_permission()
            if self.stage_phase == "executing":
                return self._maybe_auto_execution()
            return False
        return False

    def _start_stage(self) -> bool:
        stage = self.active_stage
        if stage is None:
            return False
        self._emit(f"before:{stage.action}")
        if self.terminal is not None:
            return True
        category = stage.category
        if category == "control":
            return self._start_control_stage(stage)
        if category == "trajectory":
            return self._start_trajectory_stage(stage)
        if category == "servo":
            return self._start_servo_stage(stage)
        if category == "motion":
            return self._start_motion_stage(stage)
        return self._start_fixed_stage(stage)

    def _start_motion_stage(self, stage: Sg2StagePlan) -> bool:
        task = self.active_task
        assert task is not None
        assert self.active_task_id is not None
        prereq = self._assess_fixed_prerequisites(stage.action, stage.target)
        if prereq == "blocked":
            self._handle_stage_failure("grasp_required", status_override="blocked")
            return True
        if prereq == "clarification":
            self._handle_stage_failure(
                "ambiguous_confirmation", status_override="clarification_required"
            )
            return True
        if prereq == "temporary":
            self.stage_phase = "waiting_uncertainty"
            self.waiting_reason = "grasp_confirmation_pending"
            self._record(
                "fixed_waiting",
                action=stage.action,
                details={"reason": self.waiting_reason, "outcome": prereq},
            )
            self._emit("waiting")
            return True
        goal = self._stage_goal(self.active_task_id, self.stage_index, stage)
        if goal != "compare" and any(m.kind == "parallel" for m in stage.motion):
            self._record(
                "stage_failed",
                action=stage.action,
                reason="parallel_only_for_compare",
                details={"reason": "parallel_only_for_compare"},
            )
            self._handle_stage_failure("parallel_only_for_compare")
            return True
        if goal == "compare":
            if not stage.motion:
                self._handle_stage_failure("no_feasible_branch")
                return True
            selected = next(
                (
                    m
                    for m in stage.motion
                    if self._all_true(m.canonical_when)
                ),
                None,
            )
            if selected is None:
                self._record(
                    "stage_failed",
                    action=stage.action,
                    reason="no_feasible_branch",
                    details={"reason": "no_feasible_branch", "goal": goal},
                )
                self._handle_stage_failure("no_feasible_branch")
                return True
            if selected.kind != "parallel":
                self._record(
                    "stage_failed",
                    action=stage.action,
                    reason="compare_requires_parallel",
                )
                self._handle_stage_failure("compare_requires_parallel")
                return True
        else:
            selected = select_motion_branch(
                stage.motion, lambda condition: self.truth(condition)
            )
            if selected is None or selected.kind != "plan":
                self._record(
                    "stage_failed",
                    action=stage.action,
                    reason="no_feasible_branch",
                    details={"reason": "no_feasible_branch", "goal": goal},
                )
                self._handle_stage_failure("no_feasible_branch")
                return True
        self._pending_goal = goal
        self._pending_branch = selected
        self.stage_phase = "planning"
        self.waiting_reason = "planning"
        planner = (
            selected.planner
            if selected.kind == "plan"
            else ",".join(selected.planners)
        )
        self._record(
            "planning_started",
            action=stage.action,
            planner=selected.planner if selected.kind == "plan" else None,
            details={
                "goal": goal,
                "goal_type": selected.goal_type,
                "goal_ref": selected.goal_ref,
                "pipeline": selected.pipeline,
                "planner": planner,
                "planners": list(selected.planners),
                "profile": selected.profile,
                "conditions": list(selected.canonical_when),
            },
        )
        self._emit(f"planning:{stage.action}")
        self._emit("planning")
        if self.terminal is not None:
            return True
        if self.stage_phase == "planning" and self._pending_branch is not None:
            if f"{self.active_task_id}:{self.stage_index}" in self.scenario.planning_failures:
                self._complete_planning(False, reason="planning_failed")
            else:
                self._complete_planning(True)
        return True

    def _complete_planning(
        self,
        success: bool,
        *,
        reason: str | None = None,
        failed_candidates: list[str] | None = None,
    ) -> None:
        if self._pending_branch is None or self._pending_goal is None:
            return
        stage = self.active_stage
        task = self.active_task
        assert stage is not None and task is not None
        branch = self._pending_branch
        goal = self._pending_goal
        self._pending_branch = None
        self._pending_goal = None
        if not success:
            self.stage_phase = "stage_start"
            self.waiting_reason = None
            self._record(
                "planning_failed",
                action=stage.action,
                reason=reason or "planning_failed",
                details={"reason": reason or "planning_failed"},
            )
            self._handle_stage_failure(reason or "planning_failed")
            return
        self.plan_counter += 1
        plan_id = f"plan-{self.plan_counter}"
        candidates: list[Sg2CandidateResult] = []
        comparison_complete = False
        success_rate: float | None = None
        if goal == "compare":
            failures = set(
                failed_candidates
                if failed_candidates is not None
                else self.scenario.comparison_failures
            )
            for index, pair_id in enumerate(branch.planners):
                if pair_id in failures:
                    candidates.append(
                        Sg2CandidateResult(
                            pair_id=pair_id,
                            status="failed",
                            length_m=None,
                            failure_reason="planning_failed",
                        )
                    )
                else:
                    candidates.append(
                        Sg2CandidateResult(
                            pair_id=pair_id,
                            status="succeeded",
                            length_m=0.4 + 0.1 * index,
                        )
                    )
            comparison_complete = True
            success_rate = (
                sum(1 for c in candidates if c.status == "succeeded") / len(candidates)
                if candidates
                else 0.0
            )
        plan = Sg2PlanRecord(
            plan_id=plan_id,
            version=1,
            task_id=task.id,
            stage_index=self.stage_index,
            action=stage.action,
            goal=goal,
            goal_type=branch.goal_type,
            goal_ref=branch.goal_ref,
            pipeline=branch.pipeline,
            planner=branch.planner,
            planners=list(branch.planners),
            profile=branch.profile,
            segments=list(branch.segments),
            candidates=candidates,
            comparison_complete=comparison_complete,
            success_rate=success_rate,
            binding_status=branch.binding_status,
            required_checks=list(branch.required_checks),
            created_tick=self.tick,
            revision=self.world.revision,
            epoch=self.world.world_epoch,
            motion_epoch=self.world.motion_epoch,
            tool_fingerprint=self.world.tool_fingerprint,
            trace_id=self.trace_id,
            status="valid",
            valid=True,
        )
        self.plans.append(plan)
        self.active_plan = plan
        state = self.tasks.get(task.id)
        if state is not None:
            state.plan_ids.append(plan.plan_id)
        self._record(
            "plan_saved",
            action=stage.action,
            planner=plan.planner,
            plan_id=plan.plan_id,
            plan_version=plan.version,
            details={
                "goal": plan.goal,
                "goal_type": plan.goal_type,
                "goal_ref": plan.goal_ref,
                "pipeline": plan.pipeline,
                "planner": plan.planner,
                "planners": plan.planners,
                "comparison_complete": plan.comparison_complete,
                "success_rate": plan.success_rate,
                "candidates": [c.model_dump(mode="json") for c in plan.candidates],
            },
        )
        self._emit("plan_saved")
        if self.terminal is not None:
            return
        if goal in {"plan", "compare"}:
            self._finish_stage(informational=True)
            return
        self.stage_phase = "waiting_execution"
        self.waiting_reason = "external_execution_permission"
        self._emit(f"waiting_execution:{stage.action}")
        self._emit("waiting_execution")
        if self.stage_phase == "waiting_execution" and self._maybe_auto_permission():
            return

    def _maybe_auto_permission(self) -> bool:
        if self.stage_phase != "waiting_execution" or self.active_plan is None:
            return False
        if (
            self.scenario.auto_simulate
            and self.program.mode == "plan_and_execute"
            and self.program.execution_authorized
        ):
            if not self._plan_is_fresh(self.active_plan):
                self._record("stale_plan", reason="plan_invalidated")
                return False
            self._start_execution(kind="motion")
            return True
        return False

    def _plan_is_fresh(self, plan: Sg2PlanRecord) -> bool:
        return (
            plan.status == "valid"
            and plan.revision == self.world.revision
            and plan.epoch == self.world.world_epoch
            and plan.motion_epoch == self.world.motion_epoch
            and plan.tool_fingerprint == self.world.tool_fingerprint
        )

    def _start_execution(self, *, kind: str) -> None:
        plan = self.active_plan
        task = self.active_task
        assert plan is not None and task is not None
        execution = Sg2ExecutionState(
            task_id=task.id,
            plan_id=plan.plan_id,
            plan_version=plan.version,
            trace_id=self.trace_id,
            kind=kind,
            trajectory_id=plan.trajectory_id,
            trajectory_version=plan.trajectory_version,
            sent_tick=self.tick,
            revision=self.world.revision,
            epoch=self.world.world_epoch,
            motion_epoch=self.world.motion_epoch,
            tool_fingerprint=self.world.tool_fingerprint,
            state="sent",
        )
        self.execution = execution
        self.executions.append(execution)
        self.stage_phase = "executing"
        self.waiting_reason = "execution_result_and_feedback"
        self.idle_ticks = 0
        action = (
            task.stages[self.stage_index].action
            if self.stage_index < len(task.stages)
            else None
        )
        self._record(
            "execution_started",
            action=action,
            plan_id=plan.plan_id,
            plan_version=plan.version,
            trajectory_id=plan.trajectory_id,
            trajectory_version=plan.trajectory_version,
            details={
                "command_sent": True,
                "kind": kind,
                "execution_trace_id": execution.trace_id,
            },
        )
        if action is not None:
            self._emit(f"execution_sent:{action}")
        self._emit("execution_sent")

    def _maybe_auto_execution(self) -> bool:
        if (
            self.stage_phase == "executing"
            and self.execution is not None
            and self.execution.state == "sent"
            and self.scenario.auto_simulate
        ):
            self._auto_complete_execution()
            return True
        return False

    def _auto_complete_execution(self) -> None:
        execution = self.execution
        if execution is None or execution.state != "sent":
            return
        pose = list(_CONFIRMED_POSE)
        self._store_result(
            Sg2Event(
                at=self.tick,
                kind="execution_result",
                task_id=execution.task_id,
                plan_id=execution.plan_id,
                plan_version=execution.plan_version,
                success=True,
                revision=execution.revision,
                epoch=execution.epoch,
                motion_epoch=execution.motion_epoch,
                tool_fingerprint=execution.tool_fingerprint,
                freshness_s=0.0,
                ttl_s=1.0,
            )
        )
        if self.execution is not None and self.execution.state == "sent":
            self._store_feedback(
                Sg2Event(
                    at=self.tick,
                    kind="feedback",
                    task_id=execution.task_id,
                    plan_id=execution.plan_id,
                    plan_version=execution.plan_version,
                    revision=execution.revision,
                    epoch=execution.epoch,
                    motion_epoch=execution.motion_epoch,
                    tool_fingerprint=execution.tool_fingerprint,
                    freshness_s=0.0,
                    ttl_s=1.0,
                    consistent=True,
                    source="measured",
                    measured_pose=pose,
                    commanded_pose=pose,
                )
            )

    # ------------------------------------------------------------ fixed stages
    def _start_fixed_stage(self, stage: Sg2StagePlan) -> bool:
        action = stage.action
        target = stage.target
        # Capture / handover prerequisites may be blocked by an unconfirmed attach.
        outcome = self._assess_fixed_prerequisites(action, target)
        if outcome == "blocked":
            self.stage_phase = "stage_start"
            self._handle_stage_failure("receiver_not_ready", status_override="blocked")
            return True
        if outcome == "clarification":
            self.stage_phase = "stage_start"
            self._handle_stage_failure(
                "ambiguous_confirmation", status_override="clarification_required"
            )
            return True
        if outcome == "temporary":
            self.stage_phase = "waiting_uncertainty"
            self.waiting_reason = "confirmation_pending"
            self._record(
                "fixed_waiting",
                action=action,
                details={"reason": self.waiting_reason, "outcome": outcome},
            )
            self._emit("waiting")
            return True
        self.stage_phase = "waiting_confirmation"
        self.waiting_reason = "action_confirmation_required"
        self.idle_ticks = 0
        self._record(
            "action_started",
            action=action,
            details={"confirmation_required": True},
        )
        self._emit(f"confirming:{action}")
        self._emit("confirming")
        if self.terminal is not None or self.stage_phase != "waiting_confirmation":
            return True
        if self.scenario.auto_simulate:
            self._simulate_fixed_confirmation(stage)
        if self.stage_phase == "waiting_confirmation":
            self._emit("waiting")
        return True

    def _assess_fixed_prerequisites(self, action: str, target: str | None) -> str:
        if action == "wait_for_receiver":
            receiver = target or self.program.receiver
            if receiver is None:
                return "blocked"
            state = self._assess_fact(f"receiver_ready({receiver})")
            if state == "ambiguous":
                return "clarification"
            return state
        if action in {"open_gripper", "confirm_handover"}:
            if target is not None:
                attached = self.world.objects.get(target)
                if (
                    attached is not None
                    and attached.attached_to is not None
                    and self.world.holding != target
                ):
                    grasp = self._assess_fact(f"grasp_confirmed({target})")
                    if grasp != "true":
                        return "blocked" if grasp in {"blocked", "false"} else (
                            "clarification" if grasp == "ambiguous" else "temporary"
                        )
            receiver = self.program.receiver
            if action in {"open_gripper", "confirm_handover"} and receiver is not None:
                state = self._assess_fact(f"receiver_ready({receiver})")
                if state != "true":
                    if state in {"blocked", "false"}:
                        return "blocked"
                    if state == "ambiguous":
                        return "clarification"
                    return "temporary"
            if action == "confirm_handover" and target is not None:
                released = self._assess_fact(f"released({target})")
                if released != "true":
                    return "blocked" if released in {"blocked", "false"} else "temporary"
            return "ok"
        if action in {"ascend", "move_to"}:
            attached_objects = [
                obj
                for obj in self.world.objects.values()
                if obj.attached_to is not None
            ]
            if attached_objects and self.world.holding is None:
                obj = attached_objects[0]
                state = self._assess_fact(f"grasp_confirmed({obj.id})")
                if state != "true":
                    if state in {"blocked", "false"}:
                        return "blocked"
                    if state == "ambiguous":
                        return "clarification"
                    return "temporary"
        return "ok"

    def _assess_fact(self, name: str) -> str:
        state = self._fact_truth(name)
        if state == "true":
            return "true"
        if state == "blocked":
            return "blocked"
        if state == "ambiguous":
            return "ambiguous"
        if state == "false":
            return "blocked"
        return "temporary"

    def _simulate_fixed_confirmation(self, stage: Sg2StagePlan) -> None:
        action = stage.action
        target = stage.target
        # Respect scenario-fixed obstructions (unknown/false/ambiguous facts).
        if action == "close_gripper" and target is not None:
            if self._fact_truth(f"grasp_confirmed({target})") in {"false", "blocked", "ambiguous"}:
                return
            self._apply_fixed_effect("close_gripper", target)
        elif action == "wait_for_receiver":
            receiver = target or self.program.receiver
            if receiver is None:
                return
            if self._fact_truth(f"receiver_ready({receiver})") in {"false", "blocked", "ambiguous"}:
                return
            self._set_fact(f"receiver_ready({receiver})", True, source="simulator")
            self._apply_fixed_effect("wait_for_receiver", receiver)
        elif action == "open_gripper" and target is not None:
            receiver = self.program.receiver
            if receiver is not None and self._fact_truth(f"receiver_ready({receiver})") in {
                "false",
                "blocked",
                "ambiguous",
            }:
                return
            if receiver is not None:
                self._set_fact(f"receiver_ready({receiver})", True, source="simulator")
            self._apply_fixed_effect("open_gripper", target)
        elif action == "confirm_handover" and target is not None:
            self._apply_fixed_effect("confirm_handover", target)
        elif action == "mount_tool" and target is not None:
            self._apply_fixed_effect("mount_tool", target)
        elif action == "dismount_tool" and target is not None:
            self._apply_fixed_effect("dismount_tool", target)
        elif action == "place_on_seat" and target is not None:
            self._apply_fixed_effect("place_on_seat", target)
        elif action == "confirm_placement" and target is not None:
            self._apply_fixed_effect("confirm_placement", target)
        else:
            self._finish_stage(informational=False)

    def _apply_fixed_effect(self, action: str, target: str | None) -> None:
        stage = self.active_stage
        if stage is None:
            return
        if action == "close_gripper" and target is not None:
            self.world.holding = target
            obj = self.world.objects.get(target)
            if obj is not None:
                obj.attached_to = "gripper"
            self._set_fact(f"grasp_confirmed({target})", True, source="controller")
            self.world.revision += 1
        elif action == "wait_for_receiver":
            self._set_fact(
                f"receiver_ready({target or self.program.receiver})",
                True,
                source="controller",
            )
        elif action == "open_gripper" and target is not None:
            self.world.holding = None
            obj = self.world.objects.get(target)
            if obj is not None:
                obj.attached_to = None
            self._set_fact(f"released({target})", True, source="controller")
            self.world.revision += 1
        elif action == "confirm_handover" and target is not None:
            self._set_fact(f"delivered({target})", True, source="controller")
            if target not in self.world.delivered:
                self.world.delivered.append(target)
        elif action == "mount_tool" and target is not None:
            self.world.tool = target
            self.world.tool_fingerprint = f"tool:{target}:r{self.world.revision + 1}"
            self.world.revision += 1
            self._invalidate_artifacts("tool_changed")
        elif action == "dismount_tool":
            self.world.tool = None
            self.world.tool_fingerprint = f"tool:none:r{self.world.revision + 1}"
            self.world.revision += 1
            self._invalidate_artifacts("tool_changed")
        elif action == "place_on_seat" and target is not None:
            seat = stage.params.get("seat")
            if self.world.holding == target:
                self.world.holding = None
            obj = self.world.objects.get(target)
            if obj is not None:
                obj.attached_to = None
            self._set_fact(f"released({target})", True, source="controller")
            if isinstance(seat, str) and seat:
                self._set_fact(
                    f"placed({target},{seat})", True, source="controller"
                )
            self.world.revision += 1
        elif action == "confirm_placement" and target is not None:
            seat = stage.params.get("seat")
            if isinstance(seat, str) and seat:
                self._set_fact(
                    f"placed({target},{seat})", True, source="controller"
                )
                self._set_fact(
                    f"placement_confirmed({target},{seat})", True, source="controller"
                )
        self._record(
            "execution_confirmed",
            action=action,
            details={"target": target, "effects_applied": True},
        )
        self._finish_stage(informational=False)

    # --------------------------------------------------------- trajectory stages
    def _start_trajectory_stage(self, stage: Sg2StagePlan) -> bool:
        action = stage.action
        target_ref = stage.target or ""
        resource_id, _, explicit_version = target_ref.partition("@")
        traj = self.world.trajectories.get(resource_id)
        if traj is None:
            self._handle_stage_failure("unknown_trajectory_resource")
            return True
        if action == "trajectory_import":
            if not traj.trusted:
                self._record(
                    "trajectory_import_rejected",
                    action=action,
                    trajectory_id=resource_id,
                    reason="untrusted_trajectory",
                )
                self._handle_stage_failure("untrusted_trajectory", status_override="blocked")
                return True
            if any(fmt not in {"json", "csv"} for fmt in traj.formats):
                self._record(
                    "trajectory_import_rejected",
                    action=action,
                    trajectory_id=resource_id,
                    reason="unsupported_trajectory_format",
                )
                self._handle_stage_failure(
                    "unsupported_trajectory_format", status_override="blocked"
                )
                return True
            traj.imported = True
            self._record(
                "trajectory_imported",
                action=action,
                trajectory_id=resource_id,
                trajectory_version=traj.version,
            )
            self._finish_stage(informational=True)
            return True
        if action == "trajectory_delete":
            self.world.trajectories.pop(resource_id, None)
            self._record(
                "trajectory_deleted",
                action=action,
                trajectory_id=resource_id,
                trajectory_version=traj.version,
            )
            self._finish_stage(informational=True)
            return True
        if explicit_version and explicit_version != traj.version:
            self._record(
                "trajectory_version_mismatch",
                action=action,
                trajectory_id=resource_id,
                trajectory_version=explicit_version,
                details={"current_version": traj.version},
            )
            self._handle_stage_failure("trajectory_version_mismatch")
            return True
        if action in {"trajectory_validate", "trajectory_smooth", "trajectory_retime"}:
            if self.scenario.auto_simulate:
                if action in {"trajectory_smooth", "trajectory_retime"}:
                    returned = traj.returned_versions.get(action)
                    if returned:
                        traj.version = returned
                        traj.check = None
                if action not in {"trajectory_smooth", "trajectory_retime"} or traj.check is None:
                    if f"{self.active_task_id}:{self.stage_index}" in self.scenario.planning_failures:
                        self._handle_stage_failure("trajectory_validation_failed")
                        return True
                    traj.check = Sg2TrajectoryCheck(
                        version=traj.version,
                        revision=self.world.revision,
                        epoch=self.world.world_epoch,
                        motion_epoch=self.world.motion_epoch,
                        tool_fingerprint=self.world.tool_fingerprint,
                        freshness_s=0.0,
                        ttl_s=1.0,
                    )
                    traj.check_updated_at_s = self.now_s
                self._record(
                    "trajectory_validated",
                    action=action,
                    trajectory_id=resource_id,
                    trajectory_version=traj.version,
                )
                self._finish_stage(informational=True)
                return True
            self.stage_phase = "waiting_trajectory_check"
            self.waiting_reason = "trajectory_check_required"
            self._record(
                "trajectory_check_waiting",
                action=action,
                trajectory_id=resource_id,
                trajectory_version=traj.version,
            )
            self._emit(f"{action}")
            self._emit("waiting")
            return True
        if action == "trajectory_export":
            if not self._trajectory_check_fresh(traj):
                self._record(
                    "trajectory_check_failed",
                    action=action,
                    trajectory_id=resource_id,
                    trajectory_version=traj.version,
                    details={"reasons": ["recheck_required"]},
                )
                self._handle_stage_failure("trajectory_recheck_required")
                return True
            self._record(
                "trajectory_exported",
                action=action,
                trajectory_id=resource_id,
                trajectory_version=traj.version,
            )
            self._finish_stage(informational=True)
            return True
        if action == "trajectory_execute":
            if not traj.imported or not traj.trusted:
                self._record(
                    "trajectory_execute_rejected",
                    action=action,
                    trajectory_id=resource_id,
                    reason="trajectory_not_trusted_or_imported",
                )
                self._handle_stage_failure("trajectory_not_trusted_or_imported")
                return True
            reasons = self._trajectory_check_failure_reasons(traj)
            if reasons:
                self._record(
                    "trajectory_check_failed",
                    action=action,
                    trajectory_id=resource_id,
                    trajectory_version=traj.version,
                    details={"reasons": reasons},
                )
                self._handle_stage_failure("trajectory_recheck_required")
                return True
            if not self.permissions.execute_trajectory:
                self._record(
                    "trajectory_execute_rejected",
                    action=action,
                    trajectory_id=resource_id,
                    trajectory_version=traj.version,
                    reason="permission_required",
                )
                self._handle_stage_failure("permission_required")
                return True
            # A concrete saved plan version is required for execution.
            self.plan_counter += 1
            plan = Sg2PlanRecord(
                plan_id=f"plan-{self.plan_counter}",
                version=1,
                task_id=self.active_task_id or "",
                stage_index=self.stage_index,
                action=action,
                goal="trajectory_execute",
                goal_type=None,
                goal_ref=resource_id,
                trajectory_id=resource_id,
                trajectory_version=traj.version,
                created_tick=self.tick,
                revision=self.world.revision,
                epoch=self.world.world_epoch,
                motion_epoch=self.world.motion_epoch,
                tool_fingerprint=self.world.tool_fingerprint,
                trace_id=self.trace_id,
                valid=True,
                status="valid",
            )
            self.plans.append(plan)
            self.active_plan = plan
            state = self.tasks.get(self.active_task_id or "")
            if state is not None:
                state.plan_ids.append(plan.plan_id)
            self._record(
                "plan_saved",
                action=action,
                plan_id=plan.plan_id,
                plan_version=plan.version,
                trajectory_id=resource_id,
                trajectory_version=traj.version,
                details={
                    "goal": plan.goal,
                    "trajectory_id": resource_id,
                    "trajectory_version": traj.version,
                },
            )
            self._start_execution(kind="trajectory")
            if self.stage_phase == "executing" and self._maybe_auto_execution():
                return True
            return True
        self._handle_stage_failure("unsupported_trajectory_action")
        return True

    def _trajectory_check_failure_reasons(self, traj: Sg2TrajectoryState) -> list[str]:
        check = traj.check
        if check is None:
            return ["recheck_required"]
        reasons: list[str] = []
        if check.version != traj.version:
            reasons.append("version_mismatch")
        if not (
            check.structure_ok
            and check.time_ok
            and check.limits_ok
            and check.collisions_free
            and check.start_ok
            and check.validated
        ):
            reasons.append("check_failed")
        if check.revision != self.world.revision:
            reasons.append("stale_revision")
        if check.epoch != self.world.world_epoch:
            reasons.append("stale_epoch")
        if check.motion_epoch != self.world.motion_epoch:
            reasons.append("stale_motion_epoch")
        if check.tool_fingerprint != self.world.tool_fingerprint:
            reasons.append("stale_tool_fingerprint")
        if check.ttl_s <= 0 or check.freshness_s < 0 or check.freshness_s > check.ttl_s or check.freshness_s + max(0.0, self.now_s - traj.check_updated_at_s) > check.ttl_s:
            reasons.append("stale_freshness")
        if reasons:
            traj.check = None
        return reasons

    def _trajectory_check_fresh(self, traj: Sg2TrajectoryState) -> bool:
        return not self._trajectory_check_failure_reasons(traj)

    # ------------------------------------------------------------- servo stages
    def _start_servo_stage(self, stage: Sg2StagePlan) -> bool:
        action = stage.action
        if action == "servo_start":
            sequence = stage.params.get("sequence")
            timeout_s = stage.params.get("timeout_s")
            if not isinstance(sequence, int) or isinstance(sequence, bool):
                self._handle_stage_failure("servo_sequence_invalid")
                return True
            event = Sg2Event(
                at=self.tick,
                kind="servo_start",
                task_id=self.active_task_id,
                stream_id=self.scenario.servo_stream_id,
                sequence=sequence,
                timeout_s=float(timeout_s) if timeout_s is not None else None,
                ttl_s=float(stage.params.get("ttl_s", 0.5)),
                freshness_s=float(stage.params.get("freshness_s", 0.0)),
            )
            before_active = self.servo.active
            self._handle_servo_start(event)
            if self.servo.active and not before_active:
                self._record(
                    "execution_confirmed",
                    action=action,
                    details={"servo_accepted": True},
                )
                self._finish_stage(informational=False)
            else:
                self._handle_stage_failure("servo_start_rejected")
            return True
        if action == "servo_stop":
            self._request_stop(kind="servo_stop", reason="servo_stop")
            return True
        if action in {"servo_joints", "servo_twist", "servo_pose"}:
            sequence = stage.params.get("sequence")
            if not isinstance(sequence, int) or isinstance(sequence, bool):
                self._handle_stage_failure("servo_sequence_invalid")
                return True
            event = Sg2Event(
                at=self.tick,
                kind="servo_packet",
                stream_id=self.servo.stream_id,
                sequence=sequence,
                freshness_s=float(stage.params.get("freshness_s", 0.0)),
                ttl_s=float(stage.params.get("ttl_s", self.servo.ttl_s)),
            )
            before_seq = self.servo.last_sequence
            self._handle_servo_packet(event)
            if self.servo.last_sequence != before_seq:
                self._record(
                    "execution_confirmed",
                    action=action,
                    details={"sequence": sequence, "stream_id": self.servo.stream_id},
                )
                self._finish_stage(informational=False)
            else:
                self._handle_stage_failure("servo_packet_rejected")
            return True
        if action == "servo_status":
            if not self.servo.active:
                self._handle_stage_failure("servo_not_active")
                return True
            self._record(
                "servo_status",
                action=action,
                details={
                    "stream_id": self.servo.stream_id,
                    "last_sequence": self.servo.last_sequence,
                    "active": self.servo.active,
                },
            )
            self._finish_stage(informational=True)
            return True
        self._handle_stage_failure("unsupported_servo_action")
        return True

    # ------------------------------------------------------------ control stages
    def _start_control_stage(self, stage: Sg2StagePlan) -> bool:
        action = stage.action
        if action == "cancel":
            self._handle_cancel(
                Sg2Event(
                    at=self.tick,
                    kind="control",
                    action="cancel",
                    task_id=stage.target,
                )
            )
            return True
        if action in {"stop", "stop_and_lock", "servo_stop"}:
            self._request_stop(
                kind=action,  # type: ignore[arg-type]
                reason=action,
                lock=(action == "stop_and_lock"),
            )
            return True
        if action == "reset":
            self._handle_reset(Sg2Event(at=self.tick, kind="control", action="reset", operator=None))
            return True
        if action == "simulation_reset":
            self._handle_simulation_reset(
                Sg2Event(at=self.tick, kind="control", action="simulation_reset")
            )
            return True
        self._handle_stage_failure("unsupported_control_action")
        return True

    # --------------------------------------------------------- stage completion
    def _finish_stage(self, *, informational: bool) -> bool:
        task = self.active_task
        assert task is not None
        stage = task.stages[self.stage_index]
        state = self.tasks[task.id]
        if not informational:
            state.effects_confirmed = True
        completed_index = self.stage_index
        state.stage_index += 1
        self.stage_index = state.stage_index
        self.stage_phase = "stage_start"
        self.active_plan = None
        self.execution = None
        self.waiting_reason = None
        self.idle_ticks = 0
        self._record(
            "stage_completed",
            action=stage.action,
            stage_index=completed_index,
            details={
                "informational": informational,
                "effects_confirmed": state.effects_confirmed,
            },
        )
        self._emit(f"after:{stage.action}")
        self._emit("stage_complete")
        if self.terminal is not None:
            return True
        if state.stage_index >= len(task.stages):
            if state.effects_confirmed:
                state.status = "completed"
                state.reason = None
                goal = _canonical_goal(task.result)
                if goal not in self.world.achieved:
                    self.world.achieved.append(goal)
                self._record(
                    "goal_confirmed",
                    task_id=task.id,
                    stage_index=None,
                    details={"goal": goal, "confirmed": True},
                )
                self._record(
                    "task_completed",
                    task_id=task.id,
                    stage_index=None,
                    details={"status": "completed", "goal": goal},
                )
                self._emit("task_complete")
            else:
                state.status = "planned"
                state.reason = None
                self._record(
                    "task_completed",
                    task_id=task.id,
                    stage_index=None,
                    details={"status": "planned", "informational_only": True},
                )
                self._emit("task_complete")
            self.active_task_id = None
            self.stage_index = 0
            self.stage_phase = "idle"
        return True

    def _fail_task(self, reason: str, *, status: str = "operator_required") -> None:
        self.terminal = status
        self.reason = reason
        if self.active_task_id is not None:
            state = self.tasks.get(self.active_task_id)
            if state is not None:
                state.status = status
                state.reason = reason
        self._record("task_failed", reason=reason, details={"reason": reason, "status": status})

    def _handle_stage_failure(
        self, reason: str, *, status_override: str | None = None
    ) -> None:
        task = self.active_task
        stage = self.active_stage
        state = self.tasks.get(self.active_task_id or "")
        if task is None or state is None or stage is None:
            self._fail_task(reason, status=status_override or "operator_required")
            return
        state.reason = reason
        self._record(
            "stage_failed",
            action=stage.action,
            reason=reason,
            details={"reason": reason, "on_failure": stage.on_failure},
        )
        if status_override is not None:
            state.status = status_override
            if status_override == "blocked":
                terminal = "blocked"
            elif status_override == "clarification_required":
                terminal = "clarification_required"
            else:
                terminal = status_override
            self.terminal = terminal
            self.reason = reason
            self.active_task_id = None
            self.stage_phase = "idle"
            return
        mode = stage.on_failure
        if mode == "suspend":
            state.status = "suspended"
            self.terminal = "suspended"
            self.reason = reason
            self.active_task_id = None
            self.stage_phase = "idle"
            self._record("task_suspended", reason=reason)
            return
        if mode == "operator":
            state.status = "failed"
            self.terminal = "operator_required"
            self.reason = reason
            self.active_task_id = None
            self.stage_phase = "idle"
            self._record("operator_required", reason=reason)
            return
        # replan
        state.status = "interrupted"
        if self.replans >= 2:
            self.terminal = "operator_required"
            self.reason = "replan_limit"
        else:
            self.replans += 1
            self.terminal = "replan_required"
            self.reason = reason
        self.active_task_id = None
        self.stage_phase = "idle"
        self._record("replan_required", reason=self.reason or reason)

    # --------------------------------------------------------------- execution
    def _handle_permission(self, event: Sg2Event) -> None:
        if self.execution is not None and self.execution.state == "uncertain":
            self._retry_forbidden("uncertain_reconciliation_pending")
            return
        plan = self.active_plan
        if plan is None or self.stage_phase != "waiting_execution":
            self._record(
                "execution_permission_rejected",
                plan_id=event.plan_id,
                reason="no_plan_waiting",
            )
            return
        if event.granted is not True:
            self._record(
                "execution_permission_denied",
                plan_id=plan.plan_id,
                plan_version=plan.version,
                reason=event.reason or "denied",
            )
            return
        if plan.goal == "compare":
            self._record(
                "execution_permission_rejected",
                plan_id=plan.plan_id,
                plan_version=plan.version,
                reason="comparison_plan_not_executable",
            )
            self.active_plan.status = "stale"
            return
        reasons: list[str] = []
        if not self._plan_is_fresh(plan):
            plan.status = "stale"
            reasons.append("plan_invalidated")
        if event.task_id is not None and event.task_id != plan.task_id:
            reasons.append("task_id_mismatch")
        if event.plan_id is not None and event.plan_id != plan.plan_id:
            reasons.append("plan_id_mismatch")
        if event.plan_version is not None and event.plan_version != plan.version:
            reasons.append("plan_version_mismatch")
        if event.revision is not None and event.revision != plan.revision:
            reasons.append("revision_mismatch")
        if event.epoch is not None and event.epoch != self.world.world_epoch:
            reasons.append("epoch_mismatch")
        if event.motion_epoch is not None and event.motion_epoch != self.world.motion_epoch:
            reasons.append("motion_epoch_mismatch")
        if (
            event.tool_fingerprint is not None
            and event.tool_fingerprint != self.world.tool_fingerprint
        ):
            reasons.append("tool_fingerprint_mismatch")
        if event.freshness_s is not None and event.ttl_s is not None:
            raw_fresh = float(event.freshness_s)
            raw_ttl = float(event.ttl_s)
            if raw_ttl <= 0 or raw_fresh < 0 or raw_fresh > raw_ttl:
                reasons.append("stale_permission")
        if reasons:
            if "plan_invalidated" in reasons or "revision_mismatch" in reasons or (
                event.revision is not None and event.revision != plan.revision
            ) or (
                event.tool_fingerprint is not None
                and event.tool_fingerprint != self.world.tool_fingerprint
            ):
                plan.status = "stale"
            self._record(
                "stale_plan" if "plan_invalidated" in reasons or plan.status == "stale" else "execution_permission_rejected",
                plan_id=plan.plan_id,
                plan_version=plan.version,
                reason=",".join(reasons),
                details={"reasons": reasons},
            )
            return
        self._record(
            "execution_permission_granted",
            plan_id=plan.plan_id,
            plan_version=plan.version,
            details={"external": True},
        )
        self._start_execution(kind="motion")
        if self.stage_phase == "executing" and self._maybe_auto_execution():
            return

    def _store_result(self, event: Sg2Event) -> None:
        execution = self.execution
        if self.stop_request is not None and not self.stop_request.confirmed:
            self._record(
                "late_result_ignored",
                task_id=event.task_id or (execution.task_id if execution else None),
                plan_id=event.plan_id or (execution.plan_id if execution else None),
                reason="stop_requested",
                details={"success": event.success},
            )
            return
        if execution is None:
            self._record("stale_result_ignored", reason="no_execution", plan_id=event.plan_id)
            return
        if execution.state == "uncertain":
            self._record(
                "uncertain",
                task_id=execution.task_id,
                plan_id=execution.plan_id,
                reason="result_while_uncertain_reconciliation_pending",
            )
            return
        if execution.state not in {"sent"} or self.stage_phase != "executing":
            self._record(
                "late_result_ignored",
                task_id=event.task_id or execution.task_id,
                plan_id=event.plan_id or execution.plan_id,
                reason="execution_not_active",
            )
            return
        reasons = self._validate_execution_identity(event, execution)
        if event.task_id is not None and event.task_id != execution.task_id:
            reasons.append("task_id_mismatch")
        if event.plan_id is not None and event.plan_id != execution.plan_id:
            reasons.append("plan_id_mismatch")
        if event.plan_version is not None and event.plan_version != execution.plan_version:
            reasons.append("plan_version_mismatch")
        if event.success is None:
            reasons.append("missing_success")
        if reasons:
            self._record(
                "stale_result_ignored",
                task_id=event.task_id,
                plan_id=event.plan_id,
                plan_version=event.plan_version,
                reason=",".join(reasons),
                details={"reasons": reasons},
            )
            return
        execution.result_success = bool(event.success)
        execution.result_received = True
        self._record(
            "execution_result_received",
            task_id=execution.task_id,
            plan_id=execution.plan_id,
            plan_version=execution.plan_version,
            details={"success": execution.result_success},
        )
        if execution.result_success is False:
            execution.state = "failed"
            self._record("execution_failed", reason="execution_result_failed")
            self._handle_stage_failure("execution_result_failed")
            return
        self._try_complete_execution()

    def _validate_execution_identity(
        self, event: Sg2Event, execution: Sg2ExecutionState
    ) -> list[str]:
        reasons: list[str] = []
        if event.revision is None:
            reasons.append("revision_missing")
        elif event.revision != execution.revision:
            reasons.append("revision_mismatch")
        if event.epoch is None:
            reasons.append("epoch_missing")
        elif event.epoch != execution.epoch:
            reasons.append("epoch_mismatch")
        if event.motion_epoch is None:
            reasons.append("motion_epoch_missing")
        elif event.motion_epoch != execution.motion_epoch:
            reasons.append("motion_epoch_mismatch")
        if event.tool_fingerprint is None:
            reasons.append("tool_fingerprint_missing")
        elif event.tool_fingerprint != execution.tool_fingerprint:
            reasons.append("tool_fingerprint_mismatch")
        if event.trajectory_id is not None and event.trajectory_id != execution.trajectory_id:
            reasons.append("trajectory_id_mismatch")
        if (
            event.trajectory_version is not None
            and event.trajectory_version != execution.trajectory_version
        ):
            reasons.append("trajectory_version_mismatch")
        if event.freshness_s is not None or event.ttl_s is not None:
            fresh = float(event.freshness_s or 0.0)
            ttl = float(event.ttl_s or 0.0)
            if ttl <= 0 or fresh < 0 or fresh > ttl:
                reasons.append("stale_freshness")
        return reasons

    def _store_feedback(self, event: Sg2Event) -> None:
        execution = self.execution
        if execution is None or execution.state != "sent":
            self._record(
                "stale_feedback_ignored",
                task_id=event.task_id,
                plan_id=event.plan_id,
                reason="no_active_execution",
            )
            return
        if self.stop_request is not None and not self.stop_request.confirmed:
            self._record(
                "late_result_ignored",
                task_id=event.task_id or execution.task_id,
                plan_id=event.plan_id or execution.plan_id,
                reason="stop_requested",
            )
            return
        reasons = self._validate_execution_identity(event, execution)
        if event.task_id is not None and event.task_id != execution.task_id:
            reasons.append("task_id_mismatch")
        if event.plan_id is not None and event.plan_id != execution.plan_id:
            reasons.append("plan_id_mismatch")
        if event.plan_version is not None and event.plan_version != execution.plan_version:
            reasons.append("plan_version_mismatch")
        if event.freshness_s is None or event.ttl_s is None:
            reasons.append("freshness_missing")
        if event.source in {"command", "commanded"}:
            reasons.append("source_is_command")
        if event.consistent is False:
            reasons.append("inconsistent_feedback")
        measured = list(event.measured_pose) if event.measured_pose is not None else None
        commanded = (
            list(event.commanded_pose) if event.commanded_pose is not None else None
        )
        if measured is not None and commanded is not None and not _pose_equal(measured, commanded):
            reasons.append("inconsistent_feedback")
        if event.source in {"command", "commanded"}:
            measured = None
        if reasons:
            self._record(
                "stale_feedback_ignored",
                task_id=event.task_id,
                plan_id=event.plan_id,
                plan_version=event.plan_version,
                reason=",".join(reasons),
                details={"reasons": reasons},
            )
            return
        feedback = Sg2Feedback(
            freshness_s=float(event.freshness_s or 0.0),
            ttl_s=float(event.ttl_s or 1.0),
            revision=execution.revision,
            epoch=execution.epoch,
            motion_epoch=execution.motion_epoch,
            tool_fingerprint=execution.tool_fingerprint,
            measured_pose=measured,
            commanded_pose=commanded,
            consistent=True,
            source=event.source or "measured",
        )
        execution.feedback = feedback
        self._record(
            "feedback_accepted",
            task_id=execution.task_id,
            plan_id=execution.plan_id,
            plan_version=execution.plan_version,
            details={
                "freshness_s": feedback.freshness_s,
                "ttl_s": feedback.ttl_s,
            },
        )
        self._try_complete_execution()

    def _try_complete_execution(self) -> None:
        execution = self.execution
        if execution is None or execution.state != "sent":
            return
        if execution.result_success is not True or execution.feedback is None:
            return
        if self.stop_request is not None and not self.stop_request.confirmed:
            return
        if self.world.sim_mode == "paused":
            return
        execution.state = "confirmed"
        feedback = execution.feedback
        if feedback.measured_pose is not None:
            self.world.measured_pose = list(feedback.measured_pose)
        if self.world.commanded_pose is None and feedback.commanded_pose is not None:
            self.world.commanded_pose = list(feedback.commanded_pose)
        self.world.revision += 1
        self._record(
            "execution_confirmed",
            task_id=execution.task_id,
            plan_id=execution.plan_id,
            plan_version=execution.plan_version,
            trajectory_id=execution.trajectory_id,
            trajectory_version=execution.trajectory_version,
            details={
                "result_confirmed": True,
                "feedback_fresh": True,
                "feedback_source": feedback.source,
            },
        )
        self._finish_stage(informational=False)

    def _handle_link_lost(self, event: Sg2Event) -> None:
        if self.execution is not None and self.execution.state == "sent":
            self.execution.state = "uncertain"
            self.stage_phase = "uncertain"
            self.waiting_reason = "link_lost"
            state = self.active_task_state
            if state is not None:
                state.status = "uncertain"
                state.reason = event.reason or "link_lost"
            self._record(
                "uncertain",
                task_id=self.execution.task_id,
                plan_id=self.execution.plan_id,
                plan_version=self.execution.plan_version,
                reason=event.reason or "link_lost",
                details={"awaiting": "reconciliation", "retry_allowed": False},
            )
        else:
            self._record("link_lost", reason=event.reason or "link_lost")

    def _handle_reconcile(self, event: Sg2Event) -> None:
        if self.servo.reconcile_required:
            if self.stop_request is None or not self.stop_request.confirmed:
                self._record("reconcile_rejected", reason="stop_not_confirmed")
                return
            reasons = self._validate_reconcile_identity(event)
            if event.stream_id is not None and event.stream_id != self.servo.stream_id:
                reasons.append("stream_mismatch")
            if reasons:
                self._record(
                    "reconcile_rejected",
                    reason=",".join(reasons),
                    details={"reasons": reasons, "scope": "servo"},
                )
                return
            self.servo.reconcile_required = False
            self.servo.active = False
            self.servo.stop_requested = False
            self._record(
                "servo_reconciled",
                details={"stream_id": self.servo.stream_id},
            )
            self.terminal = "stopped"
            self.reason = "servo_reconciled"
            self.stage_phase = "idle"
            return
        execution = self.execution
        if (
            execution is None
            or execution.state != "uncertain"
            or self.stage_phase != "uncertain"
        ):
            self._record("reconcile_rejected", reason="nothing_uncertain")
            return
        reasons = self._validate_execution_identity(event, execution)
        if event.task_id is not None and event.task_id != execution.task_id:
            reasons.append("task_id_mismatch")
        if event.plan_id is not None and event.plan_id != execution.plan_id:
            reasons.append("plan_id_mismatch")
        if event.plan_version is not None and event.plan_version != execution.plan_version:
            reasons.append("plan_version_mismatch")
        if event.success is None:
            reasons.append("missing_success")
        measured = list(event.measured_pose) if event.measured_pose is not None else None
        commanded = (
            list(event.commanded_pose) if event.commanded_pose is not None else None
        )
        if event.consistent is False:
            reasons.append("inconsistent_feedback")
        if measured is not None and commanded is not None and not _pose_equal(measured, commanded):
            reasons.append("inconsistent_feedback")
        if event.source in {"command", "commanded"}:
            reasons.append("source_is_command")
        if reasons:
            self._record(
                "reconcile_rejected",
                task_id=event.task_id,
                plan_id=event.plan_id,
                plan_version=event.plan_version,
                reason=",".join(reasons),
                details={"reasons": reasons},
            )
            return
        execution.state = "sent"
        self.stage_phase = "executing"
        self._record(
            "reconciled",
            task_id=execution.task_id,
            plan_id=execution.plan_id,
            plan_version=execution.plan_version,
            details={"success": bool(event.success)},
        )
        if event.success is False:
            execution.result_success = False
            execution.result_received = True
            execution.state = "failed"
            self._handle_stage_failure("reconciled_failed")
            return
        execution.result_success = True
        execution.result_received = True
        execution.feedback = Sg2Feedback(
            freshness_s=float(event.freshness_s or 0.0),
            ttl_s=float(event.ttl_s or 1.0),
            revision=execution.revision,
            epoch=execution.epoch,
            motion_epoch=execution.motion_epoch,
            tool_fingerprint=execution.tool_fingerprint,
            measured_pose=measured,
            commanded_pose=commanded,
            consistent=True,
            source=event.source or "measured",
        )
        self._try_complete_execution()

    def _validate_reconcile_identity(self, event: Sg2Event) -> list[str]:
        reasons: list[str] = []
        if event.revision is None or event.revision != self.world.revision:
            reasons.append("revision_mismatch")
        if event.epoch is None or event.epoch != self.world.world_epoch:
            reasons.append("epoch_mismatch")
        if event.motion_epoch is None or event.motion_epoch != self.world.motion_epoch:
            reasons.append("motion_epoch_mismatch")
        if event.tool_fingerprint is None or event.tool_fingerprint != self.world.tool_fingerprint:
            reasons.append("tool_fingerprint_mismatch")
        if event.freshness_s is None or event.ttl_s is None:
            reasons.append("freshness_missing")
        else:
            fresh = float(event.freshness_s)
            ttl = float(event.ttl_s)
            if ttl <= 0 or fresh < 0 or fresh > ttl:
                reasons.append("stale_freshness")
        return reasons

    # ------------------------------------------------------------- stops/reset
    def _handle_cancel(self, event: Sg2Event) -> None:
        target = event.task_id or event.target
        if target is None or target not in self.tasks:
            self._record(
                "cancel_rejected",
                task_id=target,
                reason="unknown_task",
            )
            return
        if target == self.active_task_id:
            self._request_stop(
                kind="cancel", reason="cancel_requested", lock=False, target_task_id=target
            )
            state = self.tasks[target]
            state.status = "canceled"
            state.reason = "canceled"
            return
        state = self.tasks[target]
        state.status = "canceled"
        state.reason = "canceled"
        self._record(
            "task_canceled",
            task_id=target,
            stage_index=None,
            details={"reason": "canceled", "specific_task": True},
        )

    def _request_stop(
        self,
        *,
        kind: Literal["cancel", "stop", "stop_and_lock", "servo_stop"],
        reason: str,
        lock: bool = False,
        target_task_id: str | None = None,
    ) -> None:
        if self.stop_request is not None and not self.stop_request.confirmed:
            if lock and not self.stop_request.lock_required:
                self.stop_request.lock_required = True
                self.stop_request.kind = "stop_and_lock"
                self._record(
                    "stop_upgraded",
                    details={"lock_required": True, "request_id": self.stop_request.request_id},
                )
            return
        self.stop_counter += 1
        request = Sg2StopRequest(
            request_id=f"stop-{self.stop_counter}",
            kind=kind,
            reason=reason,
            target_task_id=target_task_id,
            requested_tick=self.tick,
            phase="cancel_requested" if kind == "cancel" else "STOPPING",
            lock_required=lock,
            reconcile_required=(kind == "servo_stop"),
            confirmed=False,
        )
        self.stop_request = request
        self.stop_reason = reason
        self.stage_phase = "stopping"
        self.idle_ticks = 0
        if kind == "servo_stop" and self.servo.active:
            self.servo.stop_requested = True
        self._record(
            "stop_requested",
            task_id=target_task_id if target_task_id is not None else self.active_task_id,
            stage_index=None,
            details={
                "request_id": request.request_id,
                "kind": kind,
                "reason": reason,
                "lock_required": lock,
                "reconcile_required": request.reconcile_required,
            },
        )
        phases = (
            ["cancel_requested", "STOPPING", "braking", "settling"]
            if kind == "cancel" or target_task_id is not None
            else ["STOPPING", "braking", "settling"]
        )
        for phase in phases:
            request.phase = phase
            self._record(
                "stop_phase",
                phase=phase,
                task_id=target_task_id if target_task_id is not None else self.active_task_id,
                stage_index=None,
                details={"request_id": request.request_id, "intermediate": True},
            )
        request.phase = "settling"
        # Stop has priority over queue, waiting and retries.
        for task_id, state in self.tasks.items():
            if task_id == self.active_task_id:
                if state.status not in {"completed", "planned"}:
                    state.status = "interrupted"
                    state.reason = reason
            elif state.status in {"accepted", "active", "planning", "waiting"}:
                state.status = "canceled"
                state.reason = reason
                self._record(
                    "task_canceled",
                    task_id=task_id,
                    stage_index=None,
                    details={"reason": reason, "by_stop": True},
                )
        if self.active_task_id is not None:
            state = self.tasks.get(self.active_task_id)
            if state is not None and state.status not in {"completed", "planned"}:
                state.status = "interrupted" if kind != "cancel" else "canceled"
                state.reason = reason
        if self.execution is not None and self.execution.state in {"sent", "uncertain"}:
            self.execution.state = "interrupted"
        self.active_task_id = None
        self.active_plan = None
        self._emit("stop_requested")
        if self.scenario.auto_simulate and self.stop_request is not None and not self.stop_request.confirmed:
            # Simulator confirmation is only generated for automated control
            # eg. a compiled control stage; explicit failure tests use auto=False.
            self._auto_confirm_stop()

    def _auto_confirm_stop(self) -> None:
        request = self.stop_request
        if request is None or self.terminal == "fault":
            return
        locked = request.lock_required
        self._handle_stop_confirmation(
            Sg2Event(
                at=self.tick,
                kind="stop_confirmation",
                request_id=request.request_id,
                stop_confirmed=True,
                stop_phase="stopped",
                robot_status="LOCKED" if locked else "IDLE",
                locked=locked,
                freshness_s=0.0,
                ttl_s=1.0,
                revision=self.world.revision,
                epoch=self.world.world_epoch,
                motion_epoch=self.world.motion_epoch,
                tool_fingerprint=self.world.tool_fingerprint,
            )
        )

    def _handle_stop_confirmation(self, event: Sg2Event) -> None:
        request = self.stop_request
        if request is None or request.confirmed:
            self._record(
                "stop_confirmation_rejected",
                reason="no_pending_stop_request",
                details={"request_id": event.request_id},
            )
            return
        reasons: list[str] = []
        if event.request_id is not None and event.request_id != request.request_id:
            reasons.append("request_id_mismatch")
        if event.stop_confirmed is not True:
            reasons.append("stop_confirmed_not_true")
        if event.stop_phase != "stopped":
            reasons.append("stop_phase_not_stopped")
        if event.freshness_s is None or event.ttl_s is None:
            reasons.append("measurement_missing")
        else:
            fresh = float(event.freshness_s)
            ttl = float(event.ttl_s)
            if ttl <= 0 or fresh < 0 or fresh > ttl:
                reasons.append("stale_measurement")
        if event.revision is None or event.revision != self.world.revision:
            reasons.append("revision_mismatch")
        if event.epoch is None or event.epoch != self.world.world_epoch:
            reasons.append("epoch_mismatch")
        if event.motion_epoch is None or event.motion_epoch != self.world.motion_epoch:
            reasons.append("motion_epoch_mismatch")
        if event.tool_fingerprint is None or event.tool_fingerprint != self.world.tool_fingerprint:
            reasons.append("tool_fingerprint_mismatch")
        status = event.robot_status
        locked = event.locked
        if status == "IDLE":
            if locked is not False:
                reasons.append("inconsistent_idle_lock")
        elif status == "LOCKED":
            if locked is not True:
                reasons.append("inconsistent_locked_state")
        else:
            reasons.append("inconsistent_status")
        if request.lock_required and status != "LOCKED":
            reasons.append("lock_required")
        if reasons:
            self._record(
                "stop_confirmation_rejected",
                task_id=request.target_task_id,
                stage_index=None,
                reason=",".join(reasons),
                details={
                    "request_id": event.request_id,
                    "reasons": reasons,
                    "stop_phase": event.stop_phase,
                },
            )
            return
        request.confirmed = True
        request.phase = "stopped"
        if self.execution is not None and self.execution.state == "interrupted":
            self.execution.state = "stopped"
        self.world.robot_status = "LOCKED" if status == "LOCKED" else "IDLE"
        self.world.locked = bool(locked)
        self.stage_phase = "stopped"
        self._record(
            "stop_confirmed",
            task_id=request.target_task_id,
            stage_index=None,
            phase="stopped",
            details={
                "request_id": request.request_id,
                "kind": request.kind,
                "locked": self.world.locked,
            },
        )
        if request.reconcile_required:
            if request.kind == "servo_stop":
                self.servo.active = False
                self.servo.stop_requested = False
                self.servo.reconcile_required = True
            self.terminal = None
            self.reason = "reconciliation_required"
            return
        if self.servo.active and request.kind == "servo_stop":
            self.servo.active = False
            self.servo.stop_requested = False
        self.terminal = "locked" if self.world.locked else "stopped"
        self.reason = request.reason if request.reason != request.kind else (
            "stop_and_lock" if self.world.locked else "stopped"
        )
        self.active_task_id = None
        self.stage_phase = "stopped"

    def _handle_protective_stop(self, event: Sg2Event) -> None:
        self.world.protective_stop = True
        self.world.fault = True
        self.world.robot_status = "FAULT"
        self._set_fact("protective_stop", True, category="readiness", source="protective")
        if self.execution is not None and self.execution.state == "sent":
            self.execution.state = "interrupted"
        if self.active_task_id is not None:
            state = self.tasks.get(self.active_task_id)
            if state is not None:
                state.status = "interrupted"
                state.reason = "protective_stop"
        self.stage_phase = "fault"
        self.terminal = "fault"
        self.reason = "protective_stop"
        self._record(
            "protective_stop",
            source="protective_stop",
            reason=event.reason or "protective_stop",
            details={"separate_from_command_stop": True},
        )

    def _is_busy(self) -> bool:
        if self.servo.active:
            return True
        if self.execution is not None and self.execution.state in {"sent", "uncertain"}:
            return True
        if self.stop_request is not None and not self.stop_request.confirmed:
            return True
        return self.world.robot_status in {"RUNNING", "STOPPING"}

    def _handle_reset(self, event: Sg2Event) -> None:
        if self._is_busy():
            self._record(
                "reset_rejected",
                reason="reset_while_busy",
                details={"busy": True},
            )
            return
        operator_ok = bool(event.operator is True or self.permissions.operator_reset)
        cause_cleared = (
            event.cause_cleared
            if event.cause_cleared is not None
            else self.world.cause_cleared
        )
        controllers_ok = (
            event.controllers_ok
            if event.controllers_ok is not None
            else self.world.controllers_ok
        )
        at_rest = event.at_rest if event.at_rest is not None else self.world.at_rest
        locked_or_fault = (
            self.world.fault
            or self.world.locked
            or self.world.robot_status in {"FAULT", "LOCKED"}
            or self.world.protective_stop
        )
        reasons: list[str] = []
        if locked_or_fault:
            if not operator_ok:
                reasons.append("operator_permission_required")
            if not cause_cleared:
                reasons.append("cause_not_cleared")
            if not controllers_ok:
                reasons.append("controllers_not_ok")
            if not at_rest:
                reasons.append("not_at_rest")
        else:
            if event.cause_cleared is False:
                reasons.append("cause_not_cleared")
            if event.controllers_ok is False:
                reasons.append("controllers_not_ok")
            if event.at_rest is False:
                reasons.append("not_at_rest")
        if reasons:
            self._record(
                "reset_rejected",
                reason=",".join(reasons),
                details={"reasons": reasons, "locked_or_fault": locked_or_fault},
            )
            return
        self.world.fault = False
        self.world.locked = False
        self.world.robot_status = "IDLE"
        self.world.protective_stop = False
        self.world.cause_cleared = cause_cleared
        self.world.controllers_ok = controllers_ok
        self.world.at_rest = at_rest
        # Ordinary motion reset keeps the world epoch unchanged but invalidates
        # old motion plans/checks via the motion epoch and revision.
        self.world.motion_epoch += 1
        self.world.revision += 1
        for plan in self.plans:
            if plan.status == "valid":
                plan.status = "stale"
        for traj in self.world.trajectories.values():
            if traj.check is not None:
                traj.check = None
        self.world.measured_pose = None
        self.world.commanded_pose = None
        for state in self.tasks.values():
            if state.status not in {"completed", "planned"} and state.status != "new":
                state.status = "interrupted"
                state.reason = "reset"
        self.active_task_id = None
        self.active_plan = None
        self.execution = None
        self.stage_phase = "idle"
        self.idle_ticks = 0
        self._record(
            "reset_applied",
            details={
                "motion_epoch": self.world.motion_epoch,
                "world_epoch": self.world.world_epoch,
            },
        )
        self._record("state_reread", details={"after": "reset"})
        self._record("scene_reread", details={"after": "reset"})
        self.terminal = "reset_complete"
        self.reason = "reset"
        self._emit("reset")

    def _handle_simulation_reset(self, event: Sg2Event) -> None:
        if self._is_busy():
            self._record(
                "reset_rejected",
                reason="reset_while_busy",
                details={"busy": True, "scope": "simulation_reset"},
            )
            return
        old_epoch = self.world.world_epoch
        self.world.world_epoch += 1
        self.world.revision += 1
        for obj in self.world.objects.values():
            obj.attached_to = None
            obj.stale_binding = True
            obj.binding_epoch = old_epoch
        self.world.holding = None
        self.world.measured_pose = None
        self.world.commanded_pose = None
        self.world.facts = {}
        for traj in self.world.trajectories.values():
            traj.check = None
        for plan in self.plans:
            if plan.status == "valid":
                plan.status = "stale"
        for state in self.tasks.values():
            if state.status not in {"completed", "planned"} and state.status != "new":
                state.status = "interrupted"
                state.reason = "simulation_reset"
        self.active_task_id = None
        self.active_plan = None
        self.execution = None
        self.stage_phase = "idle"
        self.idle_ticks = 0
        self._record(
            "simulation_reset",
            details={
                "old_world_epoch": old_epoch,
                "new_world_epoch": self.world.world_epoch,
                "object_names_preserved": sorted(self.world.objects),
            },
        )
        self._record(
            "bindings_invalidated",
            details={"reason": "world_epoch_changed", "old_epoch": old_epoch},
        )
        self._record("state_reread", details={"after": "simulation_reset"})
        self._record("scene_reread", details={"after": "simulation_reset"})
        self.terminal = "reset_complete"
        self.reason = "simulation_reset"
        self._emit("reset")

    # -------------------------------------------------------------- servo flow
    def _handle_servo_start(self, event: Sg2Event) -> None:
        if not self.permissions.servo:
            self._record(
                "servo_start_rejected",
                reason="permission_required",
                details={"reject_reason": "permission_required"},
            )
            return
        if self.stop_request is not None and not self.stop_request.confirmed:
            self._record("conflict", reason="stop_in_progress")
            return
        if self.world.locked or self.world.fault:
            self._record(
                "servo_start_rejected",
                reason="locked_or_fault",
                details={"reject_reason": "locked_or_fault"},
            )
            return
        if self.servo.active:
            self._record(
                "conflict",
                reason="servo_already_active",
                details={"active_stream_id": self.servo.stream_id},
            )
            return
        if self.active_task_id is not None and event.task_id != self.active_task_id:
            self._record(
                "conflict",
                reason="motion_owner_active",
                details={"owner": self.active_task_id},
            )
            return
        reasons: list[str] = []
        stream_id = event.stream_id or self.scenario.servo_stream_id
        if not stream_id:
            reasons.append("stream_id_missing")
        sequence = event.sequence
        if sequence is None or sequence <= self.servo.last_sequence:
            reasons.append("sequence_invalid")
        timeout_s = float(event.timeout_s) if event.timeout_s is not None else None
        ttl_s = float(event.ttl_s) if event.ttl_s is not None else None
        if timeout_s is None or not (0.0 < timeout_s <= 2.0):
            reasons.append("timeout_range")
        if ttl_s is None or not (0.0 < ttl_s <= 2.0):
            reasons.append("ttl_range")
        freshness = float(event.freshness_s) if event.freshness_s is not None else 0.0
        if ttl_s is not None and (freshness < 0 or freshness > ttl_s):
            reasons.append("stale_packet")
        if reasons:
            self._record(
                "servo_start_rejected",
                reason=",".join(reasons),
                details={"reject_reason": reasons[0], "reasons": reasons},
            )
            return
        assert sequence is not None and timeout_s is not None and ttl_s is not None
        self.servo = Sg2ServoState(
            active=True,
            stream_id=stream_id,
            last_sequence=sequence,
            last_update_tick=self.tick,
            last_freshness_s=freshness,
            ttl_s=ttl_s,
            timeout_s=timeout_s,
            stop_requested=False,
            reconcile_required=False,
        )
        self._record(
            "servo_started",
            stream_id=stream_id,
            details={
                "sequence": sequence,
                "timeout_s": timeout_s,
                "ttl_s": ttl_s,
                "freshness_s": freshness,
            },
        )

    def _check_servo_ttl(self) -> None:
        if not self.servo.active or self.servo.stop_requested:
            return
        if self.stop_request is not None and not self.stop_request.confirmed:
            return
        elapsed = (self.tick - self.servo.last_update_tick) * self.scenario.tick_seconds
        if elapsed > self.servo.ttl_s:
            self._record(
                "servo_ttl_expired",
                stream_id=self.servo.stream_id,
                details={
                    "elapsed_s": elapsed,
                    "ttl_s": self.servo.ttl_s,
                    "requires_stop_and_reconcile": True,
                },
            )
            self._request_stop(kind="servo_stop", reason="ttl_expired", lock=False)

    def _handle_servo_packet(self, event: Sg2Event) -> None:
        if not self.servo.active:
            self._record(
                "servo_packet_rejected",
                stream_id=event.stream_id,
                details={"reject_reason": "not_active"},
            )
            return
        if self.servo.stop_requested or (
            self.stop_request is not None and not self.stop_request.confirmed
        ):
            self._record(
                "servo_packet_rejected",
                stream_id=event.stream_id,
                details={"reject_reason": "stop_in_progress"},
            )
            return
        if event.stream_id != self.servo.stream_id:
            self._record(
                "servo_packet_rejected",
                stream_id=event.stream_id,
                details={"reject_reason": "stream_mismatch"},
            )
            return
        sequence = event.sequence
        if sequence is None or sequence <= self.servo.last_sequence:
            self._record(
                "servo_packet_rejected",
                stream_id=event.stream_id,
                details={
                    "reject_reason": "stale_sequence",
                    "sequence": sequence,
                    "last_sequence": self.servo.last_sequence,
                },
            )
            return
        ttl_s = float(event.ttl_s) if event.ttl_s is not None else self.servo.ttl_s
        freshness = float(event.freshness_s) if event.freshness_s is not None else 0.0
        reasons: list[str] = []
        if not (0.0 < ttl_s <= 2.0):
            reasons.append("ttl_range")
        if freshness < 0 or freshness > ttl_s:
            reasons.append("stale_packet")
        elapsed = (self.tick - self.servo.last_update_tick) * self.scenario.tick_seconds
        if freshness + elapsed > self.servo.ttl_s:
            reasons.append("ttl_expired")
        if event.revision is not None and event.revision != self.world.revision:
            reasons.append("stale_revision")
        if event.epoch is not None and event.epoch != self.world.world_epoch:
            reasons.append("stale_epoch")
        if event.motion_epoch is not None and event.motion_epoch != self.world.motion_epoch:
            reasons.append("stale_motion_epoch")
        if event.tool_fingerprint is not None and event.tool_fingerprint != self.world.tool_fingerprint:
            reasons.append("stale_tool_fingerprint")
        if reasons:
            self._record(
                "servo_packet_rejected",
                stream_id=event.stream_id,
                details={"reject_reason": reasons[0], "reasons": reasons, "sequence": sequence},
            )
            if "ttl_expired" in reasons or "stale_packet" in reasons:
                self._request_stop(kind="servo_stop", reason="ttl_expired", lock=False)
            return
        self.servo.last_sequence = int(sequence)
        self.servo.last_update_tick = self.tick
        self.servo.last_freshness_s = freshness
        self._record(
            "servo_packet_accepted",
            stream_id=event.stream_id,
            details={"sequence": sequence, "freshness_s": freshness, "ttl_s": ttl_s},
        )

    # ------------------------------------------------------ scene/facts/events
    def _invalidate_artifacts(self, reason: str) -> None:
        for plan in self.plans:
            if plan.status == "valid":
                plan.status = "stale"
                self._record(
                    "stale_plan",
                    plan_id=plan.plan_id,
                    plan_version=plan.version,
                    reason=reason,
                    details={"invalidated_by": reason},
                )
        for traj in self.world.trajectories.values():
            if traj.check is not None:
                traj.check = None
                self._record(
                    "trajectory_invalidated",
                    trajectory_id=traj.resource_id,
                    trajectory_version=traj.version,
                    reason=reason,
                )

    def _handle_tool_change(self, event: Sg2Event) -> None:
        new_tool = event.tool if event.tool is not None else self.world.tool
        new_fp = (
            event.tool_fingerprint
            if event.tool_fingerprint is not None
            else f"tool:{new_tool}:r{self.world.revision + 1}"
        )
        self.world.tool = new_tool
        self.world.tool_fingerprint = new_fp
        self.world.revision += 1
        self._record(
            "tool_changed",
            details={"tool": new_tool, "tool_fingerprint": new_fp},
        )
        self._invalidate_artifacts("tool_changed")

    def _handle_scene_change(self, event: Sg2Event, kind: str = "scene_change") -> None:
        self.world.revision += 1
        changed = event.target or event.object_id
        if changed is not None and changed in self.world.objects:
            self.world.objects[changed].stale_binding = True
        elif changed is None:
            for obj in self.world.objects.values():
                obj.stale_binding = True
        self._record(
            kind,
            details={"changed": changed or "all"},
        )
        self._record(
            "bindings_invalidated",
            details={"reason": kind, "changed": changed or "all"},
        )
        self._invalidate_artifacts(kind)
        # Invalidate dependent geometry/path/collision facts.
        for name, fact in list(self.world.facts.items()):
            if fact.category in {"path", "collision", "transform", "pose"}:
                fact.available = False

    def _handle_named_position_change(self, event: Sg2Event) -> None:
        target = event.target
        if target is not None:
            key = _canonical_fact_name(f"named_position({target})")
            fact = self.world.facts.get(key)
            if fact is None:
                self._set_fact(
                    f"named_position({target})",
                    False,
                    category="named_position",
                    source="controller",
                    available=False,
                )
            else:
                fact.available = False
            self.world.named_positions[target] = False
        self.world.revision += 1
        self._record("named_position_changed", details={"target": target})
        self._invalidate_artifacts("named_position_changed")
        for name, fact in list(self.world.facts.items()):
            if fact.category == "named_position":
                fact.available = False

    def _handle_attach(self, event: Sg2Event) -> None:
        obj_id = event.object_id or event.target
        if obj_id is None:
            self._record("attach_rejected", reason="object_id_missing")
            return
        obj = self.world.objects.get(obj_id)
        if obj is None:
            obj = Sg2ObjectState(id=obj_id, binding_epoch=self.world.world_epoch)
            self.world.objects[obj_id] = obj
        obj.attached_to = event.attached_to or "gripper"
        self.world.revision += 1
        self._record(
            "attach",
            details={
                "object_id": obj_id,
                "attached_to": obj.attached_to,
                "confirms_grasp": False,
                "confirms_force": False,
            },
        )

    def _handle_detach(self, event: Sg2Event) -> None:
        obj_id = event.object_id or event.target
        if obj_id is None or obj_id not in self.world.objects:
            self._record("detach_rejected", reason="unknown_object")
            return
        self.world.objects[obj_id].attached_to = None
        self.world.revision += 1
        self._record(
            "detach",
            details={"object_id": obj_id, "confirms_release": False},
        )

    def _handle_fact(self, event: Sg2Event) -> None:
        name = event.fact_name or event.target
        if not name:
            self._record("fact_rejected", reason="fact_name_missing")
            return
        source = event.source or "simulator"
        category = event.category or _infer_fact_category(name)
        value = event.value if event.value is not None else True
        lowered = name.lower()
        if (
            ("sync" in lowered or "gazebo" in lowered)
            and source in {"camera", "image", "rgbd"}
        ):
            self._record(
                "image_cannot_confirm_sync",
                details={"fact_name": name, "source": source},
            )
            return
        if ("force" in lowered or "grasp" in lowered) and source == "attach":
            self._record(
                "attach_cannot_confirm_force",
                details={"fact_name": name, "source": source},
            )
            return
        if category == "pose" and source == "command":
            self._record(
                "command_pose_not_measured",
                details={"fact_name": name, "source": source},
            )
            return
        freshness = float(event.freshness_s) if event.freshness_s is not None else 0.0
        ttl = float(event.ttl_s) if event.ttl_s is not None else 1.0
        available = event.available if event.available is not None else True
        fact = self._set_fact(
            name,
            value,
            category=category,
            source=source,
            freshness_s=freshness,
            ttl_s=ttl,
            available=available,
            reliability="confirmed" if source in {"controller", "measured", "simulator"} else "reported",
        )
        self._record(
            "fact_updated",
            details={
                "fact_name": fact.name,
                "category": fact.category,
                "source": fact.source,
                "freshness_s": fact.freshness_s,
                "ttl_s": fact.ttl_s,
                "available": fact.available,
            },
        )

    def _handle_sim_control(self, event: Sg2Event) -> None:
        action = event.action or ""
        if action == "pause":
            if self.world.sim_mode != "running":
                self._record("sim_control_rejected", reason="not_running", details={"action": action})
                return
            self.world.sim_mode = "paused"
            self._record("sim_pause", details={"mode": "paused"})
            return
        if action == "resume":
            if self.world.sim_mode != "paused":
                self._record("sim_control_rejected", reason="not_paused", details={"action": action})
                return
            self.world.sim_mode = "running"
            self._record("sim_resume", details={"mode": "running"})
            return
        if action == "step":
            if self.world.sim_mode != "paused":
                self._record("sim_control_rejected", reason="not_paused", details={"action": action})
                return
            self._record("sim_step", details={"mode": "paused", "step": 1})
            return
        if action == "speed":
            speed = event.speed
            if speed is None or not math.isfinite(float(speed)) or float(speed) <= 0:
                self._record("sim_control_rejected", reason="invalid_speed", details={"action": action})
                return
            self.world.speed = float(speed)
            self._record("sim_speed", details={"speed": self.world.speed})
            return
        if action == "reset":
            self._handle_simulation_reset(event)
            return
        self._record("sim_control_rejected", reason="unknown_action", details={"action": action})

    def _handle_camera_toggle(self, event: Sg2Event) -> None:
        enabled = event.enabled if event.enabled is not None else True
        self.world.camera_enabled = enabled
        if not enabled:
            for fact in self.world.facts.values():
                if fact.category == "rgbd" or "rgbd" in fact.name or "camera" in fact.name:
                    fact.available = False
            self._record("camera_disabled", details={"rgbd_invalidated": True})
        else:
            self._record("camera_enabled", details={"enabled": True})

    def _set_trajectory_check(self, event: Sg2Event) -> None:
        traj_id = event.trajectory_id or event.target
        if not traj_id:
            self._record("trajectory_check_rejected", reason="trajectory_id_missing")
            return
        traj = self.world.trajectories.get(traj_id)
        if traj is None:
            self._record("trajectory_check_rejected", reason="unknown_trajectory")
            return
        version = event.trajectory_version or traj.version
        if event.trajectory_version is not None:
            traj.version = event.trajectory_version
        check = Sg2TrajectoryCheck(
            version=version,
            structure_ok=event.structure_ok if event.structure_ok is not None else True,
            time_ok=event.time_ok if event.time_ok is not None else True,
            limits_ok=event.limits_ok if event.limits_ok is not None else True,
            collisions_free=(
                event.collisions_free if event.collisions_free is not None else True
            ),
            start_ok=event.start_ok if event.start_ok is not None else True,
            validated=event.validated if event.validated is not None else True,
            revision=event.revision if event.revision is not None else self.world.revision,
            epoch=event.epoch if event.epoch is not None else self.world.world_epoch,
            motion_epoch=(
                event.motion_epoch
                if event.motion_epoch is not None
                else self.world.motion_epoch
            ),
            tool_fingerprint=(
                event.tool_fingerprint
                if event.tool_fingerprint is not None
                else self.world.tool_fingerprint
            ),
            freshness_s=(
                float(event.freshness_s) if event.freshness_s is not None else 0.0
            ),
            ttl_s=float(event.ttl_s) if event.ttl_s is not None else 1.0,
        )
        traj.check = check
        traj.check_updated_at_s = self.now_s
        self._record(
            "trajectory_checked",
            trajectory_id=traj_id,
            trajectory_version=version,
            details={
                "revision": check.revision,
                "epoch": check.epoch,
                "motion_epoch": check.motion_epoch,
                "tool_fingerprint": check.tool_fingerprint,
                "validated": check.validated,
            },
        )
        if self.stage_phase == "waiting_trajectory_check":
            stage = self.active_stage
            if stage is not None and stage.action in {
                "trajectory_validate",
                "trajectory_smooth",
                "trajectory_retime",
            }:
                if all(
                    [
                        check.structure_ok,
                        check.time_ok,
                        check.limits_ok,
                        check.collisions_free,
                        check.start_ok,
                        check.validated,
                    ]
                ):
                    self._record(
                        "trajectory_validated",
                        action=stage.action,
                        trajectory_id=traj_id,
                        trajectory_version=version,
                    )
                    self._finish_stage(informational=True)
                else:
                    self._handle_stage_failure("trajectory_validation_failed")

    def _handle_grasp_confirmation(self, event: Sg2Event) -> None:
        obj_id = event.object_id or event.target
        if obj_id is None:
            self._record("confirmation_rejected", reason="object_id_missing")
            return
        value = (
            event.value
            if event.value is not None
            else event.confirmed is not False
        )
        fresh = float(event.freshness_s) if event.freshness_s is not None else 0.0
        ttl = float(event.ttl_s) if event.ttl_s is not None else 1.0
        self._set_fact(
            f"grasp_confirmed({obj_id})",
            value,
            category="state",
            source="controller",
            freshness_s=fresh,
            ttl_s=ttl,
        )
        stage = self.active_stage
        if (
            stage is not None
            and stage.action == "close_gripper"
            and stage.target == obj_id
            and value is True
            and self.stage_phase == "waiting_confirmation"
        ):
            self._apply_fixed_effect("close_gripper", obj_id)
        elif (
            stage is not None
            and stage.action in {"ascend", "move_to"}
            and value is True
            and self.stage_phase == "waiting_uncertainty"
        ):
            self.stage_phase = "stage_start"
            self.waiting_reason = None

    def _handle_receiver_ready(self, event: Sg2Event) -> None:
        target = event.target or self.program.receiver
        if target is None:
            self._record("confirmation_rejected", reason="receiver_missing")
            return
        value = (
            event.value
            if event.value is not None
            else event.confirmed is not False
        )
        fresh = float(event.freshness_s) if event.freshness_s is not None else 0.0
        ttl = float(event.ttl_s) if event.ttl_s is not None else 1.0
        self._set_fact(
            f"receiver_ready({target})",
            value,
            category="readiness",
            source="controller",
            freshness_s=fresh,
            ttl_s=ttl,
        )
        stage = self.active_stage
        if (
            stage is not None
            and self.stage_phase in {"waiting_confirmation", "waiting_uncertainty"}
            and stage.action in {"wait_for_receiver", "open_gripper", "confirm_handover"}
        ):
            if value is True:
                if stage.action == "wait_for_receiver":
                    self.stage_phase = "waiting_confirmation"
                    self._apply_fixed_effect("wait_for_receiver", target)
                elif stage.action == "open_gripper" and stage.target is not None:
                    self._apply_fixed_effect("open_gripper", stage.target)
                elif stage.action == "confirm_handover" and stage.target is not None:
                    self._apply_fixed_effect("confirm_handover", stage.target)
            elif value == "ambiguous":
                self._handle_stage_failure(
                    "ambiguous_confirmation", status_override="clarification_required"
                )
            elif value is False:
                self._handle_stage_failure(
                    "receiver_not_ready", status_override="blocked"
                )

    def _handle_action_confirmation(self, event: Sg2Event) -> None:
        stage = self.active_stage
        if stage is None or self.stage_phase != "waiting_confirmation":
            self._record("confirmation_rejected", reason="no_waiting_stage")
            return
        if event.action is not None and event.action != stage.action:
            self._record("confirmation_rejected", reason="action_mismatch")
            return
        if event.target is not None and stage.target is not None and event.target != stage.target:
            self._record("confirmation_rejected", reason="target_mismatch")
            return
        if event.revision is not None and event.revision != self.world.revision:
            self._record("confirmation_rejected", reason="stale_revision")
            return
        if event.epoch is not None and event.epoch != self.world.world_epoch:
            self._record("confirmation_rejected", reason="stale_epoch")
            return
        if event.tool_fingerprint is not None and event.tool_fingerprint != self.world.tool_fingerprint:
            self._record("confirmation_rejected", reason="stale_tool_fingerprint")
            return
        if event.success is False:
            self._handle_stage_failure("action_failed")
            return
        self._apply_fixed_effect(stage.action, stage.target)

    # ------------------------------------------------------------- dispatcher
    def _dispatch_event(self, event: Sg2Event) -> None:
        kind = event.kind
        if kind == "control":
            action = event.action
            if action == "cancel":
                self._handle_cancel(event)
            elif action in {"stop", "stop_and_lock", "servo_stop"}:
                self._request_stop(
                    kind=action,  # type: ignore[arg-type]
                    reason=action,
                    lock=(action == "stop_and_lock"),
                )
            elif action == "reset":
                self._handle_reset(event)
            elif action == "simulation_reset":
                self._handle_simulation_reset(event)
            else:
                self._record("control_rejected", reason=f"unknown_control_{action}")
            return
        if kind == "accept_task":
            if event.task_id in self.tasks:
                self.accept_task(event.task_id)
            else:
                self._record("task_accept_rejected", reason="unknown_task")
            return
        if kind == "plan_request":
            task_id = event.task_id
            if task_id not in self.tasks:
                self._record("plan_request_rejected", task_id=task_id, reason="unknown_task")
                return
            state = self.tasks[task_id]
            if state.status == "uncertain" or (
                self.execution is not None and self.execution.state == "uncertain"
            ):
                self._retry_forbidden()
                return
            if self.servo.active:
                self._record(
                    "conflict",
                    task_id=task_id,
                    reason="servo_active",
                    details={"servo_stream_id": self.servo.stream_id},
                )
                return
            if (
                self.active_task_id is not None
                or self.execution is not None
                and self.execution.state in {"sent", "uncertain"}
                or (self.stop_request is not None and not self.stop_request.confirmed)
            ):
                self._record(
                    "single_owner_conflict",
                    task_id=task_id,
                    reason="motion_owner_active",
                    details={"owner": self.active_task_id},
                )
                return
            if state.status in {"canceled", "completed", "planned", "stopped"}:
                self._record(
                    "plan_request_rejected",
                    task_id=task_id,
                    reason=f"task_{state.status}",
                )
                return
            if not state.accepted:
                self.accept_task(task_id)
            state.status = "active"
            self.active_task_id = task_id
            self.stage_index = state.stage_index
            self.stage_phase = "stage_start"
            self.idle_ticks = 0
            self._record("task_selected", task_id=task_id)
            return
        if kind == "plan_result":
            if (
                self.active_task_id is not None
                and self.stage_phase == "planning"
                and self._pending_branch is not None
            ):
                if event.task_id is not None and event.task_id != self.active_task_id:
                    self._record("stale_plan_result_ignored", task_id=event.task_id)
                    return
                if event.stage_index is not None and event.stage_index != self.stage_index:
                    self._record("stale_plan_result_ignored", task_id=event.task_id)
                    return
                success = event.success is not False
                self._complete_planning(
                    success,
                    reason=event.reason or "planning_failed",
                    failed_candidates=event.failed_candidates or None,
                )
            else:
                self._record(
                    "stale_plan_result_ignored",
                    task_id=event.task_id,
                    details={"stage_phase": self.stage_phase},
                )
            return
        if kind == "execution_permission":
            self._handle_permission(event)
            return
        if kind == "execution_result":
            self._store_result(event)
            return
        if kind == "feedback":
            self._store_feedback(event)
            return
        if kind == "link_lost":
            self._handle_link_lost(event)
            return
        if kind == "reconcile":
            self._handle_reconcile(event)
            return
        if kind == "stop_confirmation":
            self._handle_stop_confirmation(event)
            return
        if kind == "protective_stop":
            self._handle_protective_stop(event)
            return
        if kind == "servo_start":
            self._handle_servo_start(event)
            return
        if kind == "servo_packet":
            self._handle_servo_packet(event)
            return
        if kind == "trajectory_check":
            self._set_trajectory_check(event)
            return
        if kind == "tool_change":
            self._handle_tool_change(event)
            return
        if kind in {"scene_change", "object_change", "world_reset"}:
            if kind == "world_reset":
                self._handle_simulation_reset(event)
            else:
                self._handle_scene_change(event, kind=kind)
            return
        if kind == "attach":
            self._handle_attach(event)
            return
        if kind == "detach":
            self._handle_detach(event)
            return
        if kind == "fact":
            self._handle_fact(event)
            return
        if kind == "command_pose":
            if event.pose is not None:
                self.world.commanded_pose = list(event.pose)
            elif event.value is not None and isinstance(event.value, str):
                pass
            self._record(
                "command_pose_recorded",
                details={
                    "commanded_pose": self.world.commanded_pose,
                    "measured_pose_unchanged": True,
                },
            )
            return
        if kind == "image_observation":
            value = event.value if event.value is not None else True
            self._set_fact(
                "rgbd_image",
                value,
                category="rgbd",
                source=event.source or "camera",
                freshness_s=float(event.freshness_s) if event.freshness_s is not None else 0.0,
                ttl_s=float(event.ttl_s) if event.ttl_s is not None else 1.0,
                reliability="reported",
            )
            self._record(
                "image_observation",
                details={"confirms_sync": False, "source": event.source or "camera"},
            )
            return
        if kind == "named_position_change":
            self._handle_named_position_change(event)
            return
        if kind == "camera_toggle":
            self._handle_camera_toggle(event)
            return
        if kind == "sim_control":
            self._handle_sim_control(event)
            return
        if kind == "grasp_confirmation":
            self._handle_grasp_confirmation(event)
            return
        if kind == "receiver_ready":
            self._handle_receiver_ready(event)
            return
        if kind == "action_confirmation":
            self._handle_action_confirmation(event)
            return
        if kind == "ambiguity":
            self._record("ambiguity", details={"target": event.target, "reason": event.reason})
            return
        self._record("event_rejected", reason=f"unknown_event_kind_{kind}")

    # --------------------------------------------------------------- snapshot
    def snapshot(self) -> Sg2Snapshot:
        active_state = self.active_task_state
        owner = None
        if self.servo.active:
            owner = f"servo:{self.servo.stream_id}"
        elif self.active_task_id is not None:
            owner = self.active_task_id
        plans_copy = [p.model_copy(deep=True) for p in self.plans]
        active_plan = (
            self.active_plan.model_copy(deep=True) if self.active_plan is not None else None
        )
        snap = Sg2Snapshot(
            trace_id=self.trace_id,
            generation=self.trace_id,
            tick=self.tick,
            time_s=self.now_s,
            world=self.world.model_copy(deep=True),
            tasks={k: v.model_copy(deep=True) for k, v in self.tasks.items()},
            plans=plans_copy,
            executions=[e.model_copy(deep=True) for e in self.executions],
            records=[r.model_copy(deep=True) for r in self.records],
            active_task_id=self.active_task_id,
            active_plan_id=active_plan.plan_id if active_plan is not None else None,
            active_plan=active_plan,
            active_stage_index=(
                active_state.stage_index if active_state is not None else self.stage_index
            ),
            stage_phase=self.stage_phase,
            pending_goal=self._pending_goal,
            pending_branch=(
                self._pending_branch.model_copy(deep=True)
                if self._pending_branch is not None
                else None
            ),
            execution=(
                self.execution.model_copy(deep=True)
                if self.execution is not None
                else None
            ),
            stop_request=(
                self.stop_request.model_copy(deep=True)
                if self.stop_request is not None
                else None
            ),
            stop_reason=self.stop_reason,
            waiting_point=(
                "stopping"
                if self.stop_request is not None and not self.stop_request.confirmed
                else self.stage_phase
            ),
            waiting_reason=self.waiting_reason,
            servo=self.servo.model_copy(deep=True),
            idle_ticks=self.idle_ticks,
            replans=self.replans,
            owner=owner,
            achieved=list(self.world.achieved),
            revision=self.world.revision,
            world_epoch=self.world.world_epoch,
            motion_epoch=self.world.motion_epoch,
            tool=self.world.tool,
            tool_fingerprint=self.world.tool_fingerprint,
            plan_counter=self.plan_counter,
            stop_counter=self.stop_counter,
        )
        return snap

    # ------------------------------------------------------------------- run
    def run(self, max_ticks: int = 100) -> Sg2Trace:
        while self.terminal is None and self.tick < max_ticks:
            self.tick_once()
        if self.terminal is None:
            if self.execution is not None and self.execution.state == "uncertain":
                self.terminal = "uncertain"
                self.reason = "link_lost_awaiting_reconciliation"
            elif self.stop_request is not None and not self.stop_request.confirmed:
                self.terminal = "stopping" if self.stop_request.kind != "cancel" else "waiting"
                self.reason = "stop_confirmation_pending"
            elif self.stage_phase in {"waiting_execution", "executing"}:
                self.terminal = "waiting"
                self.reason = self.waiting_reason or "awaiting_external_event"
            else:
                self.terminal = "waiting"
                self.reason = self.waiting_reason or "tick_limit"
        return Sg2Trace(
            version="sg-2",
            trace_id=self.trace_id,
            ticks=self.tick,
            terminal=self.terminal,
            reason=self.reason,
            records=[r.model_copy(deep=True) for r in self.records],
            plans=[p.model_copy(deep=True) for p in self.plans],
            executions=[e.model_copy(deep=True) for e in self.executions],
            tasks={k: v.model_copy(deep=True) for k, v in self.tasks.items()},
            final_world=self.world.model_copy(deep=True),
            physical_feasibility="not_evaluated",
        )


def _infer_fact_category(name: str) -> str:
    lowered = name.lower()
    if "rgbd" in lowered or "camera" in lowered or "image" in lowered:
        return "rgbd"
    if "collision" in lowered:
        return "collision"
    if "path" in lowered:
        return "path"
    if "transform" in lowered or "frame" in lowered:
        return "transform"
    if "pose" in lowered:
        return "pose"
    if "limit" in lowered:
        return "limits"
    if "fk" in lowered or "ik" in lowered:
        return "fk_ik"
    if "reach" in lowered:
        return "reachability"
    if "singular" in lowered:
        return "singularity"
    if "tool" in lowered or "force" in lowered:
        return "tool"
    if "named" in lowered or "position" in lowered:
        return "named_position"
    if "ready" in lowered or "controller" in lowered or "protective" in lowered:
        return "readiness"
    if "scene" in lowered:
        return "scene"
    return "state"


def simulate_sg2(
    program: Sg2Program,
    *,
    scenario: Sg2Scenario | None = None,
    events: list[Sg2Event | dict[str, Any]] | None = None,
    max_ticks: int = 100,
    snapshot: Sg2Snapshot | None = None,
) -> Sg2Trace:
    """Run the autonomous sg-2 event model without any external services."""
    runtime = Sg2Runtime(program, scenario=scenario, snapshot=snapshot)
    if events:
        runtime.enqueue_events(events)
    return runtime.run(max_ticks=max_ticks)
