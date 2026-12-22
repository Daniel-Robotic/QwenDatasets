from __future__ import annotations

from typing import Any, Literal

import simpy
from pydantic import Field

from qwen_sg.compile import Program, StagePlan, TaskPlan
from qwen_sg.models import ExecutionState, Interrupted, StrictModel
from qwen_sg.predicates import parse_predicate
from qwen_sg.world import Event, World, canonical_fact

MAX_TICKS = 1000
MAX_TASK_ATTEMPTS = 3
OBSERVATION_TIMEOUT = 10
IDLE_STOP_DURATION = 1

_ALIASES: dict[str, tuple[str, ...]] = {
    "move_above": ("approach", "move_above"),
    "descend": ("descend",),
    "close_gripper": ("close_gripper", "close"),
    "ascend": ("ascend",),
    "move_to": ("move_to",),
    "wait_for_receiver": ("wait_for_receiver",),
    "open_gripper": ("open_gripper", "open"),
    "confirm_handover": ("confirm_handover", "confirm"),
    "retreat": ("retreat",),
}

_CAPTURE_ACTIONS = {"move_above", "descend", "close_gripper"}
_ACTION_TOOL: dict[str, str] = {
    "dispense_path": "dispenser",
    "scan_label": "scanner",
    "mark_point": "marker",
}
_ACTION_CONFIRMATION: dict[str, str] = {
    "dispense_path": "application_confirmed",
    "scan_label": "code_read",
    "mark_point": "mark_confirmed",
}


class CommandRecord(StrictModel):
    tick: int
    command_id: str
    action: str
    target: str | None = None
    planner: str | None = None
    task_id: str | None = None
    revision: int = 0
    params: dict[str, Any] = Field(default_factory=dict)
    holding_before: str | None = None
    tool_before: str | None = None


class TraceRecord(StrictModel):
    tick: int
    source: str
    task_id: str | None = None
    stage_index: int | None = None
    action: str | None = None
    decision: str
    algorithm: str | None = None
    reasons: list[str] = Field(default_factory=list)
    holding: str | None = None
    confirmed_goals: list[str] = Field(default_factory=list)
    command_id: str | None = None
    message: str | None = None


class Trace(StrictModel):
    version: Literal["sg-1"] = "sg-1"
    ticks: int = 0
    terminal: Literal["completed", "replan_required", "operator_required"]
    reason: str | None = None
    order: list[str] = Field(default_factory=list)
    first_planner: str | None = None
    pauses: int = 0
    initial_tool: str | None = None
    initial_holding: str | None = None
    commands: list[CommandRecord] = Field(default_factory=list)
    records: list[TraceRecord] = Field(default_factory=list)
    final_state: ExecutionState


def snapshot(trace: Trace) -> ExecutionState:
    return trace.final_state.model_copy(deep=True)


def _phase_names(phase: str, action: str, subject: str | None) -> set[str]:
    names: set[str] = set()
    aliases = _ALIASES.get(action, (action,))
    for alias in aliases:
        names.add(f"{phase}_{alias}")
        if subject:
            names.add(f"{phase}_{alias}_{subject}")
        if phase == "closing":
            names.add(f"closing_{alias}")
            if subject:
                names.add(f"closing_{alias}_{subject}")
    if phase == "closing" and subject:
        names.add(f"closing_{subject}")
        names.add(f"closing_{action}_{subject}")
    return names


class _Runtime:
    def __init__(self, program: Program, world: World, events: list[Event]) -> None:
        self.program = program
        self.events = list(events)
        self.fired = [False] * len(self.events)
        self.facts: dict[str, bool | Literal["unknown"]] = dict(world.facts)
        state = program.initial_state
        if state is not None:
            for key, value in state.facts.items():
                self.facts.setdefault(canonical_fact(key), value)
        self.initial_state = state
        self.revision = program.revision
        self.holding: str | None = program.holding
        self.tool: str | None = program.tool
        self.initial_holding: str | None = program.holding
        self.initial_tool: str | None = program.tool
        self.achieved: list[str] = []
        self.remaining_goals: list[str] = list(program.goals)
        self.pending_exit: list[str] = []
        self.replans: int = 0
        if state is not None:
            self.achieved = list(state.achieved)
            self.remaining_goals = [
                goal for goal in program.goals if goal not in self.achieved
            ]
            self.pending_exit = list(state.pending_exit)
            self.replans = state.replans
        self.protective: bool = self.facts.get("protective_stop()") is True
        self.terminal: str | None = None
        self.reason: str | None = None
        self.order: list[str] = []
        self.first_planner: str | None = None
        self.pauses: int = 0
        self.ticks: int = 0
        self.commands: list[CommandRecord] = []
        self.records: list[TraceRecord] = []
        self.active_task: TaskPlan | None = None
        self.stage_index: int = 0
        self.active_command: dict[str, Any] | None = None
        self.active_confirm_done: bool = False
        self.attempts: dict[str, int] = {}
        self.completed_tasks: set[str] = set()
        self.idle_ticks: int = 0
        self.next_cmd: int = 1
        self.action_overridden: set[str] = set()
        self._before_scope = False
        self.fail_task_id: str | None = None
        self.fail_stage_index: int | None = None

        if state is not None and state.interrupted is not None:
            resumed = next(
                (t for t in program.tasks if t.id == state.interrupted.task_id), None
            )
            if resumed is not None:
                self.active_task = resumed
                self.stage_index = min(state.interrupted.stage_index, len(resumed.stages))
                self.attempts[resumed.id] = 1
                self.active_confirm_done = any(
                    stage.action == "confirm_handover"
                    for stage in resumed.stages[: self.stage_index]
                )
                self.log(
                    source="engine",
                    task_id=resumed.id,
                    stage_index=self.stage_index,
                    decision="resume_task",
                    reasons=[state.interrupted.reason],
                )

    # ------------------------------------------------------------------ logs
    def log(
        self,
        *,
        source: str,
        decision: str,
        task_id: str | None = None,
        stage_index: int | None = None,
        action: str | None = None,
        algorithm: str | None = None,
        reasons: list[str] | None = None,
        command_id: str | None = None,
        message: str | None = None,
    ) -> None:
        if task_id is None and self.active_task is not None:
            task_id = self.active_task.id
        if stage_index is None and self.active_task is not None:
            stage_index = self.stage_index
        if action is None and self.active_command is not None:
            action = self.active_command.get("action")
        self.records.append(
            TraceRecord(
                tick=self.ticks,
                source=source,
                task_id=task_id,
                stage_index=stage_index,
                action=action,
                decision=decision,
                algorithm=algorithm,
                reasons=list(reasons or []),
                holding=self.holding,
                confirmed_goals=list(self.achieved),
                command_id=command_id,
                message=message,
            )
        )

    def _next_command_id(self) -> str:
        value = f"cmd-{self.next_cmd}"
        self.next_cmd += 1
        return value

    # ----------------------------------------------------------------- truth
    def truth(self, expression: str) -> bool | Literal["unknown"]:
        call = parse_predicate(expression)
        key = call.canonical()
        if call.name == "gripper_empty":
            if self.holding is None:
                return True
            if self.holding == "unknown":
                return "unknown"
            return False
        if call.name == "holding" and len(call.args) == 1:
            obj = call.args[0].value
            if self.holding == "unknown":
                return "unknown"
            if self.holding is None:
                return False
            return self.holding == obj
        return self.facts.get(key, "unknown")

    def all_true(self, expressions: list[str]) -> bool:
        return all(self.truth(expr) is True for expr in expressions)

    # --------------------------------------------------------------- events
    def _trigger_names(self, names: set[str], tick: int, *, numeric: bool = False) -> bool:
        indices = [
            i
            for i, event in enumerate(self.events)
            if not self.fired[i]
            and (
                (isinstance(event.at, str) and event.at in names)
                or (numeric and isinstance(event.at, int) and event.at == tick)
            )
        ]
        if not indices:
            return False
        for i in indices:
            self.fired[i] = True
        triggered = [self.events[i] for i in indices]
        signals = [e for e in triggered if e.signal is not None]
        confirmations = [
            e
            for e in triggered
            if e.set is not None and (e.command_id is not None or e.revision is not None)
        ]
        externals = [
            e
            for e in triggered
            if e.set is not None and e.command_id is None and e.revision is None
        ]

        for sig in signals:
            if sig.signal == "protective_stop":
                self.protective = True
                self.facts["protective_stop()"] = True
                self.log(
                    source="protective_stop",
                    decision="protective_stop",
                    reasons=["protective_stop"],
                )
        for ext in externals:
            assert ext.set is not None
            self.facts[ext.set] = ext.value  # type: ignore[assignment]
            if self._before_scope or (
                self.active_command is not None
                and self.active_command.get("kind") == "action"
            ):
                self.action_overridden.add(ext.set)
            self.log(
                source="event",
                decision="external_change",
                reasons=[f"{ext.set}={ext.value}"],
            )
        if self.protective:
            return True
        for conf in confirmations:
            assert conf.set is not None
            cmd = self.active_command
            valid = (
                cmd is not None
                and cmd.get("kind") in {"action", "observation", "waiting_confirmation"}
                and (
                    conf.command_id is None
                    or str(conf.command_id) == str(cmd.get("command_id"))
                )
                and (conf.revision is None or conf.revision == self.revision)
            )
            if not valid:
                self.log(
                    source="engine",
                    decision="stale_confirmation",
                    reasons=[f"{conf.set} ignored"],
                )
                continue
            self.facts[conf.set] = conf.value  # type: ignore[assignment]
            self.action_overridden.add(conf.set)
            self.log(
                source="confirmation",
                decision="confirmation",
                reasons=[f"{conf.set}={conf.value}"],
            )
        return True

    def _trigger_phase(self, phase: str, action: str, subject: str | None, tick: int) -> None:
        names = _phase_names(phase, action, subject)
        self._trigger_names(names, tick)

    # ---------------------------------------------------------- termination
    def _terminate(
        self,
        terminal: str,
        reason: str,
        task: TaskPlan | None = None,
        stage_index: int | None = None,
        stage: StagePlan | None = None,
    ) -> None:
        if terminal == "replan_required":
            if self.replans >= 2:
                terminal = "operator_required"
                reason = "replan_limit"
            else:
                self.replans += 1
        self.terminal = terminal
        self.reason = reason
        if task is not None:
            self.fail_task_id = task.id
            self.fail_stage_index = stage_index or 0
        self.log(
            source="engine",
            task_id=task.id if task is not None else None,
            stage_index=stage_index,
            action=stage.action if stage is not None else None,
            decision=terminal,
            reasons=[reason],
        )

    def _if_protective(self, tick: int) -> bool:
        if not self.protective:
            return False
        if self.terminal is None:
            if self.active_task is not None:
                self._terminate(
                    "operator_required",
                    "protective_stop",
                    self.active_task,
                    min(self.stage_index, max(len(self.active_task.stages) - 1, 0)),
                    self.active_task.stages[
                        min(self.stage_index, len(self.active_task.stages) - 1)
                    ]
                    if self.active_task.stages
                    else None,
                )
            else:
                self._terminate("operator_required", "protective_stop")
        return True

    def _mark_achieved(self, canonical: str) -> None:
        if canonical not in self.achieved:
            self.achieved.append(canonical)
        self.remaining_goals = [g for g in self.remaining_goals if g != canonical]

    def _complete_stage(self, stage: StagePlan, task: TaskPlan, tick: int) -> None:
        self._trigger_phase("after", stage.action, stage.subject, tick)
        if self._if_protective(tick):
            return
        completed_index = self.stage_index
        self.stage_index += 1
        self.log(
            source="engine",
            task_id=task.id,
            stage_index=completed_index,
            action=stage.action,
            decision="stage_complete",
        )
        if self.stage_index >= len(task.stages):
            self.completed_tasks.add(task.id)
            self.log(
                source="engine",
                task_id=task.id,
                stage_index=completed_index,
                decision="task_complete",
            )
            self.active_task = None
            self.stage_index = 0
            self.active_confirm_done = False

    # -------------------------------------------------------------- failures
    def _record_pending_exit(self, task: TaskPlan, index: int) -> None:
        if not self.active_confirm_done:
            return
        exits = [
            stage.action
            for stage in task.stages[index:]
            if stage.action == "retreat"
        ]
        if not exits and any(s.action == "confirm_handover" for s in task.stages[: index]):
            exits = ["retreat"]
        for action in exits:
            if action not in self.pending_exit:
                self.pending_exit.append(action)

    def handle_stage_failure(
        self,
        stage: StagePlan,
        task: TaskPlan,
        index: int,
        reason: str,
    ) -> None:
        self._record_pending_exit(task, index)
        if stage.on_failure == "suspend":
            if self.holding is None:
                self.pauses += 1
                self.active_task = None
                self.stage_index = 0
                self.log(
                    source="engine",
                    task_id=task.id,
                    stage_index=index,
                    action=stage.action,
                    decision="pause",
                    reasons=[reason],
                )
                return
            if self.holding == "unknown":
                self._terminate(
                    "operator_required", "ownership_unknown", task, index, stage
                )
                return
            self._terminate(
                "replan_required", "cannot_suspend_occupied", task, index, stage
            )
            return
        if stage.on_failure == "replan":
            self._terminate("replan_required", reason, task, index, stage)
            return
        self._terminate("operator_required", reason, task, index, stage)

    # --------------------------------------------------------------- stages
    def start_stage(self, tick: int) -> str:
        assert self.active_task is not None
        task = self.active_task
        index = self.stage_index
        stage = task.stages[index]
        self.action_overridden = set()
        self._before_scope = True
        self._trigger_phase("before", stage.action, stage.subject, tick)
        self._before_scope = False
        if self._if_protective(tick):
            return "terminal"
        if self.holding == "unknown":
            self._terminate("operator_required", "ownership_unknown", task, index, stage)
            return "terminal"

        action = stage.action
        target = stage.target
        failure: str | None = None
        if action == "close_gripper":
            if self.holding is not None:
                failure = "gripper_occupied"
        elif action == "ascend":
            if self.holding is None or self.holding == "unknown":
                failure = "nothing_held"
            elif self.truth(f"grasp_confirmed({self.holding})") is not True:
                failure = "grasp_not_confirmed"
        elif action == "move_to":
            if self.holding is None or self.holding == "unknown":
                failure = "nothing_held"
        elif action == "mount_tool":
            if target is None:
                failure = "tool_target_missing"
            elif self.truth(f"available({target})") is not True:
                failure = "tool_unavailable"
            elif self.tool == target:
                failure = "tool_already_mounted"
            elif self.tool is not None:
                failure = "tool_occupied"
        elif action == "dismount_tool":
            if target is None or self.tool != target:
                failure = "tool_not_mounted"
        elif action in _ACTION_TOOL:
            required_tool = _ACTION_TOOL[action]
            tool_fact_key = f"tool_mounted({required_tool})"
            tool_fact = self.facts.get(tool_fact_key)
            if self.tool != required_tool or (
                tool_fact is not None and tool_fact is not True
            ):
                failure = "wrong_tool"
            elif target is None:
                failure = "target_missing"
            elif action == "dispense_path" and (
                self.truth(f"approved_path({target})") is not True
                or self.truth(f"approved_mode({target})") is not True
            ) or action == "scan_label" and (
                self.truth(f"scan_pose({target})") is not True
            ) or action == "mark_point" and (
                self.truth(f"approved_point({target})") is not True
            ):
                failure = "missing_precondition"
            elif self.truth(
                f"{_ACTION_CONFIRMATION[action]}({target})"
            ) is True:
                failure = "already_confirmed"
        elif action == "open_gripper":
            if (
                self.holding is None
                or self.holding == "unknown"
                or self.holding != target
            ):
                failure = "not_holding_target"
            else:
                receiver = self.program.receiver
                if receiver is None or self.truth(f"receiver_ready({receiver})") is not True:
                    failure = "receiver_not_ready"
                elif target is not None and self.truth(f"delivered({target})") is True:
                    failure = "already_delivered"
        elif action == "confirm_handover":
            if target is None or self.truth(f"released({target})") is not True:
                failure = "not_released"
            elif self.truth(f"delivered({target})") is True:
                failure = "already_delivered"
        elif action == "place_on_seat":
            seat = stage.params.get("seat")
            if (
                self.holding is None
                or self.holding == "unknown"
                or self.holding != target
            ):
                failure = "not_holding_target"
            elif not isinstance(seat, str) or self.truth(f"seat_free({seat})") is not True:
                failure = "seat_occupied"
            elif (
                target is None
                or self.truth(f"pose_known({target})") is not True
                or self.truth(f"pose_known({seat})") is not True
            ):
                failure = "pose_unknown"
            elif (
                self.truth(f"simple_placement_allowed({target},{seat})") is not True
            ):
                failure = "placement_not_allowed"
        elif action == "confirm_placement":
            seat = stage.params.get("seat")
            if (
                target is None
                or not isinstance(seat, str)
                or self.truth(f"released_on({target},{seat})") is not True
            ):
                failure = "released_on_seat_not_confirmed"
            elif self.truth(f"placed({target},{seat})") is True:
                failure = "already_confirmed"
        if failure is not None:
            self.handle_stage_failure(stage, task, index, failure)
            return "handled"

        planner: str | None = None
        conditions: list[str] = []
        if stage.motion:
            selected = None
            for option in stage.motion:
                if not self.all_true(option.conditions):
                    continue
                if (
                    action in {"move_above", "descend"}
                    and target is not None
                    and self.truth(f"available({target})") is not True
                ):
                    continue
                selected = option
                break
            if selected is None:
                self.handle_stage_failure(stage, task, index, "no_feasible_planner")
                return "handled"
            planner = selected.planner
            conditions = list(selected.conditions)

        command_id = self._next_command_id()
        self.commands.append(
            CommandRecord(
                tick=tick,
                command_id=command_id,
                action=action,
                target=target,
                planner=planner,
                task_id=task.id,
                revision=self.revision,
                params=dict(stage.params),
                holding_before=self.holding,
                tool_before=self.tool,
            )
        )
        if planner is not None and self.first_planner is None:
            self.first_planner = planner
        duration = 2 if action == "move_above" else 1
        if action == "close_gripper":
            self.holding = "unknown"
            if target is not None:
                self.facts[f"grasp_confirmed({target})"] = "unknown"
        self.active_command = {
            "kind": "action",
            "command_id": command_id,
            "revision": self.revision,
            "start_tick": tick,
            "duration": duration,
            "action": action,
            "target": target,
            "subject": stage.subject,
            "planner": planner,
            "conditions": conditions,
            "task": task,
            "stage": stage,
            "stage_index": index,
            "during_fired": False,
        }
        self.log(
            source="engine",
            task_id=task.id,
            stage_index=index,
            action=action,
            decision="start_action",
            algorithm=planner,
            command_id=command_id,
        )
        return "started"

    # -------------------------------------------------------- active command
    def advance_command(self, tick: int) -> None:
        cmd = self.active_command
        if cmd is None:
            return
        kind = cmd["kind"]
        if kind == "stop":
            if tick >= cmd["start_tick"] + cmd.get("duration", IDLE_STOP_DURATION):
                self.log(source="engine", decision="stop_confirmed", command_id=cmd["command_id"])
                self.active_command = None
                stage, task, index, reason = cmd["pending_failure"]
                self.handle_stage_failure(stage, task, index, reason)
            return
        if kind == "observation":
            target = cmd["target"]
            self._trigger_names(
                {"observe", f"observe_{target}", f"observation_{target}"}, tick
            )
            if self._if_protective(tick):
                return
            key = f"grasp_confirmed({target})"
            value = self.truth(key)
            if value is True:
                self.holding = target
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=cmd["task"].id,
                    stage_index=cmd["stage_index"],
                    action="close_gripper",
                    decision="confirm",
                    reasons=[key],
                )
                self.active_command = None
                self._complete_stage(cmd["stage"], cmd["task"], tick)
            elif tick - cmd["obs_start"] >= OBSERVATION_TIMEOUT:
                task = cmd["task"]
                index = cmd["stage_index"]
                stage = cmd["stage"]
                self.active_command = None
                self._terminate(
                    "operator_required", "observation_timeout", task, index, stage
                )
            return
        if kind == "waiting_confirmation":
            target = cmd["target"]
            self._trigger_names({"wait", f"wait_{target}", f"wait_receiver_{target}"}, tick)
            if self._if_protective(tick):
                return
            key = f"receiver_ready({target})"
            if self.truth(key) is True:
                self.log(
                    source="world_profile",
                    task_id=cmd["task"].id,
                    stage_index=cmd["stage_index"],
                    action="wait_for_receiver",
                    decision="confirm",
                    reasons=[key],
                )
                self.active_command = None
                self._complete_stage(cmd["stage"], cmd["task"], tick)
            elif tick - cmd["wait_start"] >= cmd["timeout"]:
                self.active_command = None
                self.handle_stage_failure(
                    cmd["stage"], cmd["task"], cmd["stage_index"], "receiver_timeout"
                )
            return

        # kind == "action"
        task: TaskPlan = cmd["task"]
        stage: StagePlan = cmd["stage"]
        index: int = cmd["stage_index"]
        action: str = cmd["action"]
        target: str | None = cmd["target"]
        subject: str | None = cmd["subject"]

        if not cmd["during_fired"] and tick == cmd["start_tick"] + 1:
            cmd["during_fired"] = True
            self._trigger_phase("during", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return

        if cmd["planner"] is not None:
            ok = self.all_true(cmd["conditions"])
            if action in {"move_above", "descend"} and target is not None:
                ok = ok and self.truth(f"available({target})") is True
            if not ok:
                self.log(
                    source="engine",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="controlled_stop",
                    algorithm=cmd["planner"],
                    reasons=["motion_condition_lost"],
                )
                stop_id = self._next_command_id()
                self.commands.append(
                    CommandRecord(
                        tick=tick,
                        command_id=stop_id,
                        action="controlled_stop",
                        target=None,
                        planner=None,
                        task_id=task.id,
                        revision=self.revision,
                    )
                )
                self.active_command = {
                    "kind": "stop",
                    "command_id": stop_id,
                    "start_tick": tick,
                    "duration": IDLE_STOP_DURATION,
                    "pending_failure": (stage, task, index, "motion_condition_lost"),
                }
                return

        if tick < cmd["start_tick"] + cmd["duration"]:
            return

        # Completion tick.
        if action == "close_gripper":
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            assert target is not None
            key = f"grasp_confirmed({target})"
            if key in self.action_overridden:
                confirmed = self.truth(key)
            else:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
                confirmed = True
            if confirmed is True:
                self.holding = target
                self.facts["gripper_empty()"] = False
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = {
                    "kind": "observation",
                    "command_id": cmd["command_id"],
                    "revision": self.revision,
                    "start_tick": tick,
                    "obs_start": tick,
                    "target": target,
                    "task": task,
                    "stage": stage,
                    "stage_index": index,
                    "action": action,
                    "subject": subject,
                }
                self.log(
                    source="engine",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="observe",
                    reasons=["grasp_confirmation_unconfirmed"],
                )
            return

        if action == "wait_for_receiver":
            assert target is not None
            key = f"receiver_ready({target})"
            if key in self.action_overridden:
                value = self.truth(key)
            else:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
                value = True
            if value is True:
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                timeout = int(stage.params.get("timeout_ticks", 10))
                self.active_command = {
                    "kind": "waiting_confirmation",
                    "command_id": cmd["command_id"],
                    "start_tick": tick,
                    "wait_start": tick,
                    "timeout": timeout,
                    "target": target,
                    "task": task,
                    "stage": stage,
                    "stage_index": index,
                    "action": action,
                    "subject": subject,
                }
                self.log(
                    source="engine",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="wait_confirmation",
                    reasons=["receiver_not_ready"],
                )
            return

        if action == "open_gripper":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            key = f"released({target})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            value = self.truth(key)
            if value is True:
                self.holding = None
                self.facts["gripper_empty()"] = True
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(stage, task, index, "release_unconfirmed")
            return

        if action == "confirm_handover":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            key = f"delivered({target})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            value = self.truth(key)
            if value is True:
                if target not in self.order:
                    self.order.append(target)
                self._mark_achieved(key)
                self.active_confirm_done = True
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(stage, task, index, "delivery_unconfirmed")
            return

        if action == "place_on_seat":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            seat = stage.params.get("seat")
            if not isinstance(seat, str) or self.truth(f"seat_free({seat})") is not True:
                self.active_command = None
                self.handle_stage_failure(stage, task, index, "seat_occupied")
                return
            key = f"released_on({target},{seat})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            value = self.truth(key)
            if value is True:
                self.holding = None
                self.facts["gripper_empty()"] = True
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(
                    stage, task, index, "placement_unconfirmed"
                )
            return

        if action == "confirm_placement":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            seat = stage.params.get("seat")
            key = f"placed({target},{seat})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            value = self.truth(key)
            if value is True:
                self._mark_achieved(key)
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(
                    stage, task, index, "placement_unconfirmed"
                )
            return

        if action in {"dispense_path", "scan_label", "mark_point"}:
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            predicate = _ACTION_CONFIRMATION[action]
            key = f"{predicate}({target})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            value = self.truth(key)
            if value is True:
                self._mark_achieved(key)
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(
                    stage, task, index, "operation_result_unknown"
                )
            return

        if action == "mount_tool":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            key = f"tool_mounted({target})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            value = self.truth(key)
            if value is True:
                self.tool = target
                self.facts["tool_free()"] = False
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(stage, task, index, "mount_unconfirmed")
            return

        if action == "dismount_tool":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            self.tool = None
            self.facts["tool_free()"] = True
            self.facts[f"tool_mounted({target})"] = False
            self.active_command = None
            self._complete_stage(stage, task, tick)
            return

        if action == "orient_part":
            assert target is not None
            self._trigger_phase("closing", action, subject, tick)
            if self._if_protective(tick):
                self.active_command = None
                return
            orientation = stage.params.get("orientation", "default")
            key = f"oriented({target},{orientation})"
            if key not in self.action_overridden:
                self.facts[key] = True
                self.log(
                    source="world_profile",
                    task_id=task.id,
                    stage_index=index,
                    action=action,
                    decision="confirm",
                    reasons=[key],
                )
            if self.truth(key) is True:
                self.active_command = None
                self._complete_stage(stage, task, tick)
            else:
                self.active_command = None
                self.handle_stage_failure(stage, task, index, "orientation_unconfirmed")
            return

        if action == "retreat":
            if self.program.station is not None:
                key = f"retreated({self.program.station})"
                self.facts[key] = True
                if key in self.remaining_goals:
                    self._mark_achieved(key)
            if "retreat" in self.pending_exit:
                self.pending_exit.remove("retreat")
            self.active_command = None
            self._complete_stage(stage, task, tick)
            return

        # move_above, descend, ascend, move_to (and any other confirmed motion)
        self.active_command = None
        self._complete_stage(stage, task, tick)

    # -------------------------------------------------------------- helpers
    def resource_free(self, task: TaskPlan) -> bool:
        if self.holding is None:
            return True
        if self.holding == "unknown":
            return False
        return not (task.stages and task.stages[0].action in _CAPTURE_ACTIONS)

    def select_task(self, tick: int) -> bool:
        eligible: list[tuple[int, int, TaskPlan]] = []
        for order_index, task in enumerate(self.program.tasks):
            if task.id in self.completed_tasks:
                continue
            if task.result in self.achieved:
                continue
            if not all(dep in self.completed_tasks for dep in task.after):
                continue
            if not self.all_true(task.when):
                continue
            if not self.resource_free(task):
                continue
            eligible.append((task.priority, order_index, task))
        if not eligible:
            return False
        eligible.sort(key=lambda item: (item[0], item[1]))
        task = eligible[0][2]
        count = self.attempts.get(task.id, 0) + 1
        if count > MAX_TASK_ATTEMPTS:
            self._terminate(
                "operator_required",
                "task_attempts_exhausted",
                task,
                0,
                task.stages[0] if task.stages else None,
            )
            return False
        self.attempts[task.id] = count
        self.active_task = task
        self.stage_index = 0
        self.active_confirm_done = False
        self.idle_ticks = 0
        self.log(
            source="engine",
            task_id=task.id,
            stage_index=0,
            decision="select_task",
            reasons=[f"priority={task.priority}", f"attempt={count}"],
        )
        return True

    def handle_idle(self) -> None:
        self.idle_ticks += 1
        self.log(
            source="engine",
            decision="idle_wait",
            reasons=[f"idle_ticks={self.idle_ticks}"],
        )
        if self.idle_ticks >= self.program.on_idle.wait_ticks:
            if self.program.on_idle.then == "replan":
                self._terminate("replan_required", "on_idle_replan")
            else:
                self._terminate("operator_required", "on_idle_operator")

    # ------------------------------------------------------------- main step
    def step(self, tick: int) -> None:
        self.ticks = tick
        if self._if_protective(tick):
            return
        self._trigger_names(set(), tick, numeric=True)
        if self._if_protective(tick):
            return
        if self.active_command is not None:
            self.advance_command(tick)
            if self.terminal is not None:
                return
            if self.active_command is not None:
                return

        guard = 0
        while self.terminal is None and self.active_command is None:
            guard += 1
            if guard > 64:
                self._terminate("operator_required", "no_progress")
                break
            if self.active_task is None:
                if self.holding == "unknown":
                    self._terminate("operator_required", "ownership_unknown")
                    break
                if not self.remaining_goals and not self.pending_exit:
                    self._terminate("completed", "completed")
                    break
                if not self.select_task(tick):
                    if self.terminal is not None:
                        break
                    self.handle_idle()
                    break
            assert self.active_task is not None
            if self.stage_index >= len(self.active_task.stages):
                task = self.active_task
                self.completed_tasks.add(task.id)
                self.log(decision="task_complete", task_id=task.id)
                self.active_task = None
                self.stage_index = 0
                self.active_confirm_done = False
                continue
            result = self.start_stage(tick)
            if result == "started":
                break
            if self.terminal is not None:
                break
            if self.active_task is None:
                continue
            # A handled failure with an active task that did not terminate
            # should not spin in place.
            if result == "handled":
                break

    # --------------------------------------------------------------- result
    def build_state(self) -> ExecutionState:
        achieved = list(self.achieved)
        remaining = [g for g in self.program.goals if g not in achieved]
        if self.pending_exit and "retreat" in self.pending_exit:
            obligation = (
                f"retreated({self.program.station})"
                if self.program.station is not None
                else "retreated(station)"
            )
            if obligation not in remaining:
                remaining.append(obligation)
        facts = dict(self.facts)
        if self.holding is None:
            facts["gripper_empty()"] = True
        elif self.holding == "unknown":
            facts["gripper_empty()"] = "unknown"
        else:
            facts["gripper_empty()"] = False
            facts[f"holding({self.holding})"] = True
        if self.protective:
            facts["protective_stop()"] = True
        interrupted: Interrupted | None = None
        if self.terminal != "completed":
            if self.fail_task_id is not None:
                interrupted = Interrupted(
                    task_id=self.fail_task_id,
                    stage_index=self.fail_stage_index or 0,
                    reason=self.reason or self.terminal or "failed",
                )
            elif self.active_task is not None:
                interrupted = Interrupted(
                    task_id=self.active_task.id,
                    stage_index=min(
                        self.stage_index, max(len(self.active_task.stages) - 1, 0)
                    ),
                    reason=self.reason or self.terminal or "failed",
                )
        return ExecutionState(
            revision=self.revision,
            achieved=achieved,
            remaining=remaining,
            holding=self.holding,
            tool=self.tool,
            interrupted=interrupted,
            facts=facts,
            pending_exit=list(self.pending_exit),
            replans=self.replans,
        )


def simulate(program: Program, world: World, events: list[Event]) -> Trace:
    runtime = _Runtime(program, world, events)
    env = simpy.Environment()

    def process():
        while runtime.terminal is None:
            if runtime.ticks >= MAX_TICKS:
                runtime._terminate("operator_required", "tick_limit")
                break
            runtime.step(runtime.ticks + 1)
            if runtime.terminal is not None:
                break
            if runtime.ticks >= MAX_TICKS:
                runtime._terminate("operator_required", "tick_limit")
                break
            yield env.timeout(1)

    env.process(process())
    env.run()
    if runtime.terminal is None:
        runtime._terminate("operator_required", "tick_limit")
    trace = Trace(
        version="sg-1",
        ticks=runtime.ticks,
        terminal=runtime.terminal,
        reason=runtime.reason,
        order=list(runtime.order),
        first_planner=runtime.first_planner,
        pauses=runtime.pauses,
        initial_tool=runtime.initial_tool,
        initial_holding=runtime.initial_holding,
        commands=list(runtime.commands),
        records=list(runtime.records),
        final_state=runtime.build_state(),
    )
    return trace
