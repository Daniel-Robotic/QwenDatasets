from __future__ import annotations

import math
from typing import Any, Literal

import networkx as nx
from pydantic import Field

from qwen_sg.catalog import ActionSpec, Catalog, ProfileParam
from qwen_sg.models import (
    ExecutionState,
    IdlePolicy,
    PublicCase,
    Ready,
    SceneObject,
    Stage,
    StrictModel,
    Task,
)
from qwen_sg.predicates import PredicateError, parse_predicate, validate_call

MAX_TASKS = 32
MAX_ACTIONS = 256
MAX_PROCEDURE_DEPTH = 32

_ALLOWED_PLAN_FAILURE = {"suspend", "replan", "operator"}


class CompileError(ValueError):
    def __init__(self, code: str, path: list[str | int], message: str) -> None:
        super().__init__(f"{code} at {path}: {message}")
        self.code = code
        self.path = path
        self.message = message


class MotionOptionPlan(StrictModel):
    planner: str
    conditions: list[str] = Field(default_factory=list)


class StagePlan(StrictModel):
    action: str
    target: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    motion: list[MotionOptionPlan] = Field(default_factory=list)
    on_failure: Literal["suspend", "replan", "operator"] = "replan"
    subject: str | None = None


class TaskPlan(StrictModel):
    id: str
    after: list[str] = Field(default_factory=list)
    priority: int
    when: list[str] = Field(default_factory=list)
    result: str
    stages: list[StagePlan]


class Program(StrictModel):
    version: Literal["sg-1"] = "sg-1"
    goals: list[str]
    tasks: list[TaskPlan]
    on_idle: IdlePolicy
    revision: int = 0
    initial_state: ExecutionState | None = None
    receiver: str | None = None
    station: str | None = None
    tool: str | None = None
    holding: str | None = None
    objects: list[SceneObject] = Field(default_factory=list)


def _fail(code: str, path: list[str | int], message: str) -> None:
    raise CompileError(code, path, message)


def _canonical(
    text: str,
    catalog: Catalog,
    object_ids: list[str],
    variables: dict[str, Any] | None,
    path: list[str | int],
) -> str:
    try:
        call = parse_predicate(text)
        resolved = validate_call(call, catalog, object_ids, variables)
        return resolved.canonical()
    except PredicateError as exc:
        _fail(exc.code, path, exc.message)


def dependency_structure(program: Program) -> set[tuple[str, str]]:
    """Return result-predicate edges of the transitive task dependency DAG."""
    tasks = {task.id: task for task in program.tasks}
    graph = nx.DiGraph()
    graph.add_nodes_from(tasks)
    for task in program.tasks:
        for prerequisite in task.after:
            if prerequisite in tasks:
                graph.add_edge(prerequisite, task.id)
    if not nx.is_directed_acyclic_graph(graph):
        return set()
    closure = nx.transitive_closure_dag(graph)
    return {
        (tasks[source].result, tasks[target].result)
        for source, target in closure.edges()
    }


def _object_ids(case: PublicCase) -> list[str]:
    return [obj.id for obj in case.objects]


def _object_types(case: PublicCase) -> dict[str, str]:
    return {obj.id: obj.type for obj in case.objects}


def _resolve_params(
    action_name: str,
    spec: ActionSpec,
    target: str | None,
    raw_params: dict[str, Any],
    case: PublicCase,
    catalog: Catalog,
    path: list[str | int],
) -> dict[str, Any]:
    for name in raw_params:
        if name not in spec.params:
            _fail("UNKNOWN_PARAM", [*path, "params", name], f"action {action_name} has no parameter {name!r}")

    target_type = _object_types(case).get(target) if target else None
    tool = case.robot.tool
    profile_keys: list[str] = []
    if tool:
        profile_keys.extend([f"tool:{tool}", tool])
    if target_type:
        profile_keys.append(target_type)
    profile_keys.append(action_name)

    def matching_profile_entries(param_name: str) -> list[ProfileParam]:
        entries: list[ProfileParam] = []
        for key in profile_keys:
            profile = catalog.profiles.get(key)
            if profile and param_name in profile:
                entries.append(profile[param_name])
        return entries

    resolved: dict[str, Any] = {}
    mandatory_map = case.technology.parameters.get(action_name, {})
    for param_name, param_spec in spec.params.items():
        entries = matching_profile_entries(param_name)
        mins = [v for v in [param_spec.min, *(e.min for e in entries)] if v is not None]
        maxs = [v for v in [param_spec.max, *(e.max for e in entries)] if v is not None]
        min_value = max(mins) if mins else None
        max_value = min(maxs) if maxs else None
        if min_value is not None and max_value is not None and min_value > max_value:
            _fail(
                "CONSTRAINT_CONFLICT",
                [*path, "params", param_name],
                f"empty constraint intersection for {action_name}.{param_name}",
            )
        overridable = param_spec.overridable and all(e.overridable for e in entries)
        explicit_present = param_name in raw_params
        if explicit_present:
            if not overridable:
                _fail(
                    "PARAM_NOT_OVERRIDABLE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name} is not overridable",
                )
            value: Any = raw_params[param_name]
        elif param_name in mandatory_map:
            value = mandatory_map[param_name]
        else:
            value = None
            for entry in entries:
                if entry.value is not None:
                    value = entry.value
                    break
            if value is None:
                value = param_spec.default
        if value is None:
            if param_spec.required:
                _fail(
                    "MISSING_PARAM",
                    [*path, "params", param_name],
                    f"required parameter {action_name}.{param_name} is missing",
                )
            continue
        if isinstance(value, str) and "$" in value:
            _fail(
                "UNKNOWN_VARIABLE",
                [*path, "params", param_name],
                f"unresolved variable in {action_name}.{param_name}",
            )
        if param_spec.type == "integer":
            if type(value) is not int:
                _fail(
                    "PARAM_TYPE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name} must be an integer",
                )
            numeric: int | float = value
        elif param_spec.type == "number":
            if type(value) is bool or not isinstance(value, (int, float)):
                _fail(
                    "PARAM_TYPE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name} must be a number",
                )
            if not math.isfinite(float(value)):
                _fail("PARAM_TYPE", [*path, "params", param_name], "non-finite parameter")
            numeric = float(value)
            value = numeric
        elif param_spec.type == "boolean":
            if type(value) is not bool:
                _fail(
                    "PARAM_TYPE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name} must be a boolean",
                )
            numeric = 0
        else:  # string
            if not isinstance(value, str):
                _fail(
                    "PARAM_TYPE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name} must be a string",
                )
            numeric = 0
        if param_spec.type in {"integer", "number"}:
            if min_value is not None and numeric < min_value:
                _fail(
                    "PARAM_OUT_OF_RANGE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name}={value} below {min_value}",
                )
            if max_value is not None and numeric > max_value:
                _fail(
                    "PARAM_OUT_OF_RANGE",
                    [*path, "params", param_name],
                    f"{action_name}.{param_name}={value} above {max_value}",
                )
        resolved[param_name] = value
    return resolved


def _substitute_value(
    value: Any,
    variables: dict[str, Any] | None,
    path: list[str | int],
) -> Any:
    if isinstance(value, str) and "$" in value:
        if not value.startswith("$") or len(value) < 2:
            _fail("INVALID_VARIABLE_REFERENCE", path, f"bad variable reference {value!r}")
        name = value[1:]
        if variables is None or name not in variables:
            _fail("UNKNOWN_VARIABLE", path, f"unknown procedure parameter ${name}")
        resolved = variables[name]
        if isinstance(resolved, str) and "$" in resolved:
            _fail("UNKNOWN_VARIABLE", path, f"unresolved variable ${name}")
        return resolved
    return value


class _Compiler:
    def __init__(self, answer: Ready, case: PublicCase, catalog: Catalog) -> None:
        self.answer = answer
        self.case = case
        self.catalog = catalog
        self.object_ids = _object_ids(case)
        self.stage_count = 0

    def canonical_expr(
        self, text: str, variables: dict[str, Any] | None, path: list[str | int]
    ) -> str:
        return _canonical(text, self.catalog, self.object_ids, variables, path)

    def expand_procedure(
        self,
        procedure_name: str,
        variables: dict[str, Any],
        stack: list[str],
        path: list[str | int],
        task_subject: str | None = None,
    ) -> list[StagePlan]:
        procedure = self.answer.procedures.get(procedure_name)
        if procedure is None:
            _fail("UNKNOWN_PROCEDURE", path, f"unknown procedure {procedure_name!r}")
        if procedure_name in stack:
            cycle = " -> ".join([*stack, procedure_name])
            _fail("RECURSION", path, f"recursive procedure expansion: {cycle}")
        if len(stack) >= MAX_PROCEDURE_DEPTH:
            _fail("RECURSION", path, "procedure expansion depth limit exceeded")
        stack2 = [*stack, procedure_name]
        if procedure.steps is not None:
            stages: list[StagePlan] = []
            for index, stage in enumerate(procedure.steps):
                stages.append(
                    self.expand_stage(
                        stage,
                        variables,
                        [*path, "steps", index],
                        task_subject=task_subject,
                    )
                )
            return stages
        assert procedure.call is not None
        callee = self.answer.procedures.get(procedure.call)
        if callee is None:
            _fail("UNKNOWN_PROCEDURE", [*path, "call"], f"unknown procedure {procedure.call!r}")
        args = procedure.args or {}
        bound = self.bind_arguments(callee, args, variables, [*path, "args"])
        return self.expand_procedure(
            procedure.call,
            bound,
            stack2,
            [*path, "call"],
            task_subject=task_subject,
        )

    def bind_arguments(
        self,
        procedure: Any,
        raw_args: dict[str, Any],
        caller_variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> dict[str, Any]:
        expected = list(procedure.parameters)
        for name in raw_args:
            if name not in expected:
                _fail("UNKNOWN_ARGUMENT", [*path, name], f"unknown argument {name!r}")
        for name in expected:
            if name not in raw_args:
                _fail("MISSING_ARGUMENT", [*path, name], f"missing argument {name!r}")
        bound: dict[str, Any] = {}
        for name in expected:
            bound[name] = _substitute_value(raw_args[name], caller_variables, [*path, name])
        return bound

    def expand_stage(
        self,
        stage: Stage,
        variables: dict[str, Any] | None,
        path: list[str | int],
        task_subject: str | None,
    ) -> StagePlan:
        self.stage_count += 1
        if self.stage_count > MAX_ACTIONS:
            _fail("STAGE_LIMIT", path, f"expanded actions exceed limit {MAX_ACTIONS}")
        action_name = stage.action
        spec = self.catalog.actions.get(action_name)
        if spec is None:
            _fail("UNKNOWN_ACTION", [*path, "action"], f"unknown action {action_name!r}")
        target: str | None = None
        if stage.target is not None:
            substituted_target = _substitute_value(stage.target, variables, [*path, "target"])
            if not isinstance(substituted_target, str) or not substituted_target:
                _fail("INVALID_TARGET", [*path, "target"], "target must resolve to an object id")
            if "$" in substituted_target:
                _fail("UNKNOWN_VARIABLE", [*path, "target"], "unresolved target variable")
            if substituted_target not in self.object_ids:
                _fail("UNKNOWN_OBJECT", [*path, "target"], f"unknown object {substituted_target!r}")
            target = substituted_target
            if spec.target_types and _object_types(self.case)[target] not in spec.target_types:
                _fail(
                    "TARGET_TYPE",
                    [*path, "target"],
                    f"object {target!r} has incompatible type for {action_name}",
                )
        elif spec.target_required:
            _fail("MISSING_TARGET", [*path, "target"], f"action {action_name} requires a target")

        raw_params: dict[str, Any] = {}
        for key, value in stage.params.items():
            raw_params[key] = _substitute_value(value, variables, [*path, "params", key])
        resolved_params = _resolve_params(
            action_name,
            spec,
            target,
            raw_params,
            self.case,
            self.catalog,
            path,
        )

        motion: list[MotionOptionPlan] = []
        if spec.planners:
            if not stage.motion:
                _fail(
                    "MOTION_REQUIRED",
                    [*path, "motion"],
                    f"action {action_name} requires a non-empty ordered motion list",
                )
            for j, option in enumerate(stage.motion):
                if option.planner not in self.catalog.planners:
                    _fail(
                        "UNKNOWN_PLANNER",
                        [*path, "motion", j, "planner"],
                        f"unknown planner {option.planner!r}",
                    )
                if option.planner not in spec.planners:
                    _fail(
                        "PLANNER_NOT_ALLOWED",
                        [*path, "motion", j, "planner"],
                        f"planner {option.planner!r} is not compatible with {action_name}",
                    )
                conditions = [
                    self.canonical_expr(expr, variables, [*path, "motion", j, "when", k])
                    for k, expr in enumerate(option.when)
                ]
                motion.append(
                    MotionOptionPlan(planner=option.planner, conditions=conditions)
                )
        else:
            if stage.motion is not None:
                _fail(
                    "MOTION_NOT_ALLOWED",
                    [*path, "motion"],
                    f"action {action_name} does not accept motion",
                )

        subject = target or task_subject
        return StagePlan(
            action=action_name,
            target=target,
            params=resolved_params,
            motion=motion,
            on_failure=stage.on_failure,
            subject=subject,
        )

    def task_subject_from_args(self, task: Task, bound: dict[str, Any] | None) -> str | None:
        candidates: list[Any] = []
        if bound:
            candidates.extend(bound.values())
        elif task.args:
            candidates.extend(task.args.values())
        for value in candidates:
            if isinstance(value, str) and value in self.object_ids:
                return value
        return None

    def compile(self) -> Program:
        answer = self.answer
        case = self.case
        state = case.execution_state

        # 1. Goals and required goals after normalization.
        goals: list[str] = []
        seen_goals: set[str] = set()
        for i, goal in enumerate(answer.goals):
            canonical = self.canonical_expr(goal, None, ["goals", i])
            if canonical in seen_goals:
                _fail("DUPLICATE_GOAL", ["goals", i], f"duplicate goal {canonical!r}")
            seen_goals.add(canonical)
            goals.append(canonical)

        requires = [
            self.canonical_expr(expr, None, ["technology", "requires", i])
            for i, expr in enumerate(case.technology.requires)
        ]
        preferences = [
            self.canonical_expr(expr, None, ["technology", "preferences", i])
            for i, expr in enumerate(case.technology.preferences)
        ]
        dependencies: list[tuple[str, str]] = []
        for i, dep in enumerate(case.technology.dependencies):
            before = self.canonical_expr(
                dep.before, None, ["technology", "dependencies", i, "before"]
            )
            after = self.canonical_expr(
                dep.after, None, ["technology", "dependencies", i, "after"]
            )
            dependencies.append((before, after))

        achieved_initial: list[str] = []
        if state is not None:
            for i, expr in enumerate(state.achieved):
                achieved_initial.append(
                    self.canonical_expr(expr, None, ["execution_state", "achieved", i])
                )
            state_remaining = [
                self.canonical_expr(expr, None, ["execution_state", "remaining", i])
                for i, expr in enumerate(state.remaining)
            ]
            if set(goals) != set(state_remaining):
                _fail(
                    "GOAL_MISMATCH",
                    ["goals"],
                    "ready goals must equal remaining goals of the snapshot",
                )
        elif requires and set(goals) != set(requires):
            _fail(
                "GOAL_MISMATCH",
                ["goals"],
                "ready goals must equal mandatory remaining goals",
            )

        # 2. Task count and after-DAG checks (before expansion).
        tasks = answer.tasks
        if len(tasks) > MAX_TASKS:
            _fail("TASK_LIMIT", ["tasks"], f"task count exceeds limit {MAX_TASKS}")
        task_ids = [task.id for task in tasks]
        if len(task_ids) != len(set(task_ids)):
            _fail("DUPLICATE_TASK_ID", ["tasks"], "duplicate task id")
        graph = nx.DiGraph()
        graph.add_nodes_from(task_ids)
        for i, task in enumerate(tasks):
            for dep_id in task.after:
                if dep_id not in task_ids:
                    _fail(
                        "UNKNOWN_TASK",
                        ["tasks", i, "after", dep_id],
                        f"unknown prerequisite task {dep_id!r}",
                    )
                graph.add_edge(dep_id, task.id)
        if not nx.is_directed_acyclic_graph(graph):
            cycle = nx.find_cycle(graph)
            _fail(
                "AFTER_CYCLE",
                ["tasks", cycle[0][0], "after"],
                f"dependency cycle: {cycle}",
            )

        # 3. Expand tasks.
        task_plans: list[TaskPlan] = []
        result_to_tasks: dict[str, list[str]] = {}
        for i, task in enumerate(tasks):
            base_path: list[str | int] = ["tasks", i]
            when = [
                self.canonical_expr(expr, None, [*base_path, "when", j])
                for j, expr in enumerate(task.when)
            ]
            result = self.canonical_expr(task.result, None, [*base_path, "result"])
            task_subject: str | None = None
            if task.call is not None:
                procedure = answer.procedures.get(task.call)
                if procedure is None:
                    _fail(
                        "UNKNOWN_PROCEDURE",
                        [*base_path, "call"],
                        f"unknown procedure {task.call!r}",
                    )
                bound = self.bind_arguments(
                    procedure, task.args or {}, None, [*base_path, "args"]
                )
                task_subject = self.task_subject_from_args(task, bound)
                stages = self.expand_procedure(
                    task.call, bound, [], [*base_path, "call"], task_subject=task_subject
                )
            else:
                assert task.steps is not None
                task_subject = self.task_subject_from_args(task, None)
                stages = [
                    self.expand_stage(
                        stage,
                        None,
                        [*base_path, "steps", j],
                        task_subject=task_subject,
                    )
                    for j, stage in enumerate(task.steps)
                ]

            # Handover confirmation requires a later retreat (mandatory exit).
            confirm_indices = [k for k, s in enumerate(stages) if s.action == "confirm_handover"]
            retreat_indices = [k for k, s in enumerate(stages) if s.action == "retreat"]
            if confirm_indices:
                last_confirm = max(confirm_indices)
                if not any(index > last_confirm for index in retreat_indices):
                    _fail(
                        "MISSING_EXIT",
                        [*base_path, "steps"],
                        "confirm_handover requires a subsequent retreat stage",
                    )

            plan = TaskPlan(
                id=task.id,
                after=list(task.after),
                priority=task.priority,
                when=when,
                result=result,
                stages=stages,
            )
            task_plans.append(plan)
            result_to_tasks.setdefault(result, []).append(task.id)

        # 4. Every goal must be reachable through a task result.
        produced_results = set(result_to_tasks)
        for i, goal in enumerate(goals):
            if goal not in produced_results:
                _fail(
                    "GOAL_UNREACHABLE",
                    ["goals", i],
                    f"no task produces goal {goal!r}",
                )

        # 5. Mandatory technology dependencies and artificial barriers.
        dep_graph = nx.DiGraph()
        mandatory_nodes: set[str] = set(goals) | set(requires)
        for before, after in dependencies:
            dep_graph.add_edge(before, after)
            mandatory_nodes.update([before, after])
        mandatory_nodes.update(preferences)
        if not nx.is_directed_acyclic_graph(dep_graph):
            _fail("DEPENDENCY_CYCLE", ["technology", "dependencies"], "cyclic technology requirements")
        dep_closure = nx.transitive_closure_dag(dep_graph)
        achieved_set = set(achieved_initial)
        for i, (before, after) in enumerate(dependencies):
            if before in achieved_set:
                continue
            before_tasks = result_to_tasks.get(before, [])
            after_tasks = result_to_tasks.get(after, [])
            if after in achieved_set:
                continue
            if not before_tasks or not after_tasks:
                _fail(
                    "MISSING_DEPENDENCY",
                    ["technology", "dependencies", i],
                    f"dependency {before} -> {after} is not represented by tasks",
                )
            for bt in before_tasks:
                for at in after_tasks:
                    if nx.has_path(graph, at, bt):
                        _fail(
                            "CONFLICTING_ORDER",
                            ["tasks", at, "after"],
                            f"task order contradicts mandatory dependency {before} -> {after}",
                        )
                    if not nx.has_path(graph, bt, at):
                        _fail(
                            "MISSING_DEPENDENCY",
                            ["technology", "dependencies", i],
                            f"graph does not enforce {before} before {after}",
                        )

        tasks_by_id = {plan.id: plan for plan in task_plans}
        for i, plan in enumerate(task_plans):
            for dep_id in plan.after:
                prerequisite = tasks_by_id[dep_id]
                allowed = (
                    prerequisite.result in dep_closure
                    and plan.result in dep_closure
                    and nx.has_path(dep_closure, prerequisite.result, plan.result)
                )
                if not allowed:
                    if prerequisite.result in mandatory_nodes and plan.result in mandatory_nodes:
                        _fail(
                            "ARTIFICIAL_ORDER",
                            ["tasks", i, "after", dep_id],
                            f"artificial barrier between independent results {prerequisite.result} and {plan.result}",
                        )
                    if (
                        plan.result in dep_closure
                        and prerequisite.result in dep_closure
                        and nx.has_path(dep_closure, plan.result, prerequisite.result)
                    ):
                        _fail(
                            "CONFLICTING_ORDER",
                            ["tasks", i, "after", dep_id],
                            "order contradicts mandatory dependency",
                        )

        # 6. Continuation checks from the execution snapshot.
        holding = state.holding if state is not None else case.robot.holding
        if state is not None and holding == "unknown" and task_plans:
            _fail(
                "OWNERSHIP_UNKNOWN",
                ["tasks"],
                "cannot issue commands while ownership after closing is unknown",
            )
        if state is not None:
            for i, plan in enumerate(task_plans):
                if plan.result in achieved_set:
                    _fail(
                        "GOAL_ALREADY_ACHIEVED",
                        ["tasks", i, "result"],
                        f"task result {plan.result!r} is already achieved",
                    )
                start_index = 0
                resumed = (
                    state.interrupted is not None
                    and state.interrupted.task_id == plan.id
                )
                if resumed and state.interrupted is not None:
                    start_index = min(state.interrupted.stage_index, len(plan.stages))
                held: str | None = holding
                waits_for_empty = "gripper_empty()" in plan.when
                for j in range(start_index, len(plan.stages)):
                    stage = plan.stages[j]
                    if (
                        stage.action in {"open_gripper", "confirm_handover"}
                        and stage.target
                        and f"delivered({stage.target})" in achieved_set
                    ):
                        _fail(
                            "REPEAT_HANDOVER",
                            ["tasks", i, "stages", j, "target"],
                            f"{stage.target!r} is already delivered",
                        )
                    if (
                        held is not None
                        and stage.action in {"move_above", "descend", "close_gripper"}
                        and not (start_index == 0 and waits_for_empty and not resumed)
                    ):
                        _fail(
                            "REGRASP_WITH_HELD",
                            ["tasks", i, "stages", j],
                            "continuation with a held object cannot start with capture",
                        )
                    if stage.action == "open_gripper":
                        held = None

        # 7. Program metadata and initial state.
        receiver = next((o.id for o in case.objects if o.type == "human"), None)
        station = next((o.id for o in case.objects if o.type == "handover_zone"), None)
        revision = state.revision + 1 if state is not None else 0
        tool = state.tool if state is not None and state.tool is not None else case.robot.tool
        initial_holding = state.holding if state is not None else case.robot.holding
        return Program(
            version="sg-1",
            goals=goals,
            tasks=task_plans,
            on_idle=answer.on_idle,
            revision=revision,
            initial_state=state,
            receiver=receiver,
            station=station,
            tool=tool,
            holding=initial_holding,
            objects=list(case.objects),
        )


def compile_program(
    answer: Ready,
    case: PublicCase,
    catalog: Catalog,
    *,
    registry: Any = None,
    bindings: Any = None,
) -> Any:
    """Compile sg-1 (legacy) or sg-2 (typed motion branches) programs.

    For sg-2 ``registry`` optionally supplies a loaded capability snapshot and
    ``bindings`` supplies closed stand-side geometry bindings.  Without
    bindings the resulting program is explicitly marked ``binding_unverified``.
    """
    if getattr(answer, "version", None) == "sg-2":
        from qwen_sg.sg2_compile import compile_sg2

        return compile_sg2(
            answer, case, catalog, registry=registry, bindings=bindings
        )
    if answer.status != "ready":
        raise CompileError("READY_REQUIRED", ["status"], "compile_program requires a ready answer")
    return _Compiler(answer, case, catalog).compile()
