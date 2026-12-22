"""Assembly assistance domain: three roles, catalog operations and patterns.

This module is deliberately symbolic and works without Webots, MoveIt, ROS or
robot hardware.  Physical feasibility is always reported as ``not_evaluated``:
the checks only verify catalog membership, role boundaries, declared motion
constraints and independent result predicates.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from qwen_sg.catalog import Catalog
from qwen_sg.compile import Program
from qwen_sg.engine import CommandRecord, Trace
from qwen_sg.models import Answer, PublicCase, StrictModel
from qwen_sg.oracle import Verdict
from qwen_sg.predicates import PredicateError, parse_predicate

Family = Literal["handover", "tool_use", "simple_placement"]
ExecutionPattern = Literal[
    "sequence",
    "independent",
    "repeated_items",
    "wait_for_operator",
    "tool_change",
    "conditional",
    "recovery",
]
ALL_FAMILIES: tuple[Family, ...] = ("handover", "tool_use", "simple_placement")
ALL_PATTERNS: tuple[ExecutionPattern, ...] = (
    "sequence",
    "independent",
    "repeated_items",
    "wait_for_operator",
    "tool_change",
    "conditional",
    "recovery",
)
PHYSICAL_FEASIBILITY = "not_evaluated"

_FAMILY_RESULT: dict[Family, str] = {
    "handover": "delivered",
    "tool_use": "operation_confirmed",
    "simple_placement": "placed",
}
_TOOL_USE_ACTIONS = {"dispense_path", "scan_label", "mark_point"}
_PLACEMENT_ACTIONS = {"place_on_seat", "confirm_placement", "orient_part"}
_TOOL_CHANGE_ACTIONS = {"mount_tool", "dismount_tool"}


class FamilySpec(StrictModel):
    examples: list[str] = Field(min_length=1)
    result: Literal["delivered", "operation_confirmed", "placed"]
    faults: list[str] = Field(default_factory=list)


class OperationSpec(StrictModel):
    tool: str = Field(min_length=1)
    target: str = Field(min_length=1)
    requires: list[str] = Field(default_factory=list)
    motion: list[str] = Field(default_factory=list)
    confirmation: str = Field(min_length=1)

    @field_validator("requires", "motion")
    @classmethod
    def _names(cls, values: list[str]) -> list[str]:
        for value in values:
            if not isinstance(value, str) or not value.replace("_", "").isalnum():
                raise ValueError(f"invalid identifier {value!r}")
        return values


class TestOnlyRecipe(StrictModel):
    family: Family
    task: str = Field(min_length=1)


class PilotQuota(StrictModel):
    train: dict[Family, int] = Field(default_factory=dict)
    validation: dict[Family, int] = Field(default_factory=dict)
    test: dict[Family, int] = Field(default_factory=dict)


class AssemblyCatalog(Catalog):
    version: Literal["assistance-1"] = "assistance-1"
    manipulators: int = Field(default=1, ge=1)
    families: dict[str, FamilySpec]
    operation_catalog: dict[str, OperationSpec]
    execution_patterns: list[ExecutionPattern]
    test_only_recipes: dict[str, TestOnlyRecipe] = Field(default_factory=dict)
    pilot_ready: dict[str, dict[str, int]] = Field(default_factory=dict)

    @field_validator("families")
    @classmethod
    def _families(cls, values: dict[str, FamilySpec]) -> dict[str, FamilySpec]:
        missing = set(ALL_FAMILIES) - set(values)
        if missing:
            raise ValueError(f"assembly catalog missing families: {sorted(missing)}")
        for family, spec in values.items():
            if family in _FAMILY_RESULT and spec.result != _FAMILY_RESULT[family]:
                raise ValueError(f"family {family} has wrong result {spec.result!r}")
        return values

    @field_validator("execution_patterns")
    @classmethod
    def _patterns(cls, values: list[ExecutionPattern]) -> list[ExecutionPattern]:
        if len(values) != len(set(values)):
            raise ValueError("execution_patterns must not repeat")
        if set(values) != set(ALL_PATTERNS):
            raise ValueError("execution_patterns must contain all seven patterns")
        return values

    @model_validator(mode="after")
    def _operations(self) -> AssemblyCatalog:
        for name, spec in self.operation_catalog.items():
            if name not in self.actions:
                raise ValueError(f"operation {name!r} is not in actions")
            for planner in spec.motion:
                if planner not in self.planners:
                    raise ValueError(f"operation {name!r} uses unknown planner {planner!r}")
            for requirement in spec.requires:
                if requirement not in self.predicates:
                    raise ValueError(f"operation {name!r} requires unknown predicate {requirement!r}")
            if spec.confirmation not in self.predicates:
                raise ValueError(f"operation {name!r} confirms unknown predicate {spec.confirmation!r}")
            action = self.actions[name]
            if spec.motion != action.planners:
                raise ValueError(f"operation {name!r} motion disagrees with action planners")
        for name, recipe in self.test_only_recipes.items():
            if recipe.family not in self.families:
                raise ValueError(f"test-only recipe {name!r} uses unknown family")
        for split, quotas in self.pilot_ready.items():
            for family, count in quotas.items():
                if family not in self.families:
                    raise ValueError(f"pilot_ready.{split} uses unknown family {family!r}")
                if count < 0:
                    raise ValueError("pilot_ready counts must be non-negative")
        return self

    def sg1_catalog(self) -> Catalog:
        cached = getattr(self, "_sg1_catalog_cached", None)
        if cached is None:
            cached = Catalog(
                name=self.name,
                actions=self.actions,
                planners=self.planners,
                predicates=self.predicates,
                profiles=self.profiles,
            )
            object.__setattr__(self, "_sg1_catalog_cached", cached)
        return cached


def default_assembly_catalog_path() -> Path:
    return Path(__file__).resolve().parent / "catalogs" / "assembly.yaml"


def load_assembly_catalog(path: Path | str) -> AssemblyCatalog:
    import yaml

    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("assembly catalog YAML must contain a mapping")
    return AssemblyCatalog.model_validate(raw)


@lru_cache(maxsize=4)
def load_default_assembly_catalog() -> AssemblyCatalog:
    return load_assembly_catalog(default_assembly_catalog_path())


class AssemblyCheck(StrictModel):
    passed: bool
    errors: list[str] = Field(default_factory=list)
    family: Family | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


class RoleDecision(StrictModel):
    status: Literal["ready", "blocked", "clarification_required"]
    family: Family | None = None
    secondary: list[Family] = Field(default_factory=list)
    operation: str | None = None
    reason: str | None = None
    missing: list[str] = Field(default_factory=list)


def classify_results(results: list[Family]) -> tuple[Family, list[Family]]:
    """Primary class follows the last mandatory result; others are secondary."""
    if not results:
        raise ValueError("at least one mandatory result is required")
    primary = results[-1]
    secondary: list[Family] = []
    for family in results[:-1]:
        if family != primary and family not in secondary:
            secondary.append(family)
    return primary, secondary


def classify_assistance(
    catalog: AssemblyCatalog,
    *,
    results: list[Family] | None = None,
    operation: str | None = None,
    requested_operation: str | None = None,
    ambiguous_target: bool = False,
    missing_profile: str | None = None,
    unavailable_operation: str | None = None,
    compatible_tool: bool = True,
) -> RoleDecision:
    """Small deterministic classifier used by fixtures and domain tests.

    It never invents operations outside ``catalog.operation_catalog`` and keeps
    handover of a tool separate from using that tool.
    """
    if ambiguous_target:
        return RoleDecision(
            status="clarification_required",
            reason="identity_of_target",
            missing=["identity_of_target"],
        )
    if missing_profile:
        return RoleDecision(
            status="clarification_required",
            reason="missing_required_profile",
            missing=[missing_profile],
        )
    if unavailable_operation:
        return RoleDecision(
            status="blocked",
            reason=f"operation {unavailable_operation!r} is not supported",
        )
    chosen_operation = requested_operation or operation
    if chosen_operation is not None:
        spec = catalog.operation_catalog.get(chosen_operation)
        if spec is None:
            return RoleDecision(
                status="blocked",
                reason=f"operation {chosen_operation!r} is absent from catalog",
            )
        if not compatible_tool:
            return RoleDecision(
                status="blocked",
                reason=f"no compatible tool for operation {chosen_operation!r}",
            )
        if results is not None:
            primary, secondary = classify_results(results)
            return RoleDecision(
                status="ready",
                family=primary,
                secondary=secondary,
                operation=chosen_operation,
            )
        return RoleDecision(
            status="ready",
            family="tool_use",
            secondary=[],
            operation=chosen_operation,
        )
    if not results:
        return RoleDecision(
            status="clarification_required",
            reason="intent_ambiguous",
            missing=["family_of_assistance"],
        )
    primary, secondary = classify_results(results)
    return RoleDecision(status="ready", family=primary, secondary=secondary)


def _action_names(program: Program) -> set[str]:
    return {
        stage.action
        for task in program.tasks
        for stage in task.stages
    }


def _object_types(case: PublicCase) -> dict[str, str]:
    return {obj.id: obj.type for obj in case.objects}


def _predicate_name(text: str) -> str:
    try:
        return parse_predicate(text).name
    except PredicateError:
        return ""


def _validate_operation_use(
    catalog: AssemblyCatalog,
    program: Program,
    case: PublicCase,
    operation_names: list[str],
) -> list[str]:
    errors: list[str] = []
    types = _object_types(case)
    all_stages = [stage for task in program.tasks for stage in task.stages]
    for operation in dict.fromkeys(operation_names):
        spec = catalog.operation_catalog.get(operation)
        if spec is None:
            errors.append(f"unknown_catalog_operation:{operation}")
            continue
        operation_stages = [stage for stage in all_stages if stage.action == operation]
        if not operation_stages:
            errors.append(f"operation_not_expanded:{operation}")
            continue
        mounted_ok = program.tool == spec.tool or any(
            stage.action == "mount_tool" and stage.target == spec.tool
            for stage in all_stages
        )
        if not mounted_ok:
            errors.append(f"wrong_tool:{operation}:expected_{spec.tool}")
        for stage in operation_stages:
            planners = [option.planner for option in stage.motion]
            if not set(planners) <= set(spec.motion):
                errors.append(f"operation_motion_not_allowed:{operation}:{planners}")
            if not spec.motion and planners:
                errors.append(f"operation_motion_forbidden:{operation}")
            target = stage.target
            if not target:
                errors.append(f"operation_target_missing:{operation}")
            else:
                target_type = types.get(target)
                # Operation target is the declared object category.
                if (
                    target_type != spec.target
                    and spec.target not in {"surface", "target"}
                ):
                    errors.append(
                        f"operation_target_mismatch:{operation}:{target_type}!={spec.target}"
                    )
            for requirement in spec.requires:
                in_motion = any(
                    _predicate_name(cond) == requirement
                    for option in stage.motion
                    for cond in option.conditions
                )
                if spec.motion and not in_motion:
                    errors.append(f"operation_requirement_missing:{operation}:{requirement}")
            confirmation_call = None
            try:
                confirmation_call = parse_predicate(
                    f"{spec.confirmation}({target})" if target else f"{spec.confirmation}()"
                )
            except PredicateError:
                errors.append(f"operation_confirmation_mismatch:{operation}")
            if confirmation_call is not None:
                key = confirmation_call.canonical()
                if key not in program.goals:
                    errors.append(f"operation_goal_missing:{operation}:{key}")
    return errors


def audit_assembly_program(
    answer: Answer,
    case: PublicCase,
    program: Program,
    catalog: AssemblyCatalog,
    family: Family,
    *,
    secondary: list[Family] | None = None,
    patterns: list[ExecutionPattern] | None = None,
) -> AssemblyCheck:
    """Check role boundaries, catalog operations and simple-placement rules.

    This is a symbolic audit only; ``physical_feasibility`` is not evaluated.
    """
    errors: list[str] = []
    secondary = secondary or []
    if answer.status != "ready":
        return AssemblyCheck(
            passed=False,
            errors=["program_not_ready"],
            family=family,
        )
    actions = _action_names(program)
    types = _object_types(case)
    operations = sorted(actions & set(catalog.operation_catalog))

    if family == "handover":
        mixed = actions & (_TOOL_USE_ACTIONS | _PLACEMENT_ACTIONS | _TOOL_CHANGE_ACTIONS)
        if mixed:
            errors.append(f"mixed_handover_and_tool_or_placement:{sorted(mixed)}")
        if (
            any(_predicate_name(goal) == "delivered" for goal in program.goals)
            and "confirm_handover" not in actions
        ):
            errors.append("handover_confirmation_missing")
        if operations:
            errors.append(f"handover_must_not_run_catalog_operation:{operations}")

    elif family == "tool_use":
        mixed = actions & {"open_gripper", "confirm_handover"}
        if mixed:
            errors.append(f"tool_use_must_not_handover_tool:{sorted(mixed)}")
        if actions & _PLACEMENT_ACTIONS:
            errors.append("mixed_tool_use_and_simple_placement")
        if not operations:
            errors.append("tool_use_missing_catalog_operation")
        errors.extend(_validate_operation_use(catalog, program, case, operations))
        if answer.status == "ready" and not any(
            _predicate_name(goal) == "operation_confirmed" for goal in program.goals
        ):
            # Goals use concrete confirmation predicates from the operation catalog.
            allowed_confirmations = {
                spec.confirmation for spec in catalog.operation_catalog.values()
            }
            if not any(_predicate_name(goal) in allowed_confirmations for goal in program.goals):
                errors.append("tool_use_confirmation_goal_missing")

    elif family == "simple_placement":
        allowed_operations = set()
        if "tool_use" in secondary:
            allowed_operations = set(_TOOL_USE_ACTIONS)
        if actions & {"open_gripper", "confirm_handover"}:
            errors.append("simple_placement_must_not_handover")
        extra_ops = set(operations) - allowed_operations
        if extra_ops:
            errors.append(f"mixed_simple_placement_and_operation:{sorted(extra_ops)}")
        if not {"place_on_seat", "confirm_placement"} <= actions:
            errors.append("simple_placement_actions_missing")
        seat_ids = {
            obj.id for obj in case.objects if obj.type in {"seat", "slot", "placement_zone"}
        }
        if not seat_ids:
            errors.append("simple_placement_seat_missing")
        placement_stages = [
            stage
            for task in program.tasks
            for stage in task.stages
            if stage.action in {"place_on_seat", "confirm_placement"}
        ]
        allowed_pairs: set[tuple[str, str]] = set()
        for pref in case.technology.preferences:
            try:
                call = parse_predicate(pref)
            except PredicateError:
                continue
            if call.name == "simple_placement_allowed" and len(call.args) == 2:
                allowed_pairs.add(
                    (str(call.args[0].value), str(call.args[1].value))
                )
        for stage in placement_stages:
            target = stage.target
            seat = stage.params.get("seat")
            if not isinstance(target, str) or target not in types:
                errors.append("simple_placement_unknown_object")
                continue
            if not isinstance(seat, str) or seat not in seat_ids:
                errors.append(f"simple_placement_unknown_seat:{seat}")
                continue
            if allowed_pairs and (target, seat) not in allowed_pairs:
                errors.append(f"simple_placement_not_allowed:{target}:{seat}")
            if not allowed_pairs:
                errors.append(f"simple_placement_profile_missing:{target}:{seat}")
        expected_goal = None
        for stage in placement_stages:
            if stage.action == "confirm_placement":
                target = stage.target
                seat = stage.params.get("seat")
                if isinstance(target, str) and isinstance(seat, str):
                    expected_goal = f"placed({target},{seat})"
        if expected_goal is None or expected_goal not in program.goals:
            errors.append("simple_placement_confirmation_goal_missing")
    else:  # pragma: no cover
        errors.append(f"unknown_family:{family}")

    return AssemblyCheck(
        passed=not errors,
        errors=errors,
        family=family,
        physical_feasibility=PHYSICAL_FEASIBILITY,
    )


class Recipe(StrictModel):
    """Closed description of the assistance actually requested from the robot."""

    family: Family | None = None
    task: str | None = None
    items: list[str] = Field(default_factory=list)
    order: list[str] = Field(default_factory=list)
    operation: str | None = None
    tool: str | None = None
    target: str | None = None
    seat: str | None = None
    goals: list[str] = Field(default_factory=list)
    allowed_achieved: list[str] = Field(default_factory=list)
    secondary_family: Family | None = None
    allowed_actions: list[str] | None = None
    allowed_params: dict[str, Any] = Field(default_factory=dict)
    allowed_planners: list[str] | None = None
    expected_terminal: Literal["completed", "replan_required", "operator_required"] = (
        "completed"
    )
    expected_holding: str | None = None
    initial_tool: str | None = None
    initial_holding: str | None = None
    test_only: bool = False

    @classmethod
    def from_scenario(cls, scenario: Any) -> Recipe:
        public = scenario.public_case()
        answer = scenario.answer if isinstance(scenario.answer, dict) else {}
        goals = list(scenario.required or answer.get("goals") or [])
        family = scenario.family
        operation = scenario.operation
        steps = _answer_steps(answer)
        if family == "tool_use":
            for step in steps:
                action = step.get("action")
                if action in {"dispense_path", "scan_label", "mark_point"}:
                    operation = operation or action
                    break
        tool: str | None = None
        target: str | None = None
        seat: str | None = None
        items: list[str] = []
        order: list[str] = []
        catalog = load_default_assembly_catalog()
        if family == "handover":
            for goal in goals:
                try:
                    call = parse_predicate(goal)
                except PredicateError:
                    continue
                if call.name == "delivered" and call.args:
                    item = str(call.args[0].value)
                    if item not in items:
                        items.append(item)
            if not items:
                for trace in scenario.traces:
                    if trace.id == "nominal" or not trace.expected.order:
                        items = list(trace.expected.order)
                        break
            tasks = [t for t in answer.get("tasks") or [] if isinstance(t, dict)]
            results = {
                str(t.get("result")): t
                for t in tasks
                if isinstance(t.get("result"), str)
            }
            for item in items:
                task = results.get(f"delivered({item})")
                if task is not None:
                    order.append(item)
            if public.technology.dependencies:
                nominal = next(
                    (t for t in scenario.traces if t.id == "nominal"), None
                )
                if nominal is not None and nominal.expected.order:
                    order = list(nominal.expected.order)
            else:
                order = []
        elif family == "tool_use":
            spec = catalog.operation_catalog.get(operation or "")
            if spec is not None:
                tool = spec.tool
            for step in steps:
                if step.get("action") == operation and isinstance(step.get("target"), str):
                    target = step["target"]
                    break
            if target is None and goals:
                try:
                    args = parse_predicate(goals[0]).args
                except PredicateError:
                    args = ()
                if args:
                    target = str(args[0].value)
        elif family == "simple_placement":
            for step in steps:
                if step.get("action") in {"place_on_seat", "confirm_placement"}:
                    target = target or (
                        str(step["target"])
                        if isinstance(step.get("target"), str)
                        else None
                    )
                    params = step.get("params") or {}
                    if isinstance(params.get("seat"), str):
                        seat = seat or params["seat"]
            if target is None or seat is None:
                for goal in goals:
                    try:
                        call = parse_predicate(goal)
                    except PredicateError:
                        continue
                    if call.name == "placed" and len(call.args) == 2:
                        target = target or str(call.args[0].value)
                        seat = seat or str(call.args[1].value)
                if target is None:
                    for step in steps:
                        if step.get("action") in {
                            "descend",
                            "close_gripper",
                            "orient_part",
                        } and isinstance(step.get("target"), str):
                            target = step["target"]
                            break
            if target is not None:
                items = [target]
        initial_tool = scenario.robot.tool
        initial_holding = scenario.robot.holding
        allowed_achieved: list[str] = []
        if public.execution_state is not None:
            if public.execution_state.tool is not None:
                initial_tool = public.execution_state.tool
            initial_holding = public.execution_state.holding
            allowed_achieved = list(public.execution_state.achieved)
        return cls(
            family=family,
            task=scenario.task_text,
            items=items,
            order=order,
            operation=operation,
            tool=tool,
            target=target,
            seat=seat,
            goals=goals,
            allowed_achieved=allowed_achieved,
            secondary_family=scenario.secondary_family,
            expected_terminal="completed",
            initial_tool=initial_tool,
            initial_holding=initial_holding,
            test_only=bool(scenario.test_only),
        )

    @classmethod
    def from_case(cls, case: Any) -> Recipe:
        public = case.public
        answer: dict[str, Any] = {}
        if case.answer_json:
            try:
                import json

                loaded = json.loads(case.answer_json)
                if isinstance(loaded, dict):
                    answer = loaded
            except (TypeError, ValueError):
                answer = {}
        goals = list(case.meta.get("required") or answer.get("goals") or [])
        family = case.family
        operation = case.operation or case.meta.get("operation")
        steps = _answer_steps(answer)
        if family == "tool_use" and operation is None:
            for step in steps:
                if step.get("action") in {"dispense_path", "scan_label", "mark_point"}:
                    operation = step["action"]
                    break
        catalog = load_default_assembly_catalog()
        tool = None
        target = None
        seat = None
        items: list[str] = []
        if family == "handover":
            for goal in goals:
                try:
                    call = parse_predicate(goal)
                except PredicateError:
                    continue
                if call.name == "delivered" and call.args:
                    items.append(str(call.args[0].value))
        elif family == "tool_use":
            spec = catalog.operation_catalog.get(operation or "")
            tool = spec.tool if spec else None
            for step in steps:
                if step.get("action") == operation and isinstance(step.get("target"), str):
                    target = step["target"]
                    break
        elif family == "simple_placement":
            for step in steps:
                if step.get("action") in {"place_on_seat", "confirm_placement"}:
                    if isinstance(step.get("target"), str):
                        target = target or step["target"]
                    params = step.get("params") or {}
                    if isinstance(params.get("seat"), str):
                        seat = seat or params["seat"]
            for goal in goals:
                try:
                    call = parse_predicate(goal)
                except PredicateError:
                    continue
                if call.name == "placed" and len(call.args) == 2:
                    target = target or str(call.args[0].value)
                    seat = seat or str(call.args[1].value)
            if target:
                items = [target]
        return cls(
            family=family,
            task=public.task,
            items=items,
            operation=operation,
            tool=tool,
            target=target,
            seat=seat,
            goals=goals,
            secondary_family=case.secondary_family,
            initial_tool=public.robot.tool,
            initial_holding=public.robot.holding,
            test_only=bool(case.test_only),
        )


def _answer_steps(answer: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for procedure in (answer.get("procedures") or {}).values():
        if isinstance(procedure, dict):
            steps.extend(s for s in procedure.get("steps") or [] if isinstance(s, dict))
    for task in answer.get("tasks") or []:
        if isinstance(task, dict):
            steps.extend(s for s in task.get("steps") or [] if isinstance(s, dict))
    return steps


def _default_allowed_actions(
    family: Family | None, recipe: Recipe, catalog: AssemblyCatalog
) -> set[str]:
    if family == "handover":
        return {
            "move_above",
            "descend",
            "close_gripper",
            "ascend",
            "move_to",
            "wait_for_receiver",
            "open_gripper",
            "confirm_handover",
            "retreat",
        }
    if family == "tool_use":
        allowed = {"move_above", "descend", "ascend", "retreat", "orient_part"}
        if recipe.operation:
            allowed.add(recipe.operation)
            allowed.update({"mount_tool", "dismount_tool"})
        return allowed
    if family == "simple_placement":
        allowed = {
            "move_above",
            "descend",
            "close_gripper",
            "ascend",
            "move_to",
            "orient_part",
            "place_on_seat",
            "confirm_placement",
            "retreat",
        }
        if recipe.secondary_family == "tool_use" or recipe.operation:
            if recipe.operation:
                allowed.add(recipe.operation)
            allowed.update({"mount_tool", "dismount_tool"})
        return allowed
    # Unknown family: only explicitly listed actions.
    return set()


def _constraint_ok(value: Any, constraint: Any) -> bool:
    if isinstance(constraint, dict):
        if "allowed" in constraint and isinstance(constraint["allowed"], list):
            return value in constraint["allowed"]
        low = constraint.get("min")
        high = constraint.get("max")
        if type(value) is bool or not isinstance(value, (int, float)):
            return not (low is not None or high is not None)
        if low is not None and value < low:
            return False
        return not (high is not None and value > high)
    if isinstance(constraint, (list, tuple)):
        if len(constraint) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool)
            for x in constraint
        ):
            low, high = constraint
            if type(value) is bool or not isinstance(value, (int, float)):
                return False
            return low <= value <= high
        return value in constraint
    return value == constraint


def _check_command_params(
    command: CommandRecord,
    recipe: Recipe,
    catalog: AssemblyCatalog,
    errors: list[str],
) -> None:
    action_spec = catalog.actions.get(command.action)
    if action_spec is None:
        return
    for name, value in command.params.items():
        spec = action_spec.params.get(name)
        if spec is None:
            errors.append(f"unknown_parameter:{command.action}:{name}")
            continue
        if spec.type in {"integer", "number"}:
            if type(value) is bool or not isinstance(value, (int, float)):
                errors.append(f"param_type:{command.action}:{name}")
                continue
            if spec.min is not None and value < spec.min:
                errors.append(f"param_out_of_range:{command.action}:{name}")
            if spec.max is not None and value > spec.max:
                errors.append(f"param_out_of_range:{command.action}:{name}")
        elif spec.type == "boolean" and type(value) is not bool or spec.type == "string" and not isinstance(value, str):
            errors.append(f"param_type:{command.action}:{name}")
    for scope in ("*", command.action):
        constraints = recipe.allowed_params.get(scope)
        if not isinstance(constraints, dict):
            continue
        for name, constraint in constraints.items():
            if name in command.params:
                if not _constraint_ok(command.params[name], constraint):
                    errors.append(
                        f"param_not_allowed:{command.action}:{name}={command.params[name]!r}"
                    )
            elif isinstance(constraint, dict) and constraint.get("required"):
                errors.append(f"param_missing:{command.action}:{name}")


def _confirmation_record(trace: Trace, key: str) -> bool:
    for record in trace.records:
        if (
            record.decision == "confirm"
            and key in record.reasons
            and record.source not in {"engine"}
        ):
            return True
        if record.decision == "confirmation" and record.reasons == [f"{key}=True"]:
            return True
    return False


def check_assembly(trace: Trace, recipe: Recipe) -> Verdict:
    """Symbolically verify a simulated trace against the requested assembly help.

    Only catalog membership, ownership/tool state, allowed parameters and
    independently confirmed results are evaluated.  Physical feasibility is
    never claimed (``not_evaluated``).
    """
    catalog = load_default_assembly_catalog()
    errors: list[str] = []
    family = recipe.family
    if recipe.operation is not None and recipe.operation not in catalog.operation_catalog:
        errors.append(f"unknown_catalog_operation:{recipe.operation}")
    if recipe.family is None:
        if recipe.operation is not None:
            family = "tool_use"
        elif recipe.seat is not None:
            family = "simple_placement"
        elif recipe.items:
            family = "handover"

    if trace.terminal != recipe.expected_terminal:
        errors.append(
            f"terminal: expected {recipe.expected_terminal}, got {trace.terminal}"
        )

    commands = [c for c in trace.commands if c.action != "controlled_stop"]
    allowed = (
        set(recipe.allowed_actions)
        if recipe.allowed_actions is not None
        else _default_allowed_actions(family, recipe, catalog)
    )
    for command in commands:
        if command.action not in allowed:
            errors.append(f"action_beyond_instruction:{command.action}")
        spec = catalog.actions.get(command.action)
        if spec is None:
            errors.append(f"unknown_action:{command.action}")
        else:
            if command.planner is not None and command.planner not in spec.planners:
                errors.append(
                    f"planner_not_allowed:{command.action}:{command.planner}"
                )
            if (
                recipe.allowed_planners is not None
                and command.planner is not None
                and command.planner not in recipe.allowed_planners
            ):
                errors.append(f"planner_not_allowed_by_recipe:{command.planner}")
        _check_command_params(command, recipe, catalog, errors)

    allowed_items = set(recipe.items)
    if family == "handover" and not allowed_items:
        for goal in recipe.goals:
            try:
                call = parse_predicate(goal)
            except PredicateError:
                continue
            if call.name == "delivered" and call.args:
                allowed_items.add(str(call.args[0].value))
    expected_goal_keys: list[str] = []
    if family == "handover":
        expected_goal_keys = [f"delivered({item})" for item in recipe.items]
        if not expected_goal_keys:
            expected_goal_keys = [g for g in recipe.goals if g.startswith("delivered")]
    elif family == "tool_use":
        if recipe.operation in catalog.operation_catalog:
            spec = catalog.operation_catalog[recipe.operation]
            if recipe.target:
                expected_goal_keys = [f"{spec.confirmation}({recipe.target})"]
        if not expected_goal_keys:
            confirmations = {
                s.confirmation for s in catalog.operation_catalog.values()
            }
            for goal in recipe.goals:
                try:
                    call = parse_predicate(goal)
                except PredicateError:
                    continue
                if call.name in confirmations:
                    expected_goal_keys.append(call.canonical())
    elif family == "simple_placement":
        if recipe.goals:
            expected_goal_keys = []
            for goal in recipe.goals:
                try:
                    expected_goal_keys.append(parse_predicate(goal).canonical())
                except PredicateError:
                    expected_goal_keys.append(goal)
        elif recipe.target and recipe.seat:
            expected_goal_keys = [f"placed({recipe.target},{recipe.seat})"]

    cur_holding: str | None = (
        recipe.initial_holding
        if recipe.initial_holding is not None
        else trace.initial_holding
    )
    cur_tool: str | None = (
        recipe.initial_tool
        if recipe.initial_tool is not None
        else trace.initial_tool
    )
    released_targets: set[str] = set()
    released_places: set[tuple[str, str]] = set()
    operation_counts: dict[str, int] = {}
    unconfirmed_mounts: set[str] = set()
    for command in commands:
        action = command.action
        target = command.target
        if command.holding_before is not None and cur_holding is None:
            cur_holding = command.holding_before
        if command.tool_before is not None and cur_tool is None:
            cur_tool = command.tool_before
        if action == "close_gripper":
            if cur_holding == "unknown":
                errors.append("capture_with_unknown_ownership")
            elif cur_holding is not None:
                errors.append(f"capture_while_holding:{cur_holding}")
            if family == "handover" and target not in allowed_items:
                errors.append(f"unexpected_capture:{target}")
            if family == "simple_placement" and recipe.target and target != recipe.target:
                errors.append(f"unexpected_capture:{target}")
            if family == "tool_use":
                errors.append(f"capture_beyond_instruction:{target}")
            cur_holding = target
        elif action in {"ascend", "move_to"}:
            if cur_holding is None or cur_holding == "unknown":
                errors.append(f"motion_without_holding:{action}")
        elif action == "open_gripper":
            if cur_holding is None:
                errors.append("release_without_holding")
            elif cur_holding == "unknown":
                errors.append("release_with_unknown_ownership")
            elif target != cur_holding:
                errors.append(f"release_wrong_object:{target}!={cur_holding}")
            if family != "handover":
                errors.append(f"release_beyond_instruction:{target}")
            elif target not in allowed_items:
                errors.append(f"unexpected_release:{target}")
            if target is not None:
                released_targets.add(target)
            cur_holding = None
        elif action == "confirm_handover":
            if family != "handover":
                errors.append(f"handover_beyond_instruction:{target}")
            elif target not in allowed_items:
                errors.append(f"unexpected_delivery:{target}")
            if target not in released_targets:
                errors.append(f"handover_without_release:{target}")
        elif action == "place_on_seat":
            if family != "simple_placement":
                errors.append(f"place_beyond_instruction:{target}")
            if cur_holding is None:
                errors.append("release_without_holding")
            elif cur_holding == "unknown":
                errors.append("release_with_unknown_ownership")
            elif target != cur_holding:
                errors.append(f"release_wrong_object:{target}!={cur_holding}")
            seat = command.params.get("seat")
            if recipe.target is not None and target != recipe.target:
                errors.append(f"unexpected_target:{target}")
            if recipe.seat is not None and seat != recipe.seat:
                errors.append(f"unauthorized_seat:{seat}")
            if isinstance(seat, str) and trace.final_state.facts.get(
                f"seat_free({seat})"
            ) is False:
                errors.append(f"seat_occupied_release:{seat}")
            if (
                isinstance(target, str)
                and isinstance(seat, str)
                and trace.final_state.facts.get(
                    f"simple_placement_allowed({target},{seat})"
                )
                is False
            ):
                errors.append(f"placement_not_allowed:{target},{seat}")
            if isinstance(target, str) and isinstance(seat, str):
                released_places.add((target, seat))
            cur_holding = None
        elif action == "confirm_placement":
            if family != "simple_placement":
                errors.append(f"placement_confirmation_beyond_instruction:{target}")
            seat = command.params.get("seat")
            if recipe.target is not None and target != recipe.target:
                errors.append(f"unexpected_target:{target}")
            if recipe.seat is not None and seat != recipe.seat:
                errors.append(f"unauthorized_seat:{seat}")
            if (
                isinstance(target, str)
                and isinstance(seat, str)
                and (target, seat) not in released_places
            ):
                errors.append(f"placement_without_release:{target},{seat}")
        elif action in catalog.operation_catalog:
            operation_counts[action] = operation_counts.get(action, 0) + 1
            if operation_counts[action] > 1:
                errors.append(f"repeat_operation:{action}")
            if recipe.operation is not None and action != recipe.operation or recipe.operation is None and family != "tool_use":
                errors.append(f"operation_beyond_instruction:{action}")
            spec = catalog.operation_catalog[action]
            active_tool = command.tool_before if command.tool_before is not None else cur_tool
            if active_tool != spec.tool or spec.tool in unconfirmed_mounts:
                errors.append(
                    f"wrong_tool:{action}:expected_{spec.tool}:got_{active_tool}"
                )
            if spec.tool in unconfirmed_mounts:
                errors.append(f"tool_mount_unconfirmed:{spec.tool}")
            if target is not None:
                fact_name = {
                    "dispense_path": "approved_path",
                    "scan_label": "scan_pose",
                    "mark_point": "approved_point",
                }[action]
                if trace.final_state.facts.get(f"{fact_name}({target})") is False:
                    errors.append(f"operation_precondition_false:{fact_name}:{target}")
            if recipe.target is not None and target != recipe.target:
                errors.append(f"unexpected_target:{target}")
        elif action == "mount_tool":
            if target is None:
                errors.append("mount_target_missing")
            elif family == "tool_use" and recipe.tool is not None and target != recipe.tool:
                errors.append(f"wrong_tool_mount:{target}:expected_{recipe.tool}")
            if cur_tool == target:
                errors.append(f"repeat_mount:{target}")
            elif cur_tool is not None:
                errors.append(f"mount_with_tool_installed:{cur_tool}")
            mount_key = f"tool_mounted({target})" if target is not None else ""
            confirmed_mount = target is not None and _confirmation_record(trace, mount_key)
            if target is not None and not confirmed_mount:
                unconfirmed_mounts.add(target)
                if recipe.expected_terminal == "completed":
                    errors.append(f"mount_unconfirmed:{target}")
            if confirmed_mount and target is not None:
                unconfirmed_mounts.discard(target)
                cur_tool = target
        elif action == "dismount_tool":
            if cur_tool != target:
                errors.append(f"dismount_wrong_tool:{target}!={cur_tool}")
            cur_tool = None
        elif action == "orient_part":
            if family != "simple_placement":
                errors.append(f"orientation_beyond_instruction:{target}")
            if recipe.target is not None and target != recipe.target:
                errors.append(f"unexpected_target:{target}")

    if recipe.expected_terminal == "completed":
        for key in expected_goal_keys:
            if key not in trace.final_state.achieved:
                errors.append(f"result_not_achieved:{key}")
            if trace.final_state.facts.get(key) is not True:
                errors.append(f"result_not_confirmed:{key}")
            if not _confirmation_record(trace, key):
                errors.append(f"result_without_independent_confirmation:{key}")
        extra_achieved = (
            set(trace.final_state.achieved)
            - set(expected_goal_keys)
            - set(recipe.allowed_achieved)
        )
        if extra_achieved:
            errors.append(f"unexpected_results:{sorted(extra_achieved)}")
        if family == "handover":
            order = list(trace.order)
            if len(order) != len(set(order)):
                errors.append(f"duplicate_delivery:{order}")
            if recipe.order:
                if order != recipe.order:
                    errors.append(f"order: expected {recipe.order}, got {order}")
            elif allowed_items and set(order) != allowed_items:
                errors.append(
                    f"delivery_set: expected {sorted(allowed_items)}, got {sorted(set(order))}"
                )
            elif allowed_items and len(order) != len(allowed_items):
                errors.append(f"delivery_count:{order}")
        elif family == "tool_use":
            if recipe.operation and operation_counts.get(recipe.operation, 0) == 0:
                errors.append(f"operation_missing:{recipe.operation}")
            if recipe.operation and operation_counts.get(recipe.operation, 0) > 1:
                errors.append(f"repeat_operation:{recipe.operation}")
        elif family == "simple_placement":
            actions = [c.action for c in commands]
            if "place_on_seat" not in actions:
                errors.append("placement_missing")
            if "confirm_placement" not in actions:
                errors.append("placement_confirmation_missing")
            if trace.final_state.holding not in (None,):
                errors.append(f"holding_after_placement:{trace.final_state.holding}")
    elif (
        recipe.expected_holding is not None
        and trace.final_state.holding != recipe.expected_holding
    ):
        errors.append(
            f"holding: expected {recipe.expected_holding}, got {trace.final_state.holding}"
        )
    if recipe.expected_terminal != "completed":
        # A failed episode must not claim independently confirmed completion.
        for key in expected_goal_keys:
            if key in trace.final_state.achieved:
                errors.append(f"false_result_claim:{key}")

    checks = {
        "ownership": not any(
            token in error
            for error in errors
            for token in ("holding", "release", "capture", "ownership")
        ),
        "tool": not any("tool" in error for error in errors),
        "params": not any("param" in error for error in errors),
        "result": not any(
            token in error
            for error in errors
            for token in ("result", "confirmation", "delivery", "placement")
        ),
        "scope": not any("beyond_instruction" in error for error in errors),
    }
    return Verdict(
        passed=not errors,
        errors=errors,
        actual_terminal=trace.terminal,
        actual_order=list(trace.order),
        actual_first_planner=trace.first_planner,
        actual_pauses=trace.pauses,
        actual_holding=trace.final_state.holding,
        expected_terminal=recipe.expected_terminal,
        expected_order=list(recipe.order),
        family=family,
        physical_feasibility=PHYSICAL_FEASIBILITY,
        checks=checks,
    )


__all__ = [
    "ALL_FAMILIES",
    "ALL_PATTERNS",
    "PHYSICAL_FEASIBILITY",
    "AssemblyCatalog",
    "AssemblyCheck",
    "ExecutionPattern",
    "Family",
    "FamilySpec",
    "OperationSpec",
    "PilotQuota",
    "Recipe",
    "RoleDecision",
    "TestOnlyRecipe",
    "audit_assembly_program",
    "check_assembly",
    "classify_assistance",
    "classify_results",
    "default_assembly_catalog_path",
    "load_assembly_catalog",
    "load_default_assembly_catalog",
]
