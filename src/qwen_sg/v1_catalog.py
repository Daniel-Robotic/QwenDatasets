"""v1 operation vocabularies, predicates and capability classification.

The vocabulary is a closed, versioned dictionary.  Public inputs name a
vocabulary and the operations/pairs/goals allowed for that example; the model
never invents operations, predicates, tools or coordinates.  Each operation
states preconditions, confirmed effects, node outcomes, invalidated facts and
whether it needs an external decision.  Operations that are unsupported or
require an external decision cannot be executed autonomously by a graph.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Mapping

from pydantic import Field, field_validator

from qwen_sg.models import StrictModel
from qwen_sg.v1_registry import (
    GOAL_TYPES,
    V1_PAIR_SET,
    validate_motion_contract,
)

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,95}$")
_FACT_RE = re.compile(
    r"^[a-z][a-z0-9_]*\(([A-Za-z][A-Za-z0-9_.-]*(,[A-Za-z][A-Za-z0-9_.-]*)*)?\)$"
)

ActionKind = Literal[
    "motion",
    "action",
    "observe",
    "compare",
    "control",
    "servo",
    "trajectory",
    "tool",
    "handover",
    "composite",
    "external",
    "unsupported",
]
MotionShape = Literal["", "free", "linear", "circular", "sequence"]


class PredicateSpec(StrictModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    arg_types: list[Literal["object", "zone", "tool", "human", "goal_ref", "id"]] = Field(
        default_factory=list
    )
    description: str
    effect: bool = False
    condition: bool = True

    @property
    def arity(self) -> int:
        return len(self.arg_types)


class OperationSpec(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,95}$")
    kind: ActionKind
    family: str
    description: str
    goal_types: list[str] = Field(default_factory=list)
    motion_shape: MotionShape = ""
    profile: str | None = None
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    outcomes: list[str] = Field(default_factory=list)
    invalidated_facts: list[str] = Field(default_factory=list)
    external_permission: bool = False
    autonomous_execution_allowed: bool = True
    requires_installed_tool: bool = False
    requires_available_tool: bool = False
    requires_tool_capabilities: list[str] = Field(default_factory=list)
    change_method: str | None = None
    requires_external_decision: bool = False
    constraints: list[str] = Field(default_factory=list)
    ttl_required: bool = False
    stop_confirmation_on_loss: bool = False
    trajectory_versions: bool = False
    supported_target_types: list[str] = Field(default_factory=list)

    @field_validator("effects", "preconditions", "invalidated_facts", "outcomes")
    @classmethod
    def _unique(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("operation lists must not repeat entries")
        return values

    @field_validator("goal_types")
    @classmethod
    def _goals(cls, values: list[str]) -> list[str]:
        for value in values:
            if value not in GOAL_TYPES:
                raise ValueError(f"unknown goal type {value!r} in operation")
        if len(values) != len(set(values)):
            raise ValueError("operation goal_types must be unique")
        return values

    @property
    def produces_motion(self) -> bool:
        return self.kind == "motion" or self.kind in {"servo", "trajectory"}

    @property
    def node_action_outcomes(self) -> list[str]:
        # Expose the operation's own outcomes so the program prompt matches
        # the graph validator (motion: done/interrupted/plan_failed,
        # observe: observed/unavailable, etc.).
        if self.outcomes:
            return list(self.outcomes)
        if self.kind == "observe":
            return ["observed", "unavailable"]
        if self.kind == "motion" or self.kind in {"servo", "trajectory"}:
            return ["done", "interrupted", "plan_failed"]
        return ["done", "failed"]


class Vocabulary(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
    version: str = "1.0"
    operations: dict[str, OperationSpec]
    predicates: dict[str, PredicateSpec]
    allowed_profiles: list[str] = Field(default_factory=lambda: ["normal", "slow", "compare"])
    profile_permissions: dict[str, list[str]] = Field(default_factory=dict)
    goal_types: list[str] = Field(default_factory=lambda: list(GOAL_TYPES))

    @field_validator("operations")
    @classmethod
    def _ops(cls, values: dict[str, OperationSpec]) -> dict[str, OperationSpec]:
        for key, spec in values.items():
            if key != spec.id:
                raise ValueError(f"operation key {key!r} != id {spec.id!r}")
        return values

    @field_validator("predicates")
    @classmethod
    def _preds(cls, values: dict[str, PredicateSpec]) -> dict[str, PredicateSpec]:
        for key, spec in values.items():
            if key != spec.name:
                raise ValueError(f"predicate key {key!r} != name {spec.name!r}")
        return values

    def public_payload(self) -> dict[str, Any]:
        """Deterministic vocabulary block used in the program system prompt.

        It includes signatures, effects, outcomes, predicate syntax,
        priorities, wildcard/limits and type compatibility — never the
        preference table, metrics, test paths or cube.json example.
        """
        return {
            "name": self.name,
            "version": self.version,
            "allowed_profiles": list(self.allowed_profiles),
            "profile_permissions": {
                key: list(value) for key, value in sorted(self.profile_permissions.items())
            },
            "operations": {
                key: {
                    "kind": spec.kind,
                    "family": spec.family,
                    "goal_types": list(spec.goal_types),
                    "motion_shape": spec.motion_shape,
                    "profile": spec.profile,
                    "preconditions": list(spec.preconditions),
                    "effects": list(spec.effects),
                    "outcomes": list(spec.node_action_outcomes),
                    "invalidated_facts": list(spec.invalidated_facts),
                    "external_permission": spec.external_permission,
                    "autonomous_execution_allowed": spec.autonomous_execution_allowed,
                    "requires_installed_tool": spec.requires_installed_tool,
                    "requires_available_tool": spec.requires_available_tool,
                    "requires_tool_capabilities": list(spec.requires_tool_capabilities),
                    "constraints": list(spec.constraints),
                    "ttl_required": spec.ttl_required,
                    "stop_confirmation_on_loss": spec.stop_confirmation_on_loss,
                    "trajectory_versions": spec.trajectory_versions,
                }
                for key, spec in sorted(self.operations.items())
            },
            "predicates": {
                key: {
                    "args": list(spec.arg_types),
                    "description": spec.description,
                    "effect": spec.effect,
                }
                for key, spec in sorted(self.predicates.items())
            },
            "graph_rules": {
                "predicate_syntax": "name(arg1,arg2); no spaces, no arbitrary code",
                "priorities": "integer 0..255, default 100; smaller wins; equal conflict is AMBIGUOUS_EDGE",
                "wildcard": "from:'*' applies only when no local edge matched and node admits the outcome",
                "limits": "nodes<=96, edges<=384, max_visits/max_ticks 1..32, execution limit 512 node visits",
                "terminal_outcomes": "success/failure/operator/replan have no outgoing outcomes",
                "unknown": "unknown fact never satisfies a condition or grants permission",
                "node_outcomes": {
                    "motion": ["done", "interrupted", "plan_failed"],
                    "action": "exact outcomes of the selected operation",
                    "parallel": ["done", "failed"],
                    "observe": ["observed", "unavailable"],
                    "condition": ["yes", "no", "unknown"],
                    "wait": ["met", "timeout"],
                    "terminal": [],
                },
                "catalog_actions_only": "node action must be listed in public.catalog.actions",
                "motion_goal_ref": "target equals catalog.goals[goal_ref][1] and action equals catalog.goals[goal_ref][2]",
                "exhausted_to": "must point to a terminal operator or failure node, never replan",
            },
        }


def _op(
    id: str,
    kind: ActionKind,
    family: str,
    description: str,
    *,
    goal_types: list[str] | None = None,
    motion_shape: MotionShape = "",
    preconditions: list[str] | None = None,
    effects: list[str] | None = None,
    outcomes: list[str] | None = None,
    invalidated: list[str] | None = None,
    external_permission: bool = False,
    autonomous: bool = True,
    requires_installed_tool: bool = False,
    requires_available_tool: bool = False,
    requires_tool_capabilities: list[str] | None = None,
    change_method: str | None = None,
    requires_external_decision: bool = False,
    constraints: list[str] | None = None,
    ttl_required: bool = False,
    stop_confirmation_on_loss: bool = False,
    trajectory_versions: bool = False,
    targets: list[str] | None = None,
    profile: str | None = None,
) -> OperationSpec:
    return OperationSpec(
        id=id,
        kind=kind,
        family=family,
        description=description,
        goal_types=list(goal_types or []),
        motion_shape=motion_shape,
        profile=profile,
        preconditions=list(preconditions or []),
        effects=list(effects or []),
        outcomes=list(outcomes or []),
        invalidated_facts=list(invalidated or []),
        external_permission=external_permission,
        autonomous_execution_allowed=autonomous,
        requires_installed_tool=requires_installed_tool,
        requires_available_tool=requires_available_tool,
        requires_tool_capabilities=list(requires_tool_capabilities or []),
        change_method=change_method,
        requires_external_decision=requires_external_decision,
        constraints=list(constraints or []),
        ttl_required=ttl_required,
        stop_confirmation_on_loss=stop_confirmation_on_loss,
        trajectory_versions=trajectory_versions,
        supported_target_types=list(targets or []),
    )


def _pred(
    name: str,
    args: list[str],
    description: str,
    *,
    effect: bool = False,
    condition: bool = True,
) -> PredicateSpec:
    return PredicateSpec(
        name=name,
        arg_types=args,  # type: ignore[arg-type]
        description=description,
        effect=effect,
        condition=condition,
    )


_PICK_PLACE_OPERATIONS: list[OperationSpec] = [
    _op("approach", "motion", "transfer",
        "Локальный прямой подвод к доступному предмету над ним.",
        goal_types=["pose", "named", "joints"], motion_shape="free",
        preconditions=["pickable($target)"], effects=["approached($target)"],
        outcomes=["done", "interrupted", "plan_failed"],
        constraints=["local_direct_approach_only", "no_side_approach_in_base_profile"],
        targets=["cube", "part", "bracket", "tool", "container"]),
    _op("descend", "motion", "transfer",
        "Строго линейное опускание к точке захвата.",
        goal_types=["pose"], motion_shape="linear",
        preconditions=["approached($target)", "motion_permitted()"],
        effects=["at_grasp($target)"], outcomes=["done", "interrupted", "plan_failed"],
        invalidated=["transfer_ready"], constraints=["strict_linear", "direct_required"],
        targets=["cube", "part", "bracket"]),
    _op("grasp", "action", "transfer",
        "Закрыть установленный захват на предмете и подтвердить удержание.",
        preconditions=["pickable($target)", "installed_tool(grasp)", "tool_capability(grasp)"],
        effects=["holding($target)"], outcomes=["done", "failed"],
        invalidated=["pickable"], requires_installed_tool=True,
        requires_tool_capabilities=["grasp"], targets=["cube", "part", "bracket"]),
    _op("lift", "motion", "transfer",
        "Строго линейно поднять удерживаемый предмет.",
        goal_types=["pose"], motion_shape="linear",
        preconditions=["holding($target)", "at_grasp($target)", "motion_permitted()", "lift_reference_available($target)"],
        effects=["lifted($target)", "transfer_ready($target)"],
        outcomes=["done", "interrupted", "plan_failed"],
        requires_installed_tool=True, requires_tool_capabilities=["hold"],
        constraints=["strict_linear", "requires_current_lift_reference"],
        targets=["cube", "part", "bracket"]),
    _op("transfer", "motion", "transfer",
        "Перенос удерживаемого предмета к целевой зоне/человеку.",
        goal_types=["pose", "named", "joints", "cartesian"],
        motion_shape="free",
        preconditions=["holding($held)", "transfer_ready($held)", "motion_permitted()"],
        effects=["at_transfer($target)"],
        outcomes=["done", "interrupted", "plan_failed"],
        requires_installed_tool=True, requires_tool_capabilities=["hold"],
        constraints=["empty_hold_transfer_forbidden", "detour_requires_alternative_corridor"],
        targets=["zone", "human", "seat"]),
    _op("lower", "motion", "transfer",
        "Строго линейно опустить предмет к месту укладки.",
        goal_types=["pose"], motion_shape="linear",
        preconditions=["holding($held)", "transfer_ready($held)", "at_transfer($target)", "motion_permitted()"],
        effects=["at_placement($target)"],
        outcomes=["done", "interrupted", "plan_failed"],
        requires_installed_tool=True, requires_tool_capabilities=["hold"],
        constraints=["strict_linear", "direct_required", "failed_lower_exhausts_attempt"],
        targets=["zone", "seat"]),
    _op("release", "action", "transfer",
        "Запросить отпускание предмета; подтверждение состояния захвата обязательно.",
        preconditions=["holding($target)", "at_placement($target)", "installed_tool(release)", "tool_capability(release)"],
        effects=["grip_empty", "released($target)"],
        outcomes=["done", "failed"], invalidated=["holding"],
        requires_installed_tool=True, requires_tool_capabilities=["release"],
        constraints=["no_release_before_placement"],
        targets=["cube", "part", "bracket"]),
    _op("verify", "observe", "transfer",
        "Независимо перепроверить результат укладки и состояние захвата.",
        preconditions=[], effects=["observed_scene"], outcomes=["observed", "unavailable"],
        constraints=["must_distinguish_placed_from_unconfirmed"],
        targets=[]),
    _op("refresh_scene", "observe", "transfer",
        "Получить актуальную сцену, удержание, применимость прежних ссылок и разрешения.",
        preconditions=[], effects=["scene_fresh"], outcomes=["observed", "unavailable"],
        targets=[]),
    # Handover / human interaction
    _op("request_handover", "handover", "handover",
        "Запросить готовность человека принять предмет.",
        preconditions=["holding($held)", "motion_permitted()"],
        effects=["receiver_requested($target)"],
        outcomes=["done", "failed", "interrupted"], targets=["human", "zone"]),
    _op("wait_for_receiver", "action", "handover",
        "Дождаться явной подтверждённой готовности получателя до отпускания.",
        preconditions=["receiver_requested($target)"],
        effects=["receiver_ready($target)"], outcomes=["done", "failed"],
        constraints=["explicit_receiver_readiness_required"],
        targets=["human", "zone"]),
    _op("cancel_handover_request", "action", "handover",
        "Явно аннулировать запрос передачи конкретному получателю до повторного запроса.",
        preconditions=[],
        effects=["receiver_request_cleared($target)"], outcomes=["done", "failed"],
        targets=["human", "zone"]),
    _op("handover", "motion", "handover",
        "Переместить удерживаемый предмет к точке передачи человеку.",
        goal_types=["pose", "named"], motion_shape="free",
        preconditions=["holding($held)", "receiver_ready($target)", "motion_permitted()"],
        effects=["at_handover($held,$target)"],
        outcomes=["done", "interrupted", "plan_failed"],
        requires_installed_tool=True, requires_tool_capabilities=["hold"],
        targets=["human", "zone"]),
    _op("release_to_human", "action", "handover",
        "Отпустить предмет человеку только при подтверждённой готовности получателя.",
        preconditions=["holding($target)"],
        effects=["handed_over($target,$zone)", "grip_empty"],
        outcomes=["done", "failed"], invalidated=["holding"],
        requires_installed_tool=True, requires_tool_capabilities=["release"],
        constraints=["explicit_receiver_readiness_required"],
        targets=["human", "zone"]),
    _op("confirm_handover", "observe", "handover",
        "Независимо подтвердить, что предмет принят человеком.",
        preconditions=[], effects=["observed_handover"], outcomes=["observed", "unavailable"],
        targets=["human", "zone"]),
    # Tool use / change
    _op("apply_tool", "tool", "tool_use",
        "Применить установленный инструмент с требуемой возможностью.",
        preconditions=["installed_tool($target)", "tool_capability(apply)"],
        effects=["tool_action_completed($target)"], outcomes=["done", "failed"],
        requires_installed_tool=True, requires_available_tool=True,
        requires_tool_capabilities=["apply"], targets=["tool"]),
    _op("dispense_path", "tool", "tool_use",
        "Нанести материал дозатором по указанной траектории/точкам.",
        preconditions=["installed_tool($target)", "tool_capability(dispense)"],
        effects=["tool_action_completed($target)"], outcomes=["done", "failed"],
        requires_installed_tool=True, requires_available_tool=True,
        requires_tool_capabilities=["dispense"], targets=["tool"]),
    _op("mark_point", "tool", "tool_use",
        "Выполнить отметку маркером в связанной точке детали; результат требует независимого наблюдения.",
        preconditions=["installed_tool($target)", "tool_capability(mark)"],
        effects=["mark_applied($target)"], outcomes=["done", "failed"],
        requires_installed_tool=True, requires_available_tool=True,
        requires_tool_capabilities=["mark"], targets=["tool"]),
    _op("scan_label", "tool", "tool_use",
        "Считать метку сканером.",
        preconditions=["installed_tool($target)", "tool_capability(scan)"],
        effects=["tool_action_completed($target)"], outcomes=["done", "failed"],
        requires_installed_tool=True, requires_available_tool=True,
        requires_tool_capabilities=["scan"], targets=["tool"]),
    _op("confirm_tool_use", "observe", "tool_use",
        "Подтвердить результат применения инструмента.",
        preconditions=[], effects=["observed_tool_use"], outcomes=["observed", "unavailable"],
        targets=["tool"]),
    _op("mount_tool", "tool", "tool_change",
        "Установить доступный инструмент через разрешённый способ смены.",
        preconditions=["tool_available($target)", "tool_change_permitted($target)"],
        effects=["installed_tool($target)", "tool_switched($target)"],
        outcomes=["done", "failed"], invalidated=["tcp_binding", "transfer_ready"],
        requires_available_tool=True, change_method="explicit", targets=["tool"]),
    _op("dismount_tool", "tool", "tool_change",
        "Снять установленный инструмент; старые TCP-привязки инвалидируются.",
        preconditions=["installed_tool($target)"],
        effects=["tool_available($target)"], outcomes=["done", "failed"],
        invalidated=["tcp_binding", "installed_tool", "transfer_ready"],
        requires_installed_tool=True, change_method="explicit", targets=["tool"]),
    _op("change_tool", "tool", "tool_change",
        "Сменить инструмент; требуется явный способ смены и проектирование заново.",
        preconditions=["tool_available($target)", "tool_change_permitted($target)"],
        effects=["tool_switched($target)", "installed_tool($target)"],
        outcomes=["done", "failed"], invalidated=["tcp_binding", "transfer_ready"],
        requires_available_tool=True, change_method="explicit", targets=["tool"]),
    # Composite tasks
    _op("place_part", "composite", "composite",
        "Составная укладка детали в посадочное место.",
        preconditions=["holding($target)", "motion_permitted()"],
        effects=["part_placed($target,$zone)", "grip_empty"],
        outcomes=["done", "failed", "interrupted"],
        requires_installed_tool=True, requires_tool_capabilities=["hold", "release"],
        constraints=["dependency_order_required"], targets=["part", "zone"]),
    _op("confirm_placement", "observe", "composite",
        "Подтвердить укладку и пустой захват в составной задаче.",
        preconditions=[], effects=["observed_placement"],
        outcomes=["observed", "unavailable"], targets=["part", "zone"]),
    # Servo
    _op("servo_start", "servo", "servo",
        "Активировать Servo по ссылке на профиль; требуется TTL и разрешение.",
        preconditions=["servo_profile_valid($target)", "motion_permitted()"],
        effects=["servo_active($target)"], outcomes=["done", "failed", "interrupted"],
        constraints=["ttl_required", "loss_requires_stop_confirmation"],
        ttl_required=True, stop_confirmation_on_loss=True, profile="servo_normal",
        targets=["servo_profile"]),
    _op("servo_command", "servo", "servo",
        "Выполнить шаг Servo в рамках активного профиля и срока действия.",
        preconditions=["servo_active($target)", "servo_ttl_valid($target)", "motion_permitted()"],
        effects=["servo_step($target)"], outcomes=["done", "failed", "interrupted"],
        constraints=["ttl_required", "loss_requires_stop_confirmation"],
        ttl_required=True, stop_confirmation_on_loss=True, profile="servo_normal",
        targets=["servo_profile"]),
    _op("servo_stop", "control", "servo",
        "Остановить Servo и подтвердить остановку.",
        preconditions=["servo_active($target)"],
        effects=["servo_stopped($target)"], outcomes=["done", "failed"],
        invalidated=["servo_active"], stop_confirmation_on_loss=True,
        targets=["servo_profile"]),
    # Trajectory lifecycle
    _op("trajectory_import", "trajectory", "trajectory",
        "Импортировать траекторию и сохранить ссылку с версией.",
        preconditions=[], effects=["trajectory_loaded($target)"],
        outcomes=["done", "failed"], trajectory_versions=True,
        constraints=["versioned_reference"], targets=["trajectory"]),
    _op("trajectory_validate", "trajectory", "trajectory",
        "Проверить импортированную версию траектории.",
        preconditions=["trajectory_loaded($target)"],
        effects=["trajectory_validated($target)"], outcomes=["done", "failed"],
        trajectory_versions=True, targets=["trajectory"]),
    _op("trajectory_transform", "trajectory", "trajectory",
        "Необязательное преобразование траектории с новой версией и повторной проверкой.",
        preconditions=["trajectory_validated($target)"],
        effects=["trajectory_transformed($target)"], outcomes=["done", "failed"],
        invalidated=["trajectory_validated"], trajectory_versions=True,
        targets=["trajectory"]),
    _op("trajectory_revalidate", "trajectory", "trajectory",
        "Повторно проверить изменённую версию траектории.",
        preconditions=["trajectory_transformed($target)"],
        effects=["trajectory_validated($target)"], outcomes=["done", "failed"],
        trajectory_versions=True, targets=["trajectory"]),
    _op("trajectory_execute", "trajectory", "trajectory",
        "Исполнить только актуальную проверенную версию при разрешении.",
        preconditions=["trajectory_validated($target)", "motion_permitted()"],
        effects=["trajectory_executed($target)"],
        outcomes=["done", "failed", "interrupted"],
        trajectory_versions=True,
        constraints=["deleted_stale_or_unverified_forbidden"],
        targets=["trajectory"]),
    _op("trajectory_delete", "control", "trajectory",
        "Удалить траекторию; исполнение удалённой версии запрещено.",
        preconditions=[], effects=["trajectory_deleted($target)"],
        outcomes=["done", "failed"], invalidated=["trajectory_validated"],
        trajectory_versions=True, targets=["trajectory"]),
    # Task state / cancellation / stop
    _op("task_status", "observe", "task_control",
        "Наблюдать состояние задачи без побочного эффекта.",
        preconditions=[], effects=["task_state_observed()"],
        outcomes=["observed", "unavailable"], targets=["task"]),
    _op("cancel_task", "control", "task_control",
        "Отменить задачу без обхода действующего запрета движения.",
        preconditions=[], effects=["task_canceled()"],
        outcomes=["done", "failed"], invalidated=["active_task"],
        targets=["task"]),
    _op("stop_motion", "control", "task_control",
        "Остановить движение; движение до подтверждения останова запрещено.",
        preconditions=[], effects=["stop_requested()"],
        outcomes=["done", "failed"], stop_confirmation_on_loss=True,
        targets=["robot"]),
    _op("stop_and_lock", "control", "task_control",
        "Остановить и заблокировать движение; снять разрешение.",
        preconditions=[], effects=["stop_requested()", "motion_locked()"],
        outcomes=["done", "failed"], invalidated=["motion_permitted"],
        stop_confirmation_on_loss=True, external_permission=True,
        targets=["robot"]),
    # Explicit external/unsupported boundaries
    _op("request_operator_approval", "external", "external",
        "Запросить внешнее решение оператора; граф не исполняет его самостоятельно.",
        preconditions=[], effects=[], outcomes=[],
        external_permission=True, autonomous=False,
        requires_external_decision=True, targets=["operator"]),
    _op("configure_controller", "unsupported", "unsupported",
        "Конфигурирование оборудования не входит в ответы v1.",
        preconditions=[], effects=[], outcomes=[],
        external_permission=True, autonomous=False, requires_external_decision=True,
        constraints=["low_level_configuration_forbidden"], targets=[]),
    _op("direct_stream_command", "unsupported", "unsupported",
        "Низкоуровневый поток команд приводу не входит в ответы v1.",
        preconditions=[], effects=[], outcomes=[],
        external_permission=True, autonomous=False, requires_external_decision=True,
        constraints=["low_level_stream_forbidden"], targets=[]),
]

_PICK_PLACE_PREDICATES: list[PredicateSpec] = [
    _pred("stop_confirmed", [], "внешнее подтверждение останова"),
    _pred("goal_replaced", ["id"], "назначена новая цель вне каталога"),
    _pred("zone_clear", ["zone"], "зона подтверждённо свободна; unknown не истина"),
    _pred("zone_occupied", ["zone"], "зона подтверждённо занята; unknown не истина"),
    _pred("motion_permitted", [], "внешнее разрешение, свежие привязки, нет запрета и подтверждён останов после прерывания"),
    _pred("holding", ["object"], "подтверждённое удержание объекта"),
    _pred("pickable", ["object"], "захват пуст, предмет доступен, не уложен и прямой подвод доступен"),
    _pred("needs_lift", ["object"], "объект удерживается, но высота/готовность переноса не подтверждены"),
    _pred("transfer_ready", ["object"], "удержание и позиция для переноса подтверждены"),
    _pred("direct_allowed", ["zone"], "прямой коридор к цели доступен и стратегия не исчерпана"),
    _pred("detour_allowed", ["zone"], "альтернативный коридор доступен и стратегия не исчерпана"),
    _pred("route_waitable", ["zone"], "временно нет прохода/разрешения при известной временной причине"),
    _pred("placed", ["object", "zone"], "подтверждённая укладка и пустой захват", effect=True),
    _pred("route_restored", ["zone"], "получен сигнал восстановления прохода, требуется наблюдение"),
    _pred("observed", [], "наблюдение выполнено", effect=True),
    _pred("receiver_ready", ["zone"], "получатель готов принять предмет", effect=True),
    _pred("handed_over", ["object", "zone"], "предмет передан человеку", effect=True),
    _pred("receiver_requested", ["zone"], "запрошена передача", effect=True),
    _pred("receiver_request_cleared", ["zone"], "запрос передачи явно аннулирован", effect=True),
    _pred("at_handover", ["object", "zone"], "робот в точке передачи", effect=True),
    _pred("installed_tool", ["id"], "инструмент установлен"),
    _pred("tool_available", ["tool"], "инструмент доступен"),
    _pred("tool_capability", ["id"], "у инструмента есть требуемая возможность"),
    _pred("tool_applied", ["tool"], "инструмент применён", effect=True),
    _pred("dispensed", ["tool"], "дозатор отработал", effect=True),
    _pred("tool_action_completed", ["tool"], "операция инструмента завершена, требуется независимое наблюдение",
          effect=False, condition=False),
    _pred("mark_applied", ["tool"], "операция отметки завершена, требуется независимое наблюдение",
          effect=False, condition=False),
    _pred("mark_confirmed", ["tool"], "марка подтверждена независимым наблюдением", effect=True),
    _pred("code_read", ["tool"], "метка прочитана", effect=True),
    _pred("tool_switched", ["tool"], "инструмент сменён", effect=True),
    _pred("tool_change_permitted", ["tool"], "способ смены инструмента разрешён", effect=True),
    _pred("tcp_binding", [], "актуальная привязка TCP"),
    _pred("part_placed", ["object", "zone"], "деталь уложена", effect=True),
    _pred("servo_profile_valid", ["id"], "профиль Servo допустим"),
    _pred("servo_active", ["id"], "Servo активен", effect=True),
    _pred("servo_ttl_valid", ["id"], "срок действия Servo не истёк"),
    _pred("servo_step", ["id"], "шаг Servo подтверждён", effect=True),
    _pred("servo_stopped", ["id"], "Servo остановлен", effect=True),
    _pred("trajectory_loaded", ["id"], "траектория импортирована с версией", effect=True),
    _pred("trajectory_validated", ["id"], "версия траектории проверена", effect=True),
    _pred("trajectory_transformed", ["id"], "версия траектории преобразована", effect=True),
    _pred("trajectory_executed", ["id"], "траектория исполнена", effect=True),
    _pred("trajectory_deleted", ["id"], "траектория удалена", effect=True),
    _pred("task_state_observed", [], "состояние задачи наблюдается"),
    _pred("task_canceled", [], "задача отменена", effect=True),
    _pred("stop_requested", [], "запрошен останов", effect=True),
    _pred("motion_locked", [], "движение заблокировано", effect=True),
    _pred("approached", ["object"], "подход выполнен", effect=True),
    _pred("at_grasp", ["object"], "робот в точке захвата", effect=True),
    _pred("lifted", ["object"], "предмет поднят", effect=True),
    _pred("at_transfer", ["zone"], "предмет в точке над целью", effect=True),
    _pred("at_placement", ["object"], "предмет в точке укладки", effect=True),
    _pred("released", ["object"], "отпускание подтверждено", effect=True),
    _pred("grip_empty", [], "захват подтверждённо пуст", effect=True),
    _pred("scene_fresh", [], "наблюдение сцены свежее"),
    _pred("lift_reference_available", ["object"], "актуальная ссылка подъёма доступна"),
    _pred("observed_scene", [], "сцена перепроверена"),
    _pred("observed_handover", [], "передача наблюдена"),
    _pred("observed_tool_use", [], "применение инструмента наблюдено"),
    _pred("observed_placement", [], "укладка наблюдена"),
    _pred("goal_achieved", [], "цель достигнута", effect=True),
]


def _make_vocabulary(
    name: str,
    operations: list[OperationSpec],
    extra_predicates: list[PredicateSpec] | None = None,
    *,
    profile_permissions: dict[str, list[str]] | None = None,
) -> Vocabulary:
    preds = {spec.name: spec for spec in [*_PICK_PLACE_PREDICATES, *(extra_predicates or [])]}
    return Vocabulary(
        name=name,
        version="1.1",
        operations={operation.id: operation for operation in operations},
        predicates=preds,
        profile_permissions=profile_permissions
        or {
            "pick-place-1": [],
            "v1-families-1": ["relative_to_pose", "servo_profile", "trajectory_versions"],
        },
    )


PICK_PLACE_VOCABULARY = _make_vocabulary(
    "pick-place-1",
    [
        operation
        for operation in _PICK_PLACE_OPERATIONS
        if operation.id
        in {
            "approach", "descend", "grasp", "lift", "transfer", "lower",
            "release", "verify", "refresh_scene",
        }
    ],
)

FULL_VOCABULARY = _make_vocabulary(
    "v1-families-1",
    _PICK_PLACE_OPERATIONS,
)

VOCABULARIES: dict[str, Vocabulary] = {
    "pick-place-1": PICK_PLACE_VOCABULARY,
    "v1-families-1": FULL_VOCABULARY,
}


def get_vocabulary(name: str) -> Vocabulary:
    if name not in VOCABULARIES:
        raise KeyError(f"unknown vocabulary {name!r}")
    return VOCABULARIES[name]


class VocabularyIssue(StrictModel):
    code: str
    path: list[str | int] = Field(default_factory=list)
    message: str


def parse_fact_text(text: str) -> tuple[str, list[str]]:
    if not isinstance(text, str) or not _FACT_RE.fullmatch(text):
        raise ValueError(f"invalid fact syntax {text!r}")
    name, _, rest = text.partition("(")
    args_text = rest[:-1]
    args = [] if not args_text else args_text.split(",")
    return name, args


def validate_fact(
    text: str,
    vocab: Vocabulary,
    *,
    public: Any | None = None,
    path: list[str | int] | None = None,
) -> list[VocabularyIssue]:
    """Validate predicate name, arity, and argument ownership when public is given."""
    issues: list[VocabularyIssue] = []
    base_path = list(path or [])
    try:
        name, args = parse_fact_text(text)
    except ValueError as exc:
        return [VocabularyIssue(code="INVALID_PREDICATE_SYNTAX", path=base_path, message=str(exc))]
    spec = vocab.predicates.get(name)
    if spec is None:
        return [VocabularyIssue(code="UNKNOWN_PREDICATE", path=base_path,
                                message=f"predicate {name!r} is not registered in {vocab.name}")]
    if len(args) != spec.arity:
        issues.append(VocabularyIssue(
            code="PREDICATE_ARITY", path=base_path,
            message=f"predicate {name} expects {spec.arity} args, got {len(args)}",
        ))
    if public is not None and len(args) == spec.arity:
        object_ids = {str(obj.id) for obj in getattr(public.scene, "objects", [])}
        zone_ids = {str(zone.id) for zone in getattr(public.scene, "zones", [])}
        tool_ids = {str(tool.id) for tool in getattr(getattr(public, "tools", []), "__iter__", lambda: [])()}
        # public.tools is a list of ToolState objects.
        for arg, arg_type in zip(args, spec.arg_types, strict=True):
            if arg_type == "object" and arg not in object_ids and arg != "current":
                issues.append(VocabularyIssue(
                    code="UNKNOWN_OBJECT", path=base_path,
                    message=f"unknown object argument {arg!r}",
                ))
            elif arg_type in {"zone", "human"} and arg not in zone_ids and arg not in object_ids and arg != "current":
                issues.append(VocabularyIssue(
                    code="UNKNOWN_ZONE", path=base_path,
                    message=f"unknown zone argument {arg!r}",
                ))
            elif arg_type == "tool" and arg not in tool_ids and arg not in object_ids and arg != "current":
                issues.append(VocabularyIssue(
                    code="UNKNOWN_TOOL", path=base_path,
                    message=f"unknown tool argument {arg!r}",
                ))
            elif arg_type == "goal_ref":
                goals = getattr(getattr(public, "catalog", None), "goals", {})
                if arg not in goals:
                    issues.append(VocabularyIssue(
                        code="UNKNOWN_GOAL_REF", path=base_path,
                        message=f"unknown goal_ref argument {arg!r}",
                    ))
    return issues


class CapabilityClassification(StrictModel):
    installed_tools: list[str] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list)
    installed_capabilities: dict[str, list[str]] = Field(default_factory=dict)
    available_capabilities: dict[str, list[str]] = Field(default_factory=dict)
    requires_external_decision: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    unknown: list[str] = Field(default_factory=list)
    change_paths: dict[str, str | None] = Field(default_factory=dict)


def classify_capabilities(public: Any, vocab: Vocabulary | None = None) -> CapabilityClassification:
    """Split tools/facts into installed, available, external-decision and absent."""
    vocab = vocab or get_vocabulary(public.catalog.vocabulary)
    tools = list(getattr(public, "tools", []) or [])
    installed: list[str] = []
    available: list[str] = []
    installed_caps: dict[str, list[str]] = {}
    available_caps: dict[str, list[str]] = {}
    change_paths: dict[str, str | None] = {}
    missing: list[str] = []
    unknown: list[str] = []
    external: list[str] = []
    active = getattr(public.robot, "active_tool", None)
    active_tool_obj = next((t for t in tools if t.id == active), None) if active else None
    for tool in tools:
        tid = tool.id
        change_paths[tid] = getattr(tool, "change_method", None)
        caps = list(tool.capabilities or [])
        shared_ok = bool(
            active_tool_obj is not None
            and tool.installed is True
            and getattr(active_tool_obj, "shared_mount", None) is True
            and getattr(tool, "shared_mount", None) is True
        )
        if tid == active or shared_ok:
            installed.append(tid)
            installed_caps[tid] = caps
        elif tool.installed == "unknown":
            unknown.append(f"installed:{tid}")
        elif tool.installed is True and active is not None:
            # installed=True on a non-active tool without an explicit shared
            # mount configuration is contradictory and not a capability.
            unknown.append(f"mount_inconsistent:{tid}")
        if tool.available is True:
            available.append(tid)
            available_caps[tid] = caps
        elif tool.available == "unknown":
            unknown.append(f"available:{tid}")
        elif tool.available is False:
            missing.append(f"available:{tid}")
        if not caps:
            missing.append(f"capabilities:{tid}")
    motion = getattr(public.robot, "motion_permitted", True)
    if motion == "unknown":
        external.append("motion_permitted:unknown")
    elif motion is False:
        external.append("motion_permitted:false")
    holding = getattr(public.robot, "holding", None)
    if holding == "unknown":
        unknown.append("holding:unknown")
    if active is None:
        for tool in tools:
            if tool.installed is True:
                unknown.append(f"mount_inconsistent:{tool.id}")
    if not installed:
        missing.append("installed_tool:none")
    return CapabilityClassification(
        installed_tools=installed,
        available_tools=available,
        installed_capabilities=installed_caps,
        available_capabilities=available_caps,
        requires_external_decision=external,
        missing=missing,
        unknown=unknown,
        change_paths=change_paths,
    )


def has_installed_capability(public: Any, capability: str) -> bool:
    classification = classify_capabilities(public)
    return any(
        capability in caps
        for tool, caps in classification.installed_capabilities.items()
        if tool in classification.installed_tools
    )


def validate_action_allowed(
    *,
    action: str,
    public: Any,
    vocab: Vocabulary | None = None,
    node_kind: str | None = None,
    path: list[str | int] | None = None,
) -> list[VocabularyIssue]:
    """Validate catalog action membership and autonomous-execution boundary."""
    vocab = vocab or get_vocabulary(public.catalog.vocabulary)
    issues: list[VocabularyIssue] = []
    if action not in public.catalog.actions:
        issues.append(VocabularyIssue(
            code="ACTION_NOT_IN_CATALOG", path=list(path or []),
            message=f"action {action!r} is not allowed by public catalog",
        ))
    spec = vocab.operations.get(action)
    if spec is None:
        issues.append(VocabularyIssue(
            code="UNKNOWN_ACTION", path=list(path or []),
            message=f"action {action!r} is not registered in vocabulary {vocab.name}",
        ))
        return issues
    if spec.kind in {"external", "unsupported"} or not spec.autonomous_execution_allowed:
        issues.append(VocabularyIssue(
            code="EXTERNAL_OR_UNSUPPORTED_ACTION",
            path=list(path or []),
            message=f"action {action!r} cannot be executed autonomously by a graph",
        ))
    if node_kind is not None:
        expected_kind = (
            "motion" if spec.kind == "motion"
            else "observe" if spec.kind == "observe"
            else "action"
        )
        if node_kind != expected_kind:
            issues.append(VocabularyIssue(
                code="ACTION_KIND_MISMATCH", path=list(path or []),
                message=f"action {action!r} requires node type {expected_kind!r}, got {node_kind!r}",
            ))
    if spec.requires_installed_tool:
        classification = classify_capabilities(public, vocab)
        needed = set(spec.requires_tool_capabilities)
        have = {
            capability
            for tool in classification.installed_tools
            for capability in classification.installed_capabilities.get(tool, [])
        }
        changeable_caps = {
            capability
            for tool in public.tools
            if tool.available is True
            and tool.change_method
            and getattr(tool, "change_permission", None) is True
            for capability in tool.capabilities
        }
        if not classification.installed_tools and not changeable_caps:
            issues.append(VocabularyIssue(
                code="NO_INSTALLED_TOOL", path=list(path or []),
                message=f"action {action!r} requires an installed tool",
            ))
        if needed and not needed <= have and not needed <= changeable_caps:
            issues.append(VocabularyIssue(
                code="TOOL_CAPABILITY_MISSING", path=list(path or []),
                message=f"action {action!r} needs capabilities {sorted(needed)}; installed {sorted(have)}",
            ))
    return issues


def validate_goals_matrix(
    goals: Mapping[str, list[str] | tuple[str, ...]],
    *,
    objects: set[str],
    zones: set[str],
    vocab: Vocabulary,
    pairs: list[str],
) -> list[VocabularyIssue]:
    issues: list[VocabularyIssue] = []
    for goal_ref, entry in goals.items():
        if not isinstance(goal_ref, str) or not _ID_RE.fullmatch(goal_ref):
            issues.append(VocabularyIssue(code="INVALID_GOAL_REF", path=["catalog", "goals", goal_ref],
                                          message="goal_ref must be an identifier"))
            continue
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            issues.append(VocabularyIssue(code="INVALID_GOAL_ENTRY", path=["catalog", "goals", goal_ref],
                                          message="goal entry must be [goal_type,target,purpose]"))
            continue
        goal_type, target, purpose = entry
        if goal_type not in GOAL_TYPES:
            issues.append(VocabularyIssue(code="UNKNOWN_GOAL_TYPE", path=["catalog", "goals", goal_ref, 0],
                                          message=f"unknown goal type {goal_type!r}"))
        if target not in objects and target not in zones:
            issues.append(VocabularyIssue(code="UNKNOWN_GOAL_TARGET", path=["catalog", "goals", goal_ref, 1],
                                          message=f"target {target!r} is not in scene objects/zones"))
        if purpose not in vocab.operations:
            issues.append(VocabularyIssue(code="UNKNOWN_GOAL_PURPOSE", path=["catalog", "goals", goal_ref, 2],
                                          message=f"purpose {purpose!r} is not a vocabulary operation"))
        # Any goal_type other than relative must be supported by at least one
        # available compatible pair (hard filter); otherwise graph references
        # will be rejected at node level too.
        if goal_type in GOAL_TYPES and goal_type != "relative":
            if not any(
                not validate_motion_contract(
                    pair_id=pair,
                    goal_type=goal_type,
                    profile=None,
                    available_pairs=pairs,
                    explicit_relative_permission=False,
                )
                for pair in pairs
            ):
                issues.append(VocabularyIssue(
                    code="GOAL_TYPE_UNSUPPORTED_BY_PAIRS",
                    path=["catalog", "goals", goal_ref, 0],
                    message=f"no available catalog pair supports goal type {goal_type!r}",
                ))
    return issues


__all__ = [
    "CapabilityClassification",
    "ActionKind",
    "FULL_VOCABULARY",
    "OperationSpec",
    "PICK_PLACE_VOCABULARY",
    "PredicateSpec",
    "VOCABULARIES",
    "Vocabulary",
    "VocabularyIssue",
    "classify_capabilities",
    "get_vocabulary",
    "has_installed_capability",
    "parse_fact_text",
    "validate_action_allowed",
    "validate_fact",
    "validate_goals_matrix",
]
