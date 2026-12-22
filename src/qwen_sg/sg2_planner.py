"""Deterministic offline sg-2 planner and rationale helpers.

The planner reconstructs the task from public task/context/catalog only and
emits a strict sg-2 answer.  It never reads hidden scenario answers, events or
geometry.
"""

from __future__ import annotations

from typing import Any

from qwen_sg.catalog import Catalog
from qwen_sg.rationale import (
    _grounding_errors,
    validate_rationale_local,
)
from qwen_sg.scenarios import analyze_task
from qwen_sg.sg2_models import (
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2Ready,
)


def _norm(text: str) -> str:
    return text.casefold().replace("ё", "е")


def detect_requirement(task: str) -> str:
    text = _norm(task)
    if "servo" in text:
        return "servo"
    if "сохраненн" in text and "путь" in text:
        return "trajectory"
    if "сравни" in text:
        return "parallel"
    if "суставн" in text:
        return "joints"
    if "именованн" in text:
        return "named"
    if "относительн" in text:
        return "relative"
    if "в обход" in text:
        return "obstacle"
    if "по дуге" in text:
        return "arc"
    if "через точки" in text or "по точкам" in text:
        return "through_points"
    if "единым циклом" in text or "циклом" in text:
        return "single_cycle"
    if "строго по прямой" in text or "строго прям" in text:
        return "strict_linear"
    return "free_approach"


def analyze_sg2_task(
    task: str,
    context: dict[str, Any],
    catalog: Catalog | dict[str, Any] | None = None,
) -> dict[str, Any]:
    analysis = analyze_task(task, context, catalog)
    requirement = detect_requirement(task)
    analysis["requirement"] = requirement
    return analysis


def reconstruct_sg2_task_check(
    task: str,
    context: dict[str, Any],
    catalog: Catalog | dict[str, Any] | None = None,
) -> dict[str, Any]:
    analysis = analyze_sg2_task(task, context, catalog)
    if analysis["status"] == "ready":
        return {
            "status": "ready",
            "goals": analysis["goals"],
            "dependencies": analysis["dependencies"],
            "preferences": analysis["preferences"],
            "missing": [],
            "evidence": [],
            "question": None,
            "reason": None,
        }
    if analysis["status"] == "blocked":
        return {
            "status": "blocked",
            "goals": [],
            "dependencies": [],
            "preferences": [],
            "missing": [],
            "evidence": analysis["evidence"],
            "question": None,
            "reason": analysis["reason"],
        }
    return {
        "status": "clarification_required",
        "goals": [],
        "dependencies": [],
        "preferences": [],
        "missing": analysis["missing"],
        "evidence": [],
        "question": analysis["question"],
        "reason": analysis["reason"],
    }


# ---------------------------------------------------------------------------
# Motion syntax helpers
# ---------------------------------------------------------------------------


def _plan(
    *,
    goal_type: str,
    goal_ref: str,
    pipeline: str,
    planner: str,
    when: list[str] | None = None,
    profile: str = "normal",
    **extra: Any,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": "plan",
        "goal_type": goal_type,
        "goal_ref": goal_ref,
        "pipeline": pipeline,
        "planner": planner,
        "profile": profile,
        "when": list(when or []),
    }
    data.update(extra)
    return data


def _approach_motion(requirement: str, target: str) -> list[dict[str, Any]]:
    base_requirement = (
        "free_approach"
        if requirement in {"trajectory", "servo"}
        else requirement
    )
    if base_requirement == "free_approach":
        return [
            _plan(
                goal_type="pose",
                goal_ref="generic_pose",
                pipeline="pilz",
                planner="PTP",
                when=[f"ptp_allowed({target})"],
            ),
            _plan(
                goal_type="pose",
                goal_ref="generic_pose",
                pipeline="ompl",
                planner="RRTConnect",
                when=[f"detour_allowed({target})"],
            ),
        ]
    if base_requirement == "obstacle":
        return [
            _plan(
                goal_type="pose",
                goal_ref="generic_pose",
                pipeline="ompl",
                planner="RRTConnect",
                when=[f"detour_allowed({target})"],
            )
        ]
    if base_requirement == "strict_linear":
        return [
            _plan(
                goal_type="pose",
                goal_ref="generic_pose",
                pipeline="pilz",
                planner="LIN",
                when=[f"linear_clear({target})"],
            )
        ]
    if base_requirement == "joints":
        return [
            _plan(
                goal_type="joints",
                goal_ref="pre_work",
                group="iiwa",
                pipeline="pilz",
                planner="PTP",
                when=[f"ptp_allowed({target})"],
            )
        ]
    if base_requirement == "named":
        return [
            _plan(
                goal_type="named",
                goal_ref="work",
                pipeline="pilz",
                planner="PTP",
                when=[f"ptp_allowed({target})"],
            )
        ]
    if base_requirement == "relative":
        return [
            _plan(
                goal_type="relative",
                goal_ref="relative_offset",
                frame_id="tcp",
                pipeline="pilz",
                planner="PTP",
                when=[f"ptp_allowed({target})"],
            )
        ]
    if base_requirement == "arc":
        return [
            _plan(
                goal_type="circular",
                goal_ref="arc_generic",
                frame_id="base_link",
                center_ref="arc_center",
                pipeline="pilz",
                planner="CIRC",
                when=[],
            )
        ]
    if base_requirement == "through_points":
        return [
            _plan(
                goal_type="cartesian",
                goal_ref="contour_generic",
                frame_id="base_link",
                pipeline="ompl",
                planner="RRTConnect",
                when=[f"detour_allowed({target})"],
            )
        ]
    if base_requirement == "single_cycle":
        return [
            _plan(
                goal_type="sequence",
                goal_ref="cycle_generic",
                pipeline="pilz",
                planner="SEQUENCE",
                when=[],
                segments=[
                    {
                        "motion": "ptp",
                        "goal_type": "joints",
                        "goal_ref": "pre_work",
                        "blend": "stop",
                    },
                    {
                        "motion": "lin",
                        "goal_type": "pose",
                        "goal_ref": "entry",
                        "blend": "stop",
                    },
                    {
                        "motion": "circ",
                        "goal_type": "pose",
                        "goal_ref": "exit",
                        "blend": "stop",
                        "intermediate_ref": "arc_mid",
                    },
                ],
            )
        ]
    if base_requirement == "parallel":
        return [
            {
                "kind": "parallel",
                "goal_type": "pose",
                "goal_ref": "generic_pose",
                "planners": ["pilz/PTP", "ompl/RRTConnect"],
                "profile": "compare",
                "when": [],
            }
        ]
    return _approach_motion("free_approach", target)


def _stage(
    action: str,
    *,
    target: str | None = None,
    motion: list[dict[str, Any]] | None = None,
    params: dict[str, Any] | None = None,
    on_failure: str = "replan",
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "action": action,
        "motion": motion,
        "on_failure": on_failure,
    }
    if target is not None:
        data["target"] = target
    if params:
        data["params"] = params
    return data


def _lin_step(
    action: str,
    *,
    target: str | None,
    goal_ref: str,
    when: list[str],
) -> dict[str, Any]:
    return _stage(
        action,
        target=target,
        motion=[
            _plan(
                goal_type="pose",
                goal_ref=goal_ref,
                pipeline="pilz",
                planner="LIN",
                when=when,
            )
        ],
    )


def _approach_stage(target: str, requirement: str) -> dict[str, Any]:
    return _stage(
        "move_above",
        target=target,
        motion=_approach_motion(requirement, target),
    )


def _descend_lin(target: str) -> dict[str, Any]:
    return _lin_step(
        "descend",
        target=target,
        goal_ref="generic_pose",
        when=[f"linear_clear({target})"],
    )


def _ascend_lin() -> dict[str, Any]:
    return _lin_step(
        "ascend",
        target=None,
        goal_ref="lift_pose",
        when=["lift_clear()"],
    )


def _retreat_lin() -> dict[str, Any]:
    return _lin_step(
        "retreat",
        target=None,
        goal_ref="lift_pose",
        when=["retreat_clear()"],
    )


def _trajectory_steps() -> list[dict[str, Any]]:
    return [
        _stage("trajectory_import", target="seam_path"),
        _stage("trajectory_validate", target="seam_path"),
        _stage("trajectory_smooth", target="seam_path"),
        _stage("trajectory_retime", target="seam_path"),
        _stage("trajectory_export", target="seam_path@v3"),
        _stage("trajectory_execute", target="seam_path@v3"),
        _stage("trajectory_delete", target="seam_path"),
    ]


def _servo_steps() -> list[dict[str, Any]]:
    return [
        _stage(
            "servo_start",
            target="servo_normal",
            params={"sequence": 1, "timeout_s": 0.5},
        ),
        _stage(
            "servo_joints",
            target="servo_cmd_joints",
            params={"sequence": 2},
        ),
        _stage(
            "servo_twist",
            target="servo_cmd_twist",
            params={"sequence": 3},
        ),
        _stage(
            "servo_pose",
            target="servo_cmd_pose",
            params={"sequence": 4},
        ),
        _stage(
            "servo_status",
            target="servo_normal",
            params={"sequence": 5},
        ),
        _stage(
            "servo_stop",
            target="servo_normal",
            params={"sequence": 6},
        ),
    ]


def _handover_steps(item: str, requirement: str) -> list[dict[str, Any]]:
    steps = [
        _approach_stage(item, requirement),
        _descend_lin(item),
        _stage("close_gripper", target=item),
        _ascend_lin(),
        _stage(
            "move_to",
            target="station",
            motion=[
                _plan(
                    goal_type="pose",
                    goal_ref="transfer_pose",
                    pipeline="pilz",
                    planner="PTP",
                    when=["ptp_allowed(station)"],
                )
            ],
        ),
        _stage(
            "wait_for_receiver",
            target="operator",
            params={"timeout_ticks": 10},
            on_failure="operator",
        ),
        _stage("open_gripper", target=item, on_failure="operator"),
        _stage("confirm_handover", target=item, on_failure="operator"),
    ]
    if requirement == "trajectory":
        steps.extend(_trajectory_steps())
    steps.append(_retreat_lin())
    return steps


def _tool_use_steps(
    operation: str,
    target: str,
    *,
    context: dict[str, Any],
    requirement: str,
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    robot_tool = (context.get("robot") or {}).get("tool")
    tool_by_operation = {
        "dispense_path": "dispenser",
        "scan_label": "scanner",
        "mark_point": "marker",
    }
    wanted_tool = tool_by_operation[operation]
    if robot_tool and robot_tool != wanted_tool:
        steps.append(_stage("dismount_tool", target=robot_tool))
        steps.append(_stage("mount_tool", target=wanted_tool, on_failure="operator"))
    steps.append(_approach_stage(target, requirement))
    if operation != "scan_label":
        steps.append(_descend_lin(target))
    if operation == "dispense_path":
        steps.append(
            _stage(
                "dispense_path",
                target=target,
                motion=[
                    _plan(
                        goal_type="pose",
                        goal_ref="generic_pose",
                        pipeline="pilz",
                        planner="LIN",
                        when=[
                            f"approved_path({target})",
                            f"approved_mode({target})",
                        ],
                    )
                ],
                on_failure="operator",
            )
        )
    elif operation == "scan_label":
        steps.append(_stage("scan_label", target=target, on_failure="operator"))
    else:
        steps.append(_stage("mark_point", target=target, on_failure="operator"))
    if requirement == "trajectory":
        steps.extend(_trajectory_steps())
    steps.append(_retreat_lin())
    return steps


def _placement_steps(part: str, seat: str, requirement: str) -> list[dict[str, Any]]:
    steps = [
        _approach_stage(part, requirement),
        _descend_lin(part),
        _stage("close_gripper", target=part),
        _ascend_lin(),
        _stage(
            "move_to",
            target=seat,
            motion=[
                _plan(
                    goal_type="pose",
                    goal_ref="seat_pose",
                    pipeline="pilz",
                    planner="PTP",
                    when=[f"ptp_allowed({seat})"],
                )
            ],
        ),
        _stage("place_on_seat", target=part, params={"seat": seat}),
        _stage("confirm_placement", target=part, params={"seat": seat}),
    ]
    if requirement == "trajectory":
        steps.extend(_trajectory_steps())
    steps.append(_retreat_lin())
    return steps


def plan_answer_sg2(
    context: dict[str, Any],
    task: str,
    catalog: Catalog | dict[str, Any] | None = None,
) -> Sg2Ready | Sg2Blocked | Sg2ClarificationRequired:
    """Deterministic offline sg-2 answer built only from public data."""
    analysis = analyze_sg2_task(task, context, catalog)
    if analysis["status"] == "blocked":
        return Sg2Blocked.model_validate(
            {
                "version": "sg-2",
                "status": "blocked",
                "reason": analysis["reason"],
                "evidence": analysis["evidence"],
            }
        )
    if analysis["status"] == "clarification_required":
        return Sg2ClarificationRequired.model_validate(
            {
                "version": "sg-2",
                "status": "clarification_required",
                "question": analysis["question"],
                "missing": analysis["missing"],
            }
        )

    requirement = str(analysis.get("requirement") or "free_approach")
    family = analysis["family"]
    around_idle = {"wait_ticks": 10, "then": "replan"}
    raw: dict[str, Any]
    if family == "handover":
        items: list[str] = list(analysis["items"])
        result_to_task: dict[str, str] = {}
        tasks = []
        for index, item in enumerate(items):
            result = f"delivered({item})"
            task_id = f"give_{item}"
            result_to_task[result] = task_id
            tasks.append(
                {
                    "id": task_id,
                    "after": [],
                    "priority": index + 1,
                    "when": ["gripper_empty()"],
                    "result": result,
                    "steps": _handover_steps(item, requirement),
                }
            )
        for task_obj in tasks:
            task_obj["after"] = [
                result_to_task[dep["before"]]
                for dep in analysis["dependencies"]
                if dep["after"] == task_obj["result"]
                and dep["before"] in result_to_task
            ]
        goals = list(analysis["goals"])
        if requirement == "servo":
            tasks.append(
                {
                    "id": "servo_task",
                    "after": [],
                    "priority": len(tasks) + 1,
                    "when": [],
                    "result": "servo_ok()",
                    "steps": _servo_steps(),
                }
            )
        raw = {
            "version": "sg-2",
            "status": "ready",
            "goals": goals,
            "procedures": {},
            "tasks": tasks,
            "on_idle": around_idle,
        }
        return Sg2Ready.model_validate(raw)

    if family == "tool_use":
        target = analysis["target"]
        operation = analysis["operation"]
        goals = list(analysis["goals"])
        steps = _tool_use_steps(
            operation,
            target,
            context=context,
            requirement=requirement,
        )
        raw = {
            "version": "sg-2",
            "status": "ready",
            "goals": goals,
            "procedures": {},
            "tasks": [
                {
                    "id": f"apply_{target}",
                    "after": [],
                    "priority": 1,
                    "when": ["gripper_empty()"],
                    "result": goals[0],
                    "steps": steps,
                }
            ],
            "on_idle": around_idle,
        }
        return Sg2Ready.model_validate(raw)

    # simple placement (possibly combined after a catalog mark operation)
    part = analysis["part"]
    seat = analysis["seat"]
    goals = list(analysis["goals"])
    result_to_task: dict[str, str] = {}
    tasks = []
    if analysis["operation"] == "mark_point":
        mark_task_id = f"mark_{part}"
        mark_goal = f"mark_confirmed({part})"
        result_to_task[mark_goal] = mark_task_id
        mark_steps = [
            _approach_stage(part, requirement),
            _stage("mark_point", target=part, on_failure="operator"),
        ]
        robot_tool = (context.get("robot") or {}).get("tool")
        if robot_tool == "marker" and any(
            obj.get("id") == "marker" for obj in context.get("objects", [])
        ):
            mark_steps.append(_stage("dismount_tool", target="marker"))
        tasks.append(
            {
                "id": mark_task_id,
                "after": [],
                "priority": 1,
                "when": ["gripper_empty()"],
                "result": mark_goal,
                "steps": mark_steps,
            }
        )
    place_task_id = f"place_{part}"
    place_goal = f"placed({part},{seat})"
    result_to_task[place_goal] = place_task_id
    after = []
    for dep in analysis["dependencies"]:
        if dep["after"] == place_goal and dep["before"] in result_to_task:
            after.append(result_to_task[dep["before"]])
    tasks.append(
        {
            "id": place_task_id,
            "after": after,
            "priority": len(tasks) + 1,
            "when": ["gripper_empty()"],
            "result": place_goal,
            "steps": _placement_steps(part, seat, requirement),
        }
    )
    raw = {
        "version": "sg-2",
        "status": "ready",
        "goals": goals,
        "procedures": {},
        "tasks": tasks,
        "on_idle": around_idle,
    }
    return Sg2Ready.model_validate(raw)


# ---------------------------------------------------------------------------
# Rationale (public facts only; never hidden events/geometry)
# ---------------------------------------------------------------------------


def _answer_dict(answer: Any) -> dict[str, Any]:
    if hasattr(answer, "model_dump"):
        return answer.model_dump(mode="json")
    if isinstance(answer, dict):
        return answer
    return {}


def _collect_actions(answer: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    for procedure in (answer.get("procedures") or {}).values():
        if isinstance(procedure, dict):
            for step in procedure.get("steps") or []:
                if isinstance(step, dict) and isinstance(step.get("action"), str):
                    actions.append(step["action"])
    for task in answer.get("tasks") or []:
        if isinstance(task, dict):
            for step in task.get("steps") or []:
                if isinstance(step, dict) and isinstance(step.get("action"), str):
                    actions.append(step["action"])
    return actions


def generate_rationale_sg2(
    answer: Any,
    *,
    context: dict[str, Any] | None = None,
    max_tokens: int = 256,
) -> str:
    del context, max_tokens
    data = _answer_dict(answer)
    status = data.get("status")
    if status == "blocked":
        return (
            f"Ответ заблокирован: {data.get('reason', '')}. "
            f"Основание: {', '.join(data.get('evidence') or [])}."
        )
    if status == "clarification_required":
        return (
            f"Требуется уточнение: {data.get('question', '')}. "
            f"Не хватает сведений: {', '.join(data.get('missing') or [])}."
        )
    goals = list(data.get("goals") or [])
    actions = list(dict.fromkeys(_collect_actions(data)))
    return (
        "Программа проверяет публичные условия и выбирает разрешённые действия "
        "и способы движения из каталога: "
        + ", ".join(actions)
        + "; цели: "
        + ", ".join(goals)
        + "."
    )


def rationale_check_result_sg2(
    answer: Any,
    rationale: str,
    *,
    context: dict[str, Any] | None = None,
    max_tokens: int = 256,
) -> dict[str, Any]:
    case = None
    if isinstance(context, dict):
        from qwen_sg.models import public_case_from_raw

        try:
            source = dict(context)
            source.setdefault("task", "task")
            case = public_case_from_raw(source)
        except Exception:  # noqa: BLE001
            case = None
    data = _answer_dict(answer)
    errors = validate_rationale_local(rationale, data, case, max_tokens=max_tokens)
    if not errors:
        errors.extend(_grounding_errors(data, rationale, case))
    deduped: list[str] = []
    for error in errors:
        if error not in deduped:
            deduped.append(error)
    return {
        "verdict": "ok" if not deduped else "reject",
        "errors": deduped,
        "source": "offline_template",
    }


__all__ = [
    "analyze_sg2_task",
    "detect_requirement",
    "generate_rationale_sg2",
    "plan_answer_sg2",
    "rationale_check_result_sg2",
    "reconstruct_sg2_task_check",
]
