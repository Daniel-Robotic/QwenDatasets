from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg2_support import (
    base_answer,
    base_public,
    expect_error,
    parse_and_compile,
    plan_stage,
    pose_plan,
    run_catalog_mutation,
    standard_bindings,
)

from qwen_sg.models import AnswerParseError, parse_answer, public_case_from_raw
from qwen_sg.sg2_compile import (
    GoalBindings,
    MotionIntent,
    Sg2Program,
    select_motion_branch,
)
from qwen_sg.sg2_geometry import apply_relative_tcp, compose_poses


def _task(
    steps: list[dict] | None = None,
    *,
    task_id: str = "task_1",
    after: list[str] | None = None,
    result: str = "available(bracket)",
    priority: int = 1,
) -> dict:
    return {
        "id": task_id,
        "after": after or [],
        "priority": priority,
        "when": [],
        "result": result,
        "steps": steps if steps is not None else [plan_stage()],
    }


def _answer_with_tasks(tasks: list[dict], goals: list[str], public: dict | None = None):
    answer = base_answer(steps=[plan_stage()], goals=goals, tasks=tasks)
    return answer


def _sequence_motion(**segment_overrides) -> dict:
    segs = [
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


def _sequence_bindings() -> GoalBindings:
    data = standard_bindings().model_dump(mode="python")
    targets = data["targets"]
    targets["exit"] = {
        **targets["exit"],
        "circular": {
            "start": {"x": 0.4, "y": 0.1, "z": 0.3, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "end": {"x": 0.4, "y": 0.2, "z": 0.3, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "intermediate": {"x": 0.45, "y": 0.15, "z": 0.3, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "frame_id": "base_link",
        },
    }
    return GoalBindings.model_validate(data)


def _trajectory_public(checks_overrides: dict | None = None, **context_overrides) -> dict:
    checks = {}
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
            "freshness_s": 0.1,
            "ttl_s": 1.0,
        }
    if checks_overrides:
        for version, update in checks_overrides.items():
            if update is None:
                checks.pop(version, None)
            else:
                checks[version].update(update)
    context = {
        "trajectories": {"seam_path": {"version": "v1", "checks": checks}},
        "permissions": {
            "plan_only": False,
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


def _servo_public(servo_overrides: dict | None = None, **context_overrides) -> dict:
    servo = {
        "active": True,
        "stream_id": "stream_1",
        "sequence": 4,
        "last_sequence": 4,
        "freshness_s": 0.1,
        "ttl_s": 0.5,
        "timeout_s": 0.5,
        "frame_id": "base_link",
        "profile_ref": "servo_normal",
        "tool_fingerprint": "gripper-fp-1",
        "motion_epoch": 2,
    }
    if servo_overrides:
        servo.update(servo_overrides)
    context = {
        "servo": servo,
        "permissions": {
            "plan_only": False,
            "plan_and_execute": False,
            "execute_trajectory": False,
            "servo": True,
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


# ---------------------------------------------------------------------------
# Intents, plan branches and branch selection
# ---------------------------------------------------------------------------


def test_valid_pose_plan_returns_typed_intent_and_unverified_binding() -> None:
    program = parse_and_compile(base_answer())
    assert isinstance(program, Sg2Program)
    assert program.version == "sg-2"
    assert program.mode == "plan_only"
    assert program.execution_authorized is False
    assert program.binding_status == "binding_unverified"
    stage = program.tasks[0].stages[0]
    assert stage.action == "move_above"
    assert stage.intent.mode == "plan_only"
    branch = stage.motion[0]
    assert isinstance(branch, MotionIntent)
    assert branch.kind == "plan"
    assert branch.goal_type == "pose"
    assert branch.goal_ref == "approach_bracket"
    assert branch.pipeline == "pilz"
    assert branch.planner == "PTP"
    assert branch.comparison_only is False
    assert branch.execution_authorized is False
    assert branch.binding_status == "binding_unverified"
    for check in (
        "pair_exists",
        "target_exists",
        "pair_supports_goal",
        "frame_known",
        "pose_binding",
    ):
        assert check in branch.required_checks
        assert check in stage.required_checks
        assert check in program.required_checks
    dumped = program.model_dump(mode="json")
    text = json.dumps(dumped)
    assert "coefficients" not in text
    # No coordinate fields are synthesised in intents.
    assert "x" not in branch.model_dump()
    assert "pose" not in branch.model_dump()

    # Bindings provided by the stand switch the status to verified.
    verified = parse_and_compile(base_answer(), bindings=standard_bindings())
    assert verified.binding_status == "binding_verified"
    assert verified.tasks[0].stages[0].motion[0].binding_status == "binding_verified"

    # External execution permission changes mode; the model answer cannot.
    public = base_public(
        permissions={
            "plan_only": True,
            "plan_and_execute": True,
            "execute_trajectory": False,
            "servo": False,
            "operator_reset": False,
            "stop_controls": True,
        }
    )
    granted = parse_and_compile(base_answer(), public)
    assert granted.mode == "plan_and_execute"
    assert granted.execution_authorized is True


def test_motion_null_and_wrong_combinations_rejected() -> None:
    expect_error("MOTION_REQUIRED", base_answer(steps=[plan_stage(motion=[])]), path_fragment="motion")
    expect_error("MOTION_REQUIRED", base_answer(steps=[plan_stage(motion=None)]), path_fragment="motion")
    expect_error(
        "MOTION_NOT_ALLOWED",
        base_answer(steps=[plan_stage(action="close_gripper", motion=[pose_plan()])]),
        path_fragment="motion",
    )
    expect_error(
        "MOTION_NOT_ALLOWED",
        base_answer(
            steps=[
                {
                    "action": "stop",
                    "target": None,
                    "motion": [pose_plan()],
                    "params": {},
                }
            ]
        ),
        path_fragment="motion",
    )
    expect_error(
        "MOTION_NOT_ALLOWED",
        base_answer(
            steps=[
                {
                    "action": "trajectory_import",
                    "target": "seam_path",
                    "motion": [pose_plan()],
                    "params": {},
                }
            ]
        ),
        public=_trajectory_public(),
        path_fragment="motion",
    )
    # Fixed no-motion action is valid with explicit null.
    program = parse_and_compile(
        base_answer(steps=[plan_stage(action="close_gripper", motion=None)])
    )
    assert program.tasks[0].stages[0].category == "fixed"
    assert program.tasks[0].stages[0].motion == []


def test_all_branches_are_validated_and_unknown_does_not_select() -> None:
    options = [
        {
            **pose_plan(planner="PTP", when=["ptp_allowed(bracket)"]),
        },
        {
            **pose_plan(
                pipeline="ompl",
                planner="RRTConnect",
                when=["detour_allowed(bracket)"],
            ),
        },
    ]
    program = parse_and_compile(base_answer(steps=[plan_stage(motion=options)]))
    branches = program.tasks[0].stages[0].motion
    assert [b.planner for b in branches] == ["PTP", "RRTConnect"]
    assert branches[0].canonical_when == ["ptp_allowed(bracket)"]
    assert branches[1].canonical_when == ["detour_allowed(bracket)"]

    def truth(value: str):
        mapping = {
            "ptp_allowed(bracket)": False,
            "detour_allowed(bracket)": "unknown",
        }
        return mapping.get(value, "unknown")

    assert select_motion_branch(branches, truth) is None
    assert (
        select_motion_branch(branches, lambda c: "detour" in c).planner
        == "RRTConnect"
    )
    assert (
        select_motion_branch(branches, lambda c: True).planner
        == "PTP"
    )

    # Even a branch with false/unknown conditions must be valid at compile time.
    bad_second = copy.deepcopy(options)
    bad_second[1]["planner"] = "RRTConnectkConfigDefault"
    expect_error(
        "UNKNOWN_PAIR",
        base_answer(steps=[plan_stage(motion=bad_second)]),
        path_fragment="motion",
    )
    bad_second = copy.deepcopy(options)
    bad_second[1]["when"] = ["unknown_predicate(bracket)"]
    expect_error(
        "UNKNOWN_PREDICATE",
        base_answer(steps=[plan_stage(motion=bad_second)]),
        path_fragment="when",
    )


# ---------------------------------------------------------------------------
# Seven goal types
# ---------------------------------------------------------------------------


def test_all_seven_goal_types_compile_and_validate_bindings() -> None:
    bindings = standard_bindings()
    cases = [
        (
            {
                "kind": "plan",
                "goal_type": "joints",
                "goal_ref": "pre_work",
                "group": "iiwa",
                "pipeline": "pilz",
                "planner": "PTP",
                "profile": "normal",
                "when": [],
            },
            "joints",
        ),
        (
            {
                "kind": "plan",
                "goal_type": "named",
                "goal_ref": "work",
                "pipeline": "pilz",
                "planner": "PTP",
                "profile": "normal",
                "when": [],
            },
            "named",
        ),
        (pose_plan(), "pose"),
        (
            {
                "kind": "plan",
                "goal_type": "relative",
                "goal_ref": "relative_offset",
                "frame_id": "tcp",
                "pipeline": "pilz",
                "planner": "PTP",
                "profile": "normal",
                "when": [],
            },
            "relative",
        ),
        (
            {
                "kind": "plan",
                "goal_type": "cartesian",
                "goal_ref": "contour_part",
                "pipeline": "ompl",
                "planner": "RRTConnect",
                "profile": "normal",
                "when": [],
            },
            "cartesian",
        ),
        (
            {
                "kind": "plan",
                "goal_type": "circular",
                "goal_ref": "arc_end",
                "pipeline": "pilz",
                "planner": "CIRC",
                "profile": "normal",
                "center_ref": "arc_center",
                "when": [],
            },
            "circular",
        ),
        (_sequence_motion(), "sequence"),
    ]
    for motion, goal_type in cases:
        program = parse_and_compile(
            base_answer(steps=[plan_stage(motion=[motion])]),
            bindings=bindings if goal_type != "sequence" else _sequence_bindings(),
        )
        branch = program.tasks[0].stages[0].motion[0]
        assert branch.goal_type == goal_type
        assert branch.binding_status == "binding_verified", (goal_type, branch.model_dump())
        assert program.binding_status == "binding_verified"

    seq = parse_and_compile(
        base_answer(steps=[plan_stage(motion=[_sequence_motion()])]),
        bindings=_sequence_bindings(),
    ).tasks[0].stages[0].motion[0]
    assert [seg.motion for seg in seq.segments] == ["ptp", "lin", "circ"]
    assert all(seg.blend == 0.0 for seg in seq.segments)
    assert seq.segments[0].velocity_scale == 0.5
    assert seq.segments[1].velocity_scale == 0.5


def test_joints_goal_count_group_and_limits() -> None:
    motion = {
        "kind": "plan",
        "goal_type": "joints",
        "goal_ref": "pre_work",
        "group": "iiwa",
        "pipeline": "pilz",
        "planner": "PTP",
        "profile": "normal",
        "when": [],
    }
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["pre_work"]["joints"] = [0.0] * 6
    expect_error(
        "JOINT_COUNT",
        base_answer(steps=[plan_stage(motion=[motion])]),
        bindings=GoalBindings.model_validate(bad),
        path_fragment="goal_ref",
    )
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["pre_work"]["joints"][0] = 10.0
    expect_error(
        "JOINT_LIMIT",
        base_answer(steps=[plan_stage(motion=[motion])]),
        bindings=GoalBindings.model_validate(bad),
        path_fragment="joints",
    )
    motion_bad_group = {**motion, "group": "unknown_arm"}
    expect_error(
        "UNKNOWN_GROUP",
        base_answer(steps=[plan_stage(motion=[motion_bad_group])]),
        bindings=standard_bindings(),
    )
    # Pose target cannot be used for a joints goal.
    expect_error(
        "GOAL_TYPE_MISMATCH",
        base_answer(steps=[plan_stage(motion=[{**motion, "goal_ref": "approach_bracket"}])]),
    )
    # Wrong group size declared in a custom profile.
    def add_small_group(raw: dict) -> None:
        raw["motion_profile"]["constraints"]["joint_groups"]["small"] = {
            "joint_names": ["j1", "j2"],
            "lower": [-1, -1],
            "upper": [1, 1],
        }

    cat = run_catalog_mutation(add_small_group)
    ok = parse_and_compile(
        base_answer(steps=[plan_stage(motion=[{**motion, "group": "small", "goal_ref": "pre_work"}])]),
        cat=cat,
        bindings=GoalBindings.model_validate(
            {"targets": {"pre_work": {"joints": [0.1, 0.2]}}}
        ),
    )
    assert ok.binding_status == "binding_verified"


def test_named_goal_requires_declared_position_not_arbitrary_object() -> None:
    motion = {
        "kind": "plan",
        "goal_type": "named",
        "goal_ref": "work",
        "pipeline": "pilz",
        "planner": "PTP",
        "profile": "normal",
        "when": [],
    }
    expect_error(
        "UNKNOWN_NAMED_POSITION",
        base_answer(steps=[plan_stage(motion=[{**motion, "goal_ref": "bracket"}])]),
    )
    expect_error(
        "UNKNOWN_GOAL_REF",
        base_answer(steps=[plan_stage(motion=[{**motion, "goal_ref": "no_such_position"}])]),
    )


def test_pose_goal_frame_orientation_and_binding_checks() -> None:
    expect_error(
        "UNKNOWN_FRAME",
        base_answer(steps=[plan_stage(motion=[pose_plan(frame_id="no_frame")])]),
    )
    expect_error(
        "FRAME_TRANSFORM_UNKNOWN",
        base_answer(steps=[plan_stage(motion=[pose_plan(frame_id="camera")])]),
        path_fragment="frame_id",
    )
    cat = run_catalog_mutation(
        lambda raw: raw["targets"]["approach_bracket"].update({"orientation_known": False})
    )
    expect_error(
        "ORIENTATION_UNKNOWN",
        base_answer(steps=[plan_stage(motion=[pose_plan(preserve_orientation=True)])]),
        cat=cat,
    )
    # Without preserve_orientation an unknown orientation target is still valid.
    parse_and_compile(
        base_answer(steps=[plan_stage(motion=[pose_plan()])]),
        cat=run_catalog_mutation(
            lambda raw: raw["targets"]["approach_bracket"].update({"orientation_known": False})
        ),
    )
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["approach_bracket"]["pose"]["frame_id"] = "camera"
    expect_error(
        "FRAME_TRANSFORM_UNKNOWN",
        base_answer(steps=[plan_stage()]),
        bindings=GoalBindings.model_validate(bad),
    )


def test_relative_goal_only_tcp_and_right_multiplication() -> None:
    motion = {
        "kind": "plan",
        "goal_type": "relative",
        "goal_ref": "relative_offset",
        "frame_id": "tcp",
        "pipeline": "pilz",
        "planner": "PTP",
        "profile": "normal",
        "when": [],
    }
    expect_error(
        "RELATIVE_FRAME_FORBIDDEN",
        base_answer(steps=[plan_stage(motion=[{**motion, "frame_id": "base_link"}])]),
        path_fragment="frame_id",
    )
    expect_error(
        "RELATIVE_FRAME_FORBIDDEN",
        base_answer(steps=[plan_stage(motion=[{**motion, "frame_id": "world"}])]),
    )
    expect_error(
        "UNKNOWN_GOAL_REF",
        base_answer(steps=[plan_stage(motion=[{**motion, "relative": "missing_ref"}])]),
    )
    # Right multiplication by a rotated TCP frame rotates the offset.
    current = (1.0, 2.0, 3.0, math.pi / 2, 0.0, 0.0)
    offset = (0.1, 0.0, 0.0, 0.0, 0.0, 0.0)
    moved = apply_relative_tcp(current, offset)
    assert moved[0] == pytest.approx(1.0, abs=1e-9)
    assert moved[1] == pytest.approx(2.1, abs=1e-9)
    assert moved[2] == pytest.approx(3.0, abs=1e-9)
    left_composed = compose_poses(offset, current)
    assert left_composed[0] == pytest.approx(1.1, abs=1e-9)
    assert left_composed[1] == pytest.approx(2.0, abs=1e-9)
    assert moved != left_composed
    # An absolute base-frame pose is represented separately as a pose goal.
    parse_and_compile(
        base_answer(
            steps=[
                plan_stage(motion=[pose_plan(goal_ref="entry", pipeline="ompl", planner="RRTConnect")])
            ]
        )
    )


def test_cartesian_goal_capability_contour_completeness_and_step() -> None:
    motion = {
        "kind": "plan",
        "goal_type": "cartesian",
        "goal_ref": "contour_part",
        "pipeline": "ompl",
        "planner": "RRTConnect",
        "profile": "normal",
        "when": [],
    }
    expect_error(
        "PAIR_GOAL_UNSUPPORTED",
        base_answer(
            steps=[plan_stage(motion=[{**motion, "pipeline": "pilz", "planner": "LIN"}])]
        ),
    )

    def drop_cap(raw: dict) -> None:
        raw["motion_profile"]["capabilities"].remove("cartesian_path")
        raw["motion_profile"]["pairs"]["ompl/RRTConnect"]["capabilities"].remove("cartesian_path")

    expect_error(
        "MISSING_CAPABILITY",
        base_answer(steps=[plan_stage(motion=[motion])]),
        cat=run_catalog_mutation(drop_cap),
    )
    expect_error(
        "EMPTY_CONTOUR",
        base_answer(steps=[plan_stage(motion=[motion])]),
        cat=run_catalog_mutation(
            lambda raw: raw["targets"]["contour_part"].update({"contour_refs": []})
        ),
    )
    expect_error(
        "FRAME_MISMATCH",
        base_answer(steps=[plan_stage(motion=[motion])]),
        cat=run_catalog_mutation(
            lambda raw: raw["targets"]["entry"].update({"frame_id": "tcp"})
        ),
        path_fragment="contour_refs",
    )
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["contour_part"]["cartesian"]["completeness"] = 0.998
    expect_error(
        "CARTESIAN_COMPLETENESS",
        base_answer(steps=[plan_stage(motion=[motion])]),
        bindings=GoalBindings.model_validate(bad),
    )
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["contour_part"]["cartesian"]["step_m"] = 0.02
    expect_error(
        "CARTESIAN_STEP",
        base_answer(steps=[plan_stage(motion=[motion])]),
        bindings=GoalBindings.model_validate(bad),
    )
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["contour_part"]["cartesian"]["poses"] = bad["targets"]["contour_part"]["cartesian"]["poses"][:2]
    expect_error(
        "CONTOUR_LENGTH",
        base_answer(steps=[plan_stage(motion=[motion])]),
        bindings=GoalBindings.model_validate(bad),
    )
    bad = standard_bindings().model_dump(mode="python")
    bad["targets"]["contour_part"]["cartesian"]["frame_id"] = "camera"
    expect_error(
        "FRAME_TRANSFORM_UNKNOWN",
        base_answer(steps=[plan_stage(motion=[motion])]),
        bindings=GoalBindings.model_validate(bad),
    )
    # Contour binding absent => shape valid, binding_unverified.
    program = parse_and_compile(base_answer(steps=[plan_stage(motion=[motion])]), bindings=standard_bindings())
    assert program.tasks[0].stages[0].motion[0].required_checks
    # Empty binding contour is a schema-level error in the binding model.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        GoalBindings.model_validate({"targets": {"contour_part": {"cartesian": {"poses": []}}}})


def test_circular_goal_support_exclusivity_and_geometry() -> None:
    base = {
        "kind": "plan",
        "goal_type": "circular",
        "goal_ref": "arc_end",
        "pipeline": "pilz",
        "planner": "CIRC",
        "profile": "normal",
        "center_ref": "arc_center",
        "when": [],
    }
    expect_error(
        "CIRCULAR_REQUIRES_PILZ_CIRC",
        base_answer(steps=[plan_stage(motion=[{**base, "pipeline": "ompl", "planner": "RRTConnect"}])]),
    )
    neither = {k: v for k, v in base.items() if k != "center_ref"}
    expect_error("CIRCLE_SUPPORT_REQUIRED", base_answer(steps=[plan_stage(motion=[neither])]))
    expect_error(
        "CIRCLE_SUPPORT_REQUIRED",
        base_answer(steps=[plan_stage(motion=[{**base, "intermediate_ref": "arc_mid"}])]),
    )
    expect_error(
        "UNKNOWN_GOAL_REF",
        base_answer(steps=[plan_stage(motion=[{**base, "center_ref": "ghost_center"}])]),
    )
    expect_error(
        "FRAME_MISMATCH",
        base_answer(steps=[plan_stage(motion=[base])]),
        cat=run_catalog_mutation(
            lambda raw: raw["targets"]["arc_center"].update({"frame_id": "tcp"})
        ),
    )

    def circular_binding(**geometry) -> GoalBindings:
        data = standard_bindings().model_dump(mode="python")
        geom = {
            "start": {"x": 0.4, "y": 0.0, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "end": {"x": 0.4, "y": 0.2, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "center": {"x": 0.4, "y": 0.1, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
            "frame_id": "base_link",
        }
        geom.update(geometry)
        data["targets"]["arc_end"]["circular"] = geom
        return GoalBindings.model_validate(data)

    expect_error(
        "CIRCLE_ZERO_ARC",
        base_answer(steps=[plan_stage(motion=[base])]),
        bindings=circular_binding(end={"x": 0.4, "y": 0.0, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"}),
    )
    expect_error(
        "CIRCLE_ZERO_RADIUS",
        base_answer(steps=[plan_stage(motion=[base])]),
        bindings=circular_binding(center={"x": 0.4, "y": 0.0, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"}),
    )
    expect_error(
        "CIRCLE_NOT_EQUIDISTANT",
        base_answer(steps=[plan_stage(motion=[base])]),
        bindings=circular_binding(center={"x": 0.4, "y": 0.05, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"}),
    )
    expect_error(
        "CIRCLE_SUPPORT_MISMATCH",
        base_answer(steps=[plan_stage(motion=[base])]),
        bindings=circular_binding(
            center=None,
            intermediate={"x": 0.45, "y": 0.1, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
        ),
    )

    # Intermediate point variant.
    inter_motion = {**base, "center_ref": None, "intermediate_ref": "arc_mid"}
    inter_motion.pop("center_ref")
    inter_bad = circular_binding(
        center=None,
        intermediate={"x": 0.4, "y": 0.1, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
    )
    expect_error(
        "CIRCLE_COLLINEAR",
        base_answer(steps=[plan_stage(motion=[inter_motion])]),
        bindings=inter_bad,
    )
    expect_error(
        "CIRCLE_ZERO_RADIUS",
        base_answer(steps=[plan_stage(motion=[inter_motion])]),
        bindings=circular_binding(
            center=None,
            intermediate={"x": 0.4, "y": 0.0, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
        ),
    )
    ok = parse_and_compile(
        base_answer(steps=[plan_stage(motion=[inter_motion])]),
        bindings=circular_binding(
            center=None,
            intermediate={"x": 0.45, "y": 0.1, "z": 0.5, "a": 0, "b": 0, "c": 0, "frame_id": "base_link"},
        ),
    )
    assert ok.binding_status == "binding_verified"


def test_sequence_goal_cycle_segments_order_blend_profile_and_params() -> None:
    expect_error(
        "SEQUENCE_REQUIRES_PILZ_SEQUENCE",
        base_answer(
            steps=[plan_stage(motion=[{**_sequence_motion(), "pipeline": "ompl", "planner": "RRTConnect"}])]
        ),
    )
    expect_error(
        "SEQUENCE_ORDER",
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        _sequence_motion(
                            **{
                                "0": {"goal_ref": "entry", "goal_type": "pose", "motion": "lin"},
                                "1": {"goal_ref": "pre_work", "goal_type": "joints", "motion": "ptp"},
                            }
                        )
                    ]
                )
            ]
        ),
        path_fragment="segments",
    )
    swapped = _sequence_motion()
    swapped["segments"] = swapped["segments"][:2]
    expect_error(
        "SEQUENCE_CYCLE_MISMATCH",
        base_answer(steps=[plan_stage(motion=[swapped])]),
        path_fragment="segments",
    )
    # Schema rejects lin/lib to joints before compilation.
    bad_types = _sequence_motion()
    bad_types["segments"][1]["goal_type"] = "joints"
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(base_answer(steps=[plan_stage(motion=[bad_types])])))

    cat_frame = run_catalog_mutation(
        lambda raw: raw["targets"]["exit"].update({"frame_id": "tcp"})
    )
    expect_error(
        "FRAME_MISMATCH",
        base_answer(steps=[plan_stage(motion=[_sequence_motion()])]),
        cat=cat_frame,
        path_fragment="segments",
    )
    expect_error(
        "BLEND_NOT_ALLOWED",
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        _sequence_motion(**{"0": {"blend": 0.2}})
                    ]
                )
            ]
        ),
        path_fragment="blend",
    )
    expect_error(
        "LAST_POINT_BLEND",
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        _sequence_motion(**{"2": {"blend": 0.01}})
                    ]
                )
            ]
        ),
        path_fragment="segments",
    )
    cat_contact = run_catalog_mutation(
        lambda raw: raw["targets"]["approach_cycle"].update({"exact_contact": True})
    )
    expect_error(
        "CONTACT_BLEND",
        base_answer(
            steps=[
                plan_stage(motion=[_sequence_motion(**{"0": {"blend": 0.01}})])
            ]
        ),
        cat=cat_contact,
        path_fragment="segments",
    )
    cat_merge = run_catalog_mutation(
        lambda raw: raw["targets"]["entry"].update(
            {"allowed_actions": ["move_above", "close_gripper"]}
        )
    )
    expect_error(
        "SEQUENCE_FORBIDDEN_MERGE",
        base_answer(steps=[plan_stage(motion=[_sequence_motion()])]),
        cat=cat_merge,
        path_fragment="segments",
    )
    cat_cycle = run_catalog_mutation(
        lambda raw: raw["targets"]["approach_cycle"].update({"cycle_refs": ["pre_work"]})
    )
    expect_error(
        "SEQUENCE_CYCLE_MISMATCH",
        base_answer(steps=[plan_stage(motion=[_sequence_motion()])]),
        cat=cat_cycle,
        path_fragment="segments",
    )
    cat_no_cycle = run_catalog_mutation(
        lambda raw: raw["targets"]["approach_cycle"].update({"cycle_refs": []})
    )
    expect_error(
        "UNKNOWN_CYCLE",
        base_answer(steps=[plan_stage(motion=[_sequence_motion()])]),
        cat=cat_no_cycle,
        path_fragment="motion",
    )
    expect_error(
        "UNKNOWN_PROFILE",
        base_answer(
            steps=[
                plan_stage(motion=[_sequence_motion(**{"0": {"profile": "turbo"}})])
            ]
        ),
        path_fragment="segments",
    )
    expect_error(
        "PARAM_OUT_OF_RANGE",
        base_answer(
            steps=[
                plan_stage(
                    motion=[_sequence_motion(**{"0": {"velocity_scale": 1.5}})]
                )
            ]
        ),
        path_fragment="segments",
    )
    expect_error(
        "PARAM_OUT_OF_RANGE",
        base_answer(
            steps=[
                plan_stage(
                    motion=[_sequence_motion(**{"0": {"planning_time": 61.0}})]
                )
            ]
        ),
        path_fragment="segments",
    )
    expect_error(
        "UNKNOWN_PARAM",
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        _sequence_motion(**{"0": {"params": {"not_in_snapshot": 1}}})
                    ]
                )
            ]
        ),
        path_fragment="segments",
    )
    # Inheritance: absent and zero coefficients inherit parent; explicit
    # profile replaces defaults when not overridden.
    inherited = parse_and_compile(
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        _sequence_motion(
                            **{
                                "0": {
                                    "velocity_scale": 0.0,
                                    "acceleration_scale": 0.0,
                                },
                                "1": {
                                    "profile": "slow",
                                },
                            }
                        )
                    ]
                )
            ]
        ),
        bindings=_sequence_bindings(),
    )
    segs = inherited.tasks[0].stages[0].motion[0].segments
    assert segs[0].velocity_scale == pytest.approx(0.5)
    assert segs[0].acceleration_scale == pytest.approx(0.5)
    assert segs[1].profile == "slow"
    assert segs[1].velocity_scale == pytest.approx(0.2)
    assert segs[2].velocity_scale == pytest.approx(0.5)
    # Serialised answers round-trip through the strict contract.
    seq_answer = base_answer(steps=[plan_stage(motion=[_sequence_motion()])])
    parsed = parse_answer(json.dumps(seq_answer))
    reparsed = parse_answer(json.dumps(parsed.model_dump(mode="json")))
    assert reparsed.model_dump(mode="json") == parsed.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Parallel comparison
# ---------------------------------------------------------------------------


def test_parallel_goal_validation_candidates_and_no_execution() -> None:
    parallel = {
        "kind": "parallel",
        "goal_type": "pose",
        "goal_ref": "approach_bracket",
        "planners": ["pilz/PTP", "ompl/RRTConnect"],
        "profile": "compare",
        "when": ["available(bracket)"],
    }
    public = base_public(
        permissions={
            "plan_only": True,
            "plan_and_execute": True,
            "execute_trajectory": False,
            "servo": False,
            "operator_reset": False,
            "stop_controls": True,
        }
    )
    program = parse_and_compile(
        base_answer(steps=[plan_stage(motion=[parallel])]),
        public,
        bindings=standard_bindings(),
    )
    stage = program.tasks[0].stages[0]
    branch = stage.motion[0]
    assert branch.kind == "parallel"
    assert branch.planners == ["pilz/PTP", "ompl/RRTConnect"]
    assert branch.comparison_only is True
    assert branch.execution_authorized is False
    assert branch.binding_status == "binding_verified"
    assert stage.intent.mode == "compare"
    assert any("candidate:pilz/PTP" in c for c in branch.required_checks)
    assert any("candidate:ompl/RRTConnect" in c for c in branch.required_checks)

    # Alias normalisation in candidate list.
    aliased = {**parallel, "planners": ["pilz_industrial_motion_planner/PTP", "ompl/RRTConnect"]}
    p2 = parse_and_compile(base_answer(steps=[plan_stage(motion=[aliased])]))
    assert p2.tasks[0].stages[0].motion[0].planners == ["pilz/PTP", "ompl/RRTConnect"]

    expect_error(
        "DUPLICATE_PLANNER",
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        {
                            **parallel,
                            "planners": [
                                "pilz/PTP",
                                "pilz_industrial_motion_planner/PTP",
                            ],
                        }
                    ]
                )
            ]
        ),
        path_fragment="planners",
    )
    expect_error(
        "UNKNOWN_PAIR",
        base_answer(
            steps=[
                plan_stage(
                    motion=[{**parallel, "planners": ["pilz/PTP", "ompl/UNKNOWN"]}]
                )
            ]
        ),
        path_fragment="planners",
    )
    expect_error(
        "PAIR_GOAL_UNSUPPORTED",
        base_answer(
            steps=[
                plan_stage(
                    motion=[
                        {
                            **parallel,
                            "goal_type": "joints",
                            "goal_ref": "pre_work",
                            "planners": ["pilz/CIRC", "pilz/PTP"],
                        }
                    ]
                )
            ]
        ),
        path_fragment="planners",
    )
    expect_error(
        "PLANNER_NOT_ALLOWED",
        base_answer(
            steps=[
                plan_stage(
                    action="descend",
                    motion=[{**parallel, "planners": ["pilz/CIRC", "pilz/LIN"]}],
                )
            ]
        ),
        path_fragment="planners",
    )
    expect_error(
        "UNKNOWN_NAMED_POSITION",
        base_answer(
            steps=[
                plan_stage(
                    motion=[{**parallel, "goal_type": "named", "goal_ref": "bracket"}]
                )
            ]
        ),
    )
    expect_error(
        "UNKNOWN_PROFILE",
        base_answer(steps=[plan_stage(motion=[{**parallel, "profile": "missing"}])]),
    )
    # Parallel only validates joints|pose|named.
    with pytest.raises(AnswerParseError):
        parse_answer(
            json.dumps(
                base_answer(
                    steps=[
                        plan_stage(
                            motion=[{**parallel, "goal_type": "cartesian", "goal_ref": "contour_part"}]
                        )
                    ]
                )
            )
        )


# ---------------------------------------------------------------------------
# Trajectory resource operations
# ---------------------------------------------------------------------------


def test_trajectory_flow_uses_returned_versions_and_rechecks() -> None:
    public = _trajectory_public()
    steps = [
        {"action": "trajectory_import", "target": "seam_path", "motion": None, "params": {}},
        {"action": "trajectory_validate", "target": "seam_path", "motion": None, "params": {}},
        {"action": "trajectory_smooth", "target": "seam_path", "motion": None, "params": {}},
        {"action": "trajectory_retime", "target": "seam_path@v2", "motion": None, "params": {}},
        {"action": "trajectory_execute", "target": "seam_path@v3", "motion": None, "params": {}},
        {"action": "trajectory_export", "target": "seam_path", "motion": None, "params": {}},
    ]
    program = parse_and_compile(base_answer(steps=steps), public)
    categories = [stage.category for stage in program.tasks[0].stages]
    assert categories == ["trajectory"] * 6
    first = program.tasks[0].stages[0]
    assert first.intent.mode == "plan_only"
    assert "trusted_content" in first.required_checks
    assert "json_or_csv_only" in first.required_checks
    smooth_checks = program.tasks[0].stages[2].required_checks
    assert "trajectory_structure" in smooth_checks
    assert "trajectory_collisions" not in smooth_checks
    assert "trajectory_collision_free" in smooth_checks
    execute_checks = program.tasks[0].stages[4].required_checks
    assert "external_execute_permission" in execute_checks
    assert program.tasks[0].stages[4].intent.mode == "execute"

    expect_error(
        "UNTRUSTED_TRAJECTORY",
        base_answer(
            steps=[
                {"action": "trajectory_import", "target": "untrusted_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(),
        path_fragment="target",
    )
    expect_error(
        "UNSUPPORTED_TRAJECTORY_FORMAT",
        base_answer(
            steps=[
                {"action": "trajectory_import", "target": "yaml_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(),
        path_fragment="target",
    )
    expect_error(
        "UNKNOWN_TRAJECTORY_RESOURCE",
        base_answer(
            steps=[
                {"action": "trajectory_import", "target": "bracket", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(),
    )
    expect_error(
        "TRAJECTORY_ACTION_NOT_ALLOWED",
        base_answer(
            steps=[
                {"action": "trajectory_execute", "target": "yaml_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(),
    )
    expect_error(
        "STALE_TRAJECTORY_VERSION",
        base_answer(
            steps=[
                {"action": "trajectory_execute", "target": "seam_path@v2", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(),
        path_fragment="target",
    )
    expect_error(
        "TRAJECTORY_STATE_MISSING",
        base_answer(
            steps=[
                {"action": "trajectory_import", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=base_public(),
    )
    expect_error(
        "PERMISSION_REQUIRED",
        base_answer(
            steps=[
                {"action": "trajectory_execute", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(permissions={"execute_trajectory": False}),
    )
    expect_error(
        "TRAJECTORY_RECHECK_FAILED",
        base_answer(
            steps=[
                {"action": "trajectory_smooth", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(checks_overrides={"v2": {"collisions_free": False}}),
    )
    expect_error(
        "STALE_TRAJECTORY_BINDING",
        base_answer(
            steps=[
                {"action": "trajectory_smooth", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(checks_overrides={"v2": {"revision": 99}}),
    )
    expect_error(
        "STALE_TRAJECTORY_BINDING",
        base_answer(
            steps=[
                {"action": "trajectory_smooth", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(checks_overrides={"v2": {"tool_fingerprint": "old-tool"}}),
    )
    expect_error(
        "TRAJECTORY_STALE",
        base_answer(
            steps=[
                {"action": "trajectory_smooth", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(checks_overrides={"v2": {"freshness_s": 2.0, "ttl_s": 1.0}}),
    )
    expect_error(
        "TRAJECTORY_RECHECK_REQUIRED",
        base_answer(
            steps=[
                {"action": "trajectory_smooth", "target": "seam_path", "motion": None, "params": {}}
            ]
        ),
        public=_trajectory_public(checks_overrides={"v2": None}),
    )
    expect_error(
        "MISSING_TARGET",
        base_answer(
            steps=[{"action": "trajectory_import", "target": None, "motion": None, "params": {}}]
        ),
        public=_trajectory_public(),
    )
    # Delete does not require execute permission and is current-version checked.
    delete_program = parse_and_compile(
        base_answer(
            steps=[
                {"action": "trajectory_delete", "target": "seam_path@v1", "motion": None, "params": {}}
            ]
        ),
        _trajectory_public(permissions={"execute_trajectory": False}),
    )
    assert "delete_reconcile" in delete_program.tasks[0].stages[0].required_checks


# ---------------------------------------------------------------------------
# Servo stream
# ---------------------------------------------------------------------------


def test_servo_valid_sequence_commands_and_start() -> None:
    public = _servo_public()
    steps = [
        {"action": "servo_joints", "target": "servo_cmd_joints", "motion": None, "params": {"sequence": 5}},
        {"action": "servo_twist", "target": "servo_cmd_twist", "motion": None, "params": {"sequence": 6}},
        {"action": "servo_pose", "target": "servo_cmd_pose", "motion": None, "params": {"sequence": 7}},
        {"action": "servo_status", "target": "servo_normal", "motion": None, "params": {"sequence": 8}},
        {"action": "servo_stop", "target": "servo_normal", "motion": None, "params": {"sequence": 9}},
    ]
    program = parse_and_compile(base_answer(steps=steps), public)
    assert [s.category for s in program.tasks[0].stages] == [
        "servo",
        "servo",
        "servo",
        "servo",
        "control",
    ]
    intents = [s.intent for s in program.tasks[0].stages]
    assert intents[0].mode == "execute"
    assert any("servo_joint_names" in c for c in intents[0].required_checks)
    assert any("servo_twist_linear_angular" in c for c in intents[1].required_checks)
    assert any("servo_pose_reference" in c for c in intents[2].required_checks)

    start_public = _servo_public(
        servo_overrides={
            "active": False,
            "sequence": 0,
            "last_sequence": 0,
            "profile_ref": "servo_normal",
        }
    )
    start_steps = [
        {
            "action": "servo_start",
            "target": "servo_normal",
            "motion": None,
            "params": {"sequence": 1, "timeout_s": 0.5},
        },
        {"action": "servo_joints", "target": "servo_cmd_joints", "motion": None, "params": {"sequence": 2}},
    ]
    pstart = parse_and_compile(base_answer(steps=start_steps), start_public)
    assert pstart.tasks[0].stages[0].intent.mode == "execute"
    assert "servo_initial_timeout" in pstart.tasks[0].stages[0].required_checks


def test_servo_negative_checks_ttl_sequence_timeout_and_payload() -> None:
    action = {
        "action": "servo_joints",
        "target": "servo_cmd_joints",
        "motion": None,
        "params": {"sequence": 5},
    }
    expect_error("SERVO_SESSION_MISSING", base_answer(steps=[action]), public=base_public())
    expect_error(
        "PERMISSION_REQUIRED",
        base_answer(steps=[action]),
        public=_servo_public(permissions={"servo": False}),
    )
    expect_error(
        "SERVO_NOT_ACTIVE",
        base_answer(steps=[action]),
        public=_servo_public(servo_overrides={"active": False}),
    )
    expect_error(
        "SERVO_NOT_ACTIVE",
        base_answer(steps=[action]),
        public=_servo_public(servo_overrides={"stream_id": None}),
        path_fragment="stream_id",
    )
    expect_error(
        "SERVO_TTL_RANGE",
        base_answer(steps=[action]),
        public=_servo_public(servo_overrides={"ttl_s": 2.5}),
        path_fragment="ttl_s",
    )
    expect_error(
        "SERVO_TTL_RANGE",
        base_answer(steps=[action]),
        public=_servo_public(servo_overrides={"ttl_s": 0.0}),
    )
    err = expect_error(
        "SERVO_TTL_EXPIRED",
        base_answer(steps=[action]),
        public=_servo_public(servo_overrides={"freshness_s": 0.6, "ttl_s": 0.5}),
    )
    assert "stop" in err.message.lower()
    assert "reconcil" in err.message.lower()
    expect_error(
        "SERVO_TIMEOUT_RANGE",
        base_answer(steps=[action]),
        public=_servo_public(servo_overrides={"timeout_s": 2.5}),
    )
    expect_error(
        {"PARAM_OUT_OF_RANGE", "SERVO_TIMEOUT_RANGE"},
        base_answer(
            steps=[
                {
                    "action": "servo_start",
                    "target": "servo_normal",
                    "motion": None,
                    "params": {"sequence": 1, "timeout_s": 2.5},
                }
            ]
        ),
        public=_servo_public(
            servo_overrides={"active": False, "sequence": 0, "last_sequence": 0}
        ),
        path_fragment="timeout_s",
    )
    expect_error(
        {"PARAM_OUT_OF_RANGE", "SERVO_TIMEOUT_RANGE"},
        base_answer(
            steps=[
                {
                    "action": "servo_start",
                    "target": "servo_normal",
                    "motion": None,
                    "params": {"sequence": 1, "timeout_s": 0.0},
                }
            ]
        ),
        public=_servo_public(
            servo_overrides={"active": False, "sequence": 0, "last_sequence": 0}
        ),
        path_fragment="timeout_s",
    )
    expect_error(
        "SERVO_SEQUENCE_NOT_INCREASING",
        base_answer(steps=[{**action, "params": {"sequence": 4}}]),
        public=_servo_public(),
        path_fragment="sequence",
    )
    expect_error(
        "SERVO_SEQUENCE_REQUIRED",
        base_answer(steps=[{**action, "params": {}}]),
        public=_servo_public(),
        path_fragment="sequence",
    )
    expect_error(
        "PARAM_TYPE",
        base_answer(steps=[{**action, "params": {"sequence": "5"}}]),
        public=_servo_public(),
    )
    two = [
        {"action": "servo_joints", "target": "servo_cmd_joints", "motion": None, "params": {"sequence": 6}},
        {"action": "servo_twist", "target": "servo_cmd_twist", "motion": None, "params": {"sequence": 6}},
    ]
    expect_error(
        "SERVO_SEQUENCE_NOT_INCREASING",
        base_answer(steps=two),
        public=_servo_public(),
        path_fragment="sequence",
    )
    expect_error(
        "SERVO_ALREADY_ACTIVE",
        base_answer(
            steps=[
                {
                    "action": "servo_start",
                    "target": "servo_normal",
                    "motion": None,
                    "params": {"sequence": 5, "timeout_s": 0.5},
                }
            ]
        ),
        public=_servo_public(),
    )
    expect_error(
        "SERVO_PROFILE_MISMATCH",
        base_answer(
            steps=[
                {
                    "action": "servo_start",
                    "target": "servo_normal",
                    "motion": None,
                    "params": {"sequence": 1, "timeout_s": 0.5},
                }
            ]
        ),
        public=_servo_public(
            servo_overrides={"active": False, "profile_ref": "other_profile"}
        ),
    )
    expect_error(
        "SERVO_ACTION_NOT_ALLOWED",
        base_answer(
            steps=[
                {
                    "action": "servo_joints",
                    "target": "servo_cmd_twist",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        public=_servo_public(),
    )

    def add_servo_target(raw: dict, name: str, entry: dict) -> None:
        raw["targets"][name] = entry

    bad_joints = run_catalog_mutation(
        lambda raw: add_servo_target(
            raw,
            "servo_bad_joints",
            {
                "kind": "servo_command",
                "purpose": "bad",
                "available": True,
                "allowed_actions": ["servo_joints"],
                "command_kind": "joints",
                "joint_names": ["joint1"],
            },
        )
    )
    expect_error(
        "SERVO_JOINTS_INVALID",
        base_answer(
            steps=[
                {
                    "action": "servo_joints",
                    "target": "servo_bad_joints",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        public=_servo_public(),
        cat=bad_joints,
    )
    unknown_joint = run_catalog_mutation(
        lambda raw: add_servo_target(
            raw,
            "servo_unknown_joint",
            {
                "kind": "servo_command",
                "purpose": "bad",
                "available": True,
                "allowed_actions": ["servo_joints"],
                "command_kind": "joints",
                "joint_names": ["bad_joint"],
                "velocities": [0.1],
            },
        )
    )
    expect_error(
        "SERVO_JOINT_NAMES",
        base_answer(
            steps=[
                {
                    "action": "servo_joints",
                    "target": "servo_unknown_joint",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        public=_servo_public(),
        cat=unknown_joint,
    )
    bad_twist = run_catalog_mutation(
        lambda raw: add_servo_target(
            raw,
            "servo_bad_twist",
            {
                "kind": "servo_command",
                "purpose": "bad",
                "available": True,
                "allowed_actions": ["servo_twist"],
                "command_kind": "twist",
                "frame_id": "base_link",
            },
        )
    )
    expect_error(
        "SERVO_TWIST_INVALID",
        base_answer(
            steps=[
                {
                    "action": "servo_twist",
                    "target": "servo_bad_twist",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        public=_servo_public(),
        cat=bad_twist,
    )
    bad_pose_ref = run_catalog_mutation(
        lambda raw: raw["targets"]["servo_cmd_pose"].update({"pose_ref": "work"})
    )
    expect_error(
        "UNKNOWN_GOAL_REF",
        base_answer(
            steps=[
                {
                    "action": "servo_pose",
                    "target": "servo_cmd_pose",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        public=_servo_public(),
        cat=bad_pose_ref,
    )
    unknown_frame = run_catalog_mutation(
        lambda raw: raw["targets"]["servo_cmd_twist"].update({"frame_id": "missing_frame"})
    )
    expect_error(
        "UNKNOWN_FRAME",
        base_answer(
            steps=[
                {
                    "action": "servo_twist",
                    "target": "servo_cmd_twist",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        public=_servo_public(servo_overrides={"frame_id": None}),
        cat=unknown_frame,
    )
    # A concurrent plan execution while Servo is active is refused.
    expect_error(
        "SERVO_CONTROL_CONFLICT",
        base_answer(steps=[plan_stage()]),
        public=_servo_public(permissions={"plan_and_execute": True}),
    )


# ---------------------------------------------------------------------------
# Control actions
# ---------------------------------------------------------------------------


def test_control_actions_motion_null_catalog_targets_and_reset_rules() -> None:
    # cancel specific local task.
    program = parse_and_compile(
        base_answer(
            steps=[
                {"action": "cancel", "target": "task_1", "motion": None, "params": {}},
            ]
        )
    )
    assert program.tasks[0].stages[0].category == "control"
    assert "cancel_specific_task" in program.tasks[0].stages[0].required_checks

    expect_error(
        "UNKNOWN_TASK",
        base_answer(
            steps=[{"action": "cancel", "target": "ghost_task", "motion": None, "params": {}}]
        ),
    )
    expect_error(
        "UNKNOWN_TASK",
        base_answer(
            steps=[{"action": "cancel", "target": "bracket", "motion": None, "params": {}}]
        ),
    )
    expect_error(
        "MISSING_TARGET",
        base_answer(steps=[{"action": "cancel", "target": None, "motion": None, "params": {}}]),
    )
    for action in ("stop", "stop_and_lock", "reset", "simulation_reset"):
        stage = {"action": action, "target": None, "motion": None, "params": {}}
        done = parse_and_compile(base_answer(steps=[stage]))
        assert done.tasks[0].stages[0].category == "control"
    expect_error(
        "CONTROL_TARGET_NOT_ALLOWED",
        base_answer(
            steps=[
                {
                    "action": "stop",
                    "target": "bracket",
                    "motion": None,
                    "params": {},
                }
            ]
        ),
        path_fragment="target",
    )
    expect_error(
        "CONTROL_TARGET_NOT_ALLOWED",
        base_answer(
            steps=[
                {
                    "action": "servo_stop",
                    "target": "bracket",
                    "motion": None,
                    "params": {},
                }
            ]
        ),
        public=_servo_public(),
    )
    # servo_stop with catalog servo profile and active fresh stream.
    servo_stop_ok = parse_and_compile(
        base_answer(
            steps=[
                {
                    "action": "servo_stop",
                    "target": "servo_normal",
                    "motion": None,
                    "params": {"sequence": 5},
                }
            ]
        ),
        _servo_public(),
    )
    assert "stop_stream" in servo_stop_ok.tasks[0].stages[0].required_checks

    # reset rules
    fault_public = base_public(
        observed={
            "robot_status": "FAULT",
            "fault": True,
            "controllers_ok": True,
            "at_rest": True,
            "cause_cleared": True,
            "revision": 1,
        },
        permissions={"operator_reset": False, "stop_controls": True},
    )
    reset_stage = {"action": "reset", "target": None, "motion": None, "params": {}}
    expect_error("RESET_NOT_ALLOWED", base_answer(steps=[reset_stage]), fault_public)
    fault_ok = copy.deepcopy(fault_public)
    fault_ok["context"]["permissions"]["operator_reset"] = True
    assert parse_and_compile(base_answer(steps=[reset_stage]), fault_ok).version == "sg-2"
    for change in (
        {"controllers_ok": False},
        {"at_rest": False},
        {"cause_cleared": False},
    ):
        broken = copy.deepcopy(fault_ok)
        broken["context"]["observed"].update(change)
        expect_error("RESET_NOT_ALLOWED", base_answer(steps=[reset_stage]), broken)
    locked_public = base_public(
        observed={"robot_status": "LOCKED", "locked": True, "controllers_ok": True, "at_rest": True, "cause_cleared": True},
        permissions={"operator_reset": False, "stop_controls": True},
    )
    expect_error("RESET_NOT_ALLOWED", base_answer(steps=[reset_stage]), locked_public)
    busy = copy.deepcopy(fault_ok)
    busy["context"]["occupancy"]["busy"] = True
    expect_error("RESET_WHILE_OCCUPIED", base_answer(steps=[reset_stage]), busy, path_fragment="occupancy")
    occupied = copy.deepcopy(fault_ok)
    occupied["context"]["occupancy"]["occupied"] = ["bracket"]
    expect_error("RESET_WHILE_OCCUPIED", base_answer(steps=[reset_stage]), occupied)
    # reset while no fault/lock is allowed.
    parse_and_compile(base_answer(steps=[reset_stage]))

    expect_error(
        "UNKNOWN_ACTION",
        base_answer(steps=[{"action": "abort", "target": None, "motion": None, "params": {}}]),
    )


# ---------------------------------------------------------------------------
# NetworkX graph checks and sg-1 constraints preserved for sg-2
# ---------------------------------------------------------------------------


def test_networkx_task_cycles_limits_dependencies_and_exit_preserved() -> None:
    stop_step = {"action": "stop", "target": None, "motion": None, "params": {}}
    # Self cycle.
    tasks = [
        _task([stop_step], task_id="a", after=["a"]),
    ]
    expect_error(
        "AFTER_CYCLE",
        base_answer(goals=["available(bracket)"], tasks=tasks),
        base_public(technology={}),
    )
    # Unknown prerequisite.
    expect_error(
        "UNKNOWN_TASK",
        base_answer(
            goals=["available(bracket)"],
            tasks=[_task([stop_step], task_id="a", after=["ghost"])],
        ),
    )
    # Task limit.
    many_tasks = [
        _task([stop_step], task_id=f"t{i}", priority=i) for i in range(33)
    ]
    expect_error(
        "TASK_LIMIT",
        base_answer(
            goals=["available(bracket)"],
            tasks=many_tasks,
        ),
        base_public(),
    )
    # Stage/action limit.
    many_steps = [stop_step for _ in range(257)]
    expect_error(
        "STAGE_LIMIT",
        base_answer(steps=many_steps),
    )
    # Procedure recursion.
    procedures = {
        "loop": {"parameters": ["object"], "call": "loop", "args": {"object": "$object"}}
    }
    expect_error(
        "RECURSION",
        base_answer(
            procedures=procedures,
            tasks=[
                {
                    "id": "task_1",
                    "after": [],
                    "priority": 1,
                    "when": [],
                    "result": "available(bracket)",
                    "call": "loop",
                    "args": {"object": "bracket"},
                }
            ],
        ),
        path_fragment="call",
    )
    # Procedure argument errors.
    expect_error(
        "MISSING_ARGUMENT",
        base_answer(
            procedures={"p": {"parameters": ["object"], "steps": [stop_step]}},
            tasks=[
                {
                    "id": "task_1",
                    "after": [],
                    "priority": 1,
                    "when": [],
                    "result": "available(bracket)",
                    "call": "p",
                    "args": {},
                }
            ],
        ),
    )
    # Goal mismatch with technology.requires.
    public = base_public()
    public["technology"] = {"requires": ["available(bracket)", "available(station)"]}
    expect_error("GOAL_MISMATCH", base_answer(goals=["available(bracket)"]), public)
    # Dependency missing from tasks (both results exist but no ordering edge).
    dep_public = base_public()
    dep_public["technology"] = {
        "requires": ["available(bracket)", "available(station)"],
        "dependencies": [{"before": "available(bracket)", "after": "available(station)"}],
    }
    two_independent = [
        _task([stop_step], task_id="a", result="available(bracket)"),
        _task([stop_step], task_id="b", result="available(station)", priority=2),
    ]
    expect_error(
        "MISSING_DEPENDENCY",
        base_answer(
            goals=["available(bracket)", "available(station)"], tasks=two_independent
        ),
        dep_public,
        path_fragment="dependencies",
    )
    # Artificial barrier between independent mandatory results.
    req_public = base_public()
    req_public["technology"] = {
        "requires": ["available(bracket)", "available(station)"],
        "dependencies": [],
    }
    two_tasks = [
        _task([stop_step], task_id="a", result="available(bracket)"),
        _task([stop_step], task_id="b", after=["a"], result="available(station)", priority=2),
    ]
    expect_error(
        "ARTIFICIAL_ORDER",
        base_answer(goals=["available(bracket)", "available(station)"], tasks=two_tasks),
        req_public,
        path_fragment="after",
    )
    # confirm_handover requires a later retreat.
    expect_error(
        "MISSING_EXIT",
        base_answer(
            steps=[
                {
                    "action": "confirm_handover",
                    "target": "bracket",
                    "motion": None,
                    "params": {},
                }
            ]
        ),
    )
    # Goal unreachable.
    expect_error(
        "GOAL_UNREACHABLE",
        base_answer(goals=["available(station)"]),
    )
    # Duplicate procedure / task reference diagnostics.
    expect_error(
        "UNKNOWN_PROCEDURE",
        base_answer(
            tasks=[
                {
                    "id": "task_1",
                    "after": [],
                    "priority": 1,
                    "when": [],
                    "result": "available(bracket)",
                    "call": "missing_proc",
                    "args": {},
                }
            ]
        ),
    )


def test_stage_action_parameter_profile_and_condition_errors_have_paths() -> None:
    expect_error(
        "UNKNOWN_ACTION",
        base_answer(steps=[{"action": "dance", "target": None, "motion": None, "params": {}}]),
        path_fragment="action",
    )
    expect_error(
        "UNKNOWN_PARAM",
        base_answer(steps=[plan_stage(params={"unknown_knob": 1})]),
        path_fragment="params",
    )
    expect_error(
        "PARAM_OUT_OF_RANGE",
        base_answer(steps=[plan_stage(params={"offset_z": 0.5})]),
        path_fragment="offset_z",
    )
    expect_error(
        "UNKNOWN_PROFILE",
        base_answer(steps=[plan_stage(motion=[pose_plan(profile="turbo")])]),
        path_fragment="profile",
    )
    for field, value in (
        ("velocity_scale", 0.0),
        ("velocity_scale", 1.5),
        ("acceleration_scale", 2.0),
        ("planning_time", 61.0),
    ):
        expect_error(
            "PARAM_OUT_OF_RANGE",
            base_answer(steps=[plan_stage(motion=[pose_plan(**{field: value})])]),
            path_fragment=field,
        )
    # planning_time=0 is allowed (system-config budget).
    parse_and_compile(base_answer(steps=[plan_stage(motion=[pose_plan(planning_time=0.0)])]))
    expect_error(
        "UNKNOWN_PARAM",
        base_answer(steps=[plan_stage(motion=[pose_plan(params={"not_in_snapshot": 1})])]),
        path_fragment="params",
    )
    expect_error(
        "PARAM_TYPE",
        base_answer(steps=[plan_stage(motion=[pose_plan(params={"velocity_scale": "fast"})])]),
        path_fragment="velocity_scale",
    )
    expect_error(
        "PARAM_OUT_OF_RANGE",
        base_answer(steps=[plan_stage(motion=[pose_plan(params={"velocity_scale": 2.0})])]),
    )
    expect_error(
        "UNKNOWN_PREDICATE",
        base_answer(steps=[plan_stage(motion=[pose_plan(when=["teleport_allowed(bracket)"])])]),
        path_fragment="when",
    )
    expect_error(
        "UNKNOWN_OBJECT",
        base_answer(steps=[plan_stage(motion=[pose_plan(when=["ptp_allowed(ghost)"])])]),
        path_fragment="when",
    )
    expect_error(
        "PREDICATE_ARITY",
        base_answer(steps=[plan_stage(motion=[pose_plan(when=["ptp_allowed(bracket, station)"])])]),
        path_fragment="when",
    )
    expect_error(
        "PREDICATE_ARG_TYPE",
        base_answer(steps=[plan_stage(motion=[pose_plan(when=["ptp_allowed(42)"])])]),
        path_fragment="when",
    )
    expect_error(
        "TARGET_UNAVAILABLE",
        base_answer(steps=[plan_stage()]),
        cat=run_catalog_mutation(
            lambda raw: raw["targets"]["approach_bracket"].update({"available": False})
        ),
    )
    expect_error(
        "TARGET_ACTION_NOT_ALLOWED",
        base_answer(
            steps=[
                plan_stage(
                    action="retreat",
                    target=None,
                    motion=[pose_plan(goal_ref="approach_bracket")],
                )
            ]
        ),
    )


def test_sg1_compile_path_still_used_for_sg1_answer() -> None:
    import yaml
    from sg2_support import SG1_EXAMPLE

    from qwen_sg.compile import compile_program

    raw = yaml.safe_load(SG1_EXAMPLE.read_text(encoding="utf-8"))
    answer = parse_answer(json.dumps(raw["answer"]))
    case = public_case_from_raw(raw)
    from qwen_sg.catalog import load_catalog

    program = compile_program(
        answer,
        case,
        load_catalog(Path(__file__).resolve().parents[1] / "src/qwen_sg/catalogs/handover_v1.yaml"),
    )
    assert program.version == "sg-1"
