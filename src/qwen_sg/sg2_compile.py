"""sg-2 compiler: full-branch validation, typed references and request shape.

The sg-2 compiler works completely offline.  It validates every alternative
branch (not only the first one), resolves typed catalog references and returns
a typed intent with mandatory checks.  Geometry is never synthesised from the
answer text: when stand bindings are absent the program is explicitly marked
``binding_unverified``.
"""

from __future__ import annotations

from typing import Any, Literal

import networkx as nx
from pydantic import Field

from qwen_sg.catalog import ActionSpec, Catalog
from qwen_sg.compile import (
    MAX_ACTIONS,
    MAX_PROCEDURE_DEPTH,
    MAX_TASKS,
    CompileError,
    _resolve_params,
    _substitute_value,
)
from qwen_sg.models import ExecutionState, IdlePolicy, StrictModel
from qwen_sg.predicates import PredicateError, parse_predicate, validate_call
from qwen_sg.registry import (
    CapabilitySnapshot,
    GoalTypeName,
    MotionProfileEntry,
    RegistryError,
    TargetSpec,
    canonical_pipeline_id,
    frame_connected,
    normalize_pair_id,
    pair_supports_goal,
)
from qwen_sg.sg2_geometry import (
    Pose,
    distance,
    points_collinear,
    pose_equidistant,
    same_pose,
)
from qwen_sg.sg2_models import (
    Sg2MotionParallel,
    Sg2MotionPlan,
    Sg2PublicCase,
    Sg2Ready,
    Sg2Segment,
    Sg2Stage,
)

CONTROL_ACTIONS: tuple[str, ...] = (
    "cancel",
    "stop",
    "stop_and_lock",
    "servo_stop",
    "reset",
    "simulation_reset",
)
TRAJECTORY_ACTIONS: tuple[str, ...] = (
    "trajectory_import",
    "trajectory_validate",
    "trajectory_smooth",
    "trajectory_retime",
    "trajectory_export",
    "trajectory_execute",
    "trajectory_delete",
)
SERVO_ACTIONS: tuple[str, ...] = (
    "servo_start",
    "servo_joints",
    "servo_twist",
    "servo_pose",
    "servo_status",
    "servo_stop",
)
FORBIDDEN_SEQUENCE_MERGE = {
    "wait_for_receiver",
    "wait_for_operator",
    "close_gripper",
    "open_gripper",
    "confirm_handover",
    "mount_tool",
    "dismount_tool",
    "confirm_placement",
}


class PoseBinding(StrictModel):
    x: float
    y: float
    z: float
    a: float
    b: float
    c: float
    frame_id: str | None = None

    def as_pose(self) -> Pose:
        return (self.x, self.y, self.z, self.a, self.b, self.c)


class RelativeBinding(StrictModel):
    dx: float
    dy: float
    dz: float
    da: float = 0.0
    db: float = 0.0
    dc: float = 0.0
    frame_id: Literal["tcp"] = "tcp"

    def as_pose(self) -> Pose:
        return (self.dx, self.dy, self.dz, self.da, self.db, self.dc)


class CartesianBinding(StrictModel):
    poses: list[PoseBinding] = Field(min_length=1)
    frame_id: str | None = None
    completeness: float | None = None
    step_m: float | None = None


class CircularBinding(StrictModel):
    start: PoseBinding
    end: PoseBinding
    center: PoseBinding | None = None
    intermediate: PoseBinding | None = None
    frame_id: str | None = None


class TargetBinding(StrictModel):
    goal_type: GoalTypeName | None = None
    joints: list[float] | None = None
    pose: PoseBinding | None = None
    relative: RelativeBinding | None = None
    cartesian: CartesianBinding | None = None
    circular: CircularBinding | None = None
    name: str | None = None


class GoalBindings(StrictModel):
    """Closed stand-side geometry bindings used by the second-stage check."""

    targets: dict[str, TargetBinding] = Field(default_factory=dict)


class ResolvedMotionProfile(StrictModel):
    profile: str
    velocity_scale: float
    acceleration_scale: float
    planning_time: float
    timeout: float | None = None


class SegmentIntent(StrictModel):
    motion: Literal["ptp", "lin", "circ"]
    goal_type: Literal["joints", "pose"]
    goal_ref: str
    blend: float
    frame_id: str | None = None
    center_ref: str | None = None
    intermediate_ref: str | None = None
    profile: str | None = None
    velocity_scale: float
    acceleration_scale: float
    planning_time: float
    canonical_conditions: list[str] = Field(default_factory=list)
    required_checks: list[str] = Field(default_factory=list)
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"


class MotionIntent(StrictModel):
    kind: Literal["plan", "parallel"]
    goal_type: GoalTypeName
    goal_ref: str
    pipeline: str | None = None
    planner: str | None = None
    planners: list[str] = Field(default_factory=list)
    profile: str
    frame_id: str | None = None
    canonical_when: list[str] = Field(default_factory=list)
    resolved_profile: ResolvedMotionProfile
    segments: list[SegmentIntent] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    required_checks: list[str] = Field(default_factory=list)
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    comparison_only: bool = False
    execution_authorized: bool = False

    @property
    def conditions(self) -> list[str]:
        return self.canonical_when


class StageIntent(StrictModel):
    action: str
    target: str | None = None
    category: Literal["motion", "fixed", "trajectory", "servo", "control"]
    motion: list[MotionIntent] = Field(default_factory=list)
    required_checks: list[str] = Field(default_factory=list)
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    execution_authorized: bool = False
    mode: Literal["plan_only", "compare", "execute", "control"] = "plan_only"


class Sg2StagePlan(StrictModel):
    action: str
    target: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    motion: list[MotionIntent] = Field(default_factory=list)
    on_failure: Literal["suspend", "replan", "operator"] = "replan"
    subject: str | None = None
    category: Literal["motion", "fixed", "trajectory", "servo", "control"] = "fixed"
    intent: StageIntent
    required_checks: list[str] = Field(default_factory=list)
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"


class Sg2TaskPlan(StrictModel):
    id: str
    after: list[str] = Field(default_factory=list)
    priority: int
    when: list[str] = Field(default_factory=list)
    result: str
    stages: list[Sg2StagePlan]


class Sg2Program(StrictModel):
    version: Literal["sg-2"] = "sg-2"
    goals: list[str]
    tasks: list[Sg2TaskPlan]
    on_idle: IdlePolicy
    revision: int = 0
    initial_state: ExecutionState | None = None
    receiver: str | None = None
    station: str | None = None
    tool: str | None = None
    holding: str | None = None
    objects: list[Any] = Field(default_factory=list)
    mode: Literal["plan_only", "plan_and_execute"] = "plan_only"
    execution_authorized: bool = False
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    required_checks: list[str] = Field(default_factory=list)
    intents: list[StageIntent] = Field(default_factory=list)


def _fail(code: str, path: list[str | int], message: str) -> None:
    raise CompileError(code, path, message)


def _add_checks(target: list[str], checks: list[str]) -> None:
    for check in checks:
        if check not in target:
            target.append(check)


def select_motion_branch(
    options: list[MotionIntent] | list[Any], truth_of: Any
) -> MotionIntent | Any | None:
    """Choose the first branch whose canonical ``when`` conditions are all true.

    ``"unknown"`` is never treated as permission.
    """
    for option in options:
        conditions = getattr(option, "canonical_when", None)
        if conditions is None:
            conditions = getattr(option, "conditions", [])
        if all(truth_of(condition) is True for condition in conditions):
            return option
    return None


def _looks_like_named_position_ref(ref: str, case: Sg2PublicCase) -> bool:
    return any(obj.id == ref for obj in case.objects)


class _Sg2Compiler:
    def __init__(
        self,
        answer: Sg2Ready,
        case: Sg2PublicCase,
        catalog: Catalog,
        registry: CapabilitySnapshot | None = None,
        bindings: GoalBindings | None = None,
    ) -> None:
        self.answer = answer
        self.case = case
        self.catalog = catalog
        self.registry = registry or catalog.motion_profile
        self.bindings = bindings
        self.object_ids = [obj.id for obj in case.objects]
        self.object_types = {obj.id: obj.type for obj in case.objects}
        self.task_ids = [task.id for task in answer.tasks]
        self.stage_count = 0
        self.all_intents: list[StageIntent] = []
        self.global_checks: list[str] = []
        self.binding_verified = bindings is not None
        # trajectory state
        self.trajectory_versions: dict[str, str] = {}
        # servo state
        self.servo_last_sequence = (
            case.context.servo.last_sequence if case.context.servo is not None else 0
        )
        self.servo_active = (
            bool(case.context.servo.active) if case.context.servo is not None else False
        )
        self.servo_profile_ref = (
            case.context.servo.profile_ref if case.context.servo is not None else None
        )

    # ------------------------------------------------------------- helpers
    def _canonical(
        self,
        text: str,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> str:
        try:
            call = parse_predicate(text)
            resolved = validate_call(call, self.catalog, self.object_ids, variables)
            return resolved.canonical()
        except PredicateError as exc:
            _fail(exc.code, path, exc.message)
            raise AssertionError

    def _need_registry(self, path: list[str | int]) -> CapabilitySnapshot:
        if self.registry is None:
            _fail(
                "MOTION_PROFILE_MISSING",
                path,
                "sg-2 motion validation requires a capability motion_profile snapshot",
            )
        assert self.registry is not None
        return self.registry

    def _target_by_ref(self, ref: str) -> TargetSpec | None:
        target = self.catalog.targets.get(ref)
        if target is not None:
            return target
        if self.registry is not None:
            return self.registry.named_targets.get(ref)
        return None

    def _binding(self, ref: str) -> TargetBinding | None:
        if self.bindings is None:
            return None
        return self.bindings.targets.get(ref)

    def _status_from_binding(self, verified: bool) -> Literal[
        "binding_verified", "binding_unverified"
    ]:
        if verified and self.bindings is not None:
            return "binding_verified"
        if self.bindings is None:
            self.binding_verified = False
        return "binding_unverified"

    def _require_target(
        self,
        ref: str,
        path: list[str | int],
        *,
        action: str,
        expected_goals: set[str],
        stage_target: str | None,
    ) -> TargetSpec:
        target = self._target_by_ref(ref)
        if target is None:
            if "named" in expected_goals and _looks_like_named_position_ref(ref, self.case):
                _fail(
                    "UNKNOWN_NAMED_POSITION",
                    path,
                    f"object {ref!r} is not a declared named position",
                )
            _fail("UNKNOWN_GOAL_REF", path, f"unknown catalog goal reference {ref!r}")
        assert target is not None
        if target.kind not in {"motion", "named_position"}:
            _fail(
                "TARGET_KIND",
                path,
                f"target {ref!r} is not a motion target (kind={target.kind})",
            )
        if target.goal_type not in expected_goals:
            _fail(
                "GOAL_TYPE_MISMATCH",
                path,
                f"target {ref!r} has goal_type {target.goal_type!r}, expected {sorted(expected_goals)}",
            )
        if not target.available:
            _fail("TARGET_UNAVAILABLE", path, f"target {ref!r} is unavailable")
        if target.allowed_actions and action not in target.allowed_actions:
            _fail(
                "TARGET_ACTION_NOT_ALLOWED",
                path,
                f"target {ref!r} is not allowed for action {action!r}",
            )
        if target.object is not None and stage_target is not None and target.object != stage_target:
            _fail(
                "GOAL_TARGET_MISMATCH",
                path,
                f"goal {ref!r} belongs to object {target.object!r}, not {stage_target!r}",
            )
        return target

    def _frame_for(
        self,
        target: TargetSpec,
        explicit: str | None,
        path: list[str | int],
        *,
        action: str,
    ) -> str | None:
        registry = self._need_registry(path)
        target_frame = target.frame_id
        frame = explicit or target_frame
        if frame is None:
            if target.goal_type in {"pose", "relative", "cartesian", "circular"}:
                _fail("UNKNOWN_FRAME", path, "goal target has no frame_id and none was given")
            return None
        if frame not in registry.frames:
            _fail("UNKNOWN_FRAME", path, f"unknown frame {frame!r}")
        if (
            explicit is not None
            and target_frame is not None
            and explicit != target_frame
            and not frame_connected(registry, explicit, target_frame)
        ):
            _fail(
                "FRAME_TRANSFORM_UNKNOWN",
                path,
                f"cannot transform between {explicit!r} and {target_frame!r}",
            )
        return frame

    def _resolve_profile(
        self,
        profile_name: str,
        path: list[str | int],
    ) -> MotionProfileEntry:
        registry = self._need_registry(path)
        profile = registry.profiles.get(profile_name)
        if profile is None:
            _fail("UNKNOWN_PROFILE", path, f"unknown motion profile {profile_name!r}")
        assert profile is not None
        constraints = registry.constraints
        if not (constraints.velocity_scale_min < profile.velocity_scale <= constraints.velocity_scale_max):
            _fail("PROFILE_PARAM_RANGE", path, f"profile {profile_name} velocity_scale out of range")
        if not (
            constraints.acceleration_scale_min
            < profile.acceleration_scale
            <= constraints.acceleration_scale_max
        ):
            _fail(
                "PROFILE_PARAM_RANGE",
                path,
                f"profile {profile_name} acceleration_scale out of range",
            )
        if not (constraints.planning_time_min <= profile.planning_time <= constraints.planning_time_max):
            _fail("PROFILE_PARAM_RANGE", path, f"profile {profile_name} planning_time out of range")
        if not (0.0 <= profile.timeout <= constraints.parallel_timeout_max):
            _fail("PROFILE_PARAM_RANGE", path, f"profile {profile_name} timeout out of range")
        return profile

    def _validate_profile_params(
        self,
        registry: CapabilitySnapshot,
        profile: MotionProfileEntry,
        raw_params: dict[str, Any],
        path: list[str | int],
        *,
        segment: bool,
    ) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for key, value in raw_params.items():
            spec = registry.parameters.get(key)
            if spec is None:
                _fail("UNKNOWN_PARAM", [*path, key], f"parameter {key!r} is not in the snapshot")
            if profile.allowed_parameters and key not in profile.allowed_parameters:
                _fail(
                    "PARAM_NOT_ALLOWED_BY_PROFILE",
                    [*path, key],
                    f"profile does not allow parameter {key!r}",
                )
            if spec.type == "integer":
                if type(value) is not int:
                    _fail("PARAM_TYPE", [*path, key], f"{key} must be an integer")
                numeric: float | int = value
            elif spec.type == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    _fail("PARAM_TYPE", [*path, key], f"{key} must be a number")
                numeric = float(value)
            elif spec.type == "boolean":
                if type(value) is not bool:
                    _fail("PARAM_TYPE", [*path, key], f"{key} must be a boolean")
                numeric = 0
            else:
                if not isinstance(value, str):
                    _fail("PARAM_TYPE", [*path, key], f"{key} must be a string")
                numeric = 0
            if spec.type in {"integer", "number"}:
                if spec.min is not None and numeric < spec.min:
                    _fail("PARAM_OUT_OF_RANGE", [*path, key], f"{key}={value} below {spec.min}")
                if spec.max is not None and numeric > spec.max:
                    _fail("PARAM_OUT_OF_RANGE", [*path, key], f"{key}={value} above {spec.max}")
            resolved[key] = value
        return resolved

    def _resolve_motion_profile(
        self,
        motion: Sg2MotionPlan | Sg2Segment,
        profile_name: str,
        path: list[str | int],
        *,
        parent: ResolvedMotionProfile | None = None,
        is_segment: bool = False,
    ) -> ResolvedMotionProfile:
        registry = self._need_registry(path)
        profile = self._resolve_profile(profile_name, [*path, "profile"])
        constraints = registry.constraints
        base_velocity = profile.velocity_scale
        base_acceleration = profile.acceleration_scale
        base_time = profile.planning_time

        def choose(
            name: str,
            explicit: float | None,
            inherited: float,
            minimum: float,
            maximum: float,
            allow_zero_inherit: bool,
        ) -> float:
            if explicit is None:
                return inherited
            if allow_zero_inherit and explicit == 0:
                return inherited
            if not (minimum < explicit <= maximum):
                _fail(
                    "PARAM_OUT_OF_RANGE",
                    [*path, name],
                    f"{name}={explicit} must be in ({minimum}, {maximum}]",
                )
            return float(explicit)

        if is_segment and parent is not None and motion.profile is None:
            inherited_velocity = parent.velocity_scale
            inherited_acceleration = parent.acceleration_scale
            inherited_time = parent.planning_time
        else:
            inherited_velocity = base_velocity
            inherited_acceleration = base_acceleration
            inherited_time = base_time
        velocity = choose(
            "velocity_scale",
            motion.velocity_scale,
            inherited_velocity,
            constraints.velocity_scale_min,
            constraints.velocity_scale_max,
            is_segment,
        )
        acceleration = choose(
            "acceleration_scale",
            motion.acceleration_scale,
            inherited_acceleration,
            constraints.acceleration_scale_min,
            constraints.acceleration_scale_max,
            is_segment,
        )
        if motion.planning_time is None:
            planning_time = inherited_time
        else:
            explicit_time = float(motion.planning_time)
            if not (constraints.planning_time_min <= explicit_time <= constraints.planning_time_max):
                _fail(
                    "PARAM_OUT_OF_RANGE",
                    [*path, "planning_time"],
                    f"planning_time={explicit_time} must be in "
                    f"[{constraints.planning_time_min}, {constraints.planning_time_max}]",
                )
            planning_time = explicit_time
        return ResolvedMotionProfile(
            profile=profile_name,
            velocity_scale=velocity,
            acceleration_scale=acceleration,
            planning_time=planning_time,
            timeout=profile.timeout,
        )

    def _check_binding_frame(
        self,
        registry: CapabilitySnapshot,
        binding_frame: str | None,
        expected_frame: str | None,
        path: list[str | int],
    ) -> None:
        if binding_frame is None or expected_frame is None or binding_frame == expected_frame:
            return
        if not frame_connected(registry, binding_frame, expected_frame):
            _fail(
                "FRAME_TRANSFORM_UNKNOWN",
                path,
                f"binding frame {binding_frame!r} cannot be transformed to {expected_frame!r}",
            )

    def _validate_joints_target(
        self,
        ref: str,
        target: TargetSpec,
        group_name: str | None,
        expected_goal: str,
        path: list[str | int],
        *,
        action: str,
    ) -> tuple[bool, str, list[float] | None]:
        registry = self._need_registry(path)
        group = group_name or target.group
        if group is None and len(registry.constraints.joint_groups) == 1:
            group = next(iter(registry.constraints.joint_groups))
        if group is None:
            _fail("UNKNOWN_GROUP", path, "joint goal requires a joint group in profile")
        spec = registry.constraints.joint_groups.get(group)
        if spec is None:
            _fail("UNKNOWN_GROUP", path, f"unknown joint group {group!r}")
        assert spec is not None
        dim = len(spec.joint_names)
        binding = self._binding(ref)
        values: list[float] | None = None
        verified = self.bindings is not None and binding is not None and binding.joints is not None
        if binding is not None and binding.joints is not None:
            values = [float(v) for v in binding.joints]
            if len(values) != dim:
                _fail(
                    "JOINT_COUNT",
                    path,
                    f"joint goal {ref!r} must have {dim} values, got {len(values)}",
                )
            for index, (value, low, high) in enumerate(zip(values, spec.lower, spec.upper)):
                if value < low - 1e-9 or value > high + 1e-9:
                    _fail(
                        "JOINT_LIMIT",
                        [*path, "joints", index],
                        f"joint {spec.joint_names[index]} value {value} outside [{low}, {high}]",
                    )
        if self.bindings is not None and not verified:
            self.binding_verified = False
        return verified, group, values

    def _validate_pose_target(
        self,
        ref: str,
        target: TargetSpec,
        motion: Sg2MotionPlan,
        frame: str | None,
        path: list[str | int],
    ) -> bool:
        registry = self._need_registry(path)
        if motion.preserve_orientation and not target.orientation_known:
            _fail(
                "ORIENTATION_UNKNOWN",
                path,
                f"cannot preserve unknown orientation of target {ref!r}",
            )
        if "orientation_unknown" in target.geometry_flags and motion.preserve_orientation:
            _fail("ORIENTATION_UNKNOWN", path, f"orientation of target {ref!r} is unknown")
        binding = self._binding(ref)
        verified = self.bindings is not None and binding is not None and binding.pose is not None
        if binding is not None and binding.pose is not None:
            self._check_binding_frame(registry, binding.pose.frame_id, frame, path)
        elif self.bindings is not None:
            self.binding_verified = False
        return verified

    def _validate_relative_target(
        self,
        ref: str,
        target: TargetSpec,
        motion: Sg2MotionPlan,
        frame: str | None,
        path: list[str | int],
    ) -> bool:
        if frame != "tcp":
            _fail(
                "RELATIVE_FRAME_FORBIDDEN",
                [*path, "frame_id"],
                "direct relative offsets are only allowed in the tcp frame; "
                "use an absolute pose goal for a base-axis offset",
            )
        if motion.relative is not None and self._target_by_ref(motion.relative) is None:
            _fail(
                "UNKNOWN_GOAL_REF",
                [*path, "relative"],
                f"unknown relative offset reference {motion.relative!r}",
            )
        if motion.preserve_orientation and not target.orientation_known:
            _fail("ORIENTATION_UNKNOWN", path, f"orientation of target {ref!r} is unknown")
        registry = self._need_registry(path)
        binding = self._binding(ref)
        verified = self.bindings is not None and binding is not None and binding.relative is not None
        if binding is not None and binding.relative is not None:
            if binding.relative.frame_id != "tcp":
                _fail("RELATIVE_FRAME_FORBIDDEN", path, "relative binding must be in tcp")
            self._check_binding_frame(registry, None, frame, path)
        elif self.bindings is not None:
            self.binding_verified = False
        return verified

    def _validate_cartesian_target(
        self,
        ref: str,
        target: TargetSpec,
        motion: Sg2MotionPlan,
        frame: str | None,
        path: list[str | int],
    ) -> bool:
        registry = self._need_registry(path)
        refs = list(target.contour_refs)
        binding = self._binding(ref)
        cart_binding = binding.cartesian if binding is not None else None
        if not refs and (cart_binding is None or not cart_binding.poses):
            _fail("EMPTY_CONTOUR", path, f"cartesian target {ref!r} has no ordered contour")
        if refs:
            for index, pose_ref in enumerate(refs):
                pose_target = self._target_by_ref(pose_ref)
                if pose_target is None:
                    _fail(
                        "UNKNOWN_GOAL_REF",
                        [*path, "contour_refs", index],
                        f"unknown pose reference {pose_ref!r} in contour",
                    )
                assert pose_target is not None
                if pose_target.kind not in {"motion", "named_position"} or pose_target.goal_type != "pose":
                    _fail(
                        "CONTOUR_POSE_TYPE",
                        [*path, "contour_refs", index],
                        f"contour reference {pose_ref!r} is not a pose goal",
                    )
                if not pose_target.available:
                    _fail("TARGET_UNAVAILABLE", [*path, "contour_refs", index], f"pose {pose_ref!r} unavailable")
                if pose_target.frame_id != frame:
                    _fail(
                        "FRAME_MISMATCH",
                        [*path, "contour_refs", index],
                        f"contour pose {pose_ref!r} is in {pose_target.frame_id!r}, expected {frame!r}",
                    )
        verified = self.bindings is not None and cart_binding is not None
        if cart_binding is not None:
            if len(cart_binding.poses) < 1:
                _fail("EMPTY_CONTOUR", path, "empty cartesian contour binding")
            if refs and len(cart_binding.poses) != len(refs):
                _fail(
                    "CONTOUR_LENGTH",
                    path,
                    f"contour binding has {len(cart_binding.poses)} poses, catalog has {len(refs)} refs",
                )
            self._check_binding_frame(registry, cart_binding.frame_id, frame, path)
            if cart_binding.completeness is not None:
                minimum = registry.constraints.cartesian_completeness_min
                if not (minimum <= cart_binding.completeness <= 1.0):
                    _fail(
                        "CARTESIAN_COMPLETENESS",
                        path,
                        f"cartesian completeness {cart_binding.completeness} below {minimum}",
                    )
            else:
                verified = False
            if cart_binding.step_m is not None:
                maximum_step = registry.constraints.cartesian_step_m
                if not (0 < cart_binding.step_m <= maximum_step + 1e-12):
                    _fail(
                        "CARTESIAN_STEP",
                        path,
                        f"cartesian step {cart_binding.step_m} exceeds profile step {maximum_step}",
                    )
            else:
                verified = False
        elif self.bindings is not None:
            self.binding_verified = False
        return verified

    def _validate_circular_geometry(
        self,
        ref: str,
        motion_center: str | None,
        motion_intermediate: str | None,
        path: list[str | int],
        *,
        frame: str | None,
    ) -> bool:
        binding = self._binding(ref)
        geometry = binding.circular if binding is not None else None
        if self.bindings is None:
            return False
        if geometry is None:
            self.binding_verified = False
            return False
        registry = self._need_registry(path)
        self._check_binding_frame(registry, geometry.frame_id, frame, path)
        if motion_center is not None:
            if geometry.intermediate is not None:
                _fail("CIRCLE_SUPPORT_MISMATCH", path, "binding has intermediate but motion uses center_ref")
            if geometry.center is None:
                self.binding_verified = False
                return False
        else:
            if geometry.center is not None:
                _fail("CIRCLE_SUPPORT_MISMATCH", path, "binding has center but motion uses intermediate_ref")
            if geometry.intermediate is None:
                self.binding_verified = False
                return False
        start = geometry.start.as_pose()
        end = geometry.end.as_pose()
        if same_pose(start, end):
            _fail("CIRCLE_ZERO_ARC", path, "circular start and finish poses coincide")
        if motion_center is not None:
            assert geometry.center is not None
            center = geometry.center.as_pose()
            radius_start = distance(center, start)
            radius_end = distance(center, end)
            if radius_start <= 1e-9 or radius_end <= 1e-9:
                _fail("CIRCLE_ZERO_RADIUS", path, "circular radius must be non-zero")
            if not pose_equidistant(center, start, end):
                _fail(
                    "CIRCLE_NOT_EQUIDISTANT",
                    path,
                    "start and finish are not equidistant from declared center",
                )
        else:
            assert geometry.intermediate is not None
            intermediate = geometry.intermediate.as_pose()
            if same_pose(start, intermediate) or same_pose(intermediate, end):
                _fail("CIRCLE_ZERO_RADIUS", path, "intermediate point coincides with arc endpoint")
            if points_collinear(start, intermediate, end):
                _fail(
                    "CIRCLE_COLLINEAR",
                    path,
                    "start, intermediate and finish are collinear",
                )
            # A non-degenerate arc requires a non-zero radius; this is implied
            # by non-collinearity and distinct endpoints.
        return True

    def _validate_circular_subject(
        self,
        action: str,
        motion_goal_type: str,
        goal_ref: str,
        center_ref: str | None,
        intermediate_ref: str | None,
        frame: str | None,
        path: list[str | int],
        *,
        stage_target: str | None,
        is_segment: bool = False,
    ) -> bool:
        if (center_ref is None) == (intermediate_ref is None):
            _fail(
                "CIRCLE_SUPPORT_REQUIRED",
                path,
                "circular goal requires exactly one of center_ref or intermediate_ref",
            )
        support_ref = center_ref or intermediate_ref
        assert support_ref is not None
        support = self._target_by_ref(support_ref)
        if support is None:
            _fail("UNKNOWN_GOAL_REF", path, f"unknown circular support reference {support_ref!r}")
        assert support is not None
        if support.kind not in {"motion", "named_position"} or support.goal_type != "pose":
            _fail("CIRCLE_SUPPORT_TYPE", path, f"circular support {support_ref!r} must be a pose goal")
        if not support.available:
            _fail("TARGET_UNAVAILABLE", path, f"circular support {support_ref!r} unavailable")
        if support.frame_id != frame:
            _fail(
                "FRAME_MISMATCH",
                path,
                f"circular support {support_ref!r} is in {support.frame_id!r}, expected {frame!r}",
            )
        if (
            not is_segment
            and stage_target is not None
            and support.object is not None
            and support.object != stage_target
        ):
            _fail("GOAL_TARGET_MISMATCH", path, "circular support belongs to another object")
        return self._validate_circular_geometry(
            goal_ref,
            center_ref,
            intermediate_ref,
            path,
            frame=frame,
        )

    def _validate_sequence_target(
        self,
        action: str,
        ref: str,
        target: TargetSpec,
        segments: list[Sg2Segment] | None,
        parent_profile: ResolvedMotionProfile,
        path: list[str | int],
        *,
        stage_target: str | None,
    ) -> tuple[list[SegmentIntent], list[str], bool]:
        registry = self._need_registry(path)
        if not segments:
            _fail("EMPTY_SEGMENTS", [*path, "segments"], "sequence requires non-empty segments")
        assert segments is not None
        common_frame = target.frame_id
        if common_frame is None or common_frame not in registry.frames:
            _fail(
                "UNKNOWN_FRAME",
                path,
                f"sequence target {ref!r} requires a known common frame",
            )
        cycle_refs = list(target.cycle_refs)
        if not cycle_refs:
            _fail("UNKNOWN_CYCLE", path, f"sequence target {ref!r} has no allowed cycle")
        segment_refs = [segment.goal_ref for segment in segments]
        if set(segment_refs) != set(cycle_refs):
            _fail(
                "SEQUENCE_CYCLE_MISMATCH",
                [*path, "segments"],
                f"segments {segment_refs} do not match allowed cycle {cycle_refs}",
            )
        if segment_refs != cycle_refs:
            _fail(
                "SEQUENCE_ORDER",
                [*path, "segments"],
                f"segment order {segment_refs} differs from allowed cycle {cycle_refs}",
            )
        segment_intents: list[SegmentIntent] = []
        checks: list[str] = []
        all_verified = self.bindings is not None
        for index, segment in enumerate(segments):
            seg_path = [*path, "segments", index]
            seg_target = self._target_by_ref(segment.goal_ref)
            if seg_target is None:
                _fail(
                    "UNKNOWN_GOAL_REF",
                    [*seg_path, "goal_ref"],
                    f"unknown segment goal reference {segment.goal_ref!r}",
                )
            assert seg_target is not None
            expected = {"joints"} if segment.goal_type == "joints" else {"pose"}
            if seg_target.goal_type not in expected:
                _fail(
                    "SEGMENT_GOAL_TYPE",
                    [*seg_path, "goal_ref"],
                    f"segment goal {segment.goal_ref!r} has type {seg_target.goal_type!r}, "
                    f"expected {sorted(expected)}",
                )
            if seg_target.kind not in {"motion", "named_position"}:
                _fail("TARGET_KIND", [*seg_path, "goal_ref"], "segment goal must be a motion target")
            if not seg_target.available:
                _fail("TARGET_UNAVAILABLE", [*seg_path, "goal_ref"], f"segment goal {segment.goal_ref!r} unavailable")
            if seg_target.allowed_actions and action not in seg_target.allowed_actions:
                _fail(
                    "TARGET_ACTION_NOT_ALLOWED",
                    [*seg_path, "goal_ref"],
                    f"segment goal {segment.goal_ref!r} is not allowed for {action!r}",
                )
            if seg_target.kind == "named_position" or seg_target.goal_type == "named":
                _fail("SEGMENT_GOAL_TYPE", seg_path, "named positions are not valid sequence segment goals")
            forbidden = sorted(set(seg_target.allowed_actions) & FORBIDDEN_SEQUENCE_MERGE)
            if forbidden or seg_target.geometry_flags and "requires_intermediate_action" in seg_target.geometry_flags:
                _fail(
                    "SEQUENCE_FORBIDDEN_MERGE",
                    seg_path,
                    f"sequence cannot merge actions/intermediate steps: {forbidden}",
                )
            if segment.motion == "circ":
                if (segment.center_ref is None) == (segment.intermediate_ref is None):
                    _fail(
                        "CIRCLE_SUPPORT_REQUIRED",
                        seg_path,
                        "circ segment requires exactly one of center_ref or intermediate_ref",
                    )
                support_ref = segment.center_ref or segment.intermediate_ref
                assert support_ref is not None
                support = self._target_by_ref(support_ref)
                if support is None:
                    _fail("UNKNOWN_GOAL_REF", [*seg_path, "center_ref"], f"unknown support {support_ref!r}")
                assert support is not None
                if support.goal_type != "pose" or support.kind not in {"motion", "named_position"}:
                    _fail("CIRCLE_SUPPORT_TYPE", seg_path, "circ support must be a pose goal")
                if support.frame_id != common_frame:
                    _fail("FRAME_MISMATCH", seg_path, "circ support frame does not match common frame")
            # Common frame for all pose goals.
            if segment.frame_id is not None and segment.frame_id != common_frame:
                _fail(
                    "FRAME_MISMATCH",
                    [*seg_path, "frame_id"],
                    f"segment frame {segment.frame_id!r} differs from common frame {common_frame!r}",
                )
            if segment.goal_type == "pose":
                if seg_target.frame_id != common_frame:
                    _fail(
                        "FRAME_MISMATCH",
                        [*seg_path, "goal_ref"],
                        f"pose segment frame {seg_target.frame_id!r} differs from {common_frame!r}",
                    )
                if segment.preserve_orientation and not seg_target.orientation_known:
                    _fail(
                        "ORIENTATION_UNKNOWN",
                        [*seg_path, "preserve_orientation"],
                        f"orientation of segment target {segment.goal_ref!r} is unknown",
                    )
            # Blend rules.
            blend = 0.0 if segment.blend == "stop" else float(segment.blend)
            if blend > registry.constraints.max_blend_m + 1e-12:
                _fail(
                    "BLEND_NOT_ALLOWED",
                    [*seg_path, "blend"],
                    f"blend {blend} exceeds allowed maximum {registry.constraints.max_blend_m}",
                )
            if index == len(segments) - 1 and blend != 0.0:
                _fail(
                    "LAST_POINT_BLEND",
                    [*seg_path, "blend"],
                    "the last sequence point requires blend stop/0",
                )
            if (target.exact_contact or seg_target.exact_contact) and blend != 0.0:
                _fail(
                    "CONTACT_BLEND",
                    [*seg_path, "blend"],
                    "exact-contact point requires blend stop/0",
                )
            # Segment profile inheritance.
            if segment.profile is not None:
                seg_profile_name = segment.profile
            else:
                seg_profile_name = parent_profile.profile
            profile = self._resolve_profile(seg_profile_name, [*seg_path, "profile"])
            constraints = registry.constraints
            if segment.velocity_scale is None or segment.velocity_scale == 0:
                vel = (
                    profile.velocity_scale
                    if segment.profile is not None
                    else parent_profile.velocity_scale
                )
            else:
                if not (constraints.velocity_scale_min < segment.velocity_scale <= constraints.velocity_scale_max):
                    _fail(
                        "PARAM_OUT_OF_RANGE",
                        [*seg_path, "velocity_scale"],
                        "segment velocity_scale out of range",
                    )
                vel = float(segment.velocity_scale)
            if segment.acceleration_scale is None or segment.acceleration_scale == 0:
                acc = (
                    profile.acceleration_scale
                    if segment.profile is not None
                    else parent_profile.acceleration_scale
                )
            else:
                if not (
                    constraints.acceleration_scale_min
                    < segment.acceleration_scale
                    <= constraints.acceleration_scale_max
                ):
                    _fail(
                        "PARAM_OUT_OF_RANGE",
                        [*seg_path, "acceleration_scale"],
                        "segment acceleration_scale out of range",
                    )
                acc = float(segment.acceleration_scale)
            if segment.planning_time is None:
                ptime = (
                    profile.planning_time
                    if segment.profile is not None
                    else parent_profile.planning_time
                )
            else:
                if not (
                    constraints.planning_time_min
                    <= segment.planning_time
                    <= constraints.planning_time_max
                ):
                    _fail(
                        "PARAM_OUT_OF_RANGE",
                        [*seg_path, "planning_time"],
                        "segment planning_time out of range",
                    )
                ptime = float(segment.planning_time)
            self._validate_profile_params(
                registry, profile, segment.params, [*seg_path, "params"], segment=True
            )
            # Joins in a ptp segment and pose/circular segment checks.
            seg_verified = self.bindings is not None
            if segment.motion == "ptp" and segment.goal_type == "joints":
                verified, _, _ = self._validate_joints_target(
                    segment.goal_ref,
                    seg_target,
                    None,
                    "joints",
                    [*seg_path, "goal_ref"],
                    action=action,
                )
                seg_verified = seg_verified and verified
            if segment.goal_type == "pose":
                pose_binding = self._binding(segment.goal_ref)
                if pose_binding is not None and pose_binding.pose is not None:
                    self._check_binding_frame(
                        registry, pose_binding.pose.frame_id, common_frame, seg_path
                    )
                elif self.bindings is not None:
                    seg_verified = False
                    self.binding_verified = False
                if segment.motion == "circ":
                    circ_verified = self._validate_circular_geometry(
                        segment.goal_ref,
                        segment.center_ref,
                        segment.intermediate_ref,
                        seg_path,
                        frame=common_frame,
                    )
                    seg_verified = seg_verified and circ_verified
            if self.bindings is not None and not seg_verified:
                self.binding_verified = False
            seg_checks = [
                "segment_goal_exists",
                "segment_profile",
                "segment_blend",
                "segment_frame",
                "collision_free",
            ]
            if segment.motion == "circ":
                seg_checks.append("circular_geometry")
            if segment.goal_type == "joints":
                seg_checks.append("joint_limits")
            _add_checks(checks, seg_checks)
            segment_intents.append(
                SegmentIntent(
                    motion=segment.motion,
                    goal_type=segment.goal_type,
                    goal_ref=segment.goal_ref,
                    blend=blend,
                    frame_id=common_frame if segment.goal_type == "pose" else segment.frame_id,
                    center_ref=segment.center_ref,
                    intermediate_ref=segment.intermediate_ref,
                    profile=segment.profile,
                    velocity_scale=vel,
                    acceleration_scale=acc,
                    planning_time=ptime,
                    canonical_conditions=[],
                    required_checks=seg_checks,
                    binding_status=self._status_from_binding(seg_verified),
                )
            )
        return segment_intents, checks, all_verified

    def _validate_pair(
        self,
        motion: Sg2MotionPlan | Sg2MotionParallel,
        pipeline: str,
        planner: str,
        spec: ActionSpec,
        goal_type: GoalTypeName,
        path: list[str | int],
        *,
        allowed_planners: list[str] | None = None,
    ) -> str:
        registry = self._need_registry(path)
        canonical_pipeline = canonical_pipeline_id(pipeline)
        pair_id = f"{canonical_pipeline}/{planner}"
        try:
            canonical_pair, _, _ = normalize_pair_id(pair_id)
        except RegistryError as exc:
            _fail("INVALID_PAIR", path, str(exc))
            raise AssertionError
        pair = registry.pairs.get(canonical_pair)
        if pair is None:
            _fail("UNKNOWN_PAIR", path, f"pair {canonical_pair!r} is absent from snapshot")
        assert pair is not None
        ok, code = pair_supports_goal(registry, canonical_pair, goal_type)
        if not ok:
            _fail(code, path, f"pair {canonical_pair!r} does not support goal_type {goal_type!r}")
        allowed = allowed_planners if allowed_planners is not None else spec.planners
        if (
            allowed
            and canonical_pair not in allowed
            and not any("/" not in item and item == planner for item in allowed)
        ):
            _fail(
                "PLANNER_NOT_ALLOWED",
                path,
                f"pair {canonical_pair!r} is not compatible with action {motion.goal_type!r}",
            )
        return canonical_pair

    # --------------------------------------------------------- motion validation
    def _validate_plan_option(
        self,
        motion: Sg2MotionPlan,
        action: str,
        spec: ActionSpec,
        stage_target: str | None,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> MotionIntent:
        registry = self._need_registry(path)
        canonical_when = [
            self._canonical(expr, variables, [*path, "when", index])
            for index, expr in enumerate(motion.when)
        ]
        profile = self._resolve_motion_profile(
            motion, motion.profile, path, is_segment=False
        )
        if profile.timeout is not None and not (
            0.0 <= profile.timeout <= registry.constraints.parallel_timeout_max
        ):
            _fail("PROFILE_PARAM_RANGE", [*path, "profile"], "profile timeout out of range")
        self._validate_profile_params(
            registry, self._resolve_profile(motion.profile, [*path, "profile"]),
            motion.params, [*path, "params"], segment=False,
        )
        canonical_pipeline = canonical_pipeline_id(motion.pipeline)
        if motion.goal_type == "circular" and (
            canonical_pipeline != "pilz" or motion.planner != "CIRC"
        ):
            _fail(
                "CIRCULAR_REQUIRES_PILZ_CIRC",
                path,
                "circular goal requires pilz/CIRC",
            )
        if motion.goal_type == "sequence" and (
            canonical_pipeline != "pilz" or motion.planner != "SEQUENCE"
        ):
            _fail(
                "SEQUENCE_REQUIRES_PILZ_SEQUENCE",
                path,
                "sequence goal requires pilz/SEQUENCE",
            )
        pair_id = self._validate_pair(
            motion, motion.pipeline, motion.planner, spec, motion.goal_type, path
        )
        target = self._require_target(
            motion.goal_ref,
            [*path, "goal_ref"],
            action=action,
            expected_goals={motion.goal_type}
            if motion.goal_type != "circular"
            else {"pose", "circular"},
            stage_target=stage_target,
        )
        goal_spec = motion.goal_type
        checks: list[str] = ["pair_exists", "target_exists", "pair_supports_goal"]
        frame: str | None = None
        verified = self.bindings is not None
        if goal_spec == "joints":
            ok, _, _ = self._validate_joints_target(
                motion.goal_ref,
                target,
                motion.group,
                "joints",
                [*path, "goal_ref"],
                action=action,
            )
            verified = verified and ok
            if self.bindings is not None and not ok:
                self.binding_verified = False
            checks.extend(["joint_count", "joint_limits"])
        elif goal_spec == "named":
            if target.kind != "named_position" or target.goal_type != "named":
                _fail(
                    "UNKNOWN_NAMED_POSITION",
                    [*path, "goal_ref"],
                    f"{motion.goal_ref!r} is not a declared named position",
                )
            binding = self._binding(motion.goal_ref)
            ok = binding is not None and (binding.pose is not None or binding.joints is not None)
            verified = verified and ok
            if self.bindings is not None and not ok:
                self.binding_verified = False
            checks.extend(["named_position_exists", "named_position_binding"])
        elif goal_spec == "pose":
            frame = self._frame_for(target, motion.frame_id, [*path, "frame_id"], action=action)
            ok = self._validate_pose_target(
                motion.goal_ref, target, motion, frame, [*path, "goal_ref"]
            )
            verified = verified and ok
            checks.extend(["frame_known", "orientation", "pose_binding"])
        elif goal_spec == "relative":
            frame = self._frame_for(target, motion.frame_id, [*path, "frame_id"], action=action)
            ok = self._validate_relative_target(
                motion.goal_ref, target, motion, frame, [*path, "frame_id"]
            )
            verified = verified and ok
            checks.extend(["relative_frame_tcp", "relative_binding", "right_multiply_current"])
        elif goal_spec == "cartesian":
            pair = registry.pairs.get(pair_id)
            assert pair is not None
            if "cartesian_path" not in registry.capabilities and "cartesian_path" not in pair.capabilities:
                _fail(
                    "MISSING_CAPABILITY",
                    path,
                    "cartesian goal requires the cartesian_path capability",
                )
            frame = self._frame_for(target, motion.frame_id, [*path, "frame_id"], action=action)
            ok = self._validate_cartesian_target(
                motion.goal_ref, target, motion, frame, [*path, "goal_ref"]
            )
            verified = verified and ok
            checks.extend(["cartesian_path", "ordered_contour", "cartesian_completeness", "cartesian_step"])
        elif goal_spec == "circular":
            if pair_id != "pilz/CIRC":
                _fail(
                    "CIRCULAR_REQUIRES_PILZ_CIRC",
                    path,
                    f"circular goal requires pilz/CIRC, got {pair_id!r}",
                )
            frame = self._frame_for(target, motion.frame_id, [*path, "frame_id"], action=action)
            if (
                target.kind == "motion"
                and target.goal_type == "pose"
                and motion.preserve_orientation
                and not target.orientation_known
            ):
                # final pose target keeps its pose metadata checks
                _fail(
                    "ORIENTATION_UNKNOWN",
                    [*path, "goal_ref"],
                    "preserve_orientation requires known orientation",
                )
            ok = self._validate_circular_subject(
                action,
                motion.goal_type,
                motion.goal_ref,
                motion.center_ref,
                motion.intermediate_ref,
                frame,
                [*path, "goal_ref"],
                stage_target=stage_target,
            )
            verified = verified and ok
            checks.extend(["circular_pair", "circular_support_exclusive", "circular_geometry", "frame_known"])
        elif goal_spec == "sequence":
            if pair_id != "pilz/SEQUENCE":
                _fail(
                    "SEQUENCE_REQUIRES_PILZ_SEQUENCE",
                    path,
                    f"sequence goal requires pilz/SEQUENCE, got {pair_id!r}",
                )
            seg_intents, seg_checks, seg_verified = self._validate_sequence_target(
                action,
                motion.goal_ref,
                target,
                motion.segments,
                profile,
                path,
                stage_target=stage_target,
            )
            verified = verified and seg_verified
            checks.extend(
                ["sequence_pair", "allowed_cycle", "segments_order", "common_frame", "blend", "segment_profiles"]
            )
            checks.extend(seg_checks)
            intent = MotionIntent(
                kind="plan",
                goal_type=motion.goal_type,
                goal_ref=motion.goal_ref,
                pipeline=canonical_pipeline_id(motion.pipeline),
                planner=motion.planner,
                planners=[],
                profile=motion.profile,
                frame_id=target.frame_id,
                canonical_when=canonical_when,
                resolved_profile=profile,
                segments=seg_intents,
                parameters=dict(motion.params),
                required_checks=list(dict.fromkeys(checks)),
                binding_status=self._status_from_binding(verified),
                comparison_only=False,
                execution_authorized=False,
            )
            return intent
        else:  # pragma: no cover - Literal guards this
            _fail("UNKNOWN_GOAL_TYPE", path, f"unknown goal_type {goal_spec!r}")
        if self.bindings is not None and not verified:
            self.binding_verified = False
        return MotionIntent(
            kind="plan",
            goal_type=motion.goal_type,
            goal_ref=motion.goal_ref,
            pipeline=canonical_pipeline_id(motion.pipeline),
            planner=motion.planner,
            planners=[],
            profile=motion.profile,
            frame_id=frame,
            canonical_when=canonical_when,
            resolved_profile=profile,
            segments=[],
            parameters=dict(motion.params),
            required_checks=list(dict.fromkeys(checks)),
            binding_status=self._status_from_binding(verified),
            comparison_only=False,
            execution_authorized=False,
        )

    def _validate_parallel_option(
        self,
        motion: Sg2MotionParallel,
        action: str,
        spec: ActionSpec,
        stage_target: str | None,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> MotionIntent:
        registry = self._need_registry(path)
        if spec.goal_types and motion.goal_type not in spec.goal_types:
            _fail(
                "ACTION_GOAL_UNSUPPORTED",
                path,
                f"action {action!r} does not allow goal_type {motion.goal_type!r}",
            )
        canonical_when = [
            self._canonical(expr, variables, [*path, "when", index])
            for index, expr in enumerate(motion.when)
        ]
        profile_entry = self._resolve_profile(motion.profile, [*path, "profile"])
        if not (0.0 <= profile_entry.timeout <= registry.constraints.parallel_timeout_max):
            _fail(
                "PARAM_OUT_OF_RANGE",
                [*path, "profile"],
                "parallel timeout must be in [0, 60] seconds",
            )
        normalized_pairs: list[str] = []
        for index, full in enumerate(motion.planners):
            try:
                canonical_pair, pipeline, planner = normalize_pair_id(full)
            except RegistryError as exc:
                _fail("INVALID_PAIR", [*path, "planners", index], str(exc))
                raise AssertionError
            if canonical_pair in normalized_pairs:
                _fail(
                    "DUPLICATE_PLANNER",
                    [*path, "planners", index],
                    f"duplicate normalised pair {canonical_pair!r}",
                )
            # Validate each candidate exactly like a plan pair.
            self._validate_pair(
                motion,
                pipeline,
                planner,
                spec,
                motion.goal_type,
                [*path, "planners", index],
            )
            normalized_pairs.append(canonical_pair)
        target = self._require_target(
            motion.goal_ref,
            [*path, "goal_ref"],
            action=action,
            expected_goals={motion.goal_type},
            stage_target=stage_target,
        )
        checks = ["parallel_unique_candidates", "parallel_same_start_scene_tool"]
        verified = self.bindings is not None
        frame: str | None = None
        if motion.goal_type == "joints":
            ok, _, _ = self._validate_joints_target(
                motion.goal_ref, target, target.group, "joints", [*path, "goal_ref"], action=action
            )
            verified = verified and ok
            checks.extend(["joint_count", "joint_limits"])
        elif motion.goal_type == "named":
            if target.kind != "named_position" or target.goal_type != "named":
                _fail("UNKNOWN_NAMED_POSITION", [*path, "goal_ref"], "not a named position")
            binding = self._binding(motion.goal_ref)
            ok = binding is not None and (binding.pose is not None or binding.joints is not None)
            verified = verified and ok
            checks.append("named_position_binding")
        else:  # pose
            frame = self._frame_for(target, None, [*path, "goal_ref"], action=action)
            binding = self._binding(motion.goal_ref)
            ok = self.bindings is not None and binding is not None and binding.pose is not None
            if binding is not None and binding.pose is not None:
                self._check_binding_frame(
                    registry, binding.pose.frame_id, frame, [*path, "goal_ref"]
                )
            verified = verified and ok
            checks.extend(["frame_known", "orientation", "pose_binding"])
        for index, pair_id in enumerate(normalized_pairs):
            pair_checks = [f"candidate:{pair_id}:same_start_scene_tool", f"candidate:{pair_id}:collision_free"]
            _add_checks(checks, pair_checks)
        if self.bindings is not None and not verified:
            self.binding_verified = False
        return MotionIntent(
            kind="parallel",
            goal_type=motion.goal_type,
            goal_ref=motion.goal_ref,
            pipeline=None,
            planner=None,
            planners=normalized_pairs,
            profile=motion.profile,
            frame_id=frame,
            canonical_when=canonical_when,
            resolved_profile=ResolvedMotionProfile(
                profile=motion.profile,
                velocity_scale=profile_entry.velocity_scale,
                acceleration_scale=profile_entry.acceleration_scale,
                planning_time=profile_entry.planning_time,
                timeout=profile_entry.timeout,
            ),
            segments=[],
            parameters={},
            required_checks=list(dict.fromkeys(checks)),
            binding_status=self._status_from_binding(verified),
            comparison_only=True,
            execution_authorized=False,
        )

    # ---------------------------------------------------------- special modes
    def _check_motion_is_null(self, stage: Sg2Stage, action: str, path: list[str | int]) -> None:
        if stage.motion is not None:
            _fail(
                "MOTION_NOT_ALLOWED",
                [*path, "motion"],
                f"action {action!r} requires motion=null",
            )

    def _resolve_special_target(
        self,
        stage: Sg2Stage,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> str | None:
        if stage.target is None:
            return None
        target = _substitute_value(stage.target, variables, [*path, "target"])
        if not isinstance(target, str) or not target or "$" in target:
            _fail("INVALID_TARGET", [*path, "target"], "invalid substituted target")
        return target

    def _compile_control(
        self,
        stage: Sg2Stage,
        spec: ActionSpec,
        action: str,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> tuple[str | None, dict[str, Any], list[str], Literal["binding_verified", "binding_unverified"]]:
        from qwen_sg.catalog import ControlSpec

        if action not in self.catalog.controls:
            _fail("UNSUPPORTED_CONTROL_ACTION", [*path, "action"], f"control action {action!r} is not in catalog")
        control: ControlSpec = self.catalog.controls[action]
        self._check_motion_is_null(stage, action, path)
        target = self._resolve_special_target(stage, variables, path)
        raw_params = {
            key: _substitute_value(value, variables, [*path, "params", key])
            for key, value in stage.params.items()
        }
        resolved_params = _resolve_params(action, spec, None, raw_params, self.case, self.catalog, path)
        checks = ["catalog_control_action", "control_target_reference"]
        if control.target_mode == "none":
            if target is not None:
                _fail("CONTROL_TARGET_NOT_ALLOWED", [*path, "target"], f"{action} does not accept a target")
            if control.target_required:
                _fail("MISSING_TARGET", [*path, "target"], f"{action} requires a target")
        elif control.target_mode == "task":
            if target is None:
                _fail("MISSING_TARGET", [*path, "target"], f"{action} requires a task reference")
            if target not in self.task_ids:
                _fail("UNKNOWN_TASK", [*path, "target"], f"unknown task {target!r}")
            checks.append("task_reference_local")
        elif control.target_mode == "object":
            if target is None and control.target_required:
                _fail("MISSING_TARGET", [*path, "target"], f"{action} requires an object target")
            if target is not None:
                if target not in self.object_ids:
                    _fail("UNKNOWN_OBJECT", [*path, "target"], f"unknown object {target!r}")
                if spec.target_types and self.object_types[target] not in spec.target_types:
                    _fail("TARGET_TYPE", [*path, "target"], "incompatible target type")
        elif control.target_mode == "catalog":
            if target is None and control.target_required:
                _fail("MISSING_TARGET", [*path, "target"], f"{action} requires a catalog reference")
            if target is not None and target not in self.catalog.targets:
                _fail("CONTROL_TARGET_NOT_ALLOWED", [*path, "target"], f"unknown catalog target {target!r}")
        elif control.target_mode == "servo_profile":
            if target is None and control.target_required:
                _fail("MISSING_TARGET", [*path, "target"], f"{action} requires a servo profile ref")
            if target is not None:
                tgt = self.catalog.targets.get(target)
                if tgt is None or tgt.kind != "servo_profile":
                    _fail(
                        "CONTROL_TARGET_NOT_ALLOWED",
                        [*path, "target"],
                        f"{action} target must be a catalog servo_profile",
                    )
        if action == "reset":
            observed = self.case.context.observed
            permissions = self.case.context.permissions
            locked_or_fault = (
                observed.fault
                or observed.locked
                or observed.robot_status in {"FAULT", "LOCKED"}
            )
            if locked_or_fault and not (
                observed.controllers_ok
                and observed.at_rest
                and observed.cause_cleared
                and permissions.operator_reset
            ):
                _fail(
                    "RESET_NOT_ALLOWED",
                    path,
                    "reset from FAULT/LOCKED requires operator permission, cleared cause, "
                    "checked controllers and standstill",
                )
            if self.case.context.occupancy.busy or self.case.context.occupancy.occupied:
                _fail(
                    "RESET_WHILE_OCCUPIED",
                    ["context", "occupancy"],
                    "reset is forbidden while scene occupancy is active",
                )
            checks.extend(["operator_reset_permission", "reconcile_after_reset"])
        elif action == "simulation_reset":
            checks.extend(["new_scene_epoch", "reconcile_after_reset"])
        elif action in {"stop", "stop_and_lock"}:
            checks.append("stop_has_priority")
        elif action == "servo_stop":
            checks.extend(["stop_stream", "reconcile_servo_state"])
            if self.case.context.servo is not None and self.case.context.servo.active:
                self._validate_servo_context_ttl(path, require_sequence=False)
            if "sequence" in resolved_params:
                seq_value = resolved_params["sequence"]
                if type(seq_value) is not int:
                    _fail("PARAM_TYPE", [*path, "params", "sequence"], "sequence must be an integer")
                if seq_value <= self.servo_last_sequence:
                    _fail(
                        "SERVO_SEQUENCE_NOT_INCREASING",
                        [*path, "params", "sequence"],
                        f"sequence {seq_value} must be strictly greater than {self.servo_last_sequence}",
                    )
                self.servo_last_sequence = seq_value
            self.servo_active = False
        elif action == "cancel":
            checks.append("cancel_specific_task")
        return (
            target,
            resolved_params,
            list(dict.fromkeys(checks)),
            self._status_from_binding(self.bindings is not None),
        )

    def _trajectory_current_version(self, resource_id: str, ctx_traj: Any) -> str:
        if resource_id in self.trajectory_versions:
            return self.trajectory_versions[resource_id]
        if ctx_traj is not None and getattr(ctx_traj, "version", None):
            return str(ctx_traj.version)
        return "v1"

    def _validate_trajectory_check(
        self,
        resource_id: str,
        version: str,
        target: TargetSpec,
        path: list[str | int],
        *,
        execute: bool,
    ) -> list[str]:
        traj_ctx = self.case.context.trajectories.get(resource_id)
        if traj_ctx is None:
            _fail("TRAJECTORY_STATE_MISSING", path, f"no observed state for resource {resource_id!r}")
        assert traj_ctx is not None
        check = traj_ctx.checks.get(version)
        if check is None:
            _fail(
                "TRAJECTORY_RECHECK_REQUIRED",
                path,
                f"trajectory {resource_id}@{version} has no fresh validation record",
            )
        assert check is not None
        if not (
            check.structure_ok
            and check.time_ok
            and check.limits_ok
            and check.collisions_free
            and check.start_ok
            and check.validated
        ):
            _fail(
                "TRAJECTORY_RECHECK_FAILED",
                path,
                f"trajectory {resource_id}@{version} failed structure/time/limits/collision/start checks",
            )
        scene = self.case.context.scene_change
        observed = self.case.context.observed
        expected_tool = scene.tool_fingerprint or observed.tool_fingerprint
        if (
            check.revision != scene.revision
            or check.epoch != scene.epoch
            or check.motion_epoch != scene.motion_epoch
            or (expected_tool is not None and check.tool_fingerprint != expected_tool)
        ):
            _fail(
                "STALE_TRAJECTORY_BINDING",
                path,
                f"trajectory {resource_id}@{version} revision/epoch/tool_fingerprint/motion_epoch "
                "does not match current scene",
            )
        if check.freshness_s > check.ttl_s or check.ttl_s <= 0:
            _fail("TRAJECTORY_STALE", path, f"trajectory {resource_id}@{version} validation is stale")
        checks = [
            "trajectory_structure",
            "trajectory_timing",
            "trajectory_limits",
            "trajectory_collision_free",
            "trajectory_start",
            "trajectory_revision",
            "trajectory_epoch",
            "trajectory_tool_fingerprint",
            "trajectory_motion_epoch",
            "trajectory_freshness",
        ]
        if execute:
            if not self.case.context.permissions.execute_trajectory:
                _fail(
                    "PERMISSION_REQUIRED",
                    ["context", "permissions", "execute_trajectory"],
                    "trajectory_execute requires separate external permission",
                )
            checks.append("external_execute_permission")
        return checks

    def _compile_trajectory(
        self,
        stage: Sg2Stage,
        spec: ActionSpec,
        action: str,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> tuple[str | None, dict[str, Any], list[str], Literal["binding_verified", "binding_unverified"]]:
        if action not in TRAJECTORY_ACTIONS:
            _fail("UNKNOWN_ACTION", [*path, "action"], f"unknown trajectory action {action!r}")
        self._check_motion_is_null(stage, action, path)
        target_ref = self._resolve_special_target(stage, variables, path)
        if target_ref is None:
            _fail("MISSING_TARGET", [*path, "target"], f"{action} requires a trajectory resource")
        assert target_ref is not None
        if target_ref.count("@") > 1:
            _fail("INVALID_TARGET", [*path, "target"], "resource reference must be id or id@version")
        resource_id, _, explicit_version = target_ref.partition("@")
        if "@" in target_ref and not explicit_version:
            _fail("INVALID_TARGET", [*path, "target"], "trajectory version after @ must not be empty")
        resource = self.catalog.targets.get(resource_id)
        if resource is None or resource.kind != "trajectory":
            _fail(
                "UNKNOWN_TRAJECTORY_RESOURCE",
                [*path, "target"],
                f"target {target_ref!r} is not a catalog trajectory resource",
            )
        assert resource is not None
        if not resource.available:
            _fail("TARGET_UNAVAILABLE", [*path, "target"], f"trajectory resource {resource_id!r} unavailable")
        if resource.allowed_actions and action not in resource.allowed_actions:
            _fail(
                "TRAJECTORY_ACTION_NOT_ALLOWED",
                [*path, "target"],
                f"action {action!r} is not allowed for resource {resource_id!r}",
            )
        raw_params = {
            key: _substitute_value(value, variables, [*path, "params", key])
            for key, value in stage.params.items()
        }
        resolved_params = _resolve_params(action, spec, target_ref, raw_params, self.case, self.catalog, path)
        traj_ctx = self.case.context.trajectories.get(resource_id)
        current = self._trajectory_current_version(resource_id, traj_ctx)
        if explicit_version and explicit_version != current:
            _fail(
                "STALE_TRAJECTORY_VERSION",
                [*path, "target"],
                f"references {resource_id}@{explicit_version}, current returned version is {current}",
            )
        version = current
        checks = ["trajectory_resource", "trajectory_version", f"trajectory_version:{version}"]
        if action == "trajectory_import":
            if not resource.trusted:
                _fail(
                    "UNTRUSTED_TRAJECTORY",
                    [*path, "target"],
                    "trajectory_import accepts only trusted JSON/CSV resources",
                )
            if not resource.formats or any(fmt not in {"json", "csv"} for fmt in resource.formats):
                _fail(
                    "UNSUPPORTED_TRAJECTORY_FORMAT",
                    [*path, "target"],
                    "trajectory_import accepts only JSON/CSV content",
                )
            checks.extend(["trusted_content", "json_or_csv_only"])
        execute = action == "trajectory_execute"
        returned = resource.returned_versions.get(action)
        if returned:
            # Returned version must be observed and rechecked before it can be used.
            if returned != version:
                self.trajectory_versions[resource_id] = returned
            checks.extend(
                self._validate_trajectory_check(
                    resource_id, returned, resource, [*path, "target"], execute=False
                )
            )
        elif execute:
            checks.extend(
                self._validate_trajectory_check(
                    resource_id, version, resource, [*path, "target"], execute=True
                )
            )
        elif action == "trajectory_delete":
            self.trajectory_versions.pop(resource_id, None)
            checks.append("delete_reconcile")
        else:
            # validate/export/delete without returned version still need a
            # fresh check for the referenced version.
            if action in {"trajectory_validate", "trajectory_export"}:
                checks.extend(
                    self._validate_trajectory_check(
                        resource_id, version, resource, [*path, "target"], execute=False
                    )
                )
        return (
            target_ref,
            resolved_params,
            list(dict.fromkeys(checks)),
            self._status_from_binding(self.bindings is not None),
        )

    def _validate_servo_context_ttl(
        self, path: list[str | int], *, require_sequence: bool
    ) -> Any:
        registry = self._need_registry(path)
        servo = self.case.context.servo
        if servo is None:
            _fail("SERVO_SESSION_MISSING", path, "servo action requires observed stream context")
        assert servo is not None
        constraints = registry.constraints
        ttl = float(servo.ttl_s)
        if not (
            constraints.servo_ttl_min < ttl <= constraints.servo_ttl_max
        ):
            _fail(
                "SERVO_TTL_RANGE",
                ["context", "servo", "ttl_s"],
                f"servo TTL {ttl} must be in (0, 2] seconds and snapshot limit",
            )
        timeout = float(servo.timeout_s)
        if not (
            constraints.servo_timeout_min < timeout <= constraints.servo_timeout_max
        ):
            _fail(
                "SERVO_TIMEOUT_RANGE",
                ["context", "servo", "timeout_s"],
                f"servo timeout {timeout} must be in (0, 2] seconds",
            )
        if servo.freshness_s < 0 or servo.freshness_s > ttl:
            _fail(
                "SERVO_TTL_EXPIRED",
                ["context", "servo", "freshness_s"],
                "servo state is stale: TTL expired, stop the stream and reconcile state",
            )
        if require_sequence and servo.last_sequence < 0:
            _fail("SERVO_SEQUENCE", ["context", "servo", "last_sequence"], "negative sequence")
        return servo

    def _compile_servo(
        self,
        stage: Sg2Stage,
        spec: ActionSpec,
        action: str,
        variables: dict[str, Any] | None,
        path: list[str | int],
    ) -> tuple[str | None, dict[str, Any], list[str], Literal["binding_verified", "binding_unverified"]]:
        if action not in SERVO_ACTIONS:
            _fail("UNKNOWN_ACTION", [*path, "action"], f"unknown servo action {action!r}")
        self._check_motion_is_null(stage, action, path)
        target_ref = self._resolve_special_target(stage, variables, path)
        if target_ref is None:
            _fail("MISSING_TARGET", [*path, "target"], f"{action} requires a servo profile/command reference")
        assert target_ref is not None
        resource = self.catalog.targets.get(target_ref)
        if resource is None:
            _fail("UNKNOWN_SERVO_TARGET", [*path, "target"], f"unknown servo target {target_ref!r}")
        assert resource is not None
        if not resource.available:
            _fail("TARGET_UNAVAILABLE", [*path, "target"], f"servo target {target_ref!r} unavailable")
        if resource.allowed_actions and action not in resource.allowed_actions:
            _fail(
                "SERVO_ACTION_NOT_ALLOWED",
                [*path, "target"],
                f"action {action!r} is not allowed for servo target {target_ref!r}",
            )
        raw_params = {
            key: _substitute_value(value, variables, [*path, "params", key])
            for key, value in stage.params.items()
        }
        resolved_params = _resolve_params(action, spec, target_ref, raw_params, self.case, self.catalog, path)
        registry = self._need_registry(path)
        servo = self._validate_servo_context_ttl(path, require_sequence=action in {
            "servo_start", "servo_joints", "servo_twist", "servo_pose", "servo_status"
        })
        permissions = self.case.context.permissions
        if not permissions.servo:
            _fail(
                "PERMISSION_REQUIRED",
                ["context", "permissions", "servo"],
                f"{action} requires separate external servo permission",
            )
        checks = ["servo_active_stream", "servo_freshness_ttl", "servo_timeout_range", "servo_sequence_increasing"]
        if action == "servo_start":
            if resource.kind != "servo_profile":
                _fail("SERVO_TARGET_KIND", [*path, "target"], "servo_start target must be a servo_profile")
            if servo.stream_id is None or not servo.stream_id:
                _fail("SERVO_NOT_ACTIVE", ["context", "servo", "stream_id"], "active stream_id is required")
            if servo.profile_ref is not None and servo.profile_ref != target_ref:
                _fail(
                    "SERVO_PROFILE_MISMATCH",
                    [*path, "target"],
                    f"context profile {servo.profile_ref!r} differs from {target_ref!r}",
                )
            if servo.active:
                _fail(
                    "SERVO_ALREADY_ACTIVE",
                    ["context", "servo", "active"],
                    "servo stream is already active; stop it before starting another",
                )
            seq_value = resolved_params.get("sequence")
            if seq_value is None:
                _fail(
                    "SERVO_SEQUENCE_REQUIRED",
                    [*path, "params", "sequence"],
                    "servo_start requires sequence",
                )
            if type(seq_value) is not int:
                _fail("PARAM_TYPE", [*path, "params", "sequence"], "sequence must be an integer")
            if seq_value <= self.servo_last_sequence:
                _fail(
                    "SERVO_SEQUENCE_NOT_INCREASING",
                    [*path, "params", "sequence"],
                    f"sequence {seq_value} must be strictly greater than {self.servo_last_sequence}",
                )
            self.servo_last_sequence = seq_value
            self.servo_active = True
            self.servo_profile_ref = target_ref
            checks.append("servo_initial_timeout")
        elif action == "servo_stop":
            # Control-style stop is handled separately, but it still validates
            # stream freshness if a session exists.
            checks.append("servo_stop_reconcile")
            if target_ref is not None and resource.kind not in {"servo_profile", "servo_command"}:
                _fail("SERVO_TARGET_KIND", [*path, "target"], "invalid servo_stop target kind")
            if target_ref is not None:
                resolved_params["target_ref"] = target_ref
            return (
                target_ref,
                resolved_params,
                list(dict.fromkeys(checks)),
                self._status_from_binding(self.bindings is not None),
            )
        elif action in {"servo_joints", "servo_twist", "servo_pose"}:
            if not self.servo_active:
                _fail("SERVO_NOT_ACTIVE", ["context", "servo", "active"], "servo stream is not active")
            if not servo.stream_id:
                _fail("SERVO_NOT_ACTIVE", ["context", "servo", "stream_id"], "active stream_id is required")
            if resource.kind != "servo_command":
                _fail("SERVO_TARGET_KIND", [*path, "target"], f"{action} requires a servo_command target")
            expected_kind = action.split("_", 1)[1]
            if resource.command_kind != expected_kind:
                _fail(
                    "SERVO_COMMAND_KIND",
                    [*path, "target"],
                    f"{action} requires command_kind {expected_kind!r}",
                )
            if (
                resource.profile_ref is not None
                and self.servo_profile_ref is not None
                and resource.profile_ref != self.servo_profile_ref
            ):
                _fail("SERVO_PROFILE_MISMATCH", [*path, "target"], "command profile mismatch")
            if action == "servo_joints":
                if not resource.joint_names or len(resource.joint_names) != len(set(resource.joint_names)):
                    _fail("SERVO_JOINTS_INVALID", [*path, "target"], "joint names are missing or duplicated")
                if (resource.velocities is None) == (resource.offsets is None):
                    _fail(
                        "SERVO_JOINTS_INVALID",
                        [*path, "target"],
                        "joint command requires exactly one of velocities or offsets",
                    )
                values = resource.velocities if resource.velocities is not None else resource.offsets
                if values is None or len(values) != len(resource.joint_names):
                    _fail("SERVO_JOINTS_INVALID", [*path, "target"], "joint values count mismatch")
                known_names: set[str] = set()
                for group in registry.constraints.joint_groups.values():
                    known_names.update(group.joint_names)
                if known_names and not set(resource.joint_names).issubset(known_names):
                    _fail("SERVO_JOINT_NAMES", [*path, "target"], "unknown joint name in servo command")
                checks.extend(["servo_joint_names", "servo_velocity_or_offset"])
            elif action == "servo_twist":
                if resource.linear is None or resource.angular is None:
                    _fail(
                        "SERVO_TWIST_INVALID",
                        [*path, "target"],
                        "twist command requires linear and angular vectors",
                    )
                frame = servo.frame_id or resource.frame_id
                if frame is None or frame not in registry.frames:
                    _fail("UNKNOWN_FRAME", [*path, "target"], "twist requires a known frame")
                if (
                    servo.frame_id is not None
                    and resource.frame_id is not None
                    and servo.frame_id != resource.frame_id
                    and not frame_connected(registry, servo.frame_id, resource.frame_id)
                ):
                    _fail("FRAME_TRANSFORM_UNKNOWN", [*path, "target"], "twist frame mismatch")
                checks.extend(["servo_twist_linear_angular", "servo_frame_known"])
            else:  # servo_pose
                pose_ref = resource.pose_ref
                if pose_ref is None:
                    _fail("SERVO_POSE_INVALID", [*path, "target"], "pose command requires pose_ref")
                pose_target = self._target_by_ref(pose_ref)
                if pose_target is None or pose_target.goal_type != "pose":
                    _fail("UNKNOWN_GOAL_REF", [*path, "target"], f"unknown servo pose {pose_ref!r}")
                assert pose_target is not None
                frame = servo.frame_id or resource.frame_id or pose_target.frame_id
                if frame is None or frame not in registry.frames:
                    _fail("UNKNOWN_FRAME", [*path, "target"], "servo pose requires a known frame")
                if (
                    pose_target.frame_id is not None
                    and frame != pose_target.frame_id
                    and not frame_connected(registry, frame, pose_target.frame_id)
                ):
                    _fail("FRAME_TRANSFORM_UNKNOWN", [*path, "target"], "servo pose frame mismatch")
                checks.extend(["servo_pose_reference", "servo_frame_known"])
            seq_value = resolved_params.get("sequence")
            if seq_value is None:
                _fail("SERVO_SEQUENCE_REQUIRED", [*path, "params", "sequence"], "servo command requires sequence")
            if type(seq_value) is not int:
                _fail("PARAM_TYPE", [*path, "params", "sequence"], "sequence must be an integer")
            if seq_value <= self.servo_last_sequence:
                _fail(
                    "SERVO_SEQUENCE_NOT_INCREASING",
                    [*path, "params", "sequence"],
                    f"sequence {seq_value} must be strictly greater than {self.servo_last_sequence}",
                )
            self.servo_last_sequence = seq_value
        elif action == "servo_status":
            if not self.servo_active:
                _fail("SERVO_NOT_ACTIVE", ["context", "servo", "active"], "servo stream is not active")
            if not servo.stream_id:
                _fail("SERVO_NOT_ACTIVE", ["context", "servo", "stream_id"], "active stream_id is required")
            if resource.kind not in {"servo_profile", "servo_command"}:
                _fail("SERVO_TARGET_KIND", [*path, "target"], "invalid servo_status target")
            seq_value = resolved_params.get("sequence")
            if seq_value is None:
                _fail("SERVO_SEQUENCE_REQUIRED", [*path, "params", "sequence"], "servo_status requires sequence")
            if seq_value <= self.servo_last_sequence:
                _fail(
                    "SERVO_SEQUENCE_NOT_INCREASING",
                    [*path, "params", "sequence"],
                    f"sequence {seq_value} must be strictly greater than {self.servo_last_sequence}",
                )
            self.servo_last_sequence = seq_value
        # Initial/effective timeout validation (0, 2].
        timeout_value = resolved_params.get("timeout_s")
        effective_timeout = float(timeout_value) if timeout_value is not None else float(servo.timeout_s)
        if action == "servo_start" and timeout_value is None:
            _fail(
                "SERVO_TIMEOUT_REQUIRED",
                [*path, "params", "timeout_s"],
                "servo_start requires an initial timeout_s",
            )
        if not (0.0 < effective_timeout <= 2.0 and effective_timeout <= registry.constraints.servo_timeout_max):
            _fail(
                "SERVO_TIMEOUT_RANGE",
                [*path, "params", "timeout_s"],
                f"servo timeout {effective_timeout} must be in (0, 2] seconds",
            )
        return (
            target_ref,
            resolved_params,
            list(dict.fromkeys(checks)),
            self._status_from_binding(self.bindings is not None),
        )

    # -------------------------------------------------------------- expansion
    def expand_procedure(
        self,
        procedure_name: str,
        variables: dict[str, Any],
        stack: list[str],
        path: list[str | int],
        task_subject: str | None = None,
    ) -> list[Sg2StagePlan]:
        procedure = self.answer.procedures.get(procedure_name)
        if procedure is None:
            _fail("UNKNOWN_PROCEDURE", path, f"unknown procedure {procedure_name!r}")
        assert procedure is not None
        if procedure_name in stack:
            cycle = " -> ".join([*stack, procedure_name])
            _fail("RECURSION", path, f"recursive procedure expansion: {cycle}")
        if len(stack) >= MAX_PROCEDURE_DEPTH:
            _fail("RECURSION", path, "procedure expansion depth limit exceeded")
        stack2 = [*stack, procedure_name]
        if procedure.steps is not None:
            stages: list[Sg2StagePlan] = []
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
        assert callee is not None
        bound = self.bind_arguments(callee, procedure.args or {}, variables, [*path, "args"])
        return self.expand_procedure(
            procedure.call, bound, stack2, [*path, "call"], task_subject=task_subject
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

    def _action_category(self, action: str, spec: ActionSpec) -> Literal[
        "motion", "fixed", "trajectory", "servo", "control"
    ]:
        if action in CONTROL_ACTIONS:
            return "control"
        if action.startswith("trajectory_"):
            return "trajectory"
        if action.startswith("servo_"):
            return "servo"
        if spec.planners or spec.motion_policy in {"required", "optional"}:
            return "motion"
        return "fixed"

    def expand_stage(
        self,
        stage: Sg2Stage,
        variables: dict[str, Any] | None,
        path: list[str | int],
        task_subject: str | None,
    ) -> Sg2StagePlan:
        self.stage_count += 1
        if self.stage_count > MAX_ACTIONS:
            _fail("STAGE_LIMIT", path, f"expanded actions exceed limit {MAX_ACTIONS}")
        action = stage.action
        spec = self.catalog.actions.get(action)
        if spec is None:
            _fail("UNKNOWN_ACTION", [*path, "action"], f"unknown action {action!r}")
        assert spec is not None
        category = self._action_category(action, spec)
        servo_ctx = self.case.context.servo
        if (
            category == "motion"
            and servo_ctx is not None
            and servo_ctx.active
            and self.case.context.permissions.plan_and_execute
        ):
            _fail(
                "SERVO_CONTROL_CONFLICT",
                [*path, "motion"],
                "a motion plan with execution conflicts with an active Servo stream",
            )
        if (
            action == "trajectory_execute"
            and servo_ctx is not None
            and servo_ctx.active
            and self.case.context.permissions.execute_trajectory
        ):
            _fail(
                "SERVO_CONTROL_CONFLICT",
                [*path, "target"],
                "trajectory execution conflicts with an active Servo stream",
            )
        if category in {"control", "trajectory", "servo"}:
            if category == "control":
                target, resolved_params, checks, binding_status = self._compile_control(
                    stage, spec, action, variables, path
                )
            elif category == "trajectory":
                target, resolved_params, checks, binding_status = self._compile_trajectory(
                    stage, spec, action, variables, path
                )
            else:
                target, resolved_params, checks, binding_status = self._compile_servo(
                    stage, spec, action, variables, path
                )
            if category == "control":
                mode: Literal["plan_only", "compare", "execute", "control"] = "control"
            elif category == "servo":
                mode = "execute"
            else:
                mode = "execute" if action == "trajectory_execute" else "plan_only"
            intent = StageIntent(
                action=action,
                target=target,
                category=category,
                motion=[],
                required_checks=checks,
                binding_status=binding_status,
                execution_authorized=bool(
                    self.case.context.permissions.plan_and_execute
                    or self.case.context.permissions.execute_trajectory
                    or self.case.context.permissions.servo
                )
                if mode == "execute"
                else False,
                mode=mode,
            )
            _add_checks(self.global_checks, checks)
            self.all_intents.append(intent)
            subject = target or task_subject
            return Sg2StagePlan(
                action=action,
                target=target,
                params=resolved_params,
                motion=[],
                on_failure=stage.on_failure,
                subject=subject,
                category=category,
                intent=intent,
                required_checks=checks,
                binding_status=binding_status,
            )

        # Regular (motion or fixed) action: target may be an object or a task
        # subject passed through a procedure call.
        target: str | None = None
        resolved_subject: str | None = task_subject
        if stage.target is not None:
            substituted = _substitute_value(stage.target, variables, [*path, "target"])
            if not isinstance(substituted, str) or not substituted:
                _fail("INVALID_TARGET", [*path, "target"], "target must resolve to an object id")
            if "$" in substituted:
                _fail("UNKNOWN_VARIABLE", [*path, "target"], "unresolved target variable")
            if substituted in self.object_ids:
                target = substituted
                resolved_subject = target
                if spec.target_types and self.object_types[target] not in spec.target_types:
                    _fail(
                        "TARGET_TYPE",
                        [*path, "target"],
                        f"object {target!r} has incompatible type for {action}",
                    )
            elif task_subject is not None and substituted == task_subject and not spec.target_required or not spec.target_required and substituted in self.catalog.targets and category == "fixed":
                target = substituted
            else:
                _fail(
                    "UNKNOWN_OBJECT",
                    [*path, "target"],
                    f"unknown object {substituted!r}",
                )
        elif spec.target_required:
            _fail("MISSING_TARGET", [*path, "target"], f"action {action} requires a target")

        raw_params = {
            key: _substitute_value(value, variables, [*path, "params", key])
            for key, value in stage.params.items()
        }
        resolved_params = _resolve_params(
            action, spec, target, raw_params, self.case, self.catalog, path
        )

        motion_intents: list[MotionIntent] = []
        checks: list[str] = []
        binding_verified_stage = self.bindings is not None
        if category == "motion":
            required_motion = bool(spec.planners) or spec.motion_policy == "required"
            if required_motion:
                if stage.motion is None or len(stage.motion) == 0:
                    _fail(
                        "MOTION_REQUIRED",
                        [*path, "motion"],
                        f"action {action} requires a non-empty ordered motion list",
                    )
            elif spec.motion_policy == "optional":
                if stage.motion is not None and len(stage.motion) == 0:
                    _fail("MOTION_REQUIRED", [*path, "motion"], "motion list must not be empty")
            else:
                if stage.motion is not None:
                    _fail(
                        "MOTION_NOT_ALLOWED",
                        [*path, "motion"],
                        f"action {action} does not accept motion",
                    )
            if stage.motion is not None:
                for index, option in enumerate(stage.motion):
                    option_path = [*path, "motion", index]
                    if isinstance(option, Sg2MotionParallel):
                        if spec.goal_types:
                            pass  # parallel goal types checked by schema/candidate goals
                        intent = self._validate_parallel_option(
                            option, action, spec, target, variables, option_path
                        )
                    elif isinstance(option, Sg2MotionPlan):
                        if spec.goal_types and option.goal_type not in spec.goal_types:
                            _fail(
                                "ACTION_GOAL_UNSUPPORTED",
                                [*option_path, "goal_type"],
                                f"action {action!r} does not allow goal_type {option.goal_type!r}",
                            )
                        intent = self._validate_plan_option(
                            option, action, spec, target, variables, option_path
                        )
                    else:  # pragma: no cover
                        _fail("UNKNOWN_MOTION_KIND", option_path, "unknown motion option")
                    motion_intents.append(intent)
                    _add_checks(checks, intent.required_checks)
                    if intent.binding_status != "binding_verified":
                        binding_verified_stage = False
            else:
                # optional no-motion action still requires a motion profile? no
                pass
        else:
            if stage.motion is not None:
                _fail(
                    "MOTION_NOT_ALLOWED",
                    [*path, "motion"],
                    f"action {action} does not accept motion",
                )
            checks.append("action_target_exists")

        if self.bindings is not None and not binding_verified_stage:
            self.binding_verified = False
        binding_status = self._status_from_binding(binding_verified_stage)
        mode = "compare" if (
            motion_intents and all(intent.kind == "parallel" for intent in motion_intents)
        ) else "plan_only"
        intent = StageIntent(
            action=action,
            target=target,
            category=category,
            motion=motion_intents,
            required_checks=list(dict.fromkeys(checks)),
            binding_status=binding_status,
            execution_authorized=False,
            mode=mode,
        )
        _add_checks(self.global_checks, checks)
        self.all_intents.append(intent)
        return Sg2StagePlan(
            action=action,
            target=target,
            params=resolved_params,
            motion=motion_intents,
            on_failure=stage.on_failure,
            subject=resolved_subject or target,
            category=category,
            intent=intent,
            required_checks=list(dict.fromkeys(checks)),
            binding_status=binding_status,
        )

    def task_subject_from_args(self, task: Any, bound: dict[str, Any] | None) -> str | None:
        candidates: list[Any] = []
        if bound:
            candidates.extend(bound.values())
        elif task.args:
            candidates.extend(task.args.values())
        for value in candidates:
            if isinstance(value, str) and value in self.object_ids:
                return value
        return None

    # --------------------------------------------------------------- compile
    def compile(self) -> Sg2Program:
        answer = self.answer
        case = self.case
        state = case.execution_state

        goals: list[str] = []
        seen_goals: set[str] = set()
        for index, goal in enumerate(answer.goals):
            canonical = self._canonical(goal, None, ["goals", index])
            if canonical in seen_goals:
                _fail("DUPLICATE_GOAL", ["goals", index], f"duplicate goal {canonical!r}")
            seen_goals.add(canonical)
            goals.append(canonical)

        requires = [
            self._canonical(expr, None, ["technology", "requires", index])
            for index, expr in enumerate(case.technology.requires)
        ]
        preferences = [
            self._canonical(expr, None, ["technology", "preferences", index])
            for index, expr in enumerate(case.technology.preferences)
        ]
        dependencies: list[tuple[str, str]] = []
        for index, dep in enumerate(case.technology.dependencies):
            before = self._canonical(dep.before, None, ["technology", "dependencies", index, "before"])
            after = self._canonical(dep.after, None, ["technology", "dependencies", index, "after"])
            dependencies.append((before, after))

        achieved_initial: list[str] = []
        if state is not None:
            for index, expr in enumerate(state.achieved):
                achieved_initial.append(
                    self._canonical(expr, None, ["execution_state", "achieved", index])
                )
            state_remaining = [
                self._canonical(expr, None, ["execution_state", "remaining", index])
                for index, expr in enumerate(state.remaining)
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

        tasks = answer.tasks
        if len(tasks) > MAX_TASKS:
            _fail("TASK_LIMIT", ["tasks"], f"task count exceeds limit {MAX_TASKS}")
        task_ids = [task.id for task in tasks]
        if len(task_ids) != len(set(task_ids)):
            _fail("DUPLICATE_TASK_ID", ["tasks"], "duplicate task id")
        graph = nx.DiGraph()
        graph.add_nodes_from(task_ids)
        for index, task in enumerate(tasks):
            for dep_id in task.after:
                if dep_id not in task_ids:
                    _fail(
                        "UNKNOWN_TASK",
                        ["tasks", index, "after", dep_id],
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

        task_plans: list[Sg2TaskPlan] = []
        result_to_tasks: dict[str, list[str]] = {}
        for index, task in enumerate(tasks):
            base_path: list[str | int] = ["tasks", index]
            when = [
                self._canonical(expr, None, [*base_path, "when", j])
                for j, expr in enumerate(task.when)
            ]
            result = self._canonical(task.result, None, [*base_path, "result"])
            task_subject: str | None = None
            if task.call is not None:
                procedure = answer.procedures.get(task.call)
                if procedure is None:
                    _fail(
                        "UNKNOWN_PROCEDURE",
                        [*base_path, "call"],
                        f"unknown procedure {task.call!r}",
                    )
                assert procedure is not None
                bound = self.bind_arguments(procedure, task.args or {}, None, [*base_path, "args"])
                task_subject = self.task_subject_from_args(task, bound)
                stages = self.expand_procedure(
                    task.call, bound, [], [*base_path, "call"], task_subject=task_subject
                )
            else:
                assert task.steps is not None
                task_subject = self.task_subject_from_args(task, None)
                stages = [
                    self.expand_stage(
                        stage, None, [*base_path, "steps", j], task_subject=task_subject
                    )
                    for j, stage in enumerate(task.steps)
                ]

            confirm_indices = [k for k, s in enumerate(stages) if s.action == "confirm_handover"]
            retreat_indices = [k for k, s in enumerate(stages) if s.action == "retreat"]
            if confirm_indices:
                last_confirm = max(confirm_indices)
                if not any(index_ > last_confirm for index_ in retreat_indices):
                    _fail(
                        "MISSING_EXIT",
                        [*base_path, "steps"],
                        "confirm_handover requires a subsequent retreat stage",
                    )
            plan = Sg2TaskPlan(
                id=task.id,
                after=list(task.after),
                priority=task.priority,
                when=when,
                result=result,
                stages=stages,
            )
            task_plans.append(plan)
            result_to_tasks.setdefault(result, []).append(task.id)

        produced_results = set(result_to_tasks)
        for index, goal in enumerate(goals):
            if goal not in produced_results:
                _fail("GOAL_UNREACHABLE", ["goals", index], f"no task produces goal {goal!r}")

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
        for index, (before, after) in enumerate(dependencies):
            if before in achieved_set:
                continue
            before_tasks = result_to_tasks.get(before, [])
            after_tasks = result_to_tasks.get(after, [])
            if after in achieved_set:
                continue
            if not before_tasks or not after_tasks:
                _fail(
                    "MISSING_DEPENDENCY",
                    ["technology", "dependencies", index],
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
                            ["technology", "dependencies", index],
                            f"graph does not enforce {before} before {after}",
                        )

        tasks_by_id = {plan.id: plan for plan in task_plans}
        for index, plan in enumerate(task_plans):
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
                            ["tasks", index, "after", dep_id],
                            f"artificial barrier between independent results "
                            f"{prerequisite.result} and {plan.result}",
                        )
                    if (
                        plan.result in dep_closure
                        and prerequisite.result in dep_closure
                        and nx.has_path(dep_closure, plan.result, prerequisite.result)
                    ):
                        _fail(
                            "CONFLICTING_ORDER",
                            ["tasks", index, "after", dep_id],
                            "order contradicts mandatory dependency",
                        )

        holding = state.holding if state is not None else case.robot.holding
        if state is not None and holding == "unknown" and task_plans:
            _fail(
                "OWNERSHIP_UNKNOWN",
                ["tasks"],
                "cannot issue commands while ownership after closing is unknown",
            )
        if state is not None:
            for index, plan in enumerate(task_plans):
                if plan.result in achieved_set:
                    _fail(
                        "GOAL_ALREADY_ACHIEVED",
                        ["tasks", index, "result"],
                        f"task result {plan.result!r} is already achieved",
                    )
                start_index = 0
                resumed = (
                    state.interrupted is not None and state.interrupted.task_id == plan.id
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
                            ["tasks", index, "stages", j, "target"],
                            f"{stage.target!r} is already delivered",
                        )
                    if (
                        held is not None
                        and stage.action in {"move_above", "descend", "close_gripper"}
                        and not (start_index == 0 and waits_for_empty and not resumed)
                    ):
                        _fail(
                            "REGRASP_WITH_HELD",
                            ["tasks", index, "stages", j],
                            "continuation with a held object cannot start with capture",
                        )
                    if stage.action == "open_gripper":
                        held = None

        receiver = next((o.id for o in case.objects if o.type == "human"), None)
        station = next((o.id for o in case.objects if o.type == "handover_zone"), None)
        revision = state.revision + 1 if state is not None else 0
        tool = state.tool if state is not None and state.tool is not None else case.robot.tool
        initial_holding = state.holding if state is not None else case.robot.holding
        permissions = case.context.permissions
        mode: Literal["plan_only", "plan_and_execute"] = (
            "plan_and_execute" if permissions.plan_and_execute else "plan_only"
        )
        binding_status: Literal["binding_verified", "binding_unverified"] = (
            "binding_verified"
            if self.bindings is not None and self.binding_verified
            else "binding_unverified"
        )
        return Sg2Program(
            version="sg-2",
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
            mode=mode,
            execution_authorized=bool(permissions.plan_and_execute),
            binding_status=binding_status,
            required_checks=list(self.global_checks),
            intents=list(self.all_intents),
        )


def compile_sg2(
    answer: Sg2Ready,
    case: Sg2PublicCase,
    catalog: Catalog,
    *,
    registry: CapabilitySnapshot | None = None,
    bindings: GoalBindings | None = None,
) -> Sg2Program:
    if answer.status != "ready":
        raise CompileError("READY_REQUIRED", ["status"], "compile_sg2 requires a ready answer")
    return _Sg2Compiler(answer, case, catalog, registry=registry, bindings=bindings).compile()
