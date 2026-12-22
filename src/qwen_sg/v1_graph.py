"""Static validation of v1 situational graphs.

Rejects broken references, undeclared goals/actions/predicates, incompatible
planner pairs, equal-priority conflicting transitions, shadowed branches,
unreachable nodes, uncovered mandatory outcomes, unbounded cycles and success
without any confirming effect.  Validation never mutates or silently repairs
the author's answer.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Iterable

from pydantic import Field

from qwen_sg.models import StrictModel
from qwen_sg.v1_destination import resolve_instruction_destination
from qwen_sg.v1_catalog import (
    FULL_VOCABULARY,
    Vocabulary,
    VocabularyIssue,
    get_vocabulary,
    validate_action_allowed,
    validate_fact,
    validate_goals_matrix,
)
from qwen_sg.v1_models import (
    V1ActionNode,
    V1Answer,
    V1Blocked,
    V1ClarificationRequired,
    V1ConditionNode,
    V1Edge,
    V1MotionNode,
    V1Node,
    V1ObserveNode,
    V1ParallelNode,
    V1PublicCase,
    V1Ready,
    V1ReasonNode,
    V1SuccessNode,
    V1WaitNode,
)
from qwen_sg.v1_planner_guide import (
    missing_guide_requirements,
    requirement_facts_from_public,
)
from qwen_sg.v1_registry import (
    DEFAULT_LINEAR_ACTIONS,
    PAIR_REGISTRY,
    V1_PAIR_SET,
    selection_kwargs_from_public,
    validate_motion_contract,
    validate_planner_capabilities,
)


class GraphIssue(StrictModel):
    code: str
    path: list[str | int] = Field(default_factory=list)
    message: str
    node_id: str | None = None
    edge_index: int | None = None


class GraphValidationReport(StrictModel):
    version: str = "v1-graph-validation-2"
    valid: bool = True
    issues: list[GraphIssue] = Field(default_factory=list)

    @property
    def codes(self) -> list[str]:
        return [issue.code for issue in self.issues]

    def has(self, code: str) -> bool:
        return any(issue.code == code for issue in self.issues)

    def raise_for_errors(self) -> None:
        if not self.valid:
            raise V1GraphError(self)


class V1GraphError(ValueError):
    def __init__(self, report: GraphValidationReport) -> None:
        first = report.issues[0] if report.issues else None
        self.report = report
        self.issues = list(report.issues)
        self.code = first.code if first is not None else "GRAPH_INVALID"
        self.path = list(first.path) if first is not None else ["$"]
        self.message = first.message if first is not None else "invalid graph"
        super().__init__(f"{self.code} at {self.path}: {self.message}")


TERMINAL_TYPES = {"success", "failure", "operator", "replan"}
BASE_MANDATORY_OUTCOMES: dict[str, tuple[str, ...]] = {
    "parallel": ("done", "failed"),
    "observe": ("observed", "unavailable"),
    "condition": ("yes", "no", "unknown"),
    "wait": ("met", "timeout"),
}
MOTION_OUTCOMES = ("done", "interrupted", "plan_failed")
TERMINAL_OUTCOMES: tuple[str, ...] = ()

# Conditions known to be mutually exclusive for static ambiguity checks.
def _complements(a: str, b: str) -> bool:
    pairs = (
        ("zone_clear(", "zone_occupied("),
        ("placed(", "zone_occupied("),
    )
    for left, right in pairs:
        if (a.startswith(left) and b.startswith(right)) or (
            a.startswith(right) and b.startswith(left)
        ):
            # Only complementary when the argument matches for zone predicates.
            def arg(text: str) -> str:
                return text[text.find("(") :]
            if left == "zone_clear(":
                return arg(a) == arg(b)
            return False
    if a.startswith("holding(") and b == "grip_empty()":
        return False
    return False


def _conditions_may_overlap(a: list[str] | None, b: list[str] | None) -> bool:
    left = list(a or [])
    right = list(b or [])
    if not left or not right:
        return True
    for x in left:
        for y in right:
            if _complements(x, y):
                return False
    if set(left) == set(right):
        return True
    return True


def _condition_subsumes(winner: list[str] | None, loser: list[str] | None) -> bool:
    """True when winner fires whenever loser would fire."""
    w = set(winner or [])
    l = set(loser or [])
    if not w:
        return True
    return w.issubset(l)


def node_outcomes(
    node: V1Node,
    public: V1PublicCase | None,
    vocab: Vocabulary,
) -> tuple[str, ...]:
    if node.type in TERMINAL_TYPES:
        return TERMINAL_OUTCOMES
    if node.type == "motion":
        return MOTION_OUTCOMES
    if node.type == "parallel":
        return BASE_MANDATORY_OUTCOMES["parallel"]
    if node.type == "observe":
        return BASE_MANDATORY_OUTCOMES["observe"]
    if node.type == "condition":
        return BASE_MANDATORY_OUTCOMES["condition"]
    if node.type == "wait":
        return BASE_MANDATORY_OUTCOMES["wait"]
    if node.type == "action":
        op = vocab.operations.get(node.action)
        if op is not None:
            return tuple(op.node_action_outcomes)
        return ("done", "failed")
    return ()


def _initial_fact_satisfied(fact: str, public: V1PublicCase | None) -> bool:
    if public is None:
        return False
    if public.scene.fresh is not True:
        return False
    name = fact.split("(", 1)[0]
    args = fact[len(name) + 1 : -1].split(",") if fact.endswith(")") and "(" in fact else []
    if name == "holding" and len(args) == 1:
        return public.robot.holding == args[0]
    if name == "grip_empty":
        return public.robot.holding is None
    if name == "placed" and len(args) == 2:
        obj_id, zone_id = args
        obj = next((o for o in public.scene.objects if o.id == obj_id), None)
        zone = next((z for z in public.scene.zones if z.id == zone_id), None)
        from qwen_sg.v1_placement import target_zone_accepts_placed_object

        objects = {item.id: {"zone": item.zone} for item in public.scene.objects}
        return bool(
            obj is not None
            and obj.zone == zone_id
            and public.robot.holding is None
            and target_zone_accepts_placed_object(
                zone_id,
                None if zone is None else {"occupied": zone.occupied},
                obj_id,
                objects,
            )
        )
    if name == "installed_tool" and len(args) == 1:
        tool = next((t for t in public.tools if t.id == args[0]), None)
        return bool(tool and tool.installed is True and (public.robot.active_tool == args[0]))
    if name == "tool_available" and len(args) == 1:
        tool = next((t for t in public.tools if t.id == args[0]), None)
        return bool(tool and tool.available is True)
    return False


def _effect_operation_names(vocab: Vocabulary, actions_in_graph: set[str] | None = None) -> set[str]:
    out: set[str] = set()
    for op in vocab.operations.values():
        if actions_in_graph is not None and op.id not in actions_in_graph:
            continue
        for effect in op.effects:
            out.add(effect.split("(", 1)[0])
    return out


def _predicate_name(fact: str) -> str:
    return fact.split("(", 1)[0]


def _node_effect_names(node: V1Node, vocab: Vocabulary) -> set[str]:
    if isinstance(node, (V1ActionNode, V1MotionNode, V1ObserveNode)):
        op = vocab.operations.get(node.action)
        if op is None:
            return set()
        return {effect.split("(", 1)[0] for effect in op.effects}
    return set()


def _validate_motion_node(
    node: V1MotionNode,
    public: V1PublicCase | None,
    vocab: Vocabulary,
    index: int,
) -> list[GraphIssue]:
    issues: list[GraphIssue] = []
    path = ["nodes", index]
    if public is None:
        pair_id = f"{node.pipeline}/{node.planner}"
        if pair_id not in PAIR_REGISTRY:
            issues.append(GraphIssue(code="UNKNOWN_PAIR", path=[*path, "planner"],
                                     message=f"pair {pair_id!r} is not in iiwa_arm profile",
                                     node_id=node.id))
        return issues
    available = list(public.catalog.pairs)
    goal_entry = public.catalog.goals.get(node.goal_ref)
    if goal_entry is None:
        issues.append(GraphIssue(code="UNKNOWN_GOAL_REF", path=[*path, "goal_ref"],
                                 message=f"undeclared goal_ref {node.goal_ref!r}",
                                 node_id=node.id))
    else:
        goal_type, target, purpose = goal_entry
        if goal_type != node.goal_type:
            issues.append(GraphIssue(code="GOAL_TYPE_MISMATCH", path=[*path, "goal_type"],
                                     message=f"goal_ref {node.goal_ref!r} has goal_type {goal_type!r}, node has {node.goal_type!r}",
                                     node_id=node.id))
        if target != node.target:
            issues.append(GraphIssue(code="GOAL_OWNER_MISMATCH", path=[*path, "target"],
                                     message=f"goal_ref {node.goal_ref!r} is owned by {target!r}, node targets {node.target!r}",
                                     node_id=node.id))
        if purpose != node.action:
            issues.append(GraphIssue(code="GOAL_PURPOSE_MISMATCH", path=[*path, "action"],
                                     message=f"goal_ref {node.goal_ref!r} purpose {purpose!r} != action {node.action!r}",
                                     node_id=node.id))
    # catalog action/vocabulary checks
    op = vocab.operations.get(node.action)
    if node.action not in public.catalog.actions:
        issues.append(GraphIssue(code="ACTION_NOT_IN_CATALOG", path=[*path, "action"],
                                 message=f"action {node.action!r} not in public catalog",
                                 node_id=node.id))
    if op is not None and op.kind != "motion":
        issues.append(GraphIssue(code="ACTION_KIND_MISMATCH", path=[*path, "action"],
                                 message=f"action {node.action!r} is not a motion operation",
                                 node_id=node.id))
    for item in validate_action_allowed(action=node.action, public=public, vocab=vocab,
                                        node_kind="motion", path=[*path, "action"]):
        issues.append(GraphIssue(code=item.code, path=item.path, message=item.message,
                                 node_id=node.id))
    target_known = (
        {obj.id for obj in public.scene.objects}
        | {zone.id for zone in public.scene.zones}
        | {tool.id for tool in public.tools}
        | {"current", "held", "unknown"}
    )
    if node.target not in target_known:
        issues.append(GraphIssue(code="UNKNOWN_TARGET", path=[*path, "target"],
                                 message=f"unknown motion target {node.target!r}",
                                 node_id=node.id))
    pair_id = f"{node.pipeline}/{node.planner}"
    permissions = set(vocab.allowed_profiles)
    if node.profile is not None:
        permissions.add(node.profile)
    explicit_relative = (
        "relative_to_pose" in (public.catalog.profile_permissions or [])
        or "relative_to_pose" in vocab.profile_permissions.get(vocab.name, [])
    )
    linear_required = node.action in DEFAULT_LINEAR_ACTIONS or node.action in set(
        public.requirements.linear
    )
    if node.action in set(public.requirements.linear) or node.action in DEFAULT_LINEAR_ACTIONS:
        # Narrow contract: mandatory descend/lift/lower cannot be silently made
        # non-linear by choosing PTP/OMPL, and straight paths require LIN.
        if linear_required and pair_id != "pilz_industrial_motion_planner/LIN":
            issues.append(GraphIssue(
                code="DIRECT_PROPERTY_CHANGED",
                path=[*path, "planner"],
                message=f"action {node.action!r} requires strict linear segment (Pilz LIN)",
                node_id=node.id,
            ))
        if linear_required and node.goal_type != "pose" and node.goal_type != "sequence":
            issues.append(GraphIssue(
                code="DIRECT_PROPERTY_CHANGED",
                path=[*path, "goal_type"],
                message="strict linear action requires pose goal or linear sequence segment",
                node_id=node.id,
            ))
    if node.action == "transfer" and public.requirements.direct is True:
        if pair_id.startswith("ompl/"):
            issues.append(GraphIssue(
                code="DIRECT_PROPERTY_CHANGED", path=[*path, "planner"],
                message="direct requirement cannot be replaced by detour planner",
                node_id=node.id,
            ))
    seg_dicts = [seg.model_dump(mode="python", by_alias=True) for seg in (node.segments or [])]
    contract_issues = validate_motion_contract(
        pair_id=pair_id,
        goal_type=node.goal_type,
        profile=node.profile,
        aux_ref=node.aux_ref,
        segments=seg_dicts or None,
        profile_permissions=permissions,
        explicit_relative_permission=explicit_relative,
        available_pairs=available,
    )
    for item in contract_issues:
        issues.append(GraphIssue(
            code=item.code,
            path=["nodes", index, *item.path],
            message=item.message,
            node_id=node.id,
        ))
    selection_facts = selection_kwargs_from_public(public)
    capability_issues = validate_planner_capabilities(
        pair_id,
        projection_available=selection_facts.get("projection_available"),
        state_space_metric=selection_facts.get("state_space_metric"),
        cost_function_available=selection_facts.get("cost_function_available"),
        initial_trajectory_available=selection_facts.get("initial_trajectory_available"),
        path_shortening_support_available=selection_facts.get("path_shortening_support"),
        sampling_batch_budget_available=selection_facts.get("sampling_batch_budget"),
        reverse_goal_available=selection_facts.get("reverse_goal_available"),
        iteration_budget_available=selection_facts.get("iteration_budget_available"),
        lazy_validation_allowed=selection_facts.get("lazy_validation_allowed"),
    )
    for item in capability_issues:
        issues.append(GraphIssue(
            code=item.code,
            path=["nodes", index, *item.path],
            message=item.message,
            node_id=node.id,
        ))
    requirement_facts = requirement_facts_from_public(public)
    if requirement_facts is not None:
        node_facts = dict(requirement_facts)
        if node.goal_type in {"pose", "circular"}:
            node_facts["pose_goal"] = True
        if node.aux_ref is not None or any(
            segment.aux_ref for segment in (node.segments or [])
        ):
            node_facts["circular_aux_ref"] = True
        if node.segments:
            node_facts["sequence_segments"] = True
        missing_requirements = missing_guide_requirements(pair_id, node_facts)
        if missing_requirements:
            issues.append(GraphIssue(
                code="UNCONFIRMED_PLANNER_REQUIREMENTS",
                path=[*path, "planner"],
                message=(
                    f"pair {pair_id!r} requires unconfirmed conditions "
                    f"{missing_requirements!r}"
                ),
                node_id=node.id,
            ))
    # Segment goal_refs must exist and match their owner/type.
    if node.segments:
        for seg_index, seg in enumerate(node.segments):
            entry = public.catalog.goals.get(seg.goal_ref)
            if entry is None:
                issues.append(GraphIssue(
                    code="UNKNOWN_GOAL_REF", path=[*path, "segments", seg_index, "goal_ref"],
                    message=f"undeclared segment goal_ref {seg.goal_ref!r}",
                    node_id=node.id,
                ))
            else:
                if entry[0] != seg.goal_type:
                    issues.append(GraphIssue(
                        code="SEGMENT_GOAL_TYPE_MISMATCH",
                        path=[*path, "segments", seg_index, "goal_type"],
                        message="segment goal_type disagrees with catalog goal",
                        node_id=node.id,
                    ))
            if seg.motion == "circ" and seg.aux_ref is not None:
                # auxiliary ref can point to named position/goal-like target
                aux_known = (
                    {obj.id for obj in public.scene.objects}
                    | {zone.id for zone in public.scene.zones}
                    | set(public.catalog.goals)
                    | {tool.id for tool in public.tools}
                )
                if seg.aux_ref not in aux_known:
                    issues.append(GraphIssue(
                        code="UNKNOWN_AUX_REF", path=[*path, "segments", seg_index, "aux_ref"],
                        message=f"unknown aux_ref {seg.aux_ref!r}",
                        node_id=node.id,
                    ))
    return issues


def _validate_parallel_node(
    node: V1ParallelNode,
    public: V1PublicCase,
    vocab: Vocabulary,
    index: int,
) -> list[GraphIssue]:
    issues: list[GraphIssue] = []
    path = ["nodes", index]
    entry = public.catalog.goals.get(node.goal_ref)
    if entry is None:
        issues.append(GraphIssue(code="UNKNOWN_GOAL_REF", path=[*path, "goal_ref"],
                                 message=f"undeclared goal_ref {node.goal_ref!r}",
                                 node_id=node.id))
        goal_type = None
    else:
        goal_type = entry[0]
        if goal_type not in {"joints", "pose", "named"}:
            issues.append(GraphIssue(
                code="PARALLEL_GOAL_TYPE", path=[*path, "goal_ref"],
                message="parallel accepts only one joints/pose/named goal_ref",
                node_id=node.id,
            ))
    if len(node.planners) < 2 or len(set(node.planners)) != len(node.planners):
        issues.append(GraphIssue(code="PARALLEL_PLANNERS", path=[*path, "planners"],
                                 message="parallel requires at least two distinct pairs",
                                 node_id=node.id))
    for planner_index, planner in enumerate(node.planners):
        if planner not in public.catalog.pairs:
            issues.append(GraphIssue(
                code="PAIR_UNAVAILABLE",
                path=[*path, "planners", planner_index],
                message=f"parallel pair {planner!r} is not available in catalog",
                node_id=node.id,
            ))
        if planner not in V1_PAIR_SET:
            issues.append(GraphIssue(
                code="UNKNOWN_PAIR",
                path=[*path, "planners", planner_index],
                message=f"parallel pair {planner!r} is not in iiwa_arm profile",
                node_id=node.id,
            ))
        elif goal_type is not None:
            from qwen_sg.v1_registry import pair_supports_goal_type

            ok, why = pair_supports_goal_type(planner, goal_type)
            if not ok:
                issues.append(GraphIssue(
                    code="GOAL_TYPE_INCOMPATIBLE",
                    path=[*path, "planners", planner_index],
                    message=f"parallel pair {planner!r} cannot serve {goal_type!r}: {','.join(why)}",
                    node_id=node.id,
                ))
    selection_facts = selection_kwargs_from_public(public)
    requirement_facts = requirement_facts_from_public(public)
    for planner_index, planner in enumerate(node.planners):
        for item in validate_planner_capabilities(
            planner,
            projection_available=selection_facts.get("projection_available"),
            state_space_metric=selection_facts.get("state_space_metric"),
            cost_function_available=selection_facts.get("cost_function_available"),
            initial_trajectory_available=selection_facts.get("initial_trajectory_available"),
            path_shortening_support_available=selection_facts.get("path_shortening_support"),
            sampling_batch_budget_available=selection_facts.get("sampling_batch_budget"),
            reverse_goal_available=selection_facts.get("reverse_goal_available"),
            iteration_budget_available=selection_facts.get("iteration_budget_available"),
            lazy_validation_allowed=selection_facts.get("lazy_validation_allowed"),
        ):
            issues.append(GraphIssue(
                code=item.code,
                path=[*path, "planners", planner_index],
                message=item.message,
                node_id=node.id,
            ))
        if requirement_facts is not None:
            planner_facts = dict(requirement_facts)
            if goal_type == "pose":
                planner_facts["pose_goal"] = True
            missing_requirements = missing_guide_requirements(
                planner, planner_facts
            )
            if missing_requirements:
                issues.append(GraphIssue(
                    code="UNCONFIRMED_PLANNER_REQUIREMENTS",
                    path=[*path, "planners", planner_index],
                    message=(
                        f"pair {planner!r} requires unconfirmed conditions "
                        f"{missing_requirements!r}"
                    ),
                    node_id=node.id,
                ))
    return issues


def _validate_action_or_observe(
    node: V1ActionNode | V1ObserveNode,
    public: V1PublicCase,
    vocab: Vocabulary,
    index: int,
) -> list[GraphIssue]:
    issues: list[GraphIssue] = []
    path = ["nodes", index]
    node_kind = "action" if isinstance(node, V1ActionNode) else "observe"
    for item in validate_action_allowed(action=node.action, public=public, vocab=vocab,
                                        node_kind=node_kind, path=[*path, "action"]):
        issues.append(GraphIssue(code=item.code, path=item.path, message=item.message,
                                 node_id=node.id))
    target: str | None = getattr(node, "target", None)
    if target is not None:
        known = (
            {obj.id for obj in public.scene.objects}
            | {zone.id for zone in public.scene.zones}
            | {tool.id for tool in public.tools}
            | set(public.catalog.goals)
            | {"current", "held", "unknown", "robot", "task"}
        )
        if target not in known:
            issues.append(GraphIssue(code="UNKNOWN_TARGET", path=[*path, "target"],
                                     message=f"unknown action target {target!r}",
                                     node_id=node.id))
        op = vocab.operations.get(node.action)
        if op is not None and op.supported_target_types and target in {
            obj.id for obj in public.scene.objects
        } | {zone.id for zone in public.scene.zones} | {tool.id for tool in public.tools}:
            # Target exists; type-specific checks are deliberately conservative
            # and only reject clearly unsupported values such as coordinates.
            if target.startswith("http:") or target.startswith("file:"):
                issues.append(GraphIssue(code="INVALID_TARGET", path=[*path, "target"],
                                         message="target must be a symbolic id, not a URL",
                                         node_id=node.id))
    if isinstance(node, V1ActionNode) and node.profile is not None:
        op = vocab.operations.get(node.action)
        if op is not None and op.profile is not None and node.profile != op.profile:
            issues.append(GraphIssue(code="PROFILE_NOT_ALLOWED", path=[*path, "profile"],
                                     message=f"operation {node.action!r} requires profile {op.profile!r}",
                                     node_id=node.id))
    return issues


def validate_public_catalog(public: V1PublicCase) -> list[GraphIssue]:
    issues: list[GraphIssue] = []
    try:
        vocab = get_vocabulary(public.catalog.vocabulary)
    except KeyError:
        issues.append(GraphIssue(
            code="UNKNOWN_VOCABULARY", path=["catalog", "vocabulary"],
            message=f"unknown vocabulary {public.catalog.vocabulary!r}",
        ))
        return issues
    for pair_index, pair in enumerate(public.catalog.pairs):
        if pair not in V1_PAIR_SET:
            issues.append(GraphIssue(
                code="UNKNOWN_PAIR", path=["catalog", "pairs", pair_index],
                message=f"pair {pair!r} is not part of the iiwa_arm 31-pair profile",
            ))
    for action_index, action in enumerate(public.catalog.actions):
        if action not in vocab.operations:
            issues.append(GraphIssue(
                code="UNKNOWN_ACTION", path=["catalog", "actions", action_index],
                message=f"action {action!r} is not registered in vocabulary {vocab.name}",
            ))
    object_ids = {o.id for o in public.scene.objects}
    zone_ids = {z.id for z in public.scene.zones}
    for item in validate_goals_matrix(
        public.catalog.goals,
        objects=object_ids,
        zones=zone_ids,
        vocab=vocab,
        pairs=list(public.catalog.pairs),
    ):
        issues.append(GraphIssue(code=item.code, path=item.path, message=item.message))
    # Catalog conditions/events, when present, must be registered predicates.
    for condition in public.catalog.conditions or []:
        for item in validate_fact(condition, vocab, public=public, path=["catalog", "conditions"]):
            issues.append(GraphIssue(code=item.code, path=item.path, message=item.message))
    return issues


OBSERVATION_ACTIONS_FOR_RESULT: dict[str, set[str]] = {
    "placed": {"verify", "confirm_placement"},
    "part_placed": {"verify", "confirm_placement"},
    "handed_over": {"confirm_handover"},
    "mark_confirmed": {"confirm_tool_use"},
    "tool_applied": {"confirm_tool_use"},
    "dispensed": {"confirm_tool_use"},
    "code_read": {"confirm_tool_use"},
}


def _success_goal_issues(
    node: V1SuccessNode,
    public: V1PublicCase,
    vocab: Vocabulary,
    index: int,
) -> list[GraphIssue]:
    issues: list[GraphIssue] = []
    result = node.result
    name, args = _fact_parts(result)
    if public.progress is not None and public.progress.remaining:
        if result not in public.progress.remaining:
            issues.append(
                GraphIssue(
                    code="SUCCESS_GOAL_MISMATCH",
                    path=["nodes", index, "result"],
                    message=(
                        f"success result {result!r} does not match remaining goal "
                        f"{list(public.progress.remaining)!r}"
                    ),
                    node_id=node.id,
                )
            )
        return issues
    if public.progress is not None:
        return issues
    zones = {z.id for z in public.scene.zones}
    objects = {o.id for o in public.scene.objects}
    destination = resolve_instruction_destination(public)
    if destination["status"] == "ambiguous":
        issues.append(GraphIssue(
            code="SUCCESS_GOAL_MISMATCH",
            path=["nodes", index, "result"],
            message=(
                "success result target is ambiguous: "
                + ",".join(destination["candidates"])
            ),
            node_id=node.id,
        ))
    if name in {"placed", "part_placed"} and len(args) == 2:
        obj, zone = args
        if obj not in objects:
            issues.append(GraphIssue(code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                                     message=f"success object {obj!r} is unknown", node_id=node.id))
        if zone not in zones:
            issues.append(GraphIssue(code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                                     message=f"success zone {zone!r} is unknown", node_id=node.id))
        expected = (
            {destination["zone"]}
            if destination["status"] == "resolved" and destination["zone"]
            else {
                entry[1]
                for entry in public.catalog.goals.values()
                if len(entry) == 3 and entry[2] in {"transfer", "lower", "place_part"} and entry[1] in zones
            }
        )
        if expected and zone not in expected:
            issues.append(GraphIssue(
                code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                message=f"success result {result!r} targets {zone!r}, expected {sorted(expected)!r}",
                node_id=node.id,
            ))
    elif name == "handed_over" and len(args) == 2:
        obj, zone = args
        if obj not in objects or zone not in zones:
            issues.append(GraphIssue(code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                                     message=f"success result {result!r} references unknown symbol",
                                     node_id=node.id))
        expected = (
            {destination["zone"]}
            if destination["status"] == "resolved" and destination["zone"]
            else {
                entry[1]
                for entry in public.catalog.goals.values()
                if len(entry) == 3 and entry[2] in {"handover", "transfer"} and entry[1] in zones
            }
        )
        if expected and zone not in expected:
            issues.append(GraphIssue(
                code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                message=f"success result {result!r} targets {zone!r}, expected {sorted(expected)!r}",
                node_id=node.id,
            ))
    elif name in {"mark_confirmed", "tool_applied", "dispensed", "code_read"} and len(args) == 1:
        tool_id = args[0]
        tool = next((t for t in public.tools if t.id == tool_id), None)
        needed = {
            "mark_confirmed": "mark", "tool_applied": "apply",
            "dispensed": "dispense", "code_read": "scan",
        }[name]
        if tool is None or tool.available is not True:
            issues.append(GraphIssue(code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                                     message=f"success tool {tool_id!r} is unavailable",
                                     node_id=node.id))
        elif needed not in tool.capabilities:
            issues.append(GraphIssue(
                code="SUCCESS_GOAL_MISMATCH", path=["nodes", index, "result"],
                message=f"success tool {tool_id!r} lacks capability {needed!r}",
                node_id=node.id,
            ))
    return issues


def _fact_parts(fact: str) -> tuple[str, list[str]]:
    if "(" not in fact or not fact.endswith(")"):
        return fact, []
    name, _, rest = fact.partition("(")
    inner = rest[:-1]
    return name, ([] if not inner else inner.split(","))


def validate_graph(
    answer: V1Ready,
    public: V1PublicCase | None = None,
    *,
    vocab: Vocabulary | None = None,
) -> GraphValidationReport:
    issues: list[GraphIssue] = []
    if public is not None:
        issues.extend(validate_public_catalog(public))
        if vocab is None:
            try:
                vocab = get_vocabulary(public.catalog.vocabulary)
            except KeyError:
                vocab = FULL_VOCABULARY
    else:
        vocab = vocab or FULL_VOCABULARY

    nodes = {node.id: node for node in answer.nodes}
    if answer.entry not in nodes:
        issues.append(GraphIssue(
            code="MISSING_ENTRY", path=["entry", "entry"],
            message=f"entry node {answer.entry!r} does not exist",
        ))

    # Per-node checks and collection of valid facts/actions.
    actions_in_graph: set[str] = set()
    for index, node in enumerate(answer.nodes):
        path = ["nodes", index]
        if isinstance(node, V1MotionNode):
            actions_in_graph.add(node.action)
            issues.extend(_validate_motion_node(node, public, vocab, index))
        elif isinstance(node, V1ParallelNode):
            if public is not None:
                issues.extend(_validate_parallel_node(node, public, vocab, index))
        elif isinstance(node, (V1ActionNode, V1ObserveNode)):
            actions_in_graph.add(node.action)
            if public is not None:
                issues.extend(_validate_action_or_observe(node, public, vocab, index))
        elif isinstance(node, V1ConditionNode):
            if public is not None:
                for item in validate_fact(node.condition, vocab, public=public,
                                          path=[*path, "condition"]):
                    issues.append(GraphIssue(code=item.code, path=item.path,
                                             message=item.message, node_id=node.id))
            elif vocab.predicates.get(_predicate_name(node.condition)) is None:
                issues.append(GraphIssue(code="UNKNOWN_PREDICATE", path=[*path, "condition"],
                                         message=f"unknown predicate {node.condition!r}",
                                         node_id=node.id))
        elif isinstance(node, V1WaitNode):
            if public is not None:
                for item in validate_fact(node.condition, vocab, public=public,
                                          path=[*path, "condition"]):
                    issues.append(GraphIssue(code=item.code, path=item.path,
                                             message=item.message, node_id=node.id))
            elif vocab.predicates.get(_predicate_name(node.condition)) is None:
                issues.append(GraphIssue(code="UNKNOWN_PREDICATE", path=[*path, "condition"],
                                         message=f"unknown predicate {node.condition!r}",
                                         node_id=node.id))
        elif isinstance(node, V1SuccessNode):
            for item in validate_fact(node.result, vocab, public=public,
                                      path=[*path, "result"]):
                issues.append(GraphIssue(code=item.code, path=item.path,
                                         message=item.message, node_id=node.id))
            spec = vocab.predicates.get(_predicate_name(node.result))
            if spec is not None and not spec.effect:
                issues.append(GraphIssue(
                    code="SUCCESS_WITHOUT_EFFECT", path=[*path, "result"],
                    message=f"success result {node.result!r} is not a confirmable effect",
                    node_id=node.id,
                ))
            if public is not None:
                issues.extend(_success_goal_issues(node, public, vocab, index))

    # Edge reference / outcome validation.
    node_outcomes_map = {
        node.id: set(node_outcomes(node, public, vocab)) for node in answer.nodes
    }
    admitted_all = {outcome for values in node_outcomes_map.values() for outcome in values}
    local_edges: dict[tuple[str, str], list[tuple[int, V1Edge]]] = defaultdict(list)
    wildcard_edges: dict[str, list[tuple[int, V1Edge]]] = defaultdict(list)
    for edge_index, edge in enumerate(answer.edges):
        path = ["edges", edge_index]
        if edge.from_ != "*":
            if edge.from_ not in nodes:
                issues.append(GraphIssue(
                    code="UNKNOWN_NODE_REF", path=[*path, "from"],
                    message=f"edge source {edge.from_!r} does not exist",
                    edge_index=edge_index,
                ))
            else:
                if nodes[edge.from_].type in TERMINAL_TYPES:
                    issues.append(GraphIssue(
                        code="TERMINAL_OUTGOING", path=[*path, "from"],
                        message=f"terminal node {edge.from_!r} cannot have outgoing edges",
                        edge_index=edge_index,
                    ))
                if edge.on not in node_outcomes_map.get(edge.from_, set()):
                    issues.append(GraphIssue(
                        code="INVALID_OUTCOME", path=[*path, "on"],
                        message=f"node {edge.from_!r} ({nodes[edge.from_].type}) does not admit outcome {edge.on!r}",
                        edge_index=edge_index,
                    ))
                local_edges[(edge.from_, edge.on)].append((edge_index, edge))
        else:
            if edge.on not in admitted_all:
                issues.append(GraphIssue(
                    code="INVALID_OUTCOME", path=[*path, "on"],
                    message=f"wildcard outcome {edge.on!r} is not admitted by any node",
                    edge_index=edge_index,
                ))
            wildcard_edges[edge.on].append((edge_index, edge))
        if edge.to not in nodes:
            issues.append(GraphIssue(
                code="UNKNOWN_NODE_REF", path=[*path, "to"],
                message=f"edge target {edge.to!r} does not exist",
                edge_index=edge_index,
            ))
        if edge.exhausted_to is not None:
            target = nodes.get(edge.exhausted_to)
            if target is None:
                issues.append(GraphIssue(
                    code="UNKNOWN_NODE_REF", path=[*path, "exhausted_to"],
                    message=f"exhausted_to node {edge.exhausted_to!r} does not exist",
                    edge_index=edge_index,
                ))
            elif target.type not in {"operator", "failure"}:
                issues.append(GraphIssue(
                    code="INVALID_EXHAUSTED_TARGET", path=[*path, "exhausted_to"],
                    message=f"exhausted_to must be terminal operator or failure, got {target.type!r}",
                    edge_index=edge_index,
                ))
        for condition_index, condition in enumerate(edge.when or []):
            if public is not None:
                for item in validate_fact(condition, vocab, public=public,
                                          path=[*path, "when", condition_index]):
                    issues.append(GraphIssue(code=item.code, path=item.path,
                                             message=item.message, edge_index=edge_index))
            elif vocab.predicates.get(_predicate_name(condition)) is None:
                issues.append(GraphIssue(
                    code="UNKNOWN_PREDICATE", path=[*path, "when", condition_index],
                    message=f"unknown predicate {condition!r}",
                    edge_index=edge_index,
                ))

    # Outcome coverage per nonterminal node.
    for node in answer.nodes:
        if node.type in TERMINAL_TYPES:
            continue
        for outcome in node_outcomes(node, public, vocab):
            has_local = bool(local_edges.get((node.id, outcome)))
            has_wild = bool(wildcard_edges.get(outcome))
            if not has_local and not has_wild:
                issues.append(GraphIssue(
                    code="UNCOVERED_OUTCOME",
                    path=["nodes", next(i for i, n in enumerate(answer.nodes) if n.id == node.id)],
                    message=f"node {node.id!r} outcome {outcome!r} has no handler",
                    node_id=node.id,
                ))

    # Equal priority conflicting and shadowed local/wildcard branches.
    def _check_conflicts(
        groups: dict[Any, list[tuple[int, V1Edge]]],
        *,
        wildcard: bool,
    ) -> None:
        for key, entries in groups.items():
            by_priority: dict[int, list[tuple[int, V1Edge]]] = defaultdict(list)
            for edge_index, edge in entries:
                by_priority[edge.priority].append((edge_index, edge))
            for priority, same in by_priority.items():
                for i in range(len(same)):
                    for j in range(i + 1, len(same)):
                        ei, e1 = same[i]
                        ej, e2 = same[j]
                        if e1.to == e2.to and e1.exhausted_to == e2.exhausted_to:
                            if (e1.when or []) == (e2.when or []):
                                issues.append(GraphIssue(
                                    code="DUPLICATE_EDGE", path=["edges", ej],
                                    message=f"duplicate conflicting edge at priority {priority}",
                                    edge_index=ej,
                                ))
                                continue
                        if _conditions_may_overlap(e1.when, e2.when):
                            issues.append(GraphIssue(
                                code="AMBIGUOUS_EDGE", path=["edges", ej, "priority"],
                                message=(
                                    f"equal priority {priority} conflicting transitions "
                                    f"{e1.to!r} and {e2.to!r} for {key!r}"
                                ),
                                edge_index=ej,
                            ))
            # Shadowed branches: higher-priority edge subsumes a lower one.
            ordered = sorted(entries, key=lambda item: (item[1].priority, item[0]))
            for j in range(len(ordered)):
                ej, loser = ordered[j]
                for i in range(j):
                    ei, winner = ordered[i]
                    if winner.priority >= loser.priority:
                        continue
                    # Cannot compare different wildcard targets? still shadowed.
                    if _condition_subsumes(winner.when, loser.when):
                        issues.append(GraphIssue(
                            code="SHADOWED_EDGE", path=["edges", ej],
                            message=(
                                f"edge to {loser.to!r} is shadowed by priority "
                                f"{winner.priority} edge to {winner.to!r}"
                            ),
                            edge_index=ej,
                        ))
                        break

    for key, entries in local_edges.items():
        _check_conflicts({key: entries}, wildcard=False)
    for outcome, entries in wildcard_edges.items():
        _check_conflicts({outcome: entries}, wildcard=True)

    # Reachability from entry (including wildcard outcomes admitted by node and
    # exhausted_to terminal paths).
    reachable: set[str] = set()
    if answer.entry in nodes:
        queue = deque([answer.entry])
        reachable.add(answer.entry)
        while queue:
            current = queue.popleft()
            current_node = nodes[current]
            admitted = node_outcomes_map.get(current, set())
            targets: list[str] = []
            for (src, on), entries in local_edges.items():
                if src == current:
                    for _, edge in entries:
                        targets.append(edge.to)
                        if edge.exhausted_to:
                            targets.append(edge.exhausted_to)
            for on in admitted:
                for _, edge in wildcard_edges.get(on, []):
                    targets.append(edge.to)
                    if edge.exhausted_to:
                        targets.append(edge.exhausted_to)
            for target in targets:
                if target in nodes and target not in reachable:
                    reachable.add(target)
                    queue.append(target)
    for index, node in enumerate(answer.nodes):
        if node.id not in reachable:
            issues.append(GraphIssue(
                code="UNREACHABLE_NODE", path=["nodes", index],
                message=f"node {node.id!r} is not reachable from entry {answer.entry!r}",
                node_id=node.id,
            ))

    # Unbounded cycles: expand wildcards, remove bounded transitions (edges
    # with max_visits; their exhausted_to terminal is not a loop).  Remaining
    # graph must be a DAG.
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in answer.edges:
        if edge.max_visits is not None:
            continue
        if edge.from_ != "*":
            if edge.from_ in nodes and edge.to in nodes:
                adjacency[edge.from_].add(edge.to)
        else:
            for node in answer.nodes:
                if edge.on in node_outcomes_map.get(node.id, set()) and edge.to in nodes:
                    if node.type not in TERMINAL_TYPES:
                        adjacency[node.id].add(edge.to)
    # Detect cycles via DFS and report first cycle path.
    color: dict[str, int] = {}
    stack: list[str] = []
    cycle_reported = False

    def _dfs(u: str) -> None:
        nonlocal cycle_reported
        if cycle_reported:
            return
        color[u] = 1
        stack.append(u)
        for v in sorted(adjacency.get(u, ())):
            if color.get(v, 0) == 1:
                start = stack.index(v)
                cycle = [*stack[start:], v]
                issues.append(GraphIssue(
                    code="UNBOUNDED_CYCLE",
                    path=["nodes", next(i for i, n in enumerate(answer.nodes) if n.id == v)],
                    message="unbounded cycle after removing limited edges: " + " -> ".join(cycle),
                    node_id=v,
                ))
                cycle_reported = True
                return
            if color.get(v, 0) == 0:
                _dfs(v)
        stack.pop()
        color[u] = 2

    for node in answer.nodes:
        if color.get(node.id, 0) == 0:
            _dfs(node.id)
        if cycle_reported:
            break

    # Success without an effect: result must be initially satisfied or there
    # must be a reachable path from entry to the success node containing an
    # action/observe that can establish/confirm it.
    predecessors: dict[str, set[str]] = defaultdict(set)
    for (src, _on), entries in local_edges.items():
        for _, edge in entries:
            predecessors[edge.to].add(src)
    for on, entries in wildcard_edges.items():
        for _, edge in entries:
            for node in answer.nodes:
                if on in node_outcomes_map.get(node.id, set()):
                    predecessors[edge.to].add(node.id)
    effect_names = _effect_operation_names(vocab, actions_in_graph)
    for index, node in enumerate(answer.nodes):
        if not isinstance(node, V1SuccessNode):
            continue
        if public is not None and _initial_fact_satisfied(node.result, public):
            continue
        result_name = _predicate_name(node.result)
        spec = vocab.predicates.get(result_name)
        if spec is not None and not spec.effect:
            continue  # already reported above
        # Find whether any node on a path from entry to success can establish
        # or confirm the result.
        confirming: set[str] = set()
        required_observe_actions = OBSERVATION_ACTIONS_FOR_RESULT.get(result_name)
        if required_observe_actions:
            for other in answer.nodes:
                if isinstance(other, V1ObserveNode) and other.action in required_observe_actions:
                    confirming.add(other.id)
        if result_name == "observed":
            for other in answer.nodes:
                if isinstance(other, (V1ParallelNode, V1ObserveNode)):
                    confirming.add(other.id)
        if (
            result_name in effect_names
            or result_name in {"observed", "placed"}
            or required_observe_actions is not None
        ):
            for other in answer.nodes:
                if isinstance(other, (V1ActionNode, V1MotionNode)):
                    if result_name in _node_effect_names(other, vocab):
                        confirming.add(other.id)
                if isinstance(other, V1ObserveNode):
                    op = vocab.operations.get(other.action)
                    if op is not None and (
                        other.action.startswith("verify")
                        or other.action.startswith("confirm_")
                        or result_name in _node_effect_names(other, vocab)
                    ):
                        confirming.add(other.id)
                if isinstance(other, V1SuccessNode) and other.id == node.id:
                    pass
        if not confirming and result_name not in {
            effect.split("(", 1)[0]
            for op in vocab.operations.values()
            for effect in op.effects
        } and result_name != "observed" and required_observe_actions is None:
            issues.append(GraphIssue(
                code="SUCCESS_WITHOUT_EFFECT", path=["nodes", index, "result"],
                message=f"success result {node.result!r} has no effect in vocabulary",
                node_id=node.id,
            ))
            continue
        if public is not None:
            # Ensure at least one confirming node is reachable from entry and
            # can reach success.
            ancestors: set[str] = set()
            q = deque([node.id])
            while q:
                cur = q.popleft()
                if cur in ancestors:
                    continue
                ancestors.add(cur)
                for pred in predecessors.get(cur, ()):
                    q.append(pred)
            if not (ancestors & confirming):
                issues.append(GraphIssue(
                    code="SUCCESS_WITHOUT_EFFECT", path=["nodes", index, "result"],
                    message=f"no reachable effect/confirmation establishes {node.result!r} before success",
                    node_id=node.id,
                ))

    # Independent observation: every path from entry to a gated success must
    # pass through an observe node of the required kind (including recovery
    # branches, not just the nominal route).  An observe/refresh edge guarded
    # by the result fact itself is allowed: the runtime predicate remains false
    # until the independent observation clears the pending binding.
    edge_graph: dict[str, list[tuple[V1Edge, str]]] = defaultdict(list)
    for edge in answer.edges:
        if edge.from_ == "*":
            for other in answer.nodes:
                if edge.on in node_outcomes_map.get(other.id, set()) and other.type not in TERMINAL_TYPES:
                    if edge.to in nodes:
                        edge_graph[other.id].append((edge, edge.to))
        elif edge.from_ in nodes and edge.to in nodes and nodes[edge.from_].type not in TERMINAL_TYPES:
            edge_graph[edge.from_].append((edge, edge.to))
    for index, node in enumerate(answer.nodes):
        if not isinstance(node, V1SuccessNode):
            continue
        name = _predicate_name(node.result)
        required_actions = OBSERVATION_ACTIONS_FOR_RESULT.get(name)
        if not required_actions:
            continue
        if public is not None and _initial_fact_satisfied(node.result, public):
            continue
        observe_ids = {
            other.id
            for other in answer.nodes
            if isinstance(other, V1ObserveNode) and other.action in required_actions
        }
        seen: set[str] = set()
        queue = deque([answer.entry]) if answer.entry in nodes else deque()
        bypass = False
        while queue:
            current = queue.popleft()
            if current in seen:
                continue
            seen.add(current)
            if current == node.id:
                bypass = True
                break
            if current in observe_ids:
                continue
            for edge, nxt in edge_graph.get(current, ()):
                if nxt == node.id and any(
                    fact == node.result for fact in (edge.when or [])
                ) and isinstance(nodes.get(current), V1ObserveNode):
                    # A refresh/recovery observation edge guarded by the
                    # confirmed result still requires the independent
                    # observation to have established that fact.
                    continue
                if nxt not in seen:
                    queue.append(nxt)
        if bypass:
            issues.append(GraphIssue(
                code="SUCCESS_WITHOUT_INDEPENDENT_OBSERVATION",
                path=["nodes", index, "result"],
                message=(
                    f"success result {node.result!r} is reachable without independent "
                    f"observation action(s) {sorted(required_actions)!r}"
                ),
                node_id=node.id,
            ))
    return GraphValidationReport(valid=not issues, issues=issues)


def validate_v1_answer(
    answer: V1Answer,
    public: V1PublicCase | None = None,
    *,
    vocab: Vocabulary | None = None,
) -> GraphValidationReport:
    if isinstance(answer, V1Ready):
        return validate_graph(answer, public, vocab=vocab)
    issues: list[GraphIssue] = []
    if isinstance(answer, V1Blocked):
        if not answer.reason.strip():
            issues.append(GraphIssue(code="EMPTY_REASON", path=["reason"],
                                     message="blocked.reason must not be blank"))
    elif isinstance(answer, V1ClarificationRequired):
        if not answer.question.strip():
            issues.append(GraphIssue(code="EMPTY_QUESTION", path=["question"],
                                     message="clarification.question must not be blank"))
    return GraphValidationReport(valid=not issues, issues=issues)


def assert_valid_v1_graph(
    answer: V1Ready,
    public: V1PublicCase | None = None,
    *,
    vocab: Vocabulary | None = None,
) -> GraphValidationReport:
    report = validate_graph(answer, public, vocab=vocab)
    report.raise_for_errors()
    return report


# Convenient aliases used by callers/tests.
validate_graph_static = validate_graph
validate_v1_graph = validate_graph


__all__ = [
    "BASE_MANDATORY_OUTCOMES",
    "GraphIssue",
    "GraphValidationReport",
    "MOTION_OUTCOMES",
    "V1GraphError",
    "TERMINAL_OUTCOMES",
    "TERMINAL_TYPES",
    "assert_valid_v1_graph",
    "node_outcomes",
    "validate_graph",
    "validate_graph_static",
    "validate_v1_graph",
    "validate_public_catalog",
    "validate_v1_answer",
]
