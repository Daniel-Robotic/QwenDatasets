"""Local regressions for the v1 case-consistency change (fix-v1-codex-rejections).

These tests are self-contained: they never read ``runs/`` or any provider
configuration and never call network/external services.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from qwen_sg.v1_assurance import expected_goal_facts, final_goal_errors
from qwen_sg.v1_models import V1Ready, load_cube_example, parse_v1_public
from qwen_sg.v1_planner import plan_answer_v1, validate_rationale_v1_local
from qwen_sg.v1_planner_guide import (
    GUIDE_VERSION,
    requirement_facts_from_public,
    v1_planner_guide_hash,
)
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    prompt_set_hash,
    render_program,
    render_program_check,
    render_program_repair,
    render_rationale,
    render_rationale_check,
    render_task,
    render_task_check,
)
from qwen_sg.v1_pipeline import _task_fields
from qwen_sg.v1_runtime import SymbolicExecutor, target_zone_for_instruction
from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_task_compat import validate_task_compatibility
from qwen_sg.v1_task_semantics import requested_effects

ROOT = Path(__file__).resolve().parents[1]


def _base_raw() -> dict[str, Any]:
    return copy.deepcopy(load_cube_example().initial.public.public_dict())


def _handover_raw(
    instruction: str,
    *,
    zones: list[dict[str, Any]] | None = None,
    target: str = "H1",
    reverse_goals: bool = False,
    progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = _base_raw()
    raw["instruction"] = instruction
    raw["scene"]["objects"] = [
        {"id": "cube_1", "type": "cube", "color": "red", "zone": "A", "graspable": True},
        {"id": "worker", "type": "human", "zone": "C"},
    ]
    if zones is None:
        zones = [
            {"id": "A", "occupied": True},
            {"id": target, "occupied": False},
            {"id": "C", "occupied": True},
        ]
    raw["scene"]["zones"] = zones
    raw["scene"]["relations"] = [
        {
            "from": "A",
            "to": target,
            "direct": True,
            "detour": True,
            "shared": True,
            "clearance": "normal",
        }
    ]
    raw["catalog"]["vocabulary"] = "v1-families-1"
    raw["catalog"]["actions"] = [
        "approach", "descend", "grasp", "lift", "transfer", "verify",
        "refresh_scene", "request_handover", "wait_for_receiver", "handover",
        "release_to_human", "confirm_handover",
    ]
    goals = {
        "cube_1.above": ["pose", "cube_1", "approach"],
        "cube_1.grasp": ["pose", "cube_1", "descend"],
        "cube_1.up": ["pose", "cube_1", "lift"],
        f"{target}.above": ["pose", target, "transfer"],
        f"{target}.handover": ["pose", target, "handover"],
    }
    if reverse_goals:
        goals = dict(reversed(list(goals.items())))
    raw["catalog"]["goals"] = goals
    if progress is not None:
        raw["mode"] = "replan"
        raw["robot"]["holding"] = "cube_1"
        raw["scene"]["objects"][0]["zone"] = "held"
        raw["progress"] = progress
    return raw


def test_handover_destination_uses_point_with_punctuation_not_source_zone() -> None:
    public = parse_v1_public(
        _handover_raw(
            "Возьми красный кубик из зоны A и передай его работнику в точке передачи H1."
        )
    )
    assert target_zone_for_instruction(public) == "H1"
    assert expected_goal_facts(public) == ["handed_over(cube_1,H1)"]
    wrong = {
        "fresh": True,
        "robot": {"holding": None},
        "objects": {"cube_1": {"zone": "A"}},
        "zones": {"A": {"occupied": True}, "H1": {"occupied": False}},
        "explicit_facts": {"handed_over(cube_1,A)": True},
        "pending_verify": [],
    }
    errors = final_goal_errors(public, wrong)
    assert "final_goal_not_satisfied:handed_over(cube_1,H1)" in errors
    from qwen_sg.v1_runtime import success_goal_mismatches

    state = {
        "fresh": True,
        "robot": {"holding": None},
        "objects": {"cube_1": {"zone": "A"}},
        "zones": {"A": {"occupied": True}, "H1": {"occupied": False}},
        "explicit_facts": {"handed_over(cube_1,A)": True},
        "pending_verify": [],
    }
    assert any(
        "expected_zone=H1" in item
        for item in success_goal_mismatches("handed_over(cube_1,A)", state, public)
    )


def test_handover_destination_distinguishes_h1_h10_and_zone_order() -> None:
    raw = _handover_raw(
        "Возьми красный кубик из зоны A и передай его работнику в точке H10.",
        zones=[
            {"id": "H10", "occupied": False},
            {"id": "A", "occupied": True},
            {"id": "H1", "occupied": True},
            {"id": "C", "occupied": True},
        ],
        target="H10",
        reverse_goals=True,
    )
    raw["scene"]["zones"] = list(reversed(raw["scene"]["zones"]))
    public = parse_v1_public(raw)
    assert target_zone_for_instruction(public) == "H10"
    assert expected_goal_facts(public) == ["handed_over(cube_1,H10)"]


def test_handover_ambiguous_destination_is_reported_without_arbitrary_pick() -> None:
    raw = _base_raw()
    raw["mode"] = "initial"
    raw["instruction"] = "Возьми красный кубик и передай человеку."
    raw["scene"]["objects"] = [
        {"id": "cube_1", "type": "cube", "color": "red", "zone": "A", "graspable": True},
        {"id": "worker", "type": "human", "zone": "C"},
    ]
    raw["scene"]["zones"] = [
        {"id": "A", "occupied": True},
        {"id": "H1", "occupied": False},
        {"id": "H2", "occupied": False},
        {"id": "C", "occupied": True},
    ]
    raw["scene"]["relations"] = [
        {
            "from": "A",
            "to": "H1",
            "direct": True,
            "detour": True,
            "shared": True,
            "clearance": "normal",
        }
    ]
    raw["catalog"]["vocabulary"] = "v1-families-1"
    raw["catalog"]["actions"] = [
        "approach", "descend", "grasp", "lift", "transfer", "verify",
        "refresh_scene", "request_handover", "wait_for_receiver", "handover",
        "release_to_human", "confirm_handover",
    ]
    raw["catalog"]["goals"] = {
        "cube_1.above": ["pose", "cube_1", "approach"],
        "cube_1.grasp": ["pose", "cube_1", "descend"],
        "cube_1.up": ["pose", "cube_1", "lift"],
        "H1.above": ["pose", "H1", "transfer"],
        "H1.handover": ["pose", "H1", "handover"],
        "H2.above": ["pose", "H2", "transfer"],
        "H2.handover": ["pose", "H2", "handover"],
    }
    public = parse_v1_public(raw)
    assert target_zone_for_instruction(public) is None
    assert not any(fact.startswith("handed_over(") for fact in expected_goal_facts(public))
    state = {
        "fresh": True,
        "robot": {"holding": None},
        "objects": {"cube_1": {"zone": "H1"}},
        "zones": {"H1": {"occupied": False}, "H2": {"occupied": False}},
        "explicit_facts": {"handed_over(cube_1,H1)": True},
        "pending_verify": [],
    }
    errors = final_goal_errors(public, state)
    assert any("ambiguous" in item for item in errors), errors
    from qwen_sg.v1_runtime import success_goal_mismatches

    assert any(
        "ambiguous_destination" in item
        for item in success_goal_mismatches(
            "handed_over(cube_1,H1)", state, public
        )
    )


def test_handover_progress_remaining_keeps_priority_in_replan() -> None:
    raw = _handover_raw(
        "Передай красный кубик работнику.",
        zones=[
            {"id": "A", "occupied": False},
            {"id": "H1R", "occupied": False},
            {"id": "C", "occupied": True},
        ],
        target="H1R",
        progress={
            "original_goal": "handed_over(cube_1,H1)",
            "completed": [],
            "holding": "cube_1",
            "interrupted_node": "handover",
            "stop_confirmed": True,
            "reason": "goal_replaced",
            "changes": [
                {"type": "confirmed_replacement", "from": "H1", "to": "H1R", "source": "operator"}
            ],
            "remaining": ["handed_over(cube_1,H1R)"],
            "remaining_replans": 1,
            "attempts": [],
            "exhausted": [],
        },
    )
    public = parse_v1_public(raw)
    assert expected_goal_facts(public) == ["handed_over(cube_1,H1R)"]
    assert target_zone_for_instruction(public) == "H1R"


def _scenario_public(family: str, mode: str = "initial", instruction: str | None = None):
    scenario = next(
        item
        for item in build_v1_pilot_scenarios()
        if item.family == family and item.mode == mode
    )
    raw = scenario.public.public_dict()
    if instruction is not None:
        raw["instruction"] = instruction
    return parse_v1_public(raw)


def test_marker_action_wording_is_mark_not_dispense_and_dispense_stays_explicit() -> None:
    marker_public = _scenario_public(
        "tool_use",
        "initial",
        "Пожалуйста, как можно быстрее нанеси маркером отметку в указанной точке "
        "на красной детали в зоне A. Траекторию выбирай свободно, при необходимости "
        "можно сделать обход.",
    )
    assert requested_effects(marker_public.instruction) == ["mark"]
    report = validate_task_compatibility(marker_public, allowed_family="tool_use")
    assert report.ok, report.issues
    planned = plan_answer_v1(marker_public)
    assert isinstance(planned, V1Ready)
    assert any(getattr(node, "action", None) == "mark_point" for node in planned.nodes)

    dispense_public = _scenario_public(
        "tool_use",
        "initial",
        "Нанеси материал дозатором в зоне A.",
    )
    assert "dispense" in requested_effects(dispense_public.instruction)
    assert "mark" not in requested_effects(dispense_public.instruction)
    bad = validate_task_compatibility(dispense_public, allowed_family="tool_use")
    assert not bad.ok
    assert any(issue.code == "task_catalog_mismatch" for issue in bad.issues)


def test_composite_mark_and_placement_accepts_ulozhi_and_requires_both_parts() -> None:
    complete = _scenario_public(
        "composite",
        "initial",
        "Сначала вручную замени патрон на маркер, поставь метку в заданной точке "
        "на красной детали в зоне A и подтверди нанесение метки. Затем вручную "
        "установи патрон обратно, захвати деталь и уложи её на свободное место S1.",
    )
    effects = requested_effects(complete.instruction)
    assert "mark" in effects and "transfer" in effects
    report = validate_task_compatibility(complete, allowed_family="composite")
    assert report.ok, report.issues
    assert report.requested_family == "composite"
    planned = plan_answer_v1(complete)
    assert isinstance(planned, V1Ready)
    actions = {getattr(node, "action", None) for node in planned.nodes}
    assert {"mark_point", "transfer", "lower", "release"} <= actions

    only_mark = _scenario_public(
        "composite",
        "initial",
        "Поставь метку на красной детали в зоне A маркером.",
    )
    mark_report = validate_task_compatibility(only_mark, allowed_family="composite")
    assert not mark_report.ok
    assert any("missing ['transfer']" in issue.message for issue in mark_report.issues)

    only_transfer = _scenario_public(
        "composite",
        "initial",
        "Захвати красную деталь и уложи её на свободное место S1.",
    )
    transfer_report = validate_task_compatibility(only_transfer, allowed_family="composite")
    assert not transfer_report.ok
    assert any("missing ['mark']" in issue.message for issue in transfer_report.issues)


def test_negated_actions_and_missing_action_are_not_confirmed() -> None:
    negated_transfer = _scenario_public(
        "tool_use",
        "initial",
        "Не передавай деталь и не укладывай её, только отметь точку маркером.",
    )
    assert "handover" not in requested_effects(negated_transfer.instruction)
    assert "transfer" not in requested_effects(negated_transfer.instruction)
    assert requested_effects(negated_transfer.instruction) == ["mark"]
    assert validate_task_compatibility(negated_transfer, allowed_family="tool_use").ok

    negated_mark = _scenario_public(
        "tool_use",
        "initial",
        "Не отмечай и не наноси метку, просто возьми деталь.",
    )
    assert requested_effects(negated_mark.instruction) == []
    no_effect = validate_task_compatibility(negated_mark, allowed_family="tool_use")
    assert not no_effect.ok
    assert any("does not request a compatible effect" in issue.message for issue in no_effect.issues)

    negated_handover = _scenario_public(
        "handover",
        "initial",
        "Не передавай кубик человеку, только перенеси его в зону H1.",
    )
    assert "handover" not in requested_effects(negated_handover.instruction)
    assert "transfer" in requested_effects(negated_handover.instruction)
    handover_report = validate_task_compatibility(negated_handover, allowed_family="handover")
    assert not handover_report.ok
    assert any(issue.code == "task_catalog_mismatch" for issue in handover_report.issues)


def test_route_claim_uses_word_boundaries_and_still_detects_real_route_claims() -> None:
    public = _scenario_public("tool_use", "initial", "Отметь точку на детали маркером.")
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    assert not any(node.type == "motion" for node in answer.nodes)
    rationale = (
        "Необходимые условия установки не подтверждены; успех подтверждается "
        "mark_confirmed(marker_0)."
    )
    issues = validate_rationale_v1_local(rationale, answer, public)
    assert not any(item["code"] == "route_claim_without_motion" for item in issues)
    assert not any(item["code"] == "missing_success_condition" for item in issues)

    claim = (
        "Робот выполнил обход препятствия; успех подтверждается "
        "mark_confirmed(marker_0)."
    )
    claim_issues = validate_rationale_v1_local(claim, answer, public)
    assert any(item["code"] == "route_claim_without_motion" for item in claim_issues)


def test_already_placed_contrast_scene_has_consistent_zone_occupancy_and_no_repeat() -> None:
    scenario = next(
        item
        for item in build_v1_pilot_scenarios()
        if "contrast_already_placed" in item.patterns
    )
    public = scenario.public
    cube = next(obj for obj in public.scene.objects if obj.id == "cube_1")
    target = cube.zone
    zones = {zone.id: zone for zone in public.scene.zones}
    assert zones[target].occupied is True
    assert zones["A"].occupied is False
    assert zones["C"].occupied is True
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    assert [node.type for node in answer.nodes] == ["success"]
    assert answer.nodes[0].result == f"placed(cube_1,{target})"
    assert validate_graph(answer, public).valid
    trace = SymbolicExecutor(answer, public).run()
    assert trace.terminal == "success"
    assert trace.path == [answer.entry]
    assert not any(
        record.action in {"transfer", "lower", "release"} for record in trace.records
    )
    assert trace.final_state["objects"]["cube_1"]["zone"] == target


def test_zone_occupancy_keeps_source_occupied_when_another_object_remains() -> None:
    from qwen_sg.v1_scenarios import _sync_zone_occupancy_from_objects

    raw = _base_raw()
    raw["scene"]["objects"] = [
        {"id": "cube_1", "type": "cube", "color": "red", "zone": "B", "graspable": True},
        {"id": "cube_2", "type": "cube", "color": "blue", "zone": "A", "graspable": True},
        {"id": "worker", "type": "human", "zone": "C"},
    ]
    raw["scene"]["zones"] = [
        {"id": "A", "occupied": False},
        {"id": "B", "occupied": False},
        {"id": "C", "occupied": False},
    ]
    _sync_zone_occupancy_from_objects(raw)
    zones = {zone["id"]: zone["occupied"] for zone in raw["scene"]["zones"]}
    assert zones == {"A": True, "B": True, "C": True}


def test_generated_scenarios_expose_simulation_conditions_in_inputs_and_messages() -> None:
    scenarios = build_v1_pilot_scenarios()
    transfer_parent = next(
        s for s in scenarios if s.family == "transfer" and s.mode == "initial"
    )
    transfer_continuation = next(
        s
        for s in scenarios
        if s.family == "transfer"
        and s.mode == "replan"
        and s.parent_case_id == transfer_parent.id
    )
    for scenario in (transfer_parent, transfer_continuation):
        facts = scenario.public.requirements.planning_facts
        caps = scenario.public.catalog.planning_capabilities
        assert facts.zero_start_velocity is True
        assert facts.source == "simulation_condition"
        assert caps.configured_pilz_pipeline is True
        assert caps.configured_ompl_pipeline is True
        assert caps.cartesian_limits is True
        assert caps.source == "simulation_condition"

        answer = plan_answer_v1(scenario.public)
        assert isinstance(answer, V1Ready)
        rationale = "Успех подтверждается placed(cube_1,B)."
        fields = _task_fields(scenario.public, scenario)
        messages = [
            render_program(scenario.public),
            render_program_repair(
                scenario.public,
                answer,
                [{"code": "INVALID_OUTCOME", "path": ["edges", 0, "on"], "message": "bad"}],
            ),
            render_program_check(scenario.public, answer),
            render_rationale(scenario.public, answer),
            render_rationale_check(scenario.public, answer, rationale),
            render_task(fields),
            render_task_check(
                fields,
                scenario.public.instruction,
                catalog=scenario.public.catalog.model_dump(mode="json"),
            ),
        ]
        for role_messages in messages:
            user_text = role_messages[1].content
            assert '"configured_pilz_pipeline":true' in user_text
            assert '"configured_ompl_pipeline":true' in user_text
            assert '"cartesian_limits":true' in user_text
            assert '"zero_start_velocity":true' in user_text
            assert '"source":"simulation_condition"' in user_text
            assert "expected_terminal" not in user_text


def test_requirement_facts_scope_unknown_false_and_wrong_section_do_not_confirm() -> None:
    scenario = next(
        s
        for s in build_v1_pilot_scenarios()
        if s.family == "transfer" and s.mode == "initial"
    )
    public = scenario.public
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Ready)
    facts = requirement_facts_from_public(public)
    assert facts is not None
    assert facts["configured_pilz_pipeline"] is True
    assert facts["configured_ompl_pipeline"] is True
    assert facts["cartesian_limits"] is True
    assert facts["zero_start_velocity"] is True

    base_raw = public.public_dict()
    for section, field, value in (
        ("catalog", "configured_pilz_pipeline", False),
        ("catalog", "configured_pilz_pipeline", "unknown"),
        ("catalog", "cartesian_limits", False),
        ("catalog", "cartesian_limits", "unknown"),
        ("requirements", "zero_start_velocity", False),
        ("requirements", "zero_start_velocity", "unknown"),
    ):
        raw = copy.deepcopy(base_raw)
        if section == "catalog":
            raw["catalog"]["planning_capabilities"][field] = value
        else:
            raw["requirements"]["planning_facts"][field] = value
        mutated = parse_v1_public(raw)
        mutated_facts = requirement_facts_from_public(mutated)
        assert mutated_facts[field] == value
        report = validate_graph(answer, mutated)
        assert not report.valid
        assert any(
            issue.code == "UNCONFIRMED_PLANNER_REQUIREMENTS"
            for issue in report.issues
        )

    no_source = copy.deepcopy(base_raw)
    no_source["catalog"]["planning_capabilities"]["source"] = None
    no_source["requirements"]["planning_facts"]["source"] = None
    parsed_no_source = parse_v1_public(no_source)
    no_source_facts = requirement_facts_from_public(parsed_no_source)
    assert no_source_facts["configured_pilz_pipeline"] != True  # noqa: E712
    assert no_source_facts["zero_start_velocity"] != True  # noqa: E712
    assert not validate_graph(answer, parsed_no_source).valid

    legacy_blocks = copy.deepcopy(base_raw)
    for key in (
        "configured_pilz_pipeline",
        "configured_ompl_pipeline",
        "configured_chomp_pipeline",
        "configured_stomp_pipeline",
        "cartesian_limits",
        "source",
    ):
        legacy_blocks["catalog"]["planning_capabilities"].pop(key, None)
    legacy_blocks["requirements"]["planning_facts"].pop("zero_start_velocity", None)
    legacy_blocks["requirements"]["planning_facts"].pop("source", None)
    legacy_public = parse_v1_public(legacy_blocks)
    legacy_facts = requirement_facts_from_public(legacy_public)
    assert legacy_facts["configured_pilz_pipeline"] != True  # noqa: E712
    assert legacy_facts["zero_start_velocity"] != True  # noqa: E712
    assert not validate_graph(answer, legacy_public).valid
    # Old explicit blocks remain round-trippable without inventing new facts.
    assert legacy_public.public_dict() == legacy_blocks

    wrong_scope_caps = copy.deepcopy(base_raw)
    wrong_scope_caps["catalog"]["planning_capabilities"]["zero_start_velocity"] = True
    with pytest.raises(Exception):
        parse_v1_public(wrong_scope_caps)
    wrong_scope_facts = copy.deepcopy(base_raw)
    wrong_scope_facts["requirements"]["planning_facts"]["cartesian_limits"] = True
    with pytest.raises(Exception):
        parse_v1_public(wrong_scope_facts)


def test_missing_pilz_prerequisites_block_instead_of_substituting_detour() -> None:
    scenario = next(
        s
        for s in build_v1_pilot_scenarios()
        if s.family == "transfer" and s.mode == "initial"
    )
    for field in ("configured_pilz_pipeline", "cartesian_limits"):
        raw = scenario.public.public_dict()
        raw["catalog"]["planning_capabilities"][field] = False
        blocked = plan_answer_v1(parse_v1_public(raw))
        assert blocked.status == "blocked", (field, blocked)

    raw = scenario.public.public_dict()
    raw["requirements"]["planning_facts"]["zero_start_velocity"] = False
    blocked = plan_answer_v1(parse_v1_public(raw))
    assert blocked.status == "blocked"


def test_prompt_and_guide_fingerprints_and_definitions_are_updated() -> None:
    assert GUIDE_VERSION == "v1-planner-guide-2"
    assert PROMPT_VERSION == "v1-prompts-7"
    assert v1_planner_guide_hash() != "a728fc2119fee285dcec151f0c84c7ec4f07d8b5e9f79f9049465f17c3a94184"
    assert prompt_set_hash() != "e98df194878b37514e710832727355d01218b9c697dc274d74e785a6a2cc84b2"
    public = next(
        s.public
        for s in build_v1_pilot_scenarios()
        if s.family == "transfer" and s.mode == "initial"
    )
    system = render_program(public)[0].content
    assert "simulation_condition" in system
    assert "configured_pilz_pipeline" in system
    assert "zero_start_velocity" in system
