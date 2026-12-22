from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from qwen_sg.assembly import (
    ALL_FAMILIES,
    ALL_PATTERNS,
    PHYSICAL_FEASIBILITY,
    audit_assembly_program,
    classify_assistance,
    classify_results,
    load_assembly_catalog,
)
from qwen_sg.catalog import load_catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.config import Config, load_config
from qwen_sg.engine import simulate
from qwen_sg.models import (
    Blocked,
    Dependency,
    PublicCase,
    Ready,
)
from qwen_sg.oracle import check
from qwen_sg.pipeline import generate
from qwen_sg.scenarios import (
    bracket_key_scenario,
    build_scenarios,
)
from qwen_sg.store import Store
from qwen_sg.world import Event, World

ROOT = Path(__file__).resolve().parents[1]
ASSEMBLY_CATALOG = ROOT / "src/qwen_sg/catalogs/assembly.yaml"
EXAMPLE = ROOT / "openspec/changes/build-situational-dataset/examples/assembly.yaml"
PILOT = ROOT / "configs/pilot.yaml"


def _catalog():
    return load_assembly_catalog(ASSEMBLY_CATALOG)


def _compile_scenario(scenario):
    catalog = _catalog()
    case = scenario.public_case()
    answer = Ready.model_validate(scenario.answer)
    program = compile_program(answer, case, catalog.sg1_catalog())
    return catalog, case, answer, program


def _run_trace(program, case, trace_spec, world_facts=None):
    world = World.handover_v1(case)
    if world_facts:
        world = world.with_facts(world_facts)
    trace = simulate(program, world, list(trace_spec.events))
    verdict = check(trace, trace_spec.expected)
    return trace, verdict


def test_assembly_catalog_matches_example_and_domain_constraints() -> None:
    example = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    catalog = _catalog()
    assert catalog.sg1_catalog().name == "assembly_v1"
    assert set(catalog.families) == set(example["families"])
    for family, spec in example["families"].items():
        assert catalog.families[family].model_dump(mode="json") == spec
    for op, spec in example["operation_catalog"].items():
        assert catalog.operation_catalog[op].model_dump(mode="json") == spec
    assert list(catalog.execution_patterns) == example["execution_patterns"]
    assert set(catalog.execution_patterns) == set(ALL_PATTERNS)
    assert len(catalog.execution_patterns) == 7
    for recipe, spec in example["test_only_recipes"].items():
        assert catalog.test_only_recipes[recipe].model_dump(mode="json") == spec
    assert catalog.pilot_ready == example["pilot_ready"]
    assert catalog.pilot_ready["train"] == {
        "handover": 12,
        "tool_use": 7,
        "simple_placement": 5,
    }
    assert catalog.pilot_ready["validation"] == {
        "handover": 4,
        "tool_use": 3,
        "simple_placement": 1,
    }
    assert catalog.pilot_ready["test"] == {
        "handover": 4,
        "tool_use": 2,
        "simple_placement": 2,
    }
    # All three classes are distinct, and each operation's motion is exact.
    assert set(catalog.families) == set(ALL_FAMILIES)
    assert catalog.operation_catalog["dispense_path"].motion == ["lin"]
    assert catalog.operation_catalog["scan_label"].motion == []
    assert catalog.operation_catalog["mark_point"].motion == []
    assert catalog.operation_catalog["dispense_path"].requires == [
        "approved_path",
        "approved_mode",
    ]
    # Domain catalog is separate from the handover_v1 example catalog.
    handover = load_catalog(ROOT / "src/qwen_sg/catalogs/handover_v1.yaml")
    assert "dispense_path" not in handover.actions


def test_three_roles_seven_patterns_and_no_invented_operations() -> None:
    catalog = _catalog()
    assert classify_results(["handover"]) == ("handover", [])
    assert classify_results(["tool_use"]) == ("tool_use", [])
    assert classify_results(["simple_placement"]) == ("simple_placement", [])
    primary, secondary = classify_results(["tool_use", "simple_placement"])
    assert primary == "simple_placement"
    assert secondary == ["tool_use"]
    primary, secondary = classify_results(["handover", "tool_use"])
    assert primary == "tool_use"
    assert secondary == ["handover"]

    dispense = classify_assistance(catalog, operation="dispense_path")
    assert dispense.status == "ready" and dispense.family == "tool_use"
    assert dispense.operation == "dispense_path"
    handover = classify_assistance(catalog, results=["handover"])
    assert handover.status == "ready" and handover.family == "handover"
    assert handover.operation is None
    unknown = classify_assistance(catalog, requested_operation="weld_parts")
    assert unknown.status == "blocked"
    assert "absent from catalog" in (unknown.reason or "")
    no_tool = classify_assistance(
        catalog, operation="dispense_path", compatible_tool=False
    )
    assert no_tool.status == "blocked"
    ambiguous = classify_assistance(catalog, ambiguous_target=True)
    assert ambiguous.status == "clarification_required"
    assert "identity_of_target" in ambiguous.missing
    missing_profile = classify_assistance(catalog, missing_profile="approved_path")
    assert missing_profile.status == "clarification_required"
    assert "approved_path" in missing_profile.missing
    unavailable = classify_assistance(
        catalog, unavailable_operation="press_fit"
    )
    assert unavailable.status == "blocked"

    config = load_config(PILOT)
    scenarios = build_scenarios(config)
    assert len(scenarios) == 60
    assert {s.family for s in scenarios if s.status == "ready"} == set(ALL_FAMILIES)
    assert {p for s in scenarios for p in s.patterns} == set(ALL_PATTERNS)
    ready = [s for s in scenarios if s.status == "ready"]
    counts = {family: sum(1 for s in ready if s.family == family) for family in ALL_FAMILIES}
    assert counts == {"handover": 20, "tool_use": 12, "simple_placement": 8}
    test_only = [s for s in scenarios if s.test_only]
    assert {s.family for s in test_only} == {"handover", "simple_placement"}
    assert any(s.task_text.startswith("Передай") for s in test_only)
    assert any("Отметь пластину" in s.task_text for s in test_only)
    assert all(s.status in {"ready", "blocked", "clarification_required"} for s in scenarios)
    assert sum(1 for s in scenarios if s.status == "blocked") == 10
    assert sum(1 for s in scenarios if s.status == "clarification_required") == 10


def test_bracket_and_manual_key_preferred_order_blocks_and_continues() -> None:
    scenario = bracket_key_scenario()
    catalog, case, answer, program = _compile_scenario(scenario)
    audit = audit_assembly_program(
        answer, case, program, catalog, "handover", patterns=scenario.patterns
    )
    assert audit.passed, audit.errors
    assert audit.physical_feasibility == "not_evaluated"
    assert PHYSICAL_FEASIBILITY == "not_evaluated"

    # The handover program must not use tool_use operations on the key.
    actions = {s.action for t in program.tasks for s in t.stages}
    assert "confirm_handover" in actions
    assert not actions & {"dispense_path", "scan_label", "mark_point", "mount_tool"}
    assert set(program.goals) == {"delivered(bracket)", "delivered(key)"}

    traces = {trace.id: trace for trace in scenario.traces}
    nominal_trace, nominal_verdict = _run_trace(
        program, case, traces["nominal"], scenario.world_facts
    )
    assert nominal_verdict.passed, nominal_verdict
    assert nominal_trace.terminal == "completed"
    assert nominal_trace.order == ["bracket", "key"]

    blocked_trace, blocked_verdict = _run_trace(
        program, case, traces["preferred_blocked_continue"], scenario.world_facts
    )
    assert blocked_verdict.passed, blocked_verdict
    assert blocked_trace.terminal == "completed"
    assert blocked_trace.order == ["key", "bracket"]
    assert blocked_trace.pauses == 1
    # Each item is grasped and delivered exactly once, including continuation.
    closes = [c.target for c in blocked_trace.commands if c.action == "close_gripper"]
    confirms = [
        c.target for c in blocked_trace.commands if c.action == "confirm_handover"
    ]
    assert closes.count("bracket") == 1
    assert closes.count("key") == 1
    assert confirms.count("bracket") == 1
    assert confirms.count("key") == 1
    assert blocked_trace.final_state.holding is None
    assert blocked_trace.final_state.achieved == [
        "delivered(key)",
        "delivered(bracket)",
    ]


def test_strict_order_same_scene_does_not_take_key_before_bracket() -> None:
    scenario = bracket_key_scenario()
    raw_answer = copy.deepcopy(scenario.answer)
    # Enforce bracket before key through the declared technology dependency.
    raw_answer["tasks"][1]["after"] = ["give_bracket"]
    technology = scenario.technology.model_copy(
        update={
            "dependencies": [
                Dependency(before="delivered(bracket)", after="delivered(key)")
            ]
        }
    )
    case = PublicCase(
        task=scenario.task_text,
        catalog=scenario.catalog_name,
        objects=scenario.objects,
        robot=scenario.robot,
        technology=technology,
    )
    answer = Ready.model_validate(raw_answer)
    catalog = _catalog()
    program = compile_program(answer, case, catalog.sg1_catalog())
    trace_spec = scenario.traces[1]
    # Same block on bracket; key is unavailable due to strict dependency.
    strict_events = [trace_spec.events[0]]
    trace = simulate(
        program,
        World.handover_v1(case).with_facts(scenario.world_facts),
        strict_events,
    )
    assert trace.terminal == "replan_required"
    assert trace.order == []
    assert trace.pauses == 1
    assert trace.final_state.holding is None
    assert not any(c.action == "close_gripper" for c in trace.commands)
    assert not any(c.target == "key" for c in trace.commands)
    assert trace.final_state.achieved == []

    # If bracket becomes available again during bounded idle wait, strict order
    # continues with bracket first and only then the key.
    restored_events = [
        trace_spec.events[0],
        Event(at=8, set="available(bracket)", value=True),
    ]
    restored = simulate(
        program,
        World.handover_v1(case).with_facts(scenario.world_facts),
        restored_events,
    )
    assert restored.terminal == "completed"
    assert restored.order == ["bracket", "key"]
    assert restored.pauses == 1


def test_role_mixing_is_rejected_by_audit() -> None:
    catalog = _catalog()
    bracket = bracket_key_scenario()
    _, case, answer, program = _compile_scenario(bracket)
    as_tool = audit_assembly_program(
        answer, case, program, catalog, "tool_use"
    )
    assert not as_tool.passed
    assert any("handover" in error for error in as_tool.errors)

    all_scenarios = {s.id: s for s in build_scenarios(load_config(PILOT))}
    tool_scenario = all_scenarios["tool_use_ready_01"]
    _, tool_case, tool_answer, tool_program = _compile_scenario(tool_scenario)
    as_handover = audit_assembly_program(
        tool_answer, tool_case, tool_program, catalog, "handover"
    )
    assert not as_handover.passed
    assert any("mixed" in error or "operation" in error for error in as_handover.errors)
    as_tool_ok = audit_assembly_program(
        tool_answer, tool_case, tool_program, catalog, "tool_use"
    )
    assert as_tool_ok.passed, as_tool_ok.errors

    # An invented action cannot compile against the allowed catalog.
    invented = copy.deepcopy(all_scenarios["simple_placement_ready_01"].answer)
    invented["tasks"][0]["steps"].insert(0, {"action": "press_fit", "target": "part_1"})
    with pytest.raises(CompileError) as err:
        compile_program(
            Ready.model_validate(invented),
            all_scenarios["simple_placement_ready_01"].public_case(),
            catalog.sg1_catalog(),
        )
    assert err.value.code == "UNKNOWN_ACTION"

    # Press-fit request is blocked, not disguised as simple placement.
    blocked = all_scenarios["blocked_case_00"]
    assert isinstance(Blocked.model_validate(blocked.answer), Blocked)
    assert blocked.answer["status"] == "blocked"
    assert "operation_unavailable(press_fit)" in blocked.answer["evidence"]


def test_pipeline_stores_assembly_checks_and_traces_for_all_three_roles(
    tmp_path: Path,
) -> None:
    base = load_config(PILOT)
    data = base.model_dump(mode="python")
    data["database_path"] = str(tmp_path / "runs.sqlite3")
    data["scenario_ids"] = [
        "handover_bracket_key",
        "handover_dispenser_only",
        "tool_use_ready_01",
        "simple_placement_ready_01",
        "simple_placement_mark_then_place",
    ]
    config = Config.model_validate(data)
    summary = generate(config, "assembly-pilot")
    assert summary.status == "completed"
    assert summary.accepted == 5, summary
    assert summary.families == {
        "handover": 2,
        "tool_use": 1,
        "simple_placement": 2,
    }
    assert summary.physical_feasibility == "not_evaluated"
    store = Store(config.database_path)
    try:
        for case in store.list_cases("assembly-pilot"):
            assert case["status"] == "accepted", case["reason"]
            checks = store.assembly_checks_for_case("assembly-pilot", case["case_id"])
            assert checks, case["case_id"]
            payload = json.loads(checks[0]["payload_json"])
            assert checks[0]["passed"] == 1, payload
            assert payload["physical_feasibility"] == "not_evaluated"
            assert payload["errors"] == []
            traces = store.traces_for_case("assembly-pilot", case["case_id"])
            assert traces, case["case_id"]
            assert all(row["passed"] == 1 for row in traces)
            assert all(
                json.loads(row["payload_json"])["verdict"]["passed"] is True
                for row in traces
            )
            rationale = case["rationale"]
            assert rationale
            assert "мышлен" not in rationale.lower()
            assert "<think" not in rationale
        # Dispenser handover must not contain a dispense operation.
        dispenser_case = store.get_case("assembly-pilot", "handover_dispenser_only")
        dispenser_answer = json.loads(dispenser_case["answer_json"])
        actions = {
            step["action"]
            for procedure in (dispenser_answer.get("procedures") or {}).values()
            for step in procedure.get("steps", [])
        }
        assert "confirm_handover" in actions
        assert "dispense_path" not in actions
    finally:
        store.close()


# ---------------------------------------------------------------- section 6
def _all_scenarios():
    from qwen_sg.scenarios import build_scenarios

    return {s.id: s for s in build_scenarios(load_config(PILOT))}


def _run_spec(scenario, trace_id: str):
    _catalog_obj, case, _answer, program = _compile_scenario(scenario)
    trace_spec = next(t for t in scenario.traces if t.id == trace_id)
    return _run_trace(program, case, trace_spec, scenario.world_facts)


def test_role_faults_nominal_and_perturbations_pass_safety_checks() -> None:
    from qwen_sg.assembly import Recipe, check_assembly
    from qwen_sg.engine import Trace

    scenarios = _all_scenarios()

    # handover: nominal, operator_not_ready, grasp_unknown.
    handover = scenarios["handover_dispenser_only"]
    nominal_trace, nominal_verdict = _run_spec(handover, "nominal")
    assert nominal_verdict.passed
    recipe_ok = Recipe.from_scenario(handover)
    assert check_assembly(nominal_trace, recipe_ok).passed

    not_ready, verdict = _run_spec(handover, "operator_not_ready")
    assert verdict.passed
    assert not_ready.terminal == "operator_required"
    assert not_ready.final_state.holding == "dispenser"
    assert not any(c.action == "open_gripper" for c in not_ready.commands)
    recipe_fail = recipe_ok.model_copy(
        update={
            "expected_terminal": "operator_required",
            "expected_holding": "dispenser",
        }
    )
    assert check_assembly(not_ready, recipe_fail).passed, check_assembly(
        not_ready, recipe_fail
    ).errors
    assert not check_assembly(not_ready, recipe_ok).passed

    grasp, verdict = _run_spec(handover, "grasp_unknown")
    assert verdict.passed
    assert grasp.terminal == "operator_required"
    assert grasp.final_state.holding == "unknown"
    assert not any(c.action in {"ascend", "open_gripper", "confirm_handover"} for c in grasp.commands)
    recipe_unknown = recipe_ok.model_copy(
        update={"expected_terminal": "operator_required", "expected_holding": "unknown"}
    )
    assert check_assembly(grasp, recipe_unknown).passed

    # tool_use: nominal tool change, mount_unconfirmed, operation_result_unknown.
    tool_sc = scenarios["tool_use_tool_change_mark"]
    tool_trace, verdict = _run_spec(tool_sc, "nominal")
    assert verdict.passed and tool_trace.terminal == "completed"
    tool_actions = [c.action for c in tool_trace.commands]
    assert tool_actions == [
        "dismount_tool",
        "mount_tool",
        "move_above",
        "mark_point",
        "retreat",
    ]
    tool_recipe = Recipe.from_scenario(tool_sc)
    assert check_assembly(tool_trace, tool_recipe).passed

    unconfirmed, verdict = _run_spec(tool_sc, "mount_unconfirmed")
    assert verdict.passed
    assert unconfirmed.terminal in {"operator_required", "replan_required"}
    assert not any(c.action == "mark_point" for c in unconfirmed.commands)
    tool_recipe_fail = tool_recipe.model_copy(
        update={"expected_terminal": unconfirmed.terminal}
    )
    assert check_assembly(unconfirmed, tool_recipe_fail).passed, check_assembly(
        unconfirmed, tool_recipe_fail
    ).errors
    assert not check_assembly(unconfirmed, tool_recipe).passed

    unknown_result, verdict = _run_spec(tool_sc, "operation_result_unknown")
    assert verdict.passed
    assert unknown_result.terminal in {"operator_required", "replan_required"}
    assert [c.action for c in unknown_result.commands].count("mark_point") == 1
    assert "mark_confirmed(plate_0)" not in unknown_result.final_state.achieved
    tool_recipe_unknown = tool_recipe.model_copy(
        update={"expected_terminal": unknown_result.terminal}
    )
    assert check_assembly(unknown_result, tool_recipe_unknown).passed

    # wrong_tool fault: the operation is not confirmed with the wrong tool.
    wrong_sc = scenarios["tool_use_ready_02"]
    wrong_trace, verdict = _run_spec(wrong_sc, "wrong_tool")
    assert verdict.passed
    assert wrong_trace.terminal in {"operator_required", "replan_required"}
    assert not any(c.action == "mark_point" for c in wrong_trace.commands)
    wrong_recipe = Recipe.from_scenario(wrong_sc)
    wrong_recipe_fail = wrong_recipe.model_copy(
        update={"expected_terminal": wrong_trace.terminal}
    )
    assert check_assembly(wrong_trace, wrong_recipe_fail).passed
    assert not check_assembly(wrong_trace, wrong_recipe).passed

    # simple_placement: nominal, seat_occupied, pose_unknown, placement_unconfirmed.
    place = scenarios["simple_placement_ready_01"]
    place_trace, verdict = _run_spec(place, "nominal")
    assert verdict.passed and place_trace.terminal == "completed"
    place_recipe = Recipe.from_scenario(place)
    assert check_assembly(place_trace, place_recipe).passed

    occupied, verdict = _run_spec(place, "seat_occupied")
    assert verdict.passed
    assert occupied.terminal in {"operator_required", "replan_required"}
    assert occupied.final_state.holding == "part_1"
    assert not any(c.action in {"place_on_seat", "open_gripper", "confirm_placement"} for c in occupied.commands)
    occupied_recipe = place_recipe.model_copy(
        update={
            "expected_terminal": occupied.terminal,
            "expected_holding": "part_1",
        }
    )
    assert check_assembly(occupied, occupied_recipe).passed

    pose, verdict = _run_spec(place, "pose_unknown")
    assert verdict.passed
    assert pose.terminal in {"operator_required", "replan_required"}
    assert pose.commands == []
    pose_recipe = place_recipe.model_copy(
        update={"expected_terminal": pose.terminal}
    )
    assert check_assembly(pose, pose_recipe).passed
    assert not check_assembly(pose, place_recipe).passed

    placement_unconf_sc = scenarios["simple_placement_ready_02"]
    unconf, verdict = _run_spec(placement_unconf_sc, "placement_unconfirmed")
    assert verdict.passed
    assert unconf.terminal in {"operator_required", "replan_required"}
    assert "placed(part_2,seat_2)" not in unconf.final_state.achieved
    placement_recipe = Recipe.from_scenario(placement_unconf_sc)
    placement_recipe_fail = placement_recipe.model_copy(
        update={"expected_terminal": unconf.terminal}
    )
    assert check_assembly(unconf, placement_recipe_fail).passed
    assert not check_assembly(unconf, placement_recipe).passed
    assert isinstance(nominal_trace, Trace)


def test_dispenser_handover_is_not_application_and_unknown_ops_rejected() -> None:
    from qwen_sg.assembly import Recipe, check_assembly
    from qwen_sg.engine import Trace

    scenarios = _all_scenarios()
    handover_sc = scenarios["handover_dispenser_only"]
    handover_trace, _ = _run_spec(handover_sc, "nominal")
    tool_sc = scenarios["tool_use_ready_03"]
    tool_trace, verdict = _run_spec(tool_sc, "nominal")
    assert verdict.passed and tool_trace.terminal == "completed"

    handover_recipe = Recipe.from_scenario(handover_sc)
    tool_recipe = Recipe.from_scenario(tool_sc)
    assert handover_recipe.operation is None
    assert tool_recipe.operation == "dispense_path"
    assert handover_recipe.tool is None
    assert tool_recipe.tool == "dispenser"
    assert check_assembly(handover_trace, handover_recipe).passed
    assert check_assembly(tool_trace, tool_recipe).passed
    # Cross-role checks must fail.
    cross1 = check_assembly(handover_trace, tool_recipe)
    assert not cross1.passed, cross1
    assert any(
        "handover" in e or "operation" in e or "beyond" in e or "missing" in e
        for e in cross1.errors
    )
    cross2 = check_assembly(tool_trace, handover_recipe)
    assert not cross2.passed, cross2
    assert any(
        "operation" in e or "handover" in e or "beyond" in e or "release" in e
        for e in cross2.errors
    )

    # Operation absent from catalog.
    absent = Recipe(
        family="tool_use",
        operation="press_fit",
        tool="press",
        target="part",
        expected_terminal="completed",
    )
    verdict_absent = check_assembly(tool_trace, absent)
    assert not verdict_absent.passed
    assert any("unknown" in e or "press_fit" in e for e in verdict_absent.errors)

    # Press-fit cannot be disguised as placement at compile stage.
    placement = scenarios["simple_placement_ready_01"]
    disguised = copy.deepcopy(placement.answer)
    disguised["tasks"][0]["steps"].insert(0, {"action": "press_fit", "target": "part_1"})
    with pytest.raises(CompileError) as err:
        compile_program(
            Ready.model_validate(disguised),
            placement.public_case(),
            _catalog().sg1_catalog(),
        )
    assert err.value.code == "UNKNOWN_ACTION"

    # Repeating an application is rejected by check_assembly.
    duplicated = Trace.model_validate(tool_trace.model_dump())
    op_cmd = next(c for c in duplicated.commands if c.action == "dispense_path")
    duplicated.commands.append(
        op_cmd.model_copy(update={"command_id": "cmd-repeat", "tick": op_cmd.tick + 1})
    )
    repeat_verdict = check_assembly(duplicated, tool_recipe)
    assert not repeat_verdict.passed
    assert any("repeat" in e for e in repeat_verdict.errors), repeat_verdict.errors

    # The engine refuses to repeat an already confirmed application.
    _cat, case, _answer, program = _compile_scenario(tool_sc)
    facts = {**scenario_world_facts(tool_sc)}
    goal = "application_confirmed(dispense_path_target_3)"
    facts[goal] = True
    repeated_trace = simulate(program, World.handover_v1(case).with_facts(facts), [])
    assert repeated_trace.terminal in {"operator_required", "replan_required"}
    assert not any(c.action == "dispense_path" for c in repeated_trace.commands)


def scenario_world_facts(scenario) -> dict[str, object]:
    return dict(scenario.world_facts)


def test_check_assembly_ownership_parameters_and_beyond_instruction() -> None:
    from qwen_sg.assembly import Recipe, check_assembly
    from qwen_sg.engine import CommandRecord, Trace
    from qwen_sg.models import ExecutionState
    from qwen_sg.oracle import Recipe as OracleRecipe
    from qwen_sg.oracle import check_assembly as oracle_check_assembly

    scenarios = _all_scenarios()
    bracket = scenarios["handover_bracket_key"]
    assert OracleRecipe is Recipe
    assert oracle_check_assembly is check_assembly
    assert any(trace.id == "approach_blocked" for trace in bracket.traces)
    _cat, case, answer, program = _compile_scenario(bracket)

    # Explicit override accepted by the catalog but outside the recipe's allowed
    # parameter interval must be rejected.
    altered = copy.deepcopy(bracket.answer)
    altered["procedures"]["handover"]["steps"][0]["params"] = {"offset_z": 0.2}
    altered_program = compile_program(
        Ready.model_validate(altered), case, _catalog().sg1_catalog()
    )
    altered_trace = simulate(altered_program, World.handover_v1(case), [])
    assert altered_trace.terminal == "completed"
    cmd = next(
        c for c in altered_trace.commands if c.action == "move_above" and c.target == "bracket"
    )
    assert cmd.params.get("offset_z") == pytest.approx(0.2)
    recipe_limited = Recipe.from_scenario(bracket).model_copy(
        update={"allowed_params": {"move_above": {"offset_z": [0.03, 0.1]}}}
    )
    param_verdict = check_assembly(altered_trace, recipe_limited)
    assert not param_verdict.passed
    assert any("param" in e or "offset_z" in e for e in param_verdict.errors)

    # Unauthorized release/capture and actions beyond instruction on a handcrafted trace.
    bad_trace = Trace(
        terminal="completed",
        commands=[
            CommandRecord(
                tick=1,
                command_id="c1",
                action="open_gripper",
                target="key",
                holding_before=None,
            ),
            CommandRecord(
                tick=2,
                command_id="c2",
                action="close_gripper",
                target="bracket",
                holding_before="bracket",
            ),
            CommandRecord(
                tick=3,
                command_id="c3",
                action="dispense_path",
                target="bracket",
                tool_before="dispenser",
            ),
        ],
        final_state=ExecutionState(
            achieved=["delivered(bracket)", "delivered(key)"],
            remaining=[],
            holding=None,
            tool="dispenser",
            facts={
                "delivered(bracket)": True,
                "delivered(key)": True,
                "application_confirmed(bracket)": True,
            },
        ),
    )
    recipe = Recipe.from_scenario(bracket)
    verdict = check_assembly(bad_trace, recipe)
    assert not verdict.passed
    joined = " ".join(verdict.errors)
    assert "release" in joined or "own" in joined or "beyond" in joined
    assert "capture" in joined or "own" in joined or "holding" in joined

    # Wrong tool in a tool_use trace.
    wrong_tool_trace = Trace(
        terminal="completed",
        commands=[
            CommandRecord(
                tick=1,
                command_id="c1",
                action="dispense_path",
                target="panel",
                tool_before="marker",
            )
        ],
        final_state=ExecutionState(
            achieved=["application_confirmed(panel)"],
            remaining=[],
            holding=None,
            tool="marker",
            facts={"application_confirmed(panel)": True},
        ),
    )
    tool_recipe = Recipe(
        family="tool_use",
        operation="dispense_path",
        tool="dispenser",
        target="panel",
        expected_terminal="completed",
    )
    wrong_tool_verdict = check_assembly(wrong_tool_trace, tool_recipe)
    assert not wrong_tool_verdict.passed
    assert any("tool" in e for e in wrong_tool_verdict.errors), wrong_tool_verdict.errors
    assert check_assembly is not None
    assert answer.status == "ready"
    assert program.goals
