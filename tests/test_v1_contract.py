from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from qwen_sg.models import AnswerParseError, parse_answer, public_case_from_raw
from qwen_sg.schema import (
    export_v1_schemas,
    v1_all_schemas,
    v1_input_schema,
    v1_result_schema as schema_v1_result,
)
from qwen_sg.v1_catalog import (
    FULL_VOCABULARY,
    PICK_PLACE_VOCABULARY,
    classify_capabilities,
    get_vocabulary,
)
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_models import (
    V1Blocked,
    V1ClarificationRequired,
    V1ParseError,
    V1Private,
    V1PublicCase,
    V1Ready,
    canonical_v1_json,
    load_cube_example,
    parse_v1_answer,
    parse_v1_example,
    parse_v1_public,
    v1_result_schema,
)
from qwen_sg.v1_planner import plan_answer_v1
from qwen_sg.v1_registry import (
    GOAL_TYPES,
    PAIR_REGISTRY,
    V1_PAIR_IDS,
    V1_PAIR_SET,
    compare_v1_pair_set,
    pair_supports_goal_type,
    select_planners,
    validate_motion_contract,
)

ROOT = Path(__file__).resolve().parents[1]
CUBE_JSON = ROOT / "openspec/changes/generate-v1-graphs/examples/cube.json"
ANSWER_SCHEMA = ROOT / "openspec/changes/generate-v1-graphs/schemas/answer.json"


def test_examples_exact_public_and_schema_packaging(tmp_path: Path) -> None:
    raw = json.loads(CUBE_JSON.read_text(encoding="utf-8"))
    example = load_cube_example()
    assert example.initial.public.public_dict() == raw["initial"]["public"]
    assert example.continuation.public.public_dict() == raw["continuation"]["public"]
    assert isinstance(example.initial.answer, V1Ready)
    assert isinstance(example.continuation.answer, V1Ready)
    assert isinstance(parse_v1_example(raw), type(example))
    assert schema_v1_result() == json.loads(ANSWER_SCHEMA.read_text(encoding="utf-8"))
    assert v1_result_schema() == json.loads(ANSWER_SCHEMA.read_text(encoding="utf-8"))
    schemas = v1_all_schemas()
    assert set(schemas) == {"input", "result", "catalog", "example", "private"}
    exported = export_v1_schemas(tmp_path)
    assert (tmp_path / "v1_result.json").is_file()
    assert exported["result"] == schema_v1_result()
    assert v1_input_schema()["title"] == V1PublicCase.model_json_schema()["title"]
    assert V1Private.model_validate(raw["private"]).group_id == "cube-fixture-01"


def test_parse_answer_and_public_case_dispatch_strictly() -> None:
    raw = json.loads(CUBE_JSON.read_text(encoding="utf-8"))
    for section in ("initial", "continuation"):
        answer = parse_answer(
            json.dumps(raw[section]["answer"], ensure_ascii=False)
        )
        assert isinstance(answer, V1Ready)
        public = public_case_from_raw({"public": raw[section]["public"]})
        assert isinstance(public, V1PublicCase)
    blocked = {"version": "v1", "status": "blocked", "reason": "Нет инструмента."}
    clar = {
        "version": "v1",
        "status": "clarification_required",
        "question": "Какой кубик перенести?",
    }
    assert isinstance(parse_v1_answer(json.dumps(blocked)), V1Blocked)
    assert isinstance(parse_v1_answer(json.dumps(clar)), V1ClarificationRequired)
    # Existing sg-1/sg-2 dispatch remains unchanged for bad v1 data.
    for bad in (
        {**blocked, "nodes": []},
        {**clar, "reason": "r"},
        {**raw["initial"]["answer"], "version": "sg-2"},
    ):
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(bad, ensure_ascii=False))


def test_strict_json_rejects_duplicates_nonfinite_coercion_and_progress_shape() -> None:
    raw = json.loads(CUBE_JSON.read_text(encoding="utf-8"))
    answer_text = json.dumps(raw["initial"]["answer"], ensure_ascii=False, separators=(",", ":"))
    with pytest.raises(V1ParseError) as exc:
        parse_v1_answer(
            answer_text.replace('"version":"v1"', '"version":"v1","version":"v1"', 1)
        )
    assert exc.value.code == "DUPLICATE_KEY"
    for token in ("NaN", "Infinity", "-Infinity"):
        bad = copy.deepcopy(raw["initial"]["answer"])
        bad["edges"][0]["priority"] = "__TOKEN__"
        text = json.dumps(bad, ensure_ascii=False).replace('"__TOKEN__"', token)
        with pytest.raises(V1ParseError):
            parse_v1_answer(text)
    bad = copy.deepcopy(raw["initial"]["answer"])
    bad["edges"][0]["priority"] = "1"
    with pytest.raises(V1ParseError):
        parse_v1_answer(json.dumps(bad, ensure_ascii=False))
    bad = copy.deepcopy(raw["initial"]["answer"])
    bad["nodes"][0]["pipeline"] = "unknown_pipeline"
    with pytest.raises(V1ParseError):
        parse_v1_answer(json.dumps(bad, ensure_ascii=False))
    bad = copy.deepcopy(raw["initial"]["answer"])
    bad["nodes"][0]["x"] = 0.2
    with pytest.raises(V1ParseError):
        parse_v1_answer(json.dumps(bad, ensure_ascii=False))
    # progress key forbidden in initial even when null; required for replan.
    initial = copy.deepcopy(raw["initial"]["public"])
    initial["progress"] = None
    with pytest.raises(V1ParseError):
        parse_v1_public(initial)
    replan = copy.deepcopy(raw["continuation"]["public"])
    replan.pop("progress")
    with pytest.raises(V1ParseError):
        parse_v1_public(replan)
    # Unknown public attribute rejected.
    bad_public = copy.deepcopy(raw["initial"]["public"])
    bad_public["hidden_rating"] = 1
    with pytest.raises(V1ParseError):
        parse_v1_public(bad_public)
    # Duplicate keys in public input string.
    pub_text = json.dumps(raw["initial"]["public"], ensure_ascii=False, separators=(",", ":"))
    with pytest.raises(V1ParseError) as exc:
        parse_v1_public(
            pub_text.replace('"mode":"initial"', '"mode":"initial","mode":"initial"', 1)
        )
    assert exc.value.code == "DUPLICATE_KEY"


def test_schema_example_roundtrip_answers_canonical() -> None:
    example = load_cube_example()
    for ans in (example.initial.answer, example.continuation.answer):
        assert isinstance(ans, V1Ready)
        dumped = ans.model_dump(mode="json")
        reparsed = parse_v1_answer(canonical_v1_json(dumped))
        assert canonical_v1_json(reparsed) == canonical_v1_json(ans)
        assert validate_graph(ans, example.initial.public if ans is example.initial.answer else example.continuation.public).valid


def test_registry_exact_31_pairs_and_substitution_detected() -> None:
    assert len(V1_PAIR_IDS) == 31
    assert V1_PAIR_SET == set(V1_PAIR_IDS)
    assert len(PAIR_REGISTRY) == 31
    assert compare_v1_pair_set(V1_PAIR_IDS).exact
    # Old sg-2 OMPL names are intentionally not part of v1.
    for old in ("ompl/Thunder", "ompl/AORRTC", "ompl/Lightning", "ompl/CForest"):
        assert old not in V1_PAIR_SET
    replaced = [p for p in V1_PAIR_IDS if p != "ompl/TRRT"] + ["ompl/Thunder"]
    cmp = compare_v1_pair_set(replaced)
    assert not cmp.exact
    assert cmp.missing == ["ompl/TRRT"]
    assert cmp.unexpected == ["ompl/Thunder"]
    assert cmp.actual_count == 31
    # Case-sensitive ids.
    assert not compare_v1_pair_set([p.lower() for p in V1_PAIR_IDS]).exact


def test_goal_type_matrix_and_negative_combinations() -> None:
    assert pair_supports_goal_type("pilz_industrial_motion_planner/PTP", "pose")[0]
    assert pair_supports_goal_type("pilz_industrial_motion_planner/PTP", "circular")[0] is False
    assert pair_supports_goal_type("pilz_industrial_motion_planner/LIN", "pose")[0]
    assert pair_supports_goal_type("pilz_industrial_motion_planner/LIN", "joints")[0] is False
    assert pair_supports_goal_type("pilz_industrial_motion_planner/SEQUENCE", "sequence")[0]
    assert pair_supports_goal_type("ompl/RRTConnect", "cartesian")[0]
    # relative is not a standalone registry type and needs explicit permission.
    assert pair_supports_goal_type("ompl/RRTConnect", "relative")[0] is False
    assert pair_supports_goal_type(
        "ompl/RRTConnect", "relative", profile_permission_relative=True
    )[0]
    # SEQUENCE requires segments and circular aux_ref; aux_ref forbidden elsewhere.
    issues = validate_motion_contract(
        pair_id="pilz_industrial_motion_planner/SEQUENCE",
        goal_type="sequence",
    )
    assert any(i.code == "SEQUENCE_SEGMENTS_REQUIRED" for i in issues)
    seq_ok = validate_motion_contract(
        pair_id="pilz_industrial_motion_planner/SEQUENCE",
        goal_type="sequence",
        segments=[
            {"motion": "ptp", "goal_type": "joints", "goal_ref": "g", "blend": "stop"},
            {"motion": "lin", "goal_type": "pose", "goal_ref": "p", "blend": "stop"},
        ],
    )
    assert seq_ok == [], seq_ok
    circ = validate_motion_contract(
        pair_id="pilz_industrial_motion_planner/CIRC",
        goal_type="circular",
    )
    assert any(i.code == "CIRC_AUX_REQUIRED" for i in circ)
    assert any(
        i.code == "AUX_REF_FORBIDDEN"
        for i in validate_motion_contract(
            pair_id="ompl/RRTConnect", goal_type="pose", aux_ref="B"
        )
    )
    assert any(
        i.code == "SEGMENTS_FORBIDDEN"
        for i in validate_motion_contract(
            pair_id="pilz_industrial_motion_planner/PTP",
            goal_type="pose",
            segments=[{"motion": "lin", "goal_type": "pose", "goal_ref": "g", "blend": "stop"}],
        )
    )


def test_preference_rules_versioned_union_and_undetermined_count() -> None:
    available = list(V1_PAIR_IDS)
    free = select_planners(
        action="approach", goal_type="pose", available_pairs=available
    )
    assert free.rule_version == "v1-preferences-1"
    assert free.preferred_pairs == ["pilz_industrial_motion_planner/PTP"]
    assert free.preference_determined
    detour = select_planners(
        action="transfer",
        goal_type="pose",
        available_pairs=available,
        detour_required=True,
        preference="fast_feasible_detour",
    )
    assert detour.preferred_pairs == ["ompl/RRTConnect"]
    assert all(not p.startswith("pilz") for p in detour.admissible_pairs)
    cost = select_planners(
        action="transfer",
        goal_type="pose",
        available_pairs=available,
        preference="cost_improvement",
        sufficient_time=True,
        single_query=True,
    )
    assert cost.preferred_pairs == ["ompl/RRTstar"]
    repeated = select_planners(
        action="transfer",
        goal_type="pose",
        available_pairs=available,
        preference="cost_improvement",
        sufficient_time=True,
        repeated_queries=True,
        same_scene=True,
        map_persistence=True,
        expensive_validation_checks=True,
    )
    # All matched rules are equal and unioned after hard filtering.
    assert set(repeated.preferred_pairs) == {
        "ompl/RRTstar",
        "ompl/PRM",
        "ompl/PRMstar",
        "ompl/LazyPRM",
        "ompl/LazyPRMstar",
    }
    assert set(repeated.lazy_planners_highlighted) == {
        "ompl/LazyPRM",
        "ompl/LazyPRMstar",
    }
    assert repeated.rule_sources and all("v1-preferences-1" in src for src in repeated.rule_sources)
    # If all recommended pairs are excluded preference is undetermined.
    only_rrt = select_planners(
        action="approach",
        goal_type="pose",
        available_pairs=["ompl/RRT"],
    )
    assert only_rrt.admissible_pairs == ["ompl/RRT"]
    assert only_rrt.preferred_pairs == []
    assert not only_rrt.preference_determined
    assert "preference_undetermined" in only_rrt.notes


def test_capability_categories_and_base_vocabularies() -> None:
    example = load_cube_example()
    classification = classify_capabilities(example.initial.public)
    assert classification.installed_tools == ["patron"]
    assert "grasp" in classification.installed_capabilities["patron"]
    assert classification.requires_external_decision == []
    assert get_vocabulary("pick-place-1") is PICK_PLACE_VOCABULARY
    assert get_vocabulary("v1-families-1") is FULL_VOCABULARY
    assert "grasp" in PICK_PLACE_VOCABULARY.operations
    assert "servo_start" in FULL_VOCABULARY.operations
    assert FULL_VOCABULARY.operations["configure_controller"].autonomous_execution_allowed is False
    assert FULL_VOCABULARY.operations["direct_stream_command"].kind == "unsupported"
    raw = example.initial.public.public_dict()
    raw["tools"] = []
    raw["robot"]["active_tool"] = None
    public = parse_v1_public(raw)
    assert classify_capabilities(public).installed_tools == []
    answer = plan_answer_v1(public)
    assert isinstance(answer, V1Blocked)
    assert answer.reason == "Нет доступного инструмента для захвата кубика."
