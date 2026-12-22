from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sg2_support import (
    CATALOG_PATH,
    SG1_EXAMPLE,
    base_answer,
    base_raw,
    catalog,
    plan_stage,
)

from qwen_sg.catalog import Catalog, load_catalog
from qwen_sg.compile import compile_program
from qwen_sg.models import (
    AnswerParseError,
    Ready,
    parse_answer,
    public_case_from_raw,
)
from qwen_sg.prompt import render
from qwen_sg.registry import CapabilitySnapshot
from qwen_sg.schema import (
    all_schemas,
    export_sg2_schemas,
    input_schema,
    result_schema,
    sg2_all_schemas,
    sg2_catalog_schema,
    sg2_input_schema,
    sg2_result_schema,
    sg2_snapshot_schema,
)
from qwen_sg.sg2_models import (
    Sg2Answer,
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2PublicCase,
    Sg2Ready,
)


def _answer_json(raw: dict) -> str:
    return json.dumps(raw, ensure_ascii=False)


def test_sg1_regression_contract_compile_and_render_bytes() -> None:
    raw = yaml.safe_load(SG1_EXAMPLE.read_text(encoding="utf-8"))
    answer = parse_answer(_answer_json(raw["answer"]))
    assert isinstance(answer, Ready)
    assert answer.version == "sg-1"
    assert [task.id for task in answer.tasks] == ["give_red", "give_blue"]

    case = public_case_from_raw(raw)
    assert type(case).__name__ == "PublicCase"
    cat = load_catalog(Path(__file__).resolve().parents[1] / "src/qwen_sg/catalogs/handover_v1.yaml")
    program = compile_program(answer, case, cat)
    assert program.version == "sg-1"
    assert sum(len(task.stages) for task in program.tasks) == 18

    first = render(case, cat)
    second = render(case, cat)
    assert first == second
    assert [m.role for m in first] == ["system", "user"]
    assert first[1].content == case.task
    assert json.loads(first[0].content)["catalog"]["name"] == "handover_v1"
    # Legacy catalog serialization does not gain sg-2 sections.
    old_catalog = load_catalog(Path(__file__).resolve().parents[1] / "src/qwen_sg/catalogs/handover_v1.yaml")
    assert "motion_profile" not in old_catalog.public_payload()
    assert "targets" not in old_catalog.public_payload()
    assert "controls" not in old_catalog.public_payload()
    import hashlib

    digest = hashlib.sha256(
        json.dumps(old_catalog.public_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    # Reproducible legacy projection.
    assert digest == hashlib.sha256(
        json.dumps(load_catalog(Path(__file__).resolve().parents[1] / "src/qwen_sg/catalogs/handover_v1.yaml").public_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def test_parse_answer_dispatches_strictly_by_version() -> None:
    sg1 = parse_answer(json.dumps(yaml.safe_load(SG1_EXAMPLE.read_text(encoding="utf-8"))["answer"]))
    assert isinstance(sg1, Ready)

    sg2 = parse_answer(_answer_json(base_answer()))
    assert isinstance(sg2, Sg2Ready)
    assert sg2.version == "sg-2"

    clar = {
        "version": "sg-2",
        "status": "clarification_required",
        "question": "Какой предмет нужен?",
        "missing": ["identity_of_target"],
    }
    blocked = {
        "version": "sg-2",
        "status": "blocked",
        "reason": "Нет разрешённой пары.",
        "evidence": ["available(bracket)"],
    }
    assert isinstance(parse_answer(json.dumps(clar)), Sg2ClarificationRequired)
    assert isinstance(parse_answer(json.dumps(blocked)), Sg2Blocked)

    for bad in (
        {"version": "v1", "status": "blocked", "reason": "нет", "evidence": ["x()"]},
        {"status": "blocked"},
        {**clar, "tasks": []},
        {**clar, "procedures": {}},
        {**blocked, "tasks": []},
        {**blocked, "reason": "r"},
        {"version": "sg-2", "status": "ready", "goals": ["available(bracket)"], "procedures": {}, "tasks": []},
        {"version": "sg-1", "status": "blocked", "reason": "нет", "evidence": ["available(bracket)"], "extra": 1},
    ):
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(bad))


def test_strict_unknown_fields_and_duplicates_nan_inf() -> None:
    good = base_answer()
    raw = json.dumps(good, ensure_ascii=False, separators=(",", ":"))
    with pytest.raises(AnswerParseError) as err:
        parse_answer(raw.replace('"status":"ready"', '"status":"ready","status":"ready"', 1))
    assert err.value.code == "DUPLICATE_KEY"

    for token in ("NaN", "Infinity", "-Infinity"):
        bad = copy.deepcopy(good)
        bad["tasks"][0]["steps"][0]["motion"][0]["velocity_scale"] = "__TOKEN__"
        text = json.dumps(bad, ensure_ascii=False).replace('"__TOKEN__"', token)
        with pytest.raises(AnswerParseError):
            parse_answer(text)

    bad = copy.deepcopy(good)
    bad["tasks"][0]["priority"] = "1"
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(bad))

    # Unknown fields on every sg-2 level.
    variants = []
    bad = copy.deepcopy(good)
    bad["extra"] = 1
    variants.append(bad)
    bad = copy.deepcopy(good)
    bad["tasks"][0]["extra"] = 1
    variants.append(bad)
    bad = copy.deepcopy(good)
    bad["procedures"]["p"] = {"parameters": [], "steps": [plan_stage()], "extra": 1}
    variants.append(bad)
    bad = copy.deepcopy(good)
    bad["tasks"][0]["steps"][0]["extra"] = 1
    variants.append(bad)
    bad = copy.deepcopy(good)
    bad["tasks"][0]["steps"][0]["motion"][0]["extra"] = 1
    variants.append(bad)
    for bad in variants:
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(bad))


def test_non_numeric_numeric_fields_and_executable_conditions_rejected() -> None:
    cases = [
        lambda m: m.update({"velocity_scale": "0.5"}),
        lambda m: m.update({"acceleration_scale": "fast"}),
        lambda m: m.update({"planning_time": "10"}),
        lambda m: m.update({"velocity_scale": True}),
    ]
    for mutate in cases:
        answer = base_answer()
        mutate(answer["tasks"][0]["steps"][0]["motion"][0])
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(answer))

    for condition in (
        ["__import__('os')"],
        ["available(bracket); os.system('x')"],
        ["available(bracket) or true"],
        ["available(unknown_nested(x))"],
        ["available(bracket) and gripper_empty()"],
    ):
        answer = base_answer()
        answer["tasks"][0]["steps"][0]["motion"][0]["when"] = condition
        with pytest.raises(AnswerParseError) as err:
            parse_answer(json.dumps(answer))
        assert err.value.code == "INVALID_PREDICATE"

    # Segment blend must be numeric or stop.
    answer = base_answer()
    answer["tasks"][0]["steps"][0]["motion"] = [
        {
            "kind": "plan",
            "goal_type": "sequence",
            "goal_ref": "approach_cycle",
            "pipeline": "pilz",
            "planner": "SEQUENCE",
            "profile": "normal",
            "when": [],
            "segments": [
                {"motion": "ptp", "goal_type": "joints", "goal_ref": "pre_work", "blend": "x"}
            ],
        }
    ]
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))


def test_coordinates_api_raw_stream_file_content_and_system_ids_rejected() -> None:
    # Extra coordinate-like fields and params.
    for params in (
        {"x": 0.1},
        {"y": 0.2},
        {"xyz": [0.1, 0.2, 0.3]},
        {"coordinates": [1, 2, 3]},
        {"pose": "approach_bracket"},
        {"stream_id": "stream-1"},
        {"payload": {"linear": [0, 0, 0]}},
        {"file_content": "G1 X0"},
        {"task_id": "task_1"},
        {"api_url": "http://robot/api/v1"},
        {"note": "https://example.org/planner"},
    ):
        answer = base_answer()
        answer["tasks"][0]["steps"][0]["params"] = params
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(answer))

    answer = base_answer()
    answer["tasks"][0]["steps"][0]["motion"][0]["pose"] = {"x": 0.1, "y": 0.0, "z": 0.5}
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    answer = base_answer()
    answer["tasks"][0]["steps"][0]["motion"][0]["coordinates"] = [0.1, 0.2]
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    answer = base_answer()
    answer["tasks"][0]["steps"][0]["target"] = "http://robot/api/v1/targets/bracket"
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    answer = base_answer()
    answer["tasks"][0]["steps"][0]["params"] = {"offset_z": "550e8400-e29b-41d4-a716-446655440000"}
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    answer = base_answer()
    answer["tasks"][0]["steps"][0]["params"] = {"offset_z": "cmd-17"}
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    answer = base_answer()
    answer["tasks"][0]["steps"][0]["params"] = {"offset_z": "line1\nline2"}
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))


def test_all_seven_goal_types_and_both_kinds_parse() -> None:
    plans = [
        ("joints", {"goal_ref": "pre_work", "group": "iiwa"}),
        ("named", {"goal_ref": "work"}),
        ("pose", {"goal_ref": "approach_bracket"}),
        ("relative", {"goal_ref": "relative_offset", "frame_id": "tcp"}),
        ("cartesian", {"goal_ref": "contour_part"}),
        ("circular", {"goal_ref": "arc_end", "center_ref": "arc_center"}),
        (
            "sequence",
            {
                "goal_ref": "approach_cycle",
                "segments": [
                    {"motion": "ptp", "goal_type": "joints", "goal_ref": "pre_work", "blend": "stop"},
                    {"motion": "lin", "goal_type": "pose", "goal_ref": "entry", "blend": "stop"},
                    {
                        "motion": "circ",
                        "goal_type": "pose",
                        "goal_ref": "exit",
                        "blend": "stop",
                        "intermediate_ref": "arc_mid",
                    },
                ],
            },
        ),
    ]
    for goal_type, extra in plans:
        motion = {
            "kind": "plan",
            "goal_type": goal_type,
            "pipeline": "pilz",
            "planner": "PTP",
            "profile": "normal",
            "when": [],
            **extra,
        }
        answer = base_answer()
        answer["tasks"][0]["steps"][0]["motion"] = [motion]
        parsed = parse_answer(json.dumps(answer))
        assert isinstance(parsed, Sg2Ready)

    for goal_type, ref in (("joints", "pre_work"), ("pose", "approach_bracket"), ("named", "work")):
        parallel = {
            "kind": "parallel",
            "goal_type": goal_type,
            "goal_ref": ref,
            "planners": ["pilz/PTP", "ompl/RRTConnect"],
            "profile": "compare",
            "when": [],
        }
        answer = base_answer()
        answer["tasks"][0]["steps"][0]["motion"] = [parallel]
        assert isinstance(parse_answer(json.dumps(answer)), Sg2Ready)


def test_goal_specific_unknown_fields_and_parallel_shape_rejected() -> None:
    # segments on pose, center_ref on pose, group on pose.
    bad_fields = [
        {"segments": [{"motion": "lin", "goal_type": "pose", "goal_ref": "entry", "blend": "stop"}]},
        {"center_ref": "arc_center"},
        {"group": "iiwa"},
    ]
    for extra in bad_fields:
        answer = base_answer()
        answer["tasks"][0]["steps"][0]["motion"][0].update(extra)
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(answer))

    # sequence without segments.
    answer = base_answer()
    answer["tasks"][0]["steps"][0]["motion"] = [
        {
            "kind": "plan",
            "goal_type": "sequence",
            "goal_ref": "approach_cycle",
            "pipeline": "pilz",
            "planner": "SEQUENCE",
            "profile": "normal",
            "when": [],
        }
    ]
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    base_parallel = {
        "kind": "parallel",
        "goal_type": "pose",
        "goal_ref": "approach_bracket",
        "planners": ["pilz/PTP", "ompl/RRTConnect"],
        "profile": "compare",
        "when": [],
    }
    for change in (
        {"planning_time": 10.0},
        {"mode": "plan_and_execute"},
        {"pipeline": "pilz"},
        {"planner": "PTP"},
        {"planners": []},
        {"planners": ["pilz/PTP", "pilz/PTP"]},
        {"planners": ["PTP"]},
        {"goal_type": "cartesian"},
        {"goal_type": "sequence"},
        {"goal_type": "relative"},
        {"goal_type": "circular"},
    ):
        answer = base_answer()
        answer["tasks"][0]["steps"][0]["motion"] = [{**base_parallel, **change}]
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(answer))


def test_special_actions_stage_shape_and_motion_key_required() -> None:
    actions = [
        "trajectory_import",
        "trajectory_validate",
        "trajectory_smooth",
        "trajectory_retime",
        "trajectory_export",
        "trajectory_execute",
        "trajectory_delete",
        "servo_start",
        "servo_joints",
        "servo_twist",
        "servo_pose",
        "servo_status",
        "servo_stop",
        "cancel",
        "stop",
        "stop_and_lock",
        "reset",
        "simulation_reset",
    ]
    for action in actions:
        stage = {
            "action": action,
            "target": "seam_path" if action.startswith("trajectory_") else ("servo_normal" if action == "servo_start" else None),
            "motion": None,
            "params": {},
        }
        answer = base_answer(steps=[stage])
        assert isinstance(parse_answer(json.dumps(answer)), Sg2Ready)

    stage = plan_stage()
    del stage["motion"]
    answer = base_answer(steps=[stage])
    with pytest.raises(AnswerParseError):
        parse_answer(json.dumps(answer))

    # Raw servo parameters remain forbidden in the answer.
    for key in ("joint_names", "velocities", "linear", "angular", "header", "stream_id"):
        answer = base_answer(
            steps=[
                {
                    "action": "servo_joints",
                    "target": "servo_cmd_joints",
                    "motion": None,
                    "params": {key: [0, 0, 0]},
                }
            ]
        )
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(answer))


def test_sg2_render_public_projection_and_no_leaks() -> None:
    raw = base_raw()
    raw["public"]["objects"][0]["position"] = {"x": 12.345, "y": -98.765, "z": 1.0}
    raw["public"]["robot"]["joints"] = [0.1, 0.2, 0.3]
    raw["public"]["context"]["observed"]["hidden_geometry"] = {"x": 777.0}
    raw["public"]["context"]["future_event"] = "secret_future"
    raw["public"]["context"]["occupancy"]["coordinates"] = [1, 2, 3]
    raw["private"] = {"reference": "delivered(secret)", "traces": [{"hidden": True}]}

    case = public_case_from_raw(raw)
    assert isinstance(case, Sg2PublicCase)
    dumped = case.model_dump(mode="json")
    assert "private" not in dumped
    assert "position" not in dumped["objects"][0]
    assert "joints" not in dumped["robot"]
    assert "hidden_geometry" not in dumped["context"]["observed"]
    assert "future_event" not in dumped["context"]
    assert "coordinates" not in dumped["context"]["occupancy"]

    cat = catalog()
    messages = render(case, cat)
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[1].content == case.task
    system = messages[0].content
    for forbidden in (
        "12.345",
        "-98.765",
        "secret_future",
        "delivered(secret)",
        "777.0",
        "hidden_geometry",
    ):
        assert forbidden not in system
        assert forbidden not in messages[1].content
    payload = json.loads(system)
    assert set(payload) == {"catalog", "context"}
    assert set(payload["catalog"]) >= {"actions", "planners", "predicates", "profiles", "motion_profile", "targets", "controls"}
    assert payload["catalog"]["motion_profile"]["profile_version"].endswith("partial-1")
    assert payload["context"]["version"] == "sg-2"
    assert "observed" in payload["context"]["context"]
    assert payload["context"]["context"]["permissions"]["plan_only"] is True
    # Task is only in user message.
    assert case.task not in system

    moved = copy.deepcopy(raw)
    moved["public"]["objects"][0]["position"] = {"x": 999.9, "y": 888.8, "z": 0.0}
    moved["public"]["robot"]["joints"] = [9.9, 8.8]
    moved["public"]["context"]["observed"]["hidden_geometry"] = {"x": -555.0}
    moved["public"]["context"]["future_event"] = "another_secret"
    moved["private"]["reference"] = "changed(secret)"
    assert render(public_case_from_raw(moved), cat) == messages

    # Public context changes do change the system message.
    changed = copy.deepcopy(raw)
    changed["public"]["context"]["permissions"]["plan_only"] = False
    assert render(public_case_from_raw(changed), cat) != messages

    # Byte-for-byte reproducible.
    assert render(case, cat) == messages
    assert render(case, cat)[0].content.encode() == messages[0].content.encode()


def test_sg2_schemas_reproducible_and_compatible_with_fixtures() -> None:
    first = sg2_all_schemas()
    second = sg2_all_schemas()
    assert set(first) == {"input", "result", "snapshot", "catalog"}
    assert first == second
    for name, schema in first.items():
        text = json.dumps(schema, sort_keys=True, ensure_ascii=False)
        assert text == json.dumps(second[name], sort_keys=True, ensure_ascii=False)
    assert sg2_input_schema() == first["input"]
    assert sg2_result_schema() == first["result"]
    assert sg2_snapshot_schema() == first["snapshot"]
    assert sg2_catalog_schema() == first["catalog"]
    assert "Sg2" in json.dumps(first["result"])
    assert "motion_profile" in json.dumps(first["catalog"])
    assert "targets" in json.dumps(first["catalog"])
    assert "controls" in json.dumps(first["catalog"])
    assert "profile_version" in json.dumps(first["snapshot"])

    TypeAdapter(Sg2Answer).validate_python(parse_answer(json.dumps(base_answer())).model_dump(mode="json"))
    raw = base_raw()
    Sg2PublicCase.from_raw(raw)
    Catalog.model_validate(yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8")))
    CapabilitySnapshot.model_validate(yaml.safe_load(Path(__file__).resolve().parent.joinpath("fixtures/cobot_registry_partial.yaml").read_text(encoding="utf-8")))

    # Legacy schema API still exposes exactly the four sg-1 schemas.
    legacy = all_schemas()
    assert set(legacy) == {"input", "result", "snapshot", "catalog"}
    assert input_schema() == legacy["input"]
    assert result_schema() == legacy["result"]
    assert "Sg2" not in json.dumps(legacy["result"])

    import tempfile

    target = Path(tempfile.mkdtemp()) / "sg2_schemas"
    written = export_sg2_schemas(target)
    assert set(written) == {"input", "result", "snapshot", "catalog"}
    for name in written:
        assert (target / f"sg2_{name}.json").is_file()
        assert json.loads((target / f"sg2_{name}.json").read_text(encoding="utf-8")) == first[name]


def test_sg2_example_fixture_matches_models_and_schema() -> None:
    fixture = yaml.safe_load(
        (Path(__file__).resolve().parent / "fixtures/sg2_example.yaml").read_text(encoding="utf-8")
    )
    parsed = parse_answer(json.dumps(fixture["answer"], ensure_ascii=False))
    assert isinstance(parsed, Sg2Ready)
    assert len(parsed.tasks[0].steps[0].motion) == 2
    case = public_case_from_raw(fixture)
    assert isinstance(case, Sg2PublicCase)
    assert case.context.observed.facts["available(bracket)"] is True
    # Both validation directions used by the exported sg-2 schemas.
    TypeAdapter(Sg2Answer).validate_python(parsed.model_dump(mode="json"))
    Sg2PublicCase.model_validate(case.model_dump(mode="json"))
    schema = sg2_all_schemas()
    assert "Sg2" in json.dumps(schema["result"])
    assert "context" in json.dumps(schema["input"])
    rendered = render(case, catalog())
    payload = json.loads(rendered[0].content)
    assert "task" not in payload["context"]
    # Raw stream payload internals are not part of the public prompt catalog.
    private_target_keys = {
        "velocities",
        "offsets",
        "linear",
        "angular",
        "joint_names",
        "pose_ref",
        "returned_versions",
    }
    for target in payload["catalog"]["targets"].values():
        assert private_target_keys.isdisjoint(target)
    for target in payload["catalog"]["motion_profile"]["named_targets"].values():
        assert private_target_keys.isdisjoint(target)
    # The fixture answer is valid but absent stand bindings => unverified.
    from sg2_support import parse_and_compile

    program = parse_and_compile(fixture["answer"], fixture["public"])
    assert program.binding_status == "binding_unverified"
    assert program.mode == "plan_only"
