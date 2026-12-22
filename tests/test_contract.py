from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter, ValidationError

from qwen_sg.catalog import Catalog, load_catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.models import (
    Answer,
    AnswerParseError,
    ClarificationRequired,
    PublicCase,
    Ready,
    parse_answer,
    public_case_from_raw,
)
from qwen_sg.prompt import render
from qwen_sg.schema import (
    all_schemas,
    catalog_schema,
    export_schemas,
    input_schema,
    result_schema,
    snapshot_schema,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "openspec/changes/build-situational-dataset/examples/two-cubes.yaml"
CATALOG = ROOT / "src/qwen_sg/catalogs/handover_v1.yaml"


def _example() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def _answer_json(raw: dict) -> str:
    return json.dumps(raw, ensure_ascii=False)


def test_parse_answer_example_ready() -> None:
    raw = _example()["answer"]
    answer = parse_answer(_answer_json(raw))
    assert isinstance(answer, Ready)
    assert answer.version == "sg-1"
    assert answer.status == "ready"
    assert answer.goals == ["delivered(red)", "delivered(blue)"]
    assert set(answer.procedures) == {"give"}
    assert [task.id for task in answer.tasks] == ["give_red", "give_blue"]
    assert answer.on_idle.wait_ticks == 10


def test_three_statuses_and_no_actions_in_non_ready() -> None:
    clarification = {
        "version": "sg-1",
        "status": "clarification_required",
        "question": "Какой из двух красных предметов нужен?",
        "missing": ["identity_of_target"],
    }
    blocked = {
        "version": "sg-1",
        "status": "blocked",
        "reason": "Нет обязательного инструмента",
        "evidence": ["available(scanner)"],
    }
    parsed_c = parse_answer(json.dumps(clarification))
    parsed_b = parse_answer(json.dumps(blocked))
    assert isinstance(parsed_c, ClarificationRequired)
    assert parsed_c.missing == ["identity_of_target"]
    assert parsed_b.status == "blocked"
    assert parsed_b.evidence == ["available(scanner)"]

    for bad in (
        {**clarification, "tasks": []},
        {**clarification, "procedures": {}},
        {**clarification, "goals": []},
        {**blocked, "tasks": []},
        {**blocked, "steps": []},
    ):
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(bad))


def test_status_required_fields() -> None:
    ready = _example()["answer"]
    for field in ("goals", "procedures", "tasks", "on_idle"):
        broken = copy.deepcopy(ready)
        del broken[field]
        with pytest.raises(AnswerParseError):
            parse_answer(_answer_json(broken))

    for broken in (
        {"version": "sg-1", "status": "clarification_required", "question": "?"},
        {"version": "sg-1", "status": "clarification_required", "missing": ["x"]},
        {"version": "sg-1", "status": "blocked", "reason": "r"},
        {"version": "sg-1", "status": "blocked", "evidence": ["available(red)"]},
        {"version": "sg-2", "status": "blocked", "reason": "r", "evidence": ["available(red)"]},
        {"version": "sg-1", "status": "done", "reason": "r", "evidence": ["available(red)"]},
    ):
        with pytest.raises(AnswerParseError):
            parse_answer(json.dumps(broken))


def test_extra_fields_rejected_at_all_levels() -> None:
    ready = _example()["answer"]
    variants = []

    bad = copy.deepcopy(ready)
    bad["extra"] = 1
    variants.append(bad)

    bad = copy.deepcopy(ready)
    bad["tasks"][0]["extra"] = True
    variants.append(bad)

    bad = copy.deepcopy(ready)
    bad["procedures"]["give"]["extra"] = []
    variants.append(bad)

    bad = copy.deepcopy(ready)
    bad["procedures"]["give"]["steps"][0]["extra"] = 1
    variants.append(bad)

    bad = copy.deepcopy(ready)
    bad["procedures"]["give"]["steps"][0]["motion"][0]["extra"] = 1
    variants.append(bad)

    bad = copy.deepcopy(ready)
    bad["on_idle"]["extra"] = 1
    variants.append(bad)

    for bad in variants:
        with pytest.raises(AnswerParseError):
            parse_answer(_answer_json(bad))


def test_duplicate_keys_rejected() -> None:
    raw = json.dumps(_example()["answer"], ensure_ascii=False, separators=(",", ":"))
    dup = raw.replace('"status":"ready"', '"status":"ready","status":"ready"', 1)
    assert dup != raw
    with pytest.raises(AnswerParseError) as err:
        parse_answer(dup)
    assert err.value.code == "DUPLICATE_KEY"
    assert "status" in err.value.message

    nested = """{
      "version":"sg-1","status":"blocked","reason":"r","evidence":["available(red)"],
      "evidence":["available(blue)"]
    }"""
    with pytest.raises(AnswerParseError) as err2:
        parse_answer(nested)
    assert err2.value.code == "DUPLICATE_KEY"


def test_nan_and_infinity_rejected() -> None:
    for token in ("NaN", "Infinity", "-Infinity"):
        raw = (
            '{"version":"sg-1","status":"ready","goals":["delivered(red)"],'
            '"procedures":{},"tasks":[],"on_idle":{"wait_ticks":1,"then":"replan"}}'
        )
        # Inject into a real parameter, not just anywhere.
        raw = raw.replace('"procedures":{}', f'"procedures":{{"p":{{"parameters":[],"steps":[{{"action":"move_above","target":"red","params":{{"offset_z":{token}}}}}]}}}}')
        with pytest.raises(AnswerParseError):
            parse_answer(raw)

    raw = _answer_json(_example()["answer"])
    overflow = raw.replace('"timeout_ticks": 10', '"timeout_ticks": 1e999')
    assert overflow != raw
    with pytest.raises(AnswerParseError):
        parse_answer(overflow)

    with pytest.raises(ValidationError):
        Ready.model_validate(
            {
                "version": "sg-1",
                "status": "ready",
                "goals": ["delivered(red)"],
                "procedures": {
                    "p": {
                        "parameters": [],
                        "steps": [
                            {
                                "action": "move_above",
                                "target": "red",
                                "params": {"offset_z": float("nan")},
                            }
                        ],
                    }
                },
                "tasks": [],
                "on_idle": {"wait_ticks": 1, "then": "replan"},
            }
        )


def test_strict_types_and_executable_condition_rejected() -> None:
    ready = _example()["answer"]
    bad = copy.deepcopy(ready)
    bad["tasks"][0]["priority"] = "1"
    with pytest.raises(AnswerParseError):
        parse_answer(_answer_json(bad))

    bad = copy.deepcopy(ready)
    bad["procedures"]["give"]["steps"][3]["action"] = "move_above"
    bad["procedures"]["give"]["steps"][3]["motion"][0]["when"] = ["__import__('os')"]
    with pytest.raises(AnswerParseError) as err:
        parse_answer(_answer_json(bad))
    assert err.value.code == "INVALID_PREDICATE"

    bad = copy.deepcopy(ready)
    bad["procedures"]["give"]["steps"][3]["motion"][0]["when"] = ["lift_clear(); os.system('x')"]
    with pytest.raises(AnswerParseError) as err2:
        parse_answer(_answer_json(bad))
    assert err2.value.code == "INVALID_PREDICATE"


def test_unknown_id_and_unsupported_planner_before_simulation() -> None:
    raw = _example()
    case = PublicCase.from_raw(raw)
    catalog = load_catalog(CATALOG)
    ready = parse_answer(_answer_json(raw["answer"]))
    assert isinstance(ready, Ready)

    bad_answer = copy.deepcopy(raw["answer"])
    bad_answer["procedures"]["give"]["steps"][0]["target"] = "green"
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(bad_answer), case, catalog)
    assert err.value.code == "UNKNOWN_OBJECT"

    bad_answer = copy.deepcopy(raw["answer"])
    bad_answer["procedures"]["give"]["steps"][0]["motion"][0]["planner"] = "slam"
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(bad_answer), case, catalog)
    assert err2.value.code == "UNKNOWN_PLANNER"

    bad_answer = copy.deepcopy(raw["answer"])
    bad_answer["procedures"]["give"]["steps"][1]["motion"][0]["planner"] = "rrt_connect"
    with pytest.raises(CompileError) as err3:
        compile_program(Ready.model_validate(bad_answer), case, catalog)
    assert err3.value.code == "PLANNER_NOT_ALLOWED"


def test_catalog_has_four_sections_and_loads() -> None:
    catalog = load_catalog(CATALOG)
    assert isinstance(catalog, Catalog)
    assert {"available", "ptp_allowed", "detour_allowed", "linear_clear", "lift_clear", "retreat_clear", "gripper_empty", "delivered"}.issubset(catalog.predicates)
    assert {"ptp", "lin", "rrt_connect"}.issubset(catalog.planners)
    assert {
        "move_above",
        "descend",
        "close_gripper",
        "ascend",
        "move_to",
        "wait_for_receiver",
        "open_gripper",
        "confirm_handover",
        "retreat",
    }.issubset(catalog.actions)
    assert "move_above" in catalog.profiles
    assert catalog.profiles["move_above"]["offset_z"].value == pytest.approx(0.10)
    assert catalog.profiles["move_above"]["offset_z"].unit == "m"
    assert catalog.profiles["move_above"]["offset_z"].overridable is True


def test_public_presentation_loses_coordinates_and_private_world() -> None:
    raw = _example()
    raw["public"]["objects"][0].update({"position": {"x": 12.345, "y": -98.765}, "pose": [1, 2, 3]})
    raw["public"]["objects"][1].update({"coordinates": [0.111, 0.222]})
    raw["public"]["robot"]["joints"] = [0.1, 0.2, 0.3]
    raw["private"]["future_event"] = "secret_future"
    raw["private"]["required"] = ["delivered(secret)"]

    case = public_case_from_raw(raw)
    assert isinstance(case, PublicCase)
    dumped = case.model_dump()
    assert "position" not in dumped["objects"][0]
    assert "pose" not in dumped["objects"][0]
    assert "coordinates" not in dumped["objects"][1]
    assert "joints" not in dumped["robot"]
    assert "private" not in dumped

    catalog = load_catalog(CATALOG)
    messages = render(case, catalog)
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[1].content == case.task
    system = messages[0].content
    for forbidden in ("12.345", "-98.765", "0.111", "0.222", "secret_future", "delivered(secret)"):
        assert forbidden not in system
        assert forbidden not in messages[1].content

    moved = copy.deepcopy(raw)
    moved["public"]["objects"][0]["position"] = {"x": 777.777, "y": 888.888}
    moved["public"]["objects"][1]["position"] = {"x": -1.0, "y": 2.0}
    assert render(public_case_from_raw(moved), catalog) == messages


def test_render_contains_catalog_and_public_context() -> None:
    raw = _example()
    case = PublicCase.from_raw(raw)
    catalog = load_catalog(CATALOG)
    messages = render(case, catalog)
    system = messages[0].content
    assert "handover_v1" in system
    assert case.task not in system
    # All four catalog sections are visible to the model.
    for action in catalog.actions:
        assert action in system
    for planner in catalog.planners:
        assert planner in system
    for predicate in catalog.predicates:
        assert predicate in system
    assert "offset_z" in system
    assert "available" in system
    assert "red" in system and "blue" in system
    assert messages[1].content == case.task


def test_schema_export_reproducible_and_compatible_with_example() -> None:
    first = all_schemas()
    second = all_schemas()
    assert set(first) == {"input", "result", "snapshot", "catalog"}
    assert first == second
    for name, schema in first.items():
        assert schema.get("type") == "object" or "oneOf" in schema or "$defs" in schema
        assert json.dumps(schema, sort_keys=True, ensure_ascii=False) == json.dumps(
            second[name], sort_keys=True, ensure_ascii=False
        )

    assert input_schema() == first["input"]
    assert result_schema() == first["result"]
    assert snapshot_schema() == first["snapshot"]
    assert catalog_schema() == first["catalog"]
    assert "Ready" in json.dumps(result_schema())

    # Schema compatibility with the checked-in example.
    raw = _example()
    TypeAdapter(Answer).validate_python(parse_answer(_answer_json(raw["answer"])).model_dump())
    PublicCase.from_raw(raw)
    Catalog.model_validate(yaml.safe_load(CATALOG.read_text(encoding="utf-8")))

    import tempfile

    target = Path(tempfile.mkdtemp()) / "schemas"
    written = export_schemas(target)
    assert set(written) == {"input", "result", "snapshot", "catalog"}
    for name in written:
        assert (target / f"{name}.json").is_file()
        assert json.loads((target / f"{name}.json").read_text(encoding="utf-8")) == first[name]
