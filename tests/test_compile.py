from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from qwen_sg.catalog import load_catalog
from qwen_sg.compile import CompileError, compile_program, dependency_structure
from qwen_sg.models import PublicCase, Ready

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "openspec/changes/build-situational-dataset/examples/two-cubes.yaml"
CATALOG = ROOT / "src/qwen_sg/catalogs/handover_v1.yaml"


def _raw() -> dict:
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def _catalog():
    return load_catalog(CATALOG)


def _compile_answer(raw: dict):
    case = PublicCase.from_raw(raw)
    answer = Ready.model_validate(raw["answer"])
    return compile_program(answer, case, _catalog())


def test_expand_two_cubes_to_two_sequences_of_nine() -> None:
    raw = _raw()
    program = _compile_answer(raw)
    assert len(program.tasks) == 2
    by_id = {task.id: task for task in program.tasks}
    assert set(by_id) == {"give_red", "give_blue"}
    assert len(by_id["give_red"].stages) == 9
    assert len(by_id["give_blue"].stages) == 9
    assert sum(len(t.stages) for t in program.tasks) == 18

    for task_id, obj in (("give_red", "red"), ("give_blue", "blue")):
        stages = by_id[task_id].stages
        assert [s.action for s in stages] == [
            "move_above",
            "descend",
            "close_gripper",
            "ascend",
            "move_to",
            "wait_for_receiver",
            "open_gripper",
            "confirm_handover",
            "retreat",
        ]
        assert stages[0].target == obj
        assert stages[1].target == obj
        assert stages[2].target == obj
        assert stages[4].target == "station"
        assert stages[5].target == "operator"
        assert stages[6].target == obj
        assert stages[7].target == obj
        assert stages[8].subject == obj
        assert stages[0].subject == obj
    tasks = {task.id: task for task in program.tasks}
    assert tasks["give_red"].priority == 1
    assert tasks["give_blue"].priority == 2
    assert tasks["give_red"].result == "delivered(red)"
    assert tasks["give_blue"].result == "delivered(blue)"
    assert program.goals == ["delivered(red)", "delivered(blue)"]
    assert program.on_idle.wait_ticks == 10
    # No artificial ordering in the example.
    assert tasks["give_red"].after == []
    assert tasks["give_blue"].after == []


def test_bad_references_return_diagnostic_code_and_path() -> None:
    raw = _raw()
    catalog = _catalog()

    cases = []
    # Unknown procedure.
    bad = copy.deepcopy(raw["answer"])
    bad["tasks"][0]["call"] = "missing_proc"
    cases.append((bad, "UNKNOWN_PROCEDURE", "call"))
    # Unknown after task.
    bad = copy.deepcopy(raw["answer"])
    bad["tasks"][0]["after"] = ["ghost"]
    cases.append((bad, "UNKNOWN_TASK", "after"))
    # Unknown object in target.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["target"] = "green"
    cases.append((bad, "UNKNOWN_OBJECT", "target"))
    # Unknown object in predicate.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["motion"][0]["when"] = ["ptp_allowed(green)"]
    cases.append((bad, "UNKNOWN_OBJECT", "when"))
    # Unknown predicate.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["motion"][0]["when"] = ["teleport_allowed(red)"]
    cases.append((bad, "UNKNOWN_PREDICATE", "when"))
    # Wrong arity.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["motion"][0]["when"] = ["ptp_allowed(red, blue)"]
    cases.append((bad, "PREDICATE_ARITY", "when"))
    # Wrong type.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["motion"][0]["when"] = ["ptp_allowed(42)"]
    cases.append((bad, "PREDICATE_ARG_TYPE", "when"))
    # Unknown param.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["params"] = {"unknown_knob": 1}
    cases.append((bad, "UNKNOWN_PARAM", "params"))
    # Unknown action.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["action"] = "dance"
    cases.append((bad, "UNKNOWN_ACTION", "action"))

    for bad, code, path_fragment in cases:
        case = PublicCase.from_raw(raw)
        answer = Ready.model_validate(bad)
        with pytest.raises(CompileError) as err:
            compile_program(answer, case, catalog)
        assert err.value.code == code, (code, err.value)
        assert err.value.path, (code, err.value)
        assert any(path_fragment in str(part) for part in err.value.path), (
            code,
            path_fragment,
            err.value.path,
        )


def test_argument_substitution_and_errors() -> None:
    raw = _raw()
    catalog = _catalog()

    # Exact whole-argument substitution in target and predicates.
    program = _compile_answer(raw)
    red = next(t for t in program.tasks if t.id == "give_red")
    blue = next(t for t in program.tasks if t.id == "give_blue")
    assert red.stages[0].motion[0].conditions == ["ptp_allowed(red)"]
    assert blue.stages[0].motion[0].conditions == ["ptp_allowed(blue)"]
    assert red.stages[5].params["timeout_ticks"] == 10

    # Missing argument for procedure.
    bad = copy.deepcopy(raw["answer"])
    del bad["tasks"][0]["args"]["object"]
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), catalog)
    assert err.value.code in {"MISSING_ARGUMENT", "ARGUMENT_MISSING"}
    assert "args" in " ".join(map(str, err.value.path))

    # Extra argument.
    bad = copy.deepcopy(raw["answer"])
    bad["tasks"][0]["args"]["other"] = "blue"
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), catalog)
    assert err2.value.code in {"UNKNOWN_ARGUMENT", "ARGUMENT_UNKNOWN"}

    # Unknown procedure variable inside step.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["target"] = "$other"
    with pytest.raises(CompileError) as err3:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), catalog)
    assert err3.value.code in {"UNKNOWN_VARIABLE", "UNKNOWN_PARAMETER"}

    # Embedded variable reference is rejected by the strict contract.
    from qwen_sg.models import AnswerParseError, parse_answer

    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["target"] = "x_$object"
    with pytest.raises(AnswerParseError) as err4:
        parse_answer(json.dumps(bad, ensure_ascii=False))
    assert err4.value.code in {"INVALID_VARIABLE_REFERENCE", "INVALID_PREDICATE"}

    # A valid whole-argument variable name that is not declared is a compile error.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["give"]["steps"][0]["target"] = "$object_suffix"
    with pytest.raises(CompileError) as err5:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), catalog)
    assert err5.value.code in {"UNKNOWN_VARIABLE", "UNKNOWN_PARAMETER"}


def test_recursive_and_nested_procedure_expansion() -> None:
    raw = _raw()
    catalog = _catalog()

    # A procedure calling another procedure is expanded with substitutions.
    good = copy.deepcopy(raw["answer"])
    good["procedures"]["give2"] = {
        "parameters": ["object"],
        "call": "give",
        "args": {"object": "$object"},
    }
    good["tasks"][0]["call"] = "give2"
    program = compile_program(Ready.model_validate(good), PublicCase.from_raw(raw), catalog)
    red = next(t for t in program.tasks if t.id == "give_red")
    assert len(red.stages) == 9
    assert red.stages[0].target == "red"

    # Self-recursion.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"]["recur"] = {
        "parameters": ["object"],
        "call": "recur",
        "args": {"object": "$object"},
    }
    bad["tasks"][0]["call"] = "recur"
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), catalog)
    assert err.value.code == "RECURSION"

    # Mutual recursion.
    bad2 = copy.deepcopy(raw["answer"])
    bad2["procedures"]["recur_a"] = {
        "parameters": ["object"],
        "call": "recur_b",
        "args": {"object": "$object"},
    }
    bad2["procedures"]["recur_b"] = {
        "parameters": ["object"],
        "call": "recur_a",
        "args": {"object": "$object"},
    }
    bad2["tasks"][0]["call"] = "recur_a"
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(bad2), PublicCase.from_raw(raw), catalog)
    assert err2.value.code == "RECURSION"


def test_after_cycle_detected_by_networkx() -> None:
    raw = _raw()
    bad = copy.deepcopy(raw["answer"])
    # Add a third task and create a 3-node cycle.
    bad["tasks"].append(
        {
            "id": "give_station",
            "after": ["give_blue"],
            "priority": 3,
            "when": [],
            "steps": [
                {
                    "action": "move_to",
                    "target": "station",
                    "motion": [{"planner": "ptp", "when": ["ptp_allowed(station)"]}],
                }
            ],
            "result": "delivered(station)",
        }
    )
    bad["tasks"][0]["after"] = ["give_station"]
    bad["tasks"][1]["after"] = ["give_red"]
    bad["goals"].append("delivered(station)")
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), _catalog())
    assert err.value.code == "AFTER_CYCLE"

    self_cycle = copy.deepcopy(raw["answer"])
    self_cycle["tasks"][0]["after"] = ["give_red"]
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(self_cycle), PublicCase.from_raw(raw), _catalog())
    assert err2.value.code == "AFTER_CYCLE"


def test_limits_tasks_actions_and_arity_boundary() -> None:
    raw = _raw()
    catalog = _catalog()

    # 257 expanded actions -> rejected. 29 tasks * 9 = 261.
    bad = copy.deepcopy(raw["answer"])
    bad["procedures"] = {"give": copy.deepcopy(raw["answer"]["procedures"]["give"])}
    bad["tasks"] = []
    bad["goals"] = ["delivered(red)", "delivered(blue)"]
    # 29 tasks with repeated procedure calls: 29*9=261 > 256.
    for i in range(29):
        obj = "red" if i % 2 == 0 else "blue"
        bad["tasks"].append(
            {
                "id": f"give_{i}",
                "after": [],
                "priority": i,
                "when": [],
                "call": "give",
                "args": {"object": obj},
                "result": f"delivered({obj})",
            }
        )
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), catalog)
    assert err.value.code == "STAGE_LIMIT"

    # 33 tasks -> task limit before expansion.
    bad2 = copy.deepcopy(raw["answer"])
    bad2["tasks"] = []
    for i in range(33):
        bad2["tasks"].append(
            {
                "id": f"t_{i}",
                "after": [],
                "priority": i,
                "when": [],
                "steps": [
                    {"action": "retreat", "motion": [{"planner": "lin", "when": ["retreat_clear()"]}]}
                ],
                "result": f"retreated(obj_{i})",
            }
        )
    # unknown object would fire only after task limit check
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(bad2), PublicCase.from_raw(raw), catalog)
    assert err2.value.code == "TASK_LIMIT"

    # 28*9 = 252 <= 256 is accepted; exactly 256 is also within the limit.
    good = copy.deepcopy(bad)
    good["tasks"] = good["tasks"][:28]
    program = compile_program(Ready.model_validate(good), PublicCase.from_raw(raw), catalog)
    assert sum(len(t.stages) for t in program.tasks) == 252


def test_mandatory_dependency_must_be_reflected_and_transitively_closed() -> None:
    raw = _raw()
    catalog = _catalog()

    # Mandatory dependency red -> blue, but tasks are independent: reject.
    bad = copy.deepcopy(raw)
    bad["public"]["technology"]["dependencies"] = [
        {"before": "delivered(red)", "after": "delivered(blue)"}
    ]
    with pytest.raises(CompileError) as err:
        compile_program(
            Ready.model_validate(bad["answer"]), PublicCase.from_raw(bad), catalog
        )
    assert err.value.code == "MISSING_DEPENDENCY"

    # Direct dependency reflected in after: valid.
    good = copy.deepcopy(bad)
    good["answer"]["tasks"][1]["after"] = ["give_red"]
    program = compile_program(
        Ready.model_validate(good["answer"]), PublicCase.from_raw(good), catalog
    )
    blue = next(t for t in program.tasks if t.id == "give_blue")
    assert blue.after == ["give_red"]

    # Transitive dependency via an intermediate result.
    good2 = copy.deepcopy(raw)
    good2["public"]["technology"]["dependencies"] = [
        {"before": "delivered(red)", "after": "delivered(blue)"}
    ]
    good2["answer"]["procedures"]["hold"] = {
        "parameters": ["object"],
        "steps": [
            {
                "action": "wait_for_receiver",
                "target": "operator",
                "params": {"timeout_ticks": 10},
                "on_failure": "operator",
            }
        ],
    }
    good2["answer"]["tasks"].insert(
        1,
        {
            "id": "hold_between",
            "after": ["give_red"],
            "priority": 2,
            "when": [],
            "call": "hold",
            "args": {"object": "red"},
            "result": "retreated(red)",
        },
    )
    good2["answer"]["tasks"][2]["id"] = "give_blue"
    good2["answer"]["tasks"][2]["after"] = ["hold_between"]
    good2["answer"]["tasks"][2]["priority"] = 3
    program2 = compile_program(
        Ready.model_validate(good2["answer"]), PublicCase.from_raw(good2), catalog
    )
    assert [t.id for t in program2.tasks] == ["give_red", "hold_between", "give_blue"]


def test_independent_tasks_cannot_get_artificial_barrier() -> None:
    raw = _raw()
    bad = copy.deepcopy(raw["answer"])
    bad["tasks"][1]["after"] = ["give_red"]
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(bad), PublicCase.from_raw(raw), _catalog())
    assert err.value.code == "ARTIFICIAL_ORDER"

    # A preference is not an obligation and cannot justify a hard edge.
    preferred = copy.deepcopy(raw)
    preferred["public"]["technology"]["preferences"] = ["delivered(red)"]
    preferred["answer"]["tasks"][1]["after"] = ["give_red"]
    with pytest.raises(CompileError) as err2:
        compile_program(
            Ready.model_validate(preferred["answer"]),
            PublicCase.from_raw(preferred),
            _catalog(),
        )
    assert err2.value.code == "ARTIFICIAL_ORDER"


def test_offset_z_values_and_constraint_substitution() -> None:
    raw = _raw()
    catalog = _catalog()

    # Missing -> profile default 0.10 m.
    program = _compile_answer(raw)
    for task in program.tasks:
        assert task.stages[0].params["offset_z"] == pytest.approx(0.10)

    # Explicit 0.15 accepted.
    explicit = copy.deepcopy(raw["answer"])
    explicit["procedures"]["give"]["steps"][0]["params"] = {"offset_z": 0.15}
    program2 = compile_program(Ready.model_validate(explicit), PublicCase.from_raw(raw), catalog)
    assert program2.tasks[0].stages[0].params["offset_z"] == pytest.approx(0.15)

    # Above 0.30 rejected.
    too_high = copy.deepcopy(raw["answer"])
    too_high["procedures"]["give"]["steps"][0]["params"] = {"offset_z": 0.31}
    with pytest.raises(CompileError) as err:
        compile_program(Ready.model_validate(too_high), PublicCase.from_raw(raw), catalog)
    assert err.value.code == "PARAM_OUT_OF_RANGE"

    too_low = copy.deepcopy(raw["answer"])
    too_low["procedures"]["give"]["steps"][0]["params"] = {"offset_z": 0.02}
    with pytest.raises(CompileError) as err2:
        compile_program(Ready.model_validate(too_low), PublicCase.from_raw(raw), catalog)
    assert err2.value.code == "PARAM_OUT_OF_RANGE"

    # Mandatory technology value cannot be overridden by a non-overridable model.
    mandatory = copy.deepcopy(raw)
    mandatory["public"]["technology"]["parameters"] = {
        "move_above": {"offset_z": 0.20}
    }
    # The model still asks for 0.15; non-overridable mandatory mode wins only
    # if the model is not allowed to override. We require rejection when the
    # explicit value contradicts mandatory non-overridable constraints.
    mandatory["answer"]["procedures"]["give"]["steps"][0]["params"] = {"offset_z": 0.15}
    # With the test profile explicit override is allowed; mandatory map is lower
    # priority only when explicit is absent. Therefore the explicit value is used.
    program3 = compile_program(
        Ready.model_validate(mandatory["answer"]),
        PublicCase.from_raw(mandatory),
        catalog,
    )
    assert program3.tasks[0].stages[0].params["offset_z"] == pytest.approx(0.15)

    # If the action parameter is marked non-overridable, explicit value is rejected.
    strict_catalog_data = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    strict_catalog_data["actions"]["move_above"]["params"]["offset_z"]["overridable"] = False
    strict_catalog_data["profiles"]["move_above"]["offset_z"]["overridable"] = False
    from qwen_sg.catalog import Catalog

    strict_catalog = Catalog.model_validate(strict_catalog_data)
    with pytest.raises(CompileError) as err3:
        compile_program(Ready.model_validate(explicit), PublicCase.from_raw(raw), strict_catalog)
    assert err3.value.code == "PARAM_NOT_OVERRIDABLE"

    # Empty intersection of action and profile constraints is a contract error.
    conflict_data = yaml.safe_load(CATALOG.read_text(encoding="utf-8"))
    conflict_data["profiles"]["move_above"]["offset_z"].update({"min": 0.5, "max": 0.6})
    conflict_catalog = Catalog.model_validate(conflict_data)
    with pytest.raises(CompileError) as err4:
        compile_program(Ready.model_validate(raw["answer"]), PublicCase.from_raw(raw), conflict_catalog)
    assert err4.value.code == "CONSTRAINT_CONFLICT"


def test_motion_contract_and_goals_contract() -> None:
    raw = _raw()
    catalog = _catalog()

    non_motion_motion = copy.deepcopy(raw["answer"])
    non_motion_motion["procedures"]["give"]["steps"][2]["motion"] = [
        {"planner": "ptp", "when": ["ptp_allowed($object)"]}
    ]
    with pytest.raises(CompileError) as err:
        compile_program(
            Ready.model_validate(non_motion_motion), PublicCase.from_raw(raw), catalog
        )
    assert err.value.code == "MOTION_NOT_ALLOWED"

    missing_motion = copy.deepcopy(raw["answer"])
    del missing_motion["procedures"]["give"]["steps"][0]["motion"]
    with pytest.raises(CompileError) as err2:
        compile_program(
            Ready.model_validate(missing_motion), PublicCase.from_raw(raw), catalog
        )
    assert err2.value.code in {"MOTION_REQUIRED", "MISSING_MOTION"}

    # Goals must equal the remaining mandatory goals from the state/technology.
    bad_goals = copy.deepcopy(raw)
    bad_goals["public"]["technology"]["requires"] = ["delivered(red)", "delivered(blue)"]
    bad_goals["answer"]["goals"] = ["delivered(red)"]
    with pytest.raises(CompileError) as err3:
        compile_program(
            Ready.model_validate(bad_goals["answer"]),
            PublicCase.from_raw(bad_goals),
            catalog,
        )
    assert err3.value.code == "GOAL_MISMATCH"

    # Handover needs a retreat after the last confirmation.
    no_retreat = copy.deepcopy(raw["answer"])
    no_retreat["procedures"]["give"]["steps"] = no_retreat["procedures"]["give"]["steps"][:-1]
    with pytest.raises(CompileError) as err4:
        compile_program(Ready.model_validate(no_retreat), PublicCase.from_raw(raw), catalog)
    assert err4.value.code in {"MISSING_EXIT", "MISSING_RETREAT"}


# ---------------------------------------------------------------------------
# Hypothesis property: consistent renaming of free identifiers preserves DAG
# ---------------------------------------------------------------------------

def _rename_predicate(expr: str, object_map: dict[str, str]) -> str:
    name, raw_args = expr[:-1].split("(", 1)
    args = [a for a in raw_args.split(",") if a]
    args = [object_map.get(a, a) for a in args]
    return f"{name}({','.join(args)})"


class _RenameContext:
    def __init__(self, raw: dict) -> None:
        self.raw = raw

    def renamed(self, obj_map: dict[str, str], task_map: dict[str, str], goals_order: list[str]) -> dict:
        raw = copy.deepcopy(self.raw)
        # Rename objects in declarations and in procedure targets/predicates.
        for obj in raw["public"]["objects"]:
            obj["id"] = obj_map.get(obj["id"], obj["id"])
        proc = raw["answer"]["procedures"]["give"]
        for step in proc["steps"]:
            if isinstance(step.get("target"), str):
                step["target"] = obj_map.get(step["target"], step["target"])
            for opt in step.get("motion", []):
                opt["when"] = [_rename_predicate(e, obj_map) for e in opt["when"]]
            if step["action"] == "wait_for_receiver":
                pass
        raw["answer"]["tasks"] = [
            {
                **task,
                "id": task_map.get(task["id"], task["id"]),
                "after": [task_map.get(a, a) for a in task.get("after", [])],
                "when": [_rename_predicate(e, obj_map) for e in task.get("when", [])],
                "args": {
                    k: obj_map.get(v, v) if isinstance(v, str) else v
                    for k, v in task.get("args", {}).items()
                },
                "result": _rename_predicate(task["result"], obj_map),
            }
            for task in raw["answer"]["tasks"]
        ]
        # Preserve arbitrary declaration order while keeping priorities/goals consistent.
        order_index = {tid: i for i, tid in enumerate(goals_order)}
        raw["answer"]["tasks"].sort(key=lambda t: order_index[t["id"]])
        raw["answer"]["goals"] = [
            _rename_predicate(g, obj_map) for g in raw["answer"]["goals"]
        ]
        raw["public"]["technology"]["preferences"] = [
            _rename_predicate(g, obj_map)
            for g in raw["public"]["technology"].get("preferences", [])
        ]
        raw["public"]["technology"]["dependencies"] = [
            {
                "before": _rename_predicate(dep["before"], obj_map),
                "after": _rename_predicate(dep["after"], obj_map),
            }
            for dep in raw["public"]["technology"].get("dependencies", [])
        ]
        return raw


@settings(max_examples=25, deadline=None)
@given(
    swap_objects=st.booleans(),
    swap_tasks=st.booleans(),
    reverse_decl=st.booleans(),
)
def test_permutation_of_free_identifiers_preserves_dependency_structure(
    swap_objects: bool, swap_tasks: bool, reverse_decl: bool
) -> None:
    raw = _raw()
    raw["public"]["technology"]["dependencies"] = [
        {"before": "delivered(red)", "after": "delivered(blue)"}
    ]
    raw["answer"]["tasks"][1]["after"] = ["give_red"]
    obj_map = {"red": "red", "blue": "blue"} if not swap_objects else {"red": "blue", "blue": "red"}
    task_map = (
        {"give_red": "give_red", "give_blue": "give_blue"}
        if not swap_tasks
        else {"give_red": "give_blue", "give_blue": "give_red"}
    )
    declaration = ["give_blue", "give_red"] if reverse_decl else ["give_red", "give_blue"]
    order = [task_map[t] for t in declaration]
    renamed_raw = _RenameContext(raw).renamed(obj_map, task_map, order)
    original = _compile_answer(raw)
    renamed = _compile_answer(renamed_raw)

    sig_original = dependency_structure(original)
    sig_renamed = dependency_structure(renamed)
    # Map original identifiers through the swapping.
    mapped = set()
    for left, right in sig_original:
        mapped.add(
            (
                _rename_predicate(left, obj_map),
                _rename_predicate(right, obj_map),
            )
        )
    assert mapped == set(sig_renamed)
    assert mapped  # the property actually exercises a dependency edge
    assert len(original.tasks) == len(renamed.tasks)
    assert [len(t.stages) for t in original.tasks] == [len(t.stages) for t in renamed.tasks]
