from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from qwen_sg.catalog import Catalog, load_catalog
from qwen_sg.compile import CompileError, compile_program
from qwen_sg.models import parse_answer, public_case_from_raw
from qwen_sg.registry import load_registry
from qwen_sg.sg2_compile import GoalBindings
from qwen_sg.sg2_models import Sg2PublicCase, Sg2Ready

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "src/qwen_sg/catalogs/cobot_v2.yaml"
REGISTRY_PATH = ROOT / "tests/fixtures/cobot_registry_partial.yaml"
SG1_EXAMPLE = ROOT / "openspec/changes/build-situational-dataset/examples/two-cubes.yaml"


def catalog() -> Catalog:
    return load_catalog(CATALOG_PATH)


def registry():
    return load_registry(REGISTRY_PATH)


def pose_plan(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "kind": "plan",
        "goal_type": "pose",
        "goal_ref": "approach_bracket",
        "pipeline": "pilz",
        "planner": "PTP",
        "profile": "normal",
        "when": [],
    }
    data.update(overrides)
    return data


def plan_stage(
    *,
    action: str = "move_above",
    target: str | None = "bracket",
    motion: Any = "default",
    params: dict[str, Any] | None = None,
    on_failure: str = "suspend",
) -> dict[str, Any]:
    if motion == "default":
        motion = [pose_plan()]
    stage: dict[str, Any] = {
        "action": action,
        "target": target,
        "motion": motion,
        "on_failure": on_failure,
    }
    if params is not None:
        stage["params"] = params
    return stage


def base_public(**context_overrides: Any) -> dict[str, Any]:
    context: dict[str, Any] = {
        "observed": {
            "robot_status": "IDLE",
            "revision": 1,
            "motion_epoch": 2,
            "tool_fingerprint": "gripper-fp-1",
        },
        "occupancy": {"occupied": [], "busy": False},
        "scene_change": {
            "epoch": 1,
            "motion_epoch": 2,
            "revision": 1,
            "tool_fingerprint": "gripper-fp-1",
        },
        "permissions": {
            "plan_only": True,
            "plan_and_execute": False,
            "execute_trajectory": False,
            "servo": False,
            "operator_reset": False,
            "stop_controls": True,
        },
    }
    context.update(context_overrides)
    return {
        "version": "sg-2",
        "task": "Подойди к кронштейну и проверь доступ.",
        "catalog": "cobot_v2",
        "objects": [
            {"id": "bracket", "type": "bracket"},
            {"id": "station", "type": "handover_zone"},
            {"id": "operator", "type": "human"},
        ],
        "robot": {"tool": "gripper", "holding": None},
        "technology": {"requires": [], "preferences": [], "parameters": {}, "dependencies": []},
        "context": context,
    }


def base_answer(
    steps: list[dict[str, Any]] | None = None,
    *,
    goals: list[str] | None = None,
    result: str = "available(bracket)",
    procedures: dict[str, Any] | None = None,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if steps is None:
        steps = [plan_stage()]
    if tasks is None:
        tasks = [
            {
                "id": "task_1",
                "after": [],
                "priority": 1,
                "when": [],
                "result": result,
                "steps": steps,
            }
        ]
    return {
        "version": "sg-2",
        "status": "ready",
        "goals": goals if goals is not None else [result],
        "procedures": procedures or {},
        "tasks": tasks,
        "on_idle": {"wait_ticks": 10, "then": "replan"},
    }


def base_raw(
    answer: dict[str, Any] | None = None,
    public: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "public": public if public is not None else base_public(),
        "answer": answer if answer is not None else base_answer(),
    }


def standard_bindings() -> GoalBindings:
    def pose(x: float, y: float, z: float, a: float = 0.0, b: float = 0.0, c: float = 0.0) -> dict[str, Any]:
        return {"x": x, "y": y, "z": z, "a": a, "b": b, "c": c, "frame_id": "base_link"}

    targets = {
        "approach_bracket": {"goal_type": "pose", "pose": pose(0.4, 0.0, 0.5)},
        "work": {"goal_type": "named", "pose": pose(0.3, 0.1, 0.4)},
        "pre_work": {"goal_type": "joints", "joints": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
        "entry": {"goal_type": "pose", "pose": pose(0.4, 0.0, 0.3)},
        "mid": {"goal_type": "pose", "pose": pose(0.4, 0.1, 0.3)},
        "exit": {"goal_type": "pose", "pose": pose(0.4, 0.2, 0.3)},
        "arc_end": {
            "goal_type": "pose",
            "pose": pose(0.4, 0.2, 0.5),
            "circular": {
                "start": pose(0.4, 0.0, 0.5),
                "end": pose(0.4, 0.2, 0.5),
                "center": pose(0.4, 0.1, 0.5),
                "frame_id": "base_link",
            },
        },
        "contour_part": {
            "goal_type": "cartesian",
            "cartesian": {
                "poses": [pose(0.4, 0.0, 0.3), pose(0.4, 0.1, 0.3), pose(0.4, 0.2, 0.3)],
                "frame_id": "base_link",
                "completeness": 1.0,
                "step_m": 0.005,
            },
        },
        "relative_offset": {
            "goal_type": "relative",
            "relative": {"dx": 0.01, "dy": 0.0, "dz": 0.02, "da": 0.0, "db": 0.0, "dc": 0.0, "frame_id": "tcp"},
        },
    }
    return GoalBindings.model_validate({"targets": targets})


def parse_and_compile(
    answer: dict[str, Any],
    public: dict[str, Any] | None = None,
    *,
    bindings: GoalBindings | None = None,
    cat: Catalog | None = None,
    reg=None,
):
    parsed = parse_answer(json.dumps(answer, ensure_ascii=False))
    assert isinstance(parsed, Sg2Ready)
    case = public_case_from_raw({"public": public if public is not None else base_public()})
    assert isinstance(case, Sg2PublicCase)
    return compile_program(parsed, case, cat or catalog(), registry=reg, bindings=bindings)


def expect_error(
    code: str | set[str] | tuple[str, ...],
    answer: dict[str, Any],
    public: dict[str, Any] | None = None,
    *,
    bindings: GoalBindings | None = None,
    cat: Catalog | None = None,
    reg=None,
    path_fragment: str | None = None,
) -> CompileError:
    try:
        parse_and_compile(answer, public, bindings=bindings, cat=cat, reg=reg)
    except CompileError as exc:
        codes = {code} if isinstance(code, str) else set(code)
        assert exc.code in codes, f"expected {codes}, got {exc.code}: {exc}"
        if path_fragment is not None:
            assert any(path_fragment in str(part) for part in exc.path), (
                path_fragment,
                exc.path,
                exc,
            )
        return exc
    raise AssertionError(f"expected CompileError {code}")


def run_catalog_mutation(mutator):
    data = copy.deepcopy(catalog().model_dump(mode="python"))
    # model_dump drops excluded ActionSpec sg-2 metadata; reload from YAML instead.
    import yaml

    data = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    mutator(data)
    return Catalog.model_validate(data)
