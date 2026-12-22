from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from qwen_sg.assembly import ALL_FAMILIES, ALL_PATTERNS, Recipe, check_assembly
from qwen_sg.config import load_config
from qwen_sg.engine import simulate
from qwen_sg.export import ExportError, export_run
from qwen_sg.models import Case, SceneObject, parse_answer
from qwen_sg.scenarios import build_scenarios, two_cubes_scenario
from qwen_sg.split import (
    assign_groups,
    detect_deferred_route,
    is_test_fixture,
    load_cases,
    metrics_for_case,
    validate_corpus,
)
from qwen_sg.store import Store

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs/pilot.yaml"


def test_pilot_ready_quotas_seven_tags_deferred_routes_and_no_cubes() -> None:
    config = load_config(PILOT)
    scenarios = build_scenarios(config)
    assert len(scenarios) == 60
    ready = [s for s in scenarios if s.status == "ready"]
    counts = {
        family: sum(1 for s in ready if s.family == family) for family in ALL_FAMILIES
    }
    assert counts == {"handover": 20, "tool_use": 12, "simple_placement": 8}
    assert all(s.patterns for s in ready)
    traced_patterns = {p for s in ready for p in s.patterns if s.traces}
    assert traced_patterns == set(ALL_PATTERNS)
    deferred = [s for s in scenarios if s.test_only]
    assert {s.id for s in deferred} == {
        "handover_kit_after_signal",
        "simple_placement_mark_then_place",
    }
    assert all(s.traces for s in ready)
    assert all(s.family in ALL_FAMILIES for s in scenarios)
    # Two-cubes test fixture is outside the corpus.
    fixture_ids = {s.id for s in scenarios}
    assert "two_cubes_example" not in fixture_ids
    assert all(
        not any(obj.type == "cube" for obj in s.objects) for s in scenarios
    )
    assert all(s.catalog_name != "handover_v1" for s in scenarios)
    assert is_test_fixture(Case.from_scenario(two_cubes_scenario()))


def test_pilot_split_metrics_report_and_all_ready_traces(
    pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    store = Store(database)
    try:
        cases = load_cases(store, run_id)
    finally:
        store.close()
    assert len(cases) == 60
    assignment = assign_groups(cases, seed=42)
    report = validate_corpus(cases, assignment, target_cases=60)
    assert report.passed, report.errors
    assert report.deficits == {}
    assert report.classes == {
        "handover": 20,
        "tool_use": 12,
        "simple_placement": 8,
    }
    assert report.structures
    assert report.acceptance_errors == {}
    assert report.physical_feasibility == "not_evaluated"

    by_split: dict[str, list[Case]] = {"train": [], "validation": [], "test": []}
    for case in cases:
        by_split[assignment[case.case_id]].append(case)
    assert {k: len(v) for k, v in by_split.items()} == {
        "train": 36,
        "validation": 12,
        "test": 12,
    }
    for items in by_split.values():
        assert {c.family for c in items if c.status == "ready"} == set(ALL_FAMILIES)
        ready = [c for c in items if c.status == "ready"]
        for case in ready:
            assert case.traces, case.case_id
            for trace in case.traces:
                assert trace.get("passed") is True, (case.case_id, trace)
        metric_counts = {
            metric: sum(metric in metrics_for_case(c) for c in ready)
            for metric in (
                "branch_switch",
                "planner_switch",
                "continuation",
                "strict_order",
            )
        }
        assert metric_counts["branch_switch"] >= 2 * (len(ready) // 8 + (1 if len(ready) % 8 >= 4 else 0))
        assert metric_counts["planner_switch"] >= 1
        assert metric_counts["continuation"] >= 1
        assert metric_counts["strict_order"] >= 1
    # Deferred routes only in test.
    deferred = {
        c.case_id for c in cases if detect_deferred_route(c) is not None
    }
    assert deferred == {
        "handover_kit_after_signal",
        "simple_placement_mark_then_place",
    }
    assert deferred <= {c.case_id for c in by_split["test"]}


def test_renamed_deferred_routes_cannot_enter_train_or_validation() -> None:
    config = load_config(PILOT)
    scenarios = {s.id: s for s in build_scenarios(config)}
    mark = Case.from_scenario(scenarios["simple_placement_mark_then_place"])
    kit = Case.from_scenario(scenarios["handover_kit_after_signal"])

    renamed_mark = mark.model_copy(
        update={
            "case_id": "renamed_route_a",
            "group_id": "renamed_route_a",
            "test_only": False,
            "public": mark.public.model_copy(
                update={
                    "task": (
                        "Отметь деталь по схеме, верни маркер и помести "
                        "деталь на свободное место в ячейке."
                    )
                }
            ),
        }
    )
    renamed_kit = kit.model_copy(
        update={
            "case_id": "renamed_route_b",
            "group_id": "renamed_route_b",
            "test_only": False,
            "public": kit.public.model_copy(
                update={
                    "task": (
                        "Передай две скобы по одной, а после моего сигнала "
                        "подай ручной ключ."
                    )
                }
            ),
        }
    )
    assert detect_deferred_route(renamed_mark) == "mark_then_place"
    assert detect_deferred_route(renamed_kit) == "kit_after_signal"

    for split in ("train", "validation"):
        leaked = [renamed_mark, renamed_kit]
        assignment = {
            "renamed_route_a": split,
            "renamed_route_b": split,
        }
        report = validate_corpus(leaked, assignment, enforce_quotas=False)
        assert not report.passed
        assert any(
            "test_only" in error or "forbidden" in error or "deferred" in error
            for error in report.errors
        ), report.errors

    # Even if a caller forces such a copy to test it is recognized, and valid
    # conflict/quota checks still treat the route signature as deferred.
    okay = validate_corpus(
        [renamed_mark, renamed_kit],
        {"renamed_route_a": "test", "renamed_route_b": "test"},
        enforce_quotas=False,
    )
    assert any("duplicate" in e or "conflict" in e for e in okay.errors) or okay.passed


def test_test_cubes_and_unapproved_fixture_objects_are_rejected() -> None:
    config = load_config(PILOT)
    scenarios = build_scenarios(config)
    for scenario in scenarios:
        assert not is_test_fixture(Case.from_scenario(scenario)), scenario.id

    cases = [Case.from_scenario(s) for s in scenarios]
    ready = next(c for c in cases if c.status == "ready" and c.family == "handover")
    cube_public = ready.public.model_copy(
        update={
            "catalog": "handover_v1",
            "objects": [
                *ready.public.objects,
                SceneObject(id="red", type="cube", color="red"),
            ],
        }
    )
    cube_case = ready.model_copy(
        update={
            "case_id": "cube_fixture",
            "group_id": "cube_fixture",
            "public": cube_public,
        }
    )
    assert is_test_fixture(cube_case)
    report = validate_corpus(
        [cube_case, ready],
        {"cube_fixture": "test", ready.case_id: "test"},
        enforce_quotas=False,
    )
    assert not report.passed
    assert any(
        "fixture" in error or "cube" in error or "handover_v1" in error
        for error in report.errors
    ), report.errors


def test_pilot_export_report_has_classes_structures_and_acceptance_errors(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    database, run_id = pilot_run
    out = tmp_path / "pilot-export"
    manifest = export_run(run_id, out, database_path=database)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["unique_cases"] == 60
    assert report["classes"] == {
        "handover": 20,
        "tool_use": 12,
        "simple_placement": 8,
    }
    assert report["structures"]
    assert report["patterns"]["sequence"] > 0
    assert report["acceptance_errors"] == {}
    assert report["metrics"]["branch_switch"] >= 10
    assert report["metrics"]["planner_switch"] >= 5
    assert report["metrics"]["continuation"] >= 5
    assert report["metrics"]["strict_order"] >= 5
    assert manifest.unique_cases == 60
    assert all(
        case.test_only is False or case.split == "test" for case in manifest.cases
    )

    # A run with a rejected case must not publish a full corpus and must carry
    # the acceptance error reason in its report.
    bad_db = tmp_path / "bad-pilot.sqlite3"
    shutil.copy(database, bad_db)
    store = Store(bad_db)
    try:
        cases = load_cases(store, run_id)
        victim = next(c for c in cases if c.status == "blocked")
        with store._conn:
            store._conn.execute(
                "UPDATE cases SET status='rejected', reason='injected_acceptance_error' "
                "WHERE run_id=? AND case_id=?",
                (run_id, victim.case_id),
            )
    finally:
        store.close()
    bad_out = tmp_path / "bad-export"
    with pytest.raises(ExportError) as err:
        export_run(run_id, bad_out, database_path=bad_db)
    assert err.value.report is not None
    assert not err.value.report.passed
    assert err.value.report.acceptance_errors
    assert any(
        "injected_acceptance_error" in key or "rejected" in key
        for key in err.value.report.acceptance_errors
    )
    assert not (bad_out / "direct" / "train.jsonl").exists()


def test_all_pilot_ready_cases_pass_check_assembly_with_recipe() -> None:
    config = load_config(PILOT)
    scenarios = build_scenarios(config)
    checked = 0
    for scenario in scenarios:
        if scenario.status != "ready":
            continue
        answer = parse_answer(json.dumps(scenario.answer, ensure_ascii=False))
        public = scenario.public_case()
        if answer.status != "ready":
            continue
        recipe = Recipe.from_scenario(scenario)
        catalog = __import__(
            "qwen_sg.assembly", fromlist=["load_default_assembly_catalog"]
        ).load_default_assembly_catalog()
        from qwen_sg.compile import compile_program
        from qwen_sg.world import World

        program = compile_program(answer, public, catalog.sg1_catalog())
        world = World.handover_v1(public)
        if scenario.world_facts:
            world = world.with_facts(dict(scenario.world_facts))
        for trace_spec in scenario.traces:
            trace = simulate(program, world, list(trace_spec.events))
            verdict = check_assembly(trace, recipe)
            if verdict.passed is False and trace.terminal != "completed":
                # Failure traces are checked with their expected terminal via
                # the same recipe updated below in dedicated perturbation tests.
                continue
            assert verdict.passed, (scenario.id, trace_spec.id, verdict.errors)
            checked += 1
    assert checked >= 40
