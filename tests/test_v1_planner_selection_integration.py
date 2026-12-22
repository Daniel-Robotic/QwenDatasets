from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
import yaml

from qwen_sg.config import load_config
from qwen_sg.llm.base import ProviderError, ProviderResult, ProviderRunnable, StageRequest
from qwen_sg.v1_corpus import evaluate_guide_knowledge
from qwen_sg.v1_limits import check_v1_context_bound
from qwen_sg.v1_models import (
    load_cube_example,
    parse_v1_public,
    parse_v1_answer,
)
from qwen_sg.v1_planner import (
    generate_rationale_v1,
    plan_answer_v1,
    validate_rationale_v1_local,
)
from qwen_sg.v1_planner_guide import (
    GUIDE_PAIR_IDS,
    GUIDE_VERSION,
    V1_TEACHING_CASES,
    compact_guide_payload,
    load_control_scenes,
    validate_control_scene_set,
    validate_public_catalog,
    validate_teaching_cases,
    v1_planner_guide_hash,
)
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    TASK_PLANNING_CONSTRAINTS,
    prompt_set_hash,
    prompt_template_hashes,
    render_program,
    render_program_check,
    render_program_repair,
    render_rationale,
    render_rationale_check,
    render_task,
    render_task_check,
)
from qwen_sg.v1_registry import (
    METRIC_DEPENDENCY_PAIRS,
    PROJECTION_DEPENDENCY_PAIRS,
    V1_PAIR_IDS,
    selection_kwargs_from_public,
    select_planners,
    validate_planner_capabilities,
)
from qwen_sg.v1_scenarios import (
    build_special_operation_scenarios,
    build_v1_pilot_scenarios,
)
from qwen_sg.v1_smoke import V1_SMOKE_CASE_IDS, select_smoke_scenarios
from qwen_sg.v1_task_compat import validate_task_compatibility

ROOT = Path(__file__).resolve().parents[1]


def _smoke_config(tmp_path: Path, **updates):
    raw = yaml.safe_load((ROOT / "configs/v1_pilot.yaml").read_text(encoding="utf-8"))
    raw["database_path"] = str(tmp_path / "runs.sqlite3")
    raw["run_mode"] = "smoke"
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(raw.get(key), dict):
            raw[key].update(value)
        else:
            raw[key] = value
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path, load_config(path)


def test_registry_projection_metric_capability_alignment_and_selection() -> None:
    assert "ompl/SBL" in PROJECTION_DEPENDENCY_PAIRS
    for pair in ("ompl/ProjEST", "ompl/LBKPIECE", "ompl/BKPIECE", "ompl/KPIECE", "ompl/PDST"):
        assert pair in PROJECTION_DEPENDENCY_PAIRS
    assert "ompl/EST" not in PROJECTION_DEPENDENCY_PAIRS
    assert "ompl/BiEST" not in PROJECTION_DEPENDENCY_PAIRS
    assert METRIC_DEPENDENCY_PAIRS == {"ompl/STRIDE"}

    pairs = list(V1_PAIR_IDS)
    no_projection = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, projection_available=False,
    )
    for pair in ("ompl/SBL", "ompl/ProjEST", "ompl/LBKPIECE", "ompl/BKPIECE", "ompl/KPIECE", "ompl/PDST"):
        assert pair in no_projection.rejected_pairs
        assert "projection_unavailable" in no_projection.rejected_pairs[pair]
    for pair in ("ompl/EST", "ompl/BiEST"):
        assert pair in no_projection.admissible_pairs
        assert not validate_planner_capabilities(pair, projection_available=False)
    assert "state_space_metric_unavailable" in select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, state_space_metric=False,
    ).rejected_pairs["ompl/STRIDE"]
    stride = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, projection_available=False, state_space_metric=True,
    )
    assert "ompl/STRIDE" in stride.admissible_pairs
    lazy_missing = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, lazy_validation_allowed=False,
    )
    assert "lazy_validation_unavailable" in lazy_missing.rejected_pairs["ompl/LazyRRT"]


def test_selection_by_sections_priority_change_and_no_preference_tie() -> None:
    pairs = list(V1_PAIR_IDS)
    fast = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, preference="fast_feasible_detour",
    )
    assert fast.preferred_pairs == ["ompl/RRTConnect"]
    cost = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, preference="cost_improvement",
        sufficient_time=True, single_query=True, cost_function_available=True,
    )
    assert cost.preferred_pairs == ["ompl/RRTstar"]
    assert set(fast.admissible_pairs) == set(cost.admissible_pairs)
    cost_without_capability = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, preference="cost_improvement",
        sufficient_time=True, single_query=True, cost_function_available=False,
    )
    assert "ompl/RRTstar" not in cost_without_capability.admissible_pairs
    descend = select_planners(
        action="descend", goal_type="pose", available_pairs=pairs,
        mandatory_linear=True, detour_required=False,
    )
    assert descend.admissible_pairs == ["pilz_industrial_motion_planner/LIN"]
    no_map = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        repeated_queries=True, same_scene=True, map_persistence=False,
        preference="cost_improvement", sufficient_time=True, single_query=False,
    )
    assert no_map.preference_determined is False and no_map.preferred_pairs == []
    tie = select_planners(
        action="transfer", goal_type="pose", available_pairs=pairs,
        detour_required=True, preference="",
    )
    assert {"ompl/SPARS", "ompl/SPARStwo"} <= set(tie.admissible_pairs)
    assert tie.preference_determined is False

    scenario = next(s for s in build_v1_pilot_scenarios() if s.id == "v1-transfer-b0-parent")
    answer = plan_answer_v1(scenario.public)
    nodes = {getattr(n, "action", None): n for n in answer.nodes if n.type == "motion"}
    assert f"{nodes['descend'].pipeline}/{nodes['descend'].planner}" == "pilz_industrial_motion_planner/LIN"
    rational = generate_rationale_v1(answer, public=scenario.public)
    assert validate_rationale_v1_local(rational, answer, scenario.public) == []
    assert "LIN" in rational and "прямолинейн" in rational
    raw = scenario.public.public_dict()
    raw["requirements"]["preference"] = "cost_improvement"
    raw["requirements"]["planning_facts"].update({"sufficient_time": True, "single_query": True})
    changed = parse_v1_public(raw)
    changed_answer = plan_answer_v1(changed)
    changed_nodes = {
        getattr(n, "action", None): n for n in changed_answer.nodes if n.type == "motion"
    }
    assert f"{changed_nodes['transfer'].pipeline}/{changed_nodes['transfer'].planner}" == "ompl/RRTstar"
    assert f"{changed_nodes['descend'].pipeline}/{changed_nodes['descend'].planner}" == "pilz_industrial_motion_planner/LIN"


def test_public_planning_facts_capabilities_schema_and_invalid_blocks() -> None:
    raw = load_cube_example().initial.public.public_dict()
    assert "planning_facts" not in raw["requirements"]
    assert "planning_capabilities" not in raw["catalog"]
    upgraded = copy.deepcopy(raw)
    upgraded["requirements"]["planning_facts"] = {
        "version": "v1-section-facts-1",
        "path_shape": "free",
        "sufficient_time": True,
        "single_query": True,
        "repeated_queries": False,
        "same_scene": False,
        "expensive_validation_checks": False,
        "detour_allowed": True,
        "detour_required": True,
    }
    upgraded["catalog"]["planning_capabilities"] = {
        "version": "v1-planning-capabilities-1",
        "projection_available": False,
        "state_space_metric": True,
        "cost_function_available": True,
        "initial_trajectory_available": False,
        "map_persistence_available": "unknown",
        "path_shortening_support": True,
        "sampling_batch_budget": False,
        "reverse_goal_available": False,
        "iteration_budget_available": False,
        "lazy_validation_allowed": False,
    }
    public = parse_v1_public(upgraded)
    assert public.public_dict() == upgraded
    kwargs = selection_kwargs_from_public(public)
    assert kwargs["projection_available"] is False
    assert kwargs["initial_trajectory_available"] is False
    assert kwargs["map_persistence_available"] is False
    assert kwargs["sampling_batch_budget"] is False
    assert kwargs["lazy_validation_allowed"] is False
    # Unknown is never confirmed.
    upgraded_unknown = copy.deepcopy(raw)
    upgraded_unknown["requirements"]["planning_facts"] = {
        "version": "v1-section-facts-1",
        "path_shape": "unknown",
        "sufficient_time": "unknown",
        "single_query": "unknown",
        "repeated_queries": "unknown",
        "same_scene": "unknown",
        "expensive_validation_checks": "unknown",
        "detour_allowed": "unknown",
        "detour_required": "unknown",
    }
    upgraded_unknown["catalog"]["planning_capabilities"] = {
        "version": "v1-planning-capabilities-1",
    }
    unknown = parse_v1_public(upgraded_unknown)
    unknown_kwargs = selection_kwargs_from_public(unknown)
    assert all(
        value is False
        for key, value in unknown_kwargs.items()
    )
    # Model rejects inconsistent facts and unknown fields/versions.
    bad_facts = copy.deepcopy(upgraded["requirements"]["planning_facts"])
    bad_facts["single_query"] = True
    bad_facts["repeated_queries"] = True
    with pytest.raises(Exception):
        parse_v1_public({**upgraded, "requirements": {**upgraded["requirements"], "planning_facts": bad_facts}})
    bad_facts = copy.deepcopy(upgraded["requirements"]["planning_facts"])
    bad_facts["detour_allowed"] = False
    bad_facts["detour_required"] = True
    with pytest.raises(Exception):
        parse_v1_public({**upgraded, "requirements": {**upgraded["requirements"], "planning_facts": bad_facts}})
    bad_caps = copy.deepcopy(upgraded["catalog"]["planning_capabilities"])
    bad_caps["version"] = "v9"
    with pytest.raises(Exception):
        parse_v1_public({**upgraded, "catalog": {**upgraded["catalog"], "planning_capabilities": bad_caps}})


def test_all_pilot_smoke_and_special_catalogs_are_exact_31_or_marked_restricted() -> None:
    scenarios = build_v1_pilot_scenarios()
    special = build_special_operation_scenarios()
    smoke = select_smoke_scenarios(scenarios)
    assert len(scenarios) == 60 and len(smoke) == 8
    assert [s.id for s in smoke] == list(V1_SMOKE_CASE_IDS)
    restricted = []
    for scenario in scenarios + special:
        report = validate_public_catalog(
            scenario.public,
            case_id=scenario.id,
            restriction=scenario.catalog_restriction,
        )
        assert report.ok, (scenario.id, report.issues)
        if scenario.catalog_restriction is None:
            assert list(scenario.public.catalog.pairs) == list(V1_PAIR_IDS)
        else:
            restricted.append(scenario.id)
            assert scenario.catalog_restriction.reason in {
                "required_planner_unavailable", "explicit_control_counterexample",
            }
            # Restriction metadata is private and never serialized into public input.
            public_text = json.dumps(scenario.public.public_dict(), ensure_ascii=False)
            assert scenario.catalog_restriction.id not in public_text
            assert "catalog_restriction" not in public_text
            assert "expected_terminal" not in public_text
    assert restricted == [
        "v1-standalone-contrast_pair_unavailable-b1",
        "v1-standalone-contrast_pair_unavailable-b3",
        "v1-blocked-b3",
    ]
    # Shortened or substituted serialized catalog stops with case id and set diff.
    for bad in (
        ["pilz_industrial_motion_planner/PTP", "pilz_industrial_motion_planner/LIN", "ompl/RRTConnect"],
        [("ompl/Thunder" if pair == "ompl/TRRT" else pair) for pair in V1_PAIR_IDS],
    ):
        report = validate_public_catalog(
            {**scenarios[0].public.public_dict(), "catalog": {**scenarios[0].public.public_dict()["catalog"], "pairs": bad}},
            case_id="case-x",
        )
        assert not report.ok
        assert report.case_id == "case-x"
        assert (report.missing or report.unexpected or report.duplicates)
        with pytest.raises(Exception) as exc:
            report.raise_for_errors()
        assert "case-x" in str(exc.value)


def test_messages_include_compact_guide_for_all_roles_forms_and_versions() -> None:
    scenario = next(s for s in build_v1_pilot_scenarios() if s.id == "v1-transfer-b0-parent")
    public = scenario.public
    answer = plan_answer_v1(public)
    guide_pairs = list(public.catalog.pairs)
    program_direct = render_program(public, variant="direct")
    program_reasoning = render_program(public, variant="reasoning")
    check_messages = render_program_check(public, answer)
    rationale_messages = render_rationale(public, answer)
    rationale = generate_rationale_v1(answer, public=public)
    rationale_check_messages = render_rationale_check(public, answer, rationale)
    repair_messages = render_program_repair(
        public,
        answer,
        [{"code": "INVALID_OUTCOME", "path": ["edges", 0, "on"], "message": "bad"}],
    )
    task_messages = render_task({
        "scene": public.public_dict()["scene"],
        "robot": public.public_dict()["robot"],
        "tools": public.public_dict()["tools"],
        "requirements": public.public_dict()["requirements"],
        "catalog": public.public_dict()["catalog"],
        "allowed_goal_family": scenario.family,
        "language": "ru",
        "style": "natural",
    })
    task_check_messages = render_task_check(
        task_messages[1].content and json.loads(task_messages[1].content) or {},
        "Перенеси кубик в зону B.",
        catalog=public.public_dict()["catalog"],
    )
    for label, messages in (
        ("program_direct", program_direct),
        ("program_reasoning", program_reasoning),
        ("program_check", check_messages),
        ("rationale", rationale_messages),
        ("rationale_check", rationale_check_messages),
        ("repair", repair_messages),
    ):
        system = messages[0].content
        assert GUIDE_VERSION in system, label
        assert v1_planner_guide_hash() in system, label
        assert "expected_terminal" not in system and "hidden_checks" not in system
        # Parse guide part after vocabulary/example; it is valid compact payload.
        compact = compact_guide_payload(guide_pairs)
        assert json.dumps(compact, ensure_ascii=False, sort_keys=True, separators=(",", ":")) in system, label
    # Task/task_check get generic constraints without target planner names.
    for messages in (task_messages, task_check_messages):
        system = messages[0].content
        assert json.dumps(TASK_PLANNING_CONSTRAINTS, ensure_ascii=False, sort_keys=True, separators=(",", ":")) in system
        for pair in ("RRTConnect", "RRTstar", "ompl/", "pilz_industrial_motion_planner/"):
            assert pair not in system
        assert "hidden_checks" not in messages[1].content and "expected_terminal" not in messages[1].content
    # Prompt hashes/version include guide metadata.
    assert PROMPT_VERSION == "v1-prompts-7"
    hashes = prompt_template_hashes()
    assert "guide_hash" not in hashes  # hashes map role -> digest, deterministic
    assert prompt_set_hash() == prompt_set_hash()
    assert all(len(value) == 64 for value in hashes.values())
    # Same public/answer gets deterministic guide block; order of catalog input
    # does not change compact guide payload bytes.
    permuted = copy.deepcopy(public.public_dict())
    permuted["catalog"]["pairs"] = list(reversed(permuted["catalog"]["pairs"]))
    assert compact_guide_payload(permuted["catalog"]["pairs"]) == compact_guide_payload(guide_pairs)
    # Real message context overflow stops before provider with no truncation.
    small = load_config(ROOT / "configs/v1_pilot.yaml").model_copy(
        update={"budget": load_config(ROOT / "configs/v1_pilot.yaml").budget.model_copy(
            update={"max_input_per_call": 1000}
        )}
    )
    request = StageRequest(stage="program", messages=program_direct)
    with pytest.raises(ProviderError) as exc:
        check_v1_context_bound(request, small)
    assert exc.value.error_class == "context_overflow"
    assert "truncation" in exc.value.message


def test_presend_serialized_catalog_sabotage_stops_before_provider(tmp_path: Path, monkeypatch) -> None:
    from qwen_sg.v1_pipeline import generate_v1

    _, config = _smoke_config(tmp_path)
    calls: list[str] = []

    class Driver(ProviderRunnable):
        async def ainvoke(self, request: StageRequest, config=None, **kwargs):
            calls.append(request.stage)
            from qwen_sg.offline import offline_response_text

            return ProviderResult(
                text=offline_response_text(request),
                provider="fake", model="fake", profile="fake",
            )

    import qwen_sg.v1_pipeline as pipeline_module

    original_render_task = pipeline_module.render_task

    def sabotage(fields):
        messages = original_render_task(fields)
        payload = json.loads(messages[1].content)
        payload["catalog"]["pairs"] = [
            "pilz_industrial_motion_planner/PTP",
            "pilz_industrial_motion_planner/LIN",
            "ompl/RRTConnect",
        ]
        messages[1].content = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return messages

    monkeypatch.setattr(pipeline_module, "render_task", sabotage)
    error = None
    try:
        summary = generate_v1(
            config, "catalog-sabotage", provider_factory=lambda profile: Driver(), smoke=True
        )
        error = summary
    except Exception as exc:  # noqa: BLE001
        error = exc
    assert calls == []
    text = str(error)
    assert "catalog" in text.lower() or "v1-transfer-b0-parent" in text
    if hasattr(error, "accepted"):
        assert error.accepted == 0


def test_rationale_and_task_compat_facts_checks() -> None:
    example = load_cube_example()
    public = example.initial.public
    answer = example.initial.answer
    good = generate_rationale_v1(answer, public=public)
    assert validate_rationale_v1_local(good, answer, public) == []
    assert any(
        item["code"] == "unverified_superiority"
        for item in validate_rationale_v1_local("RRTstar оптимален и всегда лучше.", answer, public)
    )
    raw = public.public_dict()
    raw["requirements"]["planning_facts"] = {
        "version": "v1-section-facts-1",
        "path_shape": "free",
        "sufficient_time": False,
        "single_query": True,
        "repeated_queries": False,
        "same_scene": False,
        "expensive_validation_checks": False,
        "detour_allowed": True,
        "detour_required": False,
    }
    raw["catalog"]["planning_capabilities"] = {
        "version": "v1-planning-capabilities-1",
        "projection_available": False,
        "state_space_metric": False,
        "cost_function_available": False,
        "initial_trajectory_available": False,
        "map_persistence_available": False,
        "path_shortening_support": False,
        "sampling_batch_budget": False,
        "reverse_goal_available": False,
        "iteration_budget_available": False,
        "lazy_validation_allowed": False,
    }
    capped = parse_v1_public(raw)
    assert any(
        item["code"] == "unconfirmed_capability_claim"
        for item in validate_rationale_v1_local(
            "Проекция доступна и функция стоимости задана.", answer, capped
        )
    )
    # Replan facts contradiction and linear-required consistency.
    scenarios = build_v1_pilot_scenarios()
    cont = next(s for s in scenarios if s.id == "v1-transfer-b0-continuation")
    cont_raw = cont.public.public_dict()
    cont_raw["requirements"]["planning_facts"]["detour_required"] = True
    cont_raw["scene"]["relations"] = [
        {"from": "current", "to": "B2", "direct": True, "detour": False, "shared": True, "clearance": "normal"}
    ]
    broken = parse_v1_public(cont_raw)
    report = validate_task_compatibility(broken, allowed_family="transfer")
    assert not report.ok
    assert any(issue.code == "task_catalog_contradiction" for issue in report.issues)


def test_guide_teaching_control_scenes_and_split_isolation() -> None:
    knowledge = evaluate_guide_knowledge()
    assert knowledge["guide_valid"] is True
    assert knowledge["teaching_valid"] is True
    assert knowledge["teaching_positive_count"] >= 31
    assert knowledge["teaching_counterexample_count"] >= 31
    assert len({case.pair_id for case in V1_TEACHING_CASES}) == 31
    assert validate_teaching_cases().valid
    assert knowledge["control_scene_validation_valid"] is True
    assert knowledge["control_scenes_total"] == 14
    assert knowledge["control_scenes_passed"] == 14
    assert knowledge["control_scenes_failed"] == []
    assert knowledge["changed_conditions_passed"] is True
    assert knowledge["changed_condition_groups"]
    assert knowledge["group_split_leaks"] == {}
    assert knowledge["base_scene_split_leaks"] == {}
    control = load_control_scenes()
    assert validate_control_scene_set(control).valid
    by_id = {scene.id: scene for scene in control.scenes}
    assert by_id["control-detour-fast"].expected["preferred_pairs"] == ["ompl/RRTConnect"]
    assert by_id["control-detour-cost"].expected["preferred_pairs"] == ["ompl/RRTstar"]
    assert by_id["control-mandatory-descend-lin-unavailable"].expected["blocked"] is True


def test_offline_smoke_export_and_coverage_report_versions(tmp_path: Path) -> None:
    from qwen_sg.v1_pipeline import generate_v1
    from qwen_sg.v1_export import export_v1_run
    from qwen_sg.v1_corpus import compute_v1_coverage, load_v1_cases, assign_v1_groups, v1_pilot_quotas
    from qwen_sg.store import Store
    from qwen_sg.v1_scenarios import build_v1_pilot_scenarios

    config_path, config = _smoke_config(tmp_path)
    summary = generate_v1(config, "smoke-stage-c", smoke=True)
    assert summary.status == "completed" and summary.accepted == 8
    # Smoke export remains forbidden; pilot export is verified separately.
    with pytest.raises(Exception) as exc:
        export_v1_run("smoke-stage-c", tmp_path / "export", database_path=config.database_path)
    assert "smoke_export_forbidden" in str(exc.value)
    store = Store(config.database_path)
    try:
        cases = load_v1_cases(store, "smoke-stage-c")
    finally:
        store.close()
    full_scenarios = build_v1_pilot_scenarios()
    assignment = assign_v1_groups(
        full_scenarios, seed=config.seed,
        quotas=v1_pilot_quotas(60, config=config),
    )
    coverage = compute_v1_coverage(cases, assignment=assignment, config=config)
    assert coverage.guide_version == GUIDE_VERSION
    assert coverage.guide_hash == v1_planner_guide_hash()
    assert coverage.knowledge["guide_valid"] is True
    assert coverage.knowledge["teaching_valid"] is True
    assert coverage.knowledge["control_scenes_passed"] == 14
    assert coverage.by_pair_goal
    assert coverage.pair_stages
    assert coverage.coverage_deficits
    assert coverage.full_release_allowed is False
