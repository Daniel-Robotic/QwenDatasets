from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sg2_corpus_support import (
    CATALOG_PATH,
    OLD_PILOT_CONFIG,
    OLD_SCALE_CONFIG,
    PILOT_CONFIG,
    SNAPSHOT_PATH,
    catalog,
    pilot_config,
    pilot_config_raw,
    registry,
    with_snapshot_copy,
)

from qwen_sg.config import Config, load_config
from qwen_sg.dedup import DedupIndex
from qwen_sg.llm.base import (
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    canonical_json,
)
from qwen_sg.offline import OfflineProvider
from qwen_sg.prompt import render
from qwen_sg.providers import Profile
from qwen_sg.registry import snapshot_digest, verify_snapshot_hash
from qwen_sg.scenarios import bracket_key_scenario, build_scenarios
from qwen_sg.sg2_models import (
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2PublicCase,
    Sg2Ready,
)
from qwen_sg.store import Store

# ---------------------------------------------------------------------------
# Configuration / profile / preflight
# ---------------------------------------------------------------------------


def test_sg2_pilot_config_defines_contract_snapshot_and_quotas(tmp_path: Path) -> None:
    assert PILOT_CONFIG.exists()
    cfg = load_config(PILOT_CONFIG)
    assert cfg.contract_version == "sg-2"
    assert cfg.target_cases == 60
    assert cfg.splits == {"train": 36, "validation": 12, "test": 12}
    assert cfg.status_counts == {
        "ready": 40,
        "blocked": 10,
        "clarification_required": 10,
    }
    assert cfg.ready_family_counts == {
        "handover": 20,
        "tool_use": 12,
        "simple_placement": 8,
    }
    assert cfg.coverage == "partial"
    assert cfg.binding_status == "binding_unverified"
    assert cfg.registry_snapshot
    assert cfg.registry_hash
    snap = registry()
    assert cfg.registry_hash == snap.hash == snapshot_digest(snap)
    assert verify_snapshot_hash(snap)
    # Reproducible local snapshot copy is shipped inside package catalogs.
    assert SNAPSHOT_PATH.exists()
    assert cfg.motion_catalog == "cobot_v2"
    assert CATALOG_PATH.exists()

    # Old configs stay sg-1 with no profile requirements.
    old = load_config(OLD_PILOT_CONFIG)
    assert old.contract_version == "sg-1"
    assert old.registry_snapshot is None
    assert old.registry_hash is None
    assert load_config(OLD_SCALE_CONFIG).contract_version == "sg-1"
    old_scenarios = build_scenarios(old)
    assert len(old_scenarios) == 60
    assert all(s.answer.get("version") == "sg-1" for s in old_scenarios)


def test_sg2_preflight_partial_pilot_allowed_full_release_forbidden(tmp_path: Path) -> None:
    from qwen_sg.quotas import preflight

    cfg = pilot_config(tmp_path)
    report = preflight(cfg)
    assert report.ok, report.errors
    assert report.network_requests == 0
    assert report.generation_started is False
    assert report.split_quotas == {"train": 36, "validation": 12, "test": 12}
    assert report.status_quotas["train"] == {
        "ready": 24,
        "blocked": 6,
        "clarification_required": 6,
    }
    assert report.status_quotas["validation"] == {
        "ready": 8,
        "blocked": 2,
        "clarification_required": 2,
    }
    assert report.status_quotas["test"] == {
        "ready": 8,
        "blocked": 2,
        "clarification_required": 2,
    }
    assert report.family_quotas["train"] == {
        "handover": 12,
        "tool_use": 7,
        "simple_placement": 5,
    }
    assert report.family_quotas["validation"] == {
        "handover": 4,
        "tool_use": 3,
        "simple_placement": 1,
    }
    assert report.family_quotas["test"] == {
        "handover": 4,
        "tool_use": 2,
        "simple_placement": 2,
    }
    assert report.coverage == "partial"
    assert report.gaps
    assert "chomp/CHOMP" in report.gaps
    assert report.binding_status == "binding_unverified"
    assert report.profile_version == registry().profile_version
    assert report.snapshot_hash == registry().hash
    assert report.snapshot_verified is True
    assert report.physical_feasibility == "not_evaluated"

    # Full release / 50k is forbidden with a partial snapshot.
    raw = pilot_config_raw(tmp_path)
    raw.update(
        {
            "target_cases": 50000,
            "max_candidates": 500000,
            "splits": {"train": 40000, "validation": 5000, "test": 5000},
        }
    )
    full_cfg = Config.model_validate(raw)
    full_report = preflight(full_cfg)
    assert not full_report.ok
    assert any(
        "full_release_forbidden" in error or "FULL_CORPUS_RELEASE_FORBIDDEN" in error
        for error in full_report.errors
    ), full_report.errors
    assert full_report.coverage == "partial"
    assert full_report.snapshot_verified is True


def test_sg2_preflight_rejects_snapshot_hash_gaps_and_quota_conflicts(
    tmp_path: Path,
) -> None:
    from qwen_sg.quotas import preflight

    base = pilot_config(tmp_path)
    assert preflight(base).ok

    # Snapshot hash does not match config.
    changed = base.model_copy(update={"registry_hash": "sha256:" + "0" * 64})
    report = preflight(changed)
    assert not report.ok
    assert any("snapshot_hash_mismatch" in e for e in report.errors), report.errors
    assert report.snapshot_verified is False

    # Missing snapshot file is reported offline without any network call.
    missing = base.model_copy(update={"registry_snapshot": str(tmp_path / "missing.yaml")})
    report_missing = preflight(missing)
    assert not report_missing.ok
    assert any("local_resource_missing" in e or "registry_snapshot" in e for e in report_missing.errors)
    assert report_missing.network_requests == 0

    # Quota conflicts: status totals or family totals disagree with target.
    conflict = Config.model_validate(
        pilot_config_raw(
            tmp_path,
            status_counts={"ready": 39, "blocked": 10, "clarification_required": 11},
        )
    )
    report_conflict = preflight(conflict)
    assert not report_conflict.ok
    assert any("quota_conflict" in e for e in report_conflict.errors), report_conflict.errors

    conflict_family = Config.model_validate(
        pilot_config_raw(
            tmp_path,
            ready_family_counts={"handover": 19, "tool_use": 12, "simple_placement": 9},
        )
    )
    report_family = preflight(conflict_family)
    assert not report_family.ok
    assert any("quota_conflict" in e for e in report_family.errors), report_family.errors

    # Unknown families and split sum mismatch are also explicit conflicts.
    bad_split = Config.model_validate(
        pilot_config_raw(tmp_path, splits={"train": 30, "validation": 15, "test": 15})
    )
    rbad = preflight(bad_split)
    assert not rbad.ok
    assert any("split_sum" in e or "quota_conflict" in e for e in rbad.errors)

    bad_family = Config.model_validate(
        pilot_config_raw(
            tmp_path,
            ready_family_counts={"handover": 20, "tool_use": 12, "unknown": 8},
        )
    )
    rfam = preflight(bad_family)
    assert not rfam.ok
    assert any("quota_conflict" in e or "unknown" in e for e in rfam.errors)


def test_sg2_fingerprint_includes_version_profile_snapshot_and_quotas(
    tmp_path: Path,
) -> None:
    c1 = load_config(PILOT_CONFIG)
    c2 = load_config(PILOT_CONFIG)
    kwargs = {"catalog_hash": "cat", "template_hash": "tpl"}
    fp1 = c1.fingerprint(**kwargs, profile_hash=registry().hash)
    assert fp1 == c2.fingerprint(**kwargs, profile_hash=registry().hash)

    # Changing the profile hash, coverage, version, binding status or quotas
    # changes the fingerprint and therefore requires a new run_id.
    changed_hash = c1.model_copy(update={"registry_hash": "sha256:" + "1" * 64})
    assert changed_hash.fingerprint(**kwargs, profile_hash="sha256:" + "1" * 64) != fp1
    changed_cov = c1.model_copy(update={"coverage": "full"})
    assert changed_cov.fingerprint(**kwargs, profile_hash=registry().hash) != fp1
    changed_count = c1.model_copy(
        update={"status_counts": {"ready": 41, "blocked": 9, "clarification_required": 10}}
    )
    assert changed_count.fingerprint(**kwargs, profile_hash=registry().hash) != fp1
    sg1 = load_config(OLD_PILOT_CONFIG)
    assert sg1.fingerprint(**kwargs) != c1.fingerprint(**kwargs, profile_hash=registry().hash)

    # Changing the actual snapshot content while reusing run_id must fail.
    from qwen_sg.pipeline import generate
    from qwen_sg.store import RunConfigMismatch

    cfg = pilot_config(tmp_path)
    summary = generate(cfg, "fingerprint-run")
    assert summary.status == "completed"
    assert summary.accepted == 60

    changed_path, changed_snap = with_snapshot_copy(
        tmp_path, profile_version="cobot-dev-0a8ab33a-partial-2"
    )
    cfg2 = pilot_config(tmp_path)
    cfg2 = cfg2.model_copy(
        update={
            "registry_snapshot": str(changed_path),
            "registry_hash": changed_snap.hash,
            "profile_version": changed_snap.profile_version,
        }
    )
    with pytest.raises(RunConfigMismatch):
        generate(cfg2, "fingerprint-run")

    # Quota change with the same run_id is also rejected before generation.
    cfg3 = pilot_config(tmp_path, max_candidates=601)
    with pytest.raises(RunConfigMismatch):
        generate(cfg3, "fingerprint-run")


# ---------------------------------------------------------------------------
# Generation, split, coverage, contrast variants, test-only
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sg2_pilot_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    from qwen_sg.pipeline import generate

    tmp = tmp_path_factory.mktemp("sg2-pilot")
    cfg = pilot_config(tmp)
    run_id = "sg2-pilot"
    summary = generate(cfg, run_id)
    assert summary.status == "completed", summary
    assert summary.accepted == 60, summary
    assert summary.rejected == 0, summary
    assert summary.ready == 40
    assert summary.blocked == 10
    assert summary.clarification_required == 10
    # RunSummary.families counts all accepted cases by primary family:
    # 20/12/8 ready plus blocked simple_placement (10) and clarification
    # families (4 handover / 6 tool_use).
    assert summary.families == {
        "handover": 24,
        "tool_use": 18,
        "simple_placement": 18,
    }
    return {"db": cfg.database_path, "run_id": run_id, "config": cfg}


def test_sg2_pilot_generation_60_cases_split_quotas_and_trace_coverage(
    sg2_pilot_run: dict,
) -> None:
    from qwen_sg.sg2_corpus import (
        assign_sg2_groups,
        compute_sg2_coverage,
        load_sg2_cases,
        sg2_pilot_quotas,
        validate_sg2_corpus,
    )
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios

    run = sg2_pilot_run
    store = Store(run["db"])
    try:
        row = store.get_run(run["run_id"])
        assert row is not None
        assert row["contract_version"] == "sg-2"
        assert row["profile_version"] == registry().profile_version
        assert row["profile_hash"] == registry().hash
        cases = load_sg2_cases(store, run["run_id"])
        stored_report = store.load_sg2_report(run["run_id"])
    finally:
        store.close()
    assert len(cases) == 60
    assert all(c.contract_version == "sg-2" for c in cases)
    assert all(c.decision == "accepted" for c in cases)
    assert all(c.profile_version == registry().profile_version for c in cases)
    assert stored_report is not None
    assert stored_report.passed is True, stored_report.errors

    # Splits are assigned from groups before answer generation and are stable.
    scenarios = build_sg2_pilot_scenarios()
    quotas = sg2_pilot_quotas(60, config=run["config"])
    assignment = assign_sg2_groups(scenarios, seed=run["config"].seed, quotas=quotas)
    assert assignment == assign_sg2_groups(
        scenarios, seed=run["config"].seed, quotas=quotas
    )
    split_counts: dict[str, int] = {}
    status_split: dict[str, dict[str, int]] = {}
    family_split: dict[str, dict[str, int]] = {}
    for case in cases:
        split = assignment[case.case_id]
        split_counts[split] = split_counts.get(split, 0) + 1
        status_split.setdefault(split, {})[case.status] = (
            status_split.setdefault(split, {}).get(case.status, 0) + 1
        )
        if case.status == "ready":
            family_split.setdefault(split, {})[case.family] = (
                family_split.setdefault(split, {}).get(case.family, 0) + 1
            )
    assert split_counts == {"train": 36, "validation": 12, "test": 12}
    for split in ("train", "validation", "test"):
        assert status_split[split] == {
            "ready": 8 if split != "train" else 24,
            "blocked": 6 if split == "train" else 2,
            "clarification_required": 6 if split == "train" else 2,
        }
    assert family_split["train"] == {
        "handover": 12,
        "tool_use": 7,
        "simple_placement": 5,
    }
    assert family_split["validation"] == {
        "handover": 4,
        "tool_use": 3,
        "simple_placement": 1,
    }
    assert family_split["test"] == {
        "handover": 4,
        "tool_use": 2,
        "simple_placement": 2,
    }

    report = validate_sg2_corpus(
        cases,
        assignment,
        config=run["config"],
        registry=registry(),
    )
    assert report.passed, report.errors
    assert report.deficits == {}
    assert report.coverage.contract_version == "sg-2"
    assert report.coverage.binding_status == "binding_unverified"
    assert report.coverage.physical_feasibility == "not_evaluated"

    coverage = compute_sg2_coverage(cases, registry=registry())
    # Per split actual selected branches include PTP, LIN and allowed OMPL.
    for split in ("train", "validation", "test"):
        planners = coverage.planners_by_split[split]
        assert planners.get("PTP", 0) > 0, (split, planners)
        assert planners.get("LIN", 0) > 0, (split, planners)
        assert planners.get("RRTConnect", 0) > 0, (split, planners)
        assert coverage.selected_pairs_by_split[split].get("pilz/PTP", 0) > 0
        assert coverage.selected_pairs_by_split[split].get("pilz/LIN", 0) > 0
        assert coverage.selected_pairs_by_split[split].get("ompl/RRTConnect", 0) > 0
        assert coverage.status_by_split[split]["ready"] == (24 if split == "train" else 8)
        assert coverage.status_by_split[split]["blocked"] == (6 if split == "train" else 2)
        assert (
            coverage.status_by_split[split]["clarification_required"]
            == (6 if split == "train" else 2)
        )

    # All seven goal types are selected in actual traces, not merely present.
    assert set(coverage.goal_types) >= {
        "joints",
        "named",
        "pose",
        "relative",
        "cartesian",
        "circular",
        "sequence",
    }
    # Special modes / reactions selected in actual traces.
    modes = coverage.special_modes
    for required in (
        "circular_goal",
        "sequence_goal",
        "circ_segment",
        "parallel",
        "trajectory",
        "servo",
        "cancel",
        "stop",
        "stop_and_lock",
        "reset",
        "feedback_loss",
        "blocked",
    ):
        assert modes.get(required, 0) > 0, (required, modes)
    assert set(coverage.actions) >= {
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
    }
    # Separate counters for proposed/selected/checked/rejected variants.
    variants = coverage.variants
    assert variants["proposed"] > 0
    assert variants["checked"] == variants["proposed"]
    assert variants["selected"] > 0
    assert variants["rejected"] > 0
    assert variants["selected"] <= variants["checked"]
    # Every selected pair is present in the snapshot and supports its goal.
    for pair_id in coverage.selected_pairs:
        assert pair_id in registry().pairs
        for goal_type in coverage.selected_goal_types_by_pair[pair_id]:
            assert goal_type in registry().pairs[pair_id].supported_goals


def test_sg2_fallback_branch_not_selected_does_not_close_coverage(
    sg2_pilot_run: dict,
) -> None:
    from qwen_sg.sg2_corpus import compute_sg2_coverage, load_sg2_cases

    store = Store(sg2_pilot_run["db"])
    try:
        cases = load_sg2_cases(store, sg2_pilot_run["run_id"])
    finally:
        store.close()
    # A subset with a free-approach handover case selecting only PTP; the OMPL
    # fallback is proposed/checked/rejected but must not count as selected.
    subset = None
    for case in cases:
        if (
            case.status == "ready"
            and case.family == "handover"
            and any(
                trace.get("passed")
                and "RRTConnect"
                not in str(trace.get("payload", {}))
                for trace in case.traces
            )
        ):
            answer = json.loads(case.answer_json)
            text = json.dumps(answer, ensure_ascii=False)
            if "RRTConnect" in text and "when" in text:
                subset = [case]
                break
    assert subset is not None
    report = compute_sg2_coverage(subset, registry=registry())
    assert report.planners.get("PTP", 0) > 0
    assert report.variants["proposed"] > report.variants["selected"]
    # The unselected fallback in this subset is rejected, not selected.
    assert report.planners.get("RRTConnect", 0) == 0


def test_sg2_contrast_variants_share_group_split_and_change_choices(
    sg2_pilot_run: dict,
) -> None:
    from qwen_sg.sg2_corpus import assign_sg2_groups, load_sg2_cases, sg2_pilot_quotas
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios

    scenarios = build_sg2_pilot_scenarios()
    groups: dict[str, list] = {}
    for scenario in scenarios:
        groups.setdefault(scenario.group_id, []).append(scenario)
    contrast_groups = [g for g in groups.values() if len(g) > 1 and not g[0].test_only]
    assert contrast_groups
    contrast = contrast_groups[0]
    requirements = {item.meta.get("requirement") for item in contrast}
    assert {
        "free_approach",
        "strict_linear",
        "arc",
        "through_points",
        "single_cycle",
    } <= requirements
    cfg = sg2_pilot_run["config"]
    assignment = assign_sg2_groups(
        scenarios, seed=cfg.seed, quotas=sg2_pilot_quotas(60, config=cfg)
    )
    splits = {assignment[item.id] for item in contrast}
    assert len(splits) == 1  # all derivatives of one base stay in one split

    store = Store(sg2_pilot_run["db"])
    try:
        cases = {c.case_id: c for c in load_sg2_cases(store, sg2_pilot_run["run_id"])}
    finally:
        store.close()
    chosen: dict[str, dict] = {}
    for item in contrast:
        case = cases[item.id]
        answer = json.loads(case.answer_json)
        motions = [
            motion
            for task in answer["tasks"]
            for step in task.get("steps", [])
            for motion in (step.get("motion") or [])
        ]
        planners = {
            (motion.get("pipeline"), motion.get("planner"), motion.get("goal_type"))
            for motion in motions
        }
        chosen[item.meta["requirement"]] = {
            "answer": answer,
            "planners": planners,
            "goal_types": {m.get("goal_type") for m in motions},
        }
    # Free approach keeps alternatives with the correct ordered choices.
    free_motions = [
        m
        for task in chosen["free_approach"]["answer"]["tasks"]
        for step in task["steps"]
        if step["action"] == "move_above"
        for m in step["motion"]
        if m["goal_type"] == "pose" and m.get("planner") in {"PTP", "RRTConnect"}
    ]
    assert {(m["pipeline"], m["planner"]) for m in free_motions} >= {
        ("pilz", "PTP"),
        ("ompl", "RRTConnect"),
    }
    # Strict linear has no detour fallback and selects only LIN for approach.
    assert ("pilz", "LIN", "pose") in chosen["strict_linear"]["planners"]
    assert chosen["strict_linear"]["goal_types"] == {"pose", "relative", "named", "joints"} or "pose" in chosen["strict_linear"]["goal_types"]
    assert ("pilz", "CIRC", "circular") in chosen["arc"]["planners"]
    assert ("ompl", "RRTConnect", "cartesian") in chosen["through_points"]["planners"]
    assert ("pilz", "SEQUENCE", "sequence") in chosen["single_cycle"]["planners"]
    # Different requirements produce different correct choices, not one answer.
    signatures = {
        json.dumps(sorted(v["planners"]), ensure_ascii=False)
        for v in chosen.values()
    }
    assert len(signatures) >= 4


def test_sg2_closed_test_inputs_byte_identical_and_no_reference_leak(
    sg2_pilot_run: dict,
) -> None:
    from qwen_sg.sg2_corpus import assign_sg2_groups, load_sg2_cases, sg2_pilot_quotas
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios

    cfg = sg2_pilot_run["config"]
    scenarios = build_sg2_pilot_scenarios()
    assignment = assign_sg2_groups(
        scenarios, seed=cfg.seed, quotas=sg2_pilot_quotas(60, config=cfg)
    )
    store = Store(sg2_pilot_run["db"])
    try:
        cases = {c.case_id: c for c in load_sg2_cases(store, sg2_pilot_run["run_id"])}
    finally:
        store.close()
    cat = catalog()
    test_cases = [c for c in cases.values() if assignment[c.case_id] == "test"]
    assert len(test_cases) == 12
    test_ids = {c.case_id for c in test_cases}

    # test_only and all its derivatives stay in test only.
    for c in cases.values():
        if c.test_only:
            assert c.case_id in test_ids
        if c.meta.get("test_only_base"):
            assert c.case_id in test_ids
            assert c.test_only

    for case in test_cases:
        messages = render(case.public, cat)
        assert [m.role for m in messages] == ["system", "user"]
        system, user = messages[0].content, messages[1].content
        # Closed reference, answer, events, traces and hidden markup never leak.
        assert "assistant" not in system.lower()
        assert "world_facts" not in system
        assert "expected" not in system
        assert "link_lost" not in system
        assert "future_failure" not in system
        assert '"events"' not in system
        assert '"expected"' not in system
        assert '"trace_id"' not in system
        assert case.answer_json not in system
        assert case.answer_json not in user
        assert case.rationale not in system
        for trace in case.traces:
            assert trace["trace_id"] not in system
        assert user == case.public.task
        # Public test case itself contains only public fields.
        public_text = case.public.model_dump_json()
        assert "events" not in public_text
        assert "expected" not in public_text
        assert "world_facts" not in public_text

    # Changing only hidden data/future failure leaves public system/user bytes
    # identical for a closed test derivative.
    pilot_scenarios = {s.id: s for s in scenarios}
    test_scenario = next(
        s for s in scenarios if assignment[s.id] == "test" and s.status == "ready"
    )
    base_case = cases[test_scenario.id]
    first = render(base_case.public, cat)
    # Hidden data change: different runtime facts/events, same public case.
    hidden_changed = pilot_scenarios[test_scenario.id]
    modified_scenario = hidden_changed.model_copy(
        update={
            "facts": {**hidden_changed.facts, "available": False},
            "traces": [
                trace.model_copy(
                    update={
                        "id": trace.id + "_future_failure",
                        "events": [
                            *trace.events,
                            {"at": 99, "kind": "link_lost", "reason": "network_down"},
                        ],
                    }
                )
                for trace in hidden_changed.traces
            ],
        }
    )
    second = render(modified_scenario.public_case(), cat)
    assert first == second
    assert first[0].content.encode("utf-8") == second[0].content.encode("utf-8")
    assert first[1].content.encode("utf-8") == second[1].content.encode("utf-8")
    # Original scenario objects and public case were not mutated.
    assert base_case.public.task == test_scenario.task_text
    assert hidden_changed.meta.get("requirement") == test_scenario.meta.get("requirement")


# ---------------------------------------------------------------------------
# sg-1 migration / recipe re-labelling and old artifacts
# ---------------------------------------------------------------------------


def test_sg2_migration_maps_candidates_rejects_ambiguity_and_keeps_old_jsonl(
    tmp_path: Path, pilot_run: tuple[str, str]
) -> None:
    from qwen_sg.export import export_run
    from qwen_sg.scenarios import _blocked_variant, _clarification_variant
    from qwen_sg.sg2_corpus import MigrationRejection, migrate_sg1_recipe

    sg1 = bracket_key_scenario()
    migrated = migrate_sg1_recipe(
        sg1.answer,
        sg1.public_case(),
        catalog=catalog(),
        registry=registry(),
        case_id=sg1.id,
    )
    assert isinstance(migrated, Sg2Ready)
    motions = []
    for procedure in migrated.procedures.values():
        for step in procedure.steps or []:
            for motion in step.motion or []:
                if hasattr(motion, "pipeline"):
                    motions.append((motion.pipeline, motion.planner))
    for task in migrated.tasks:
        for step in task.steps or []:
            for motion in step.motion or []:
                if hasattr(motion, "pipeline"):
                    motions.append((motion.pipeline, motion.planner))
    assert ("pilz", "PTP") in motions
    assert ("pilz", "LIN") in motions
    assert ("ompl", "RRTConnect") in motions
    # Candidate is validated against the strict sg-2 contract and compiler.
    parsed = json.loads(canonical_json(migrated.model_dump(mode="json")))
    from qwen_sg.models import parse_answer, public_case_from_raw

    answer = parse_answer(json.dumps(parsed, ensure_ascii=False))
    assert isinstance(answer, Sg2Ready)
    public = public_case_from_raw({"public": sg1.public_case().model_dump(mode="json", exclude={"task"}) | {"version": "sg-2", "catalog": "cobot_v2", "task": sg1.task_text}})
    assert isinstance(public, Sg2PublicCase)

    # Blocked and clarification recipes keep their three-way classification.
    blocked_mig = migrate_sg1_recipe(
        _blocked_variant(0).answer,
        _blocked_variant(0).public_case(),
        catalog=catalog(),
        registry=registry(),
        case_id="blocked",
    )
    assert isinstance(blocked_mig, Sg2Blocked)
    clar_mig = migrate_sg1_recipe(
        _clarification_variant(0).answer,
        _clarification_variant(0).public_case(),
        catalog=catalog(),
        registry=registry(),
        case_id="clar",
    )
    assert isinstance(clar_mig, Sg2ClarificationRequired)

    # Ambiguous goal type (move above a part can mean pose/cartesian/...).
    from qwen_sg.scenarios import _simple_placement_variant

    placement = _simple_placement_variant(1)
    rejected = migrate_sg1_recipe(
        placement.answer,
        placement.public_case(),
        catalog=catalog(),
        registry=registry(),
        case_id=placement.id,
    )
    assert isinstance(rejected, MigrationRejection)
    assert rejected.code == "AMBIGUOUS_GOAL_TYPE"

    # Unknown planner and incompatible action/goal are rejected as candidates.
    bad_answer = copy.deepcopy(sg1.answer)
    bad_answer["tasks"][0]["call"] = None
    # use a procedure call recipe mutation through procedures
    bad = copy.deepcopy(sg1.answer)
    bad["procedures"]["handover"]["steps"][0]["motion"][0]["planner"] = "unknown_planner"
    bad_rej = migrate_sg1_recipe(
        bad, sg1.public_case(), catalog=catalog(), registry=registry(), case_id="bad"
    )
    assert isinstance(bad_rej, MigrationRejection)
    assert bad_rej.code in {"UNKNOWN_PLANNER", "AMBIGUOUS_GOAL_TYPE"}

    # Old sg-1 pilot export bytes do not change after running migration on it.
    db, run_id = pilot_run
    out1 = tmp_path / "old-export-1"
    out2 = tmp_path / "old-export-2"
    export_run(run_id, out1, database_path=db)
    store = Store(db)
    try:
        from qwen_sg.split import load_cases

        old_cases = load_cases(store, run_id)
    finally:
        store.close()
    for old_case in old_cases:
        answer = old_case.answer
        if answer is None:
            continue
        migrate_sg1_recipe(
            answer,
            old_case.public,
            catalog=catalog(),
            registry=registry(),
            case_id=old_case.case_id,
        )
    export_run(run_id, out2, database_path=db)
    for split in ("train", "validation", "test"):
        rel = Path("direct") / f"{split}.jsonl"
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes()
        first_line = (out2 / rel).read_text(encoding="utf-8").splitlines()[0]
        content = json.loads(first_line)["messages"][2]["content"]
        assert json.loads(content)["version"] == "sg-1"


def test_sg2_versions_profiles_are_isolated_in_runs_export_dedup_and_groups(
    sg2_pilot_run: dict, tmp_path: Path
) -> None:
    from qwen_sg.export import export_run
    from qwen_sg.sg2_corpus import (
        assign_sg2_groups,
        load_sg2_cases,
        sg2_pilot_quotas,
        validate_sg2_corpus,
    )
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios
    from qwen_sg.store import RunConfigMismatch

    run = sg2_pilot_run
    # sg-2 export uses the paired layout and its own contract manifest; sg-1
    # manifests/exports stay untouched.
    out = tmp_path / "sg2-export"
    manifest = export_run(run["run_id"], out, database_path=run["db"])
    assert manifest.contract_version == "sg-2"
    assert manifest.coverage == "partial"
    assert manifest.gaps_count == 26
    assert manifest.full_release_allowed is False
    assert (out / "manifest.json").is_file()
    assert (out / "direct" / "test.jsonl").is_file()
    assert (out / "reasoning" / "test.jsonl").is_file()
    assert (out / "test_inputs.jsonl").is_file()

    # Mixing versions under one run_id is rejected.
    cfg_sg1 = load_config(OLD_PILOT_CONFIG)
    cfg_sg1 = cfg_sg1.model_copy(update={"database_path": str(tmp_path / "mix.sqlite3")})
    from qwen_sg.pipeline import generate as generate_run

    assert generate_run(cfg_sg1, "mix").status == "completed"
    cfg_sg2 = pilot_config(tmp_path)
    cfg_sg2 = cfg_sg2.model_copy(update={"database_path": str(tmp_path / "mix.sqlite3")})
    with pytest.raises(RunConfigMismatch):
        generate_run(cfg_sg2, "mix")

    # Dedup index rejects mixing sg-1 and sg-2/profile variants.
    from qwen_sg.models import Case

    sg1_case = Case.from_scenario(bracket_key_scenario())
    store = Store(run["db"])
    try:
        sg2_cases = load_sg2_cases(store, run["run_id"])
    finally:
        store.close()
    idx = DedupIndex()
    idx.add_case(sg1_case)
    with pytest.raises(ValueError, match="mixed_contract_version_or_profile"):
        idx.add_case(sg2_cases[0])

    idx2 = DedupIndex()
    idx2.add_case(sg2_cases[0])
    changed_profile = sg2_cases[1].model_copy(
        update={"profile_version": "other-profile-version"}
    )
    with pytest.raises(ValueError, match="mixed_contract_version_or_profile"):
        idx2.add_case(changed_profile)

    # Normalized public duplicate across groups/splits is detected by validation.
    duplicate = sg2_cases[0].model_copy(
        update={
            "case_id": "dup_public_copy",
            "group_id": "dup_public_group",
            "public": sg2_cases[0].public.model_copy(
                update={"task": "  " + sg2_cases[0].public.task + "  "}
            ),
        }
    )
    cfg = run["config"]
    scenarios = build_sg2_pilot_scenarios()
    assignment = assign_sg2_groups(
        scenarios, seed=cfg.seed, quotas=sg2_pilot_quotas(60, config=cfg)
    )
    assignment["dup_public_group"] = "test"
    report = validate_sg2_corpus(
        [*sg2_cases, duplicate],
        assignment,
        config=cfg,
        registry=registry(),
    )
    assert not report.passed
    assert any("duplicate" in e for e in report.errors), report.errors

    # Variants of one group cannot be split across splits.
    group_id = next(
        s.group_id
        for s in scenarios
        if sum(1 for other in scenarios if other.group_id == s.group_id) > 1
        and not s.test_only
    )
    members = [c for c in sg2_cases if c.group_id == group_id]
    assert len(members) >= 2
    broken = dict(assignment)
    # Assignment is keyed by group_id and case lookup resolves group; move one
    # case explicitly is impossible, so emulate corrupted per-case mapping.
    from qwen_sg.sg2_corpus import SplitAssignment

    corrupted = SplitAssignment(dict(broken), {c.case_id: c.group_id for c in sg2_cases})
    original = corrupted[members[0].case_id]
    other_split = "validation" if original != "validation" else "test"
    corrupted._case_groups[members[1].case_id] = "fake_group"
    corrupted["fake_group"] = other_split
    report_leak = validate_sg2_corpus(
        sg2_cases,
        corrupted,
        config=cfg,
        registry=registry(),
    )
    assert not report_leak.passed
    assert any("group_split_leak" in e for e in report_leak.errors), report_leak.errors


# ---------------------------------------------------------------------------
# Rationale for sg-2: no hidden leak, errors separated from program errors
# ---------------------------------------------------------------------------


def test_sg2_rationale_avoids_hidden_geometry_and_errors_are_separate(
    sg2_pilot_run: dict, tmp_path: Path
) -> None:
    from qwen_sg.rationale import validate_rationale_local
    from qwen_sg.sg2_corpus import load_sg2_cases
    from qwen_sg.sg2_planner import (
        generate_rationale_sg2,
        rationale_check_result_sg2,
    )

    store = Store(sg2_pilot_run["db"])
    try:
        cases = load_sg2_cases(store, sg2_pilot_run["run_id"])
    finally:
        store.close()
    for case in cases:
        assert case.rationale
        assert validate_rationale_local(
            case.rationale,
            case.answer,
            case.public,
            max_tokens=sg2_pilot_run["config"].export.rationale_max_tokens,
        ) == []
        lowered = case.rationale.casefold()
        for forbidden in ("координат", "будущ", "событ", "геометр", "трасс", "сустав"):
            assert forbidden not in lowered, (case.case_id, case.rationale)
        answer = json.loads(case.answer_json)
        checked = rationale_check_result_sg2(answer, case.rationale, context=case.public.public_dict())
        assert checked["verdict"] == "ok", (case.case_id, checked)
        # Offline generation from answer/context alone reproduces a valid text.
        generated = generate_rationale_sg2(answer, context=case.public.public_dict())
        assert validate_rationale_local(generated, answer, case.public) == []

    # A rationale leaking hidden events/geometry is rejected independently.
    ready_case = next(c for c in cases if c.status == "ready")
    answer = json.loads(ready_case.answer_json)
    leaked = (
        "Программа знает будущее событие отказа и координаты трассы, "
        "поэтому выбирает обход."
    )
    errors = validate_rationale_local(leaked, answer, ready_case.public)
    assert "event_leak" in errors or "hidden_event_claim" in errors
    assert "geometry_claim" in errors
    verdict = rationale_check_result_sg2(
        answer, leaked, context=ready_case.public.public_dict()
    )
    assert verdict["verdict"] == "reject"

    # Program errors and rationale errors are tracked separately: a provider
    # that always returns a bad rationale rejects only rationale, keeps the
    # verified program answer and never calls program stage again.
    cfg = pilot_config(tmp_path)
    cfg = cfg.model_copy(
        update={
            "budget": cfg.budget.model_copy(update={"max_attempts_per_stage": 1})
        }
    )

    target_case = ready_case.case_id
    calls = {"program": 0, "rationale": 0}

    def factory(profile: Profile) -> ProviderRunnable:
        base = OfflineProvider(profile)

        class BadRationale(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                if request.stage == "program":
                    calls["program"] += 1
                if request.stage == "rationale":
                    calls["rationale"] += 1
                    payload = json.loads(request.messages[-1].content)
                    answer_data = payload.get("answer") or {}
                    if (
                        request.messages[-1].content
                        and json.dumps(answer_data, ensure_ascii=False)
                    ):
                        # Detect target case by its public user task message.
                        task = request.messages[1].content
                        if task == ready_case.public.task:
                            return ProviderResult(
                                text="Будущее событие отказа и координаты трассы раскрыты.",
                                provider="offline",
                                model=profile.model,
                                profile=profile.name or "",
                            )
                return await base.ainvoke(request, config=config, **kwargs)

        return BadRationale()

    from qwen_sg.pipeline import generate

    summary = generate(cfg, "sg2-bad-rationale", provider_factory=factory)
    assert summary.status == "completed"
    assert summary.accepted == 59
    assert summary.rejected == 1
    store = Store(cfg.database_path)
    try:
        rejected = next(
            row
            for row in store.list_cases("sg2-bad-rationale")
            if row["status"] == "rejected"
        )
        assert rejected["case_id"] == target_case
        assert str(rejected["reason"]).startswith("rationale_"), rejected["reason"]
        assert rejected["answer_json"]
        # Program stage was not rewritten or retried due to rationale failure.
        attempts = store.attempts_for_case("sg2-bad-rationale", target_case)
        program_attempts = [a for a in attempts if a["stage"] == "program"]
        assert len(program_attempts) == 1
        assert any(a["stage"] == "rationale" and a["status"] == "rejected" for a in attempts)
        assert rejected["answer_json"] == canonical_json(json.loads(rejected["answer_json"]))
    finally:
        store.close()
    assert calls["program"] >= 60
    assert calls["rationale"] >= 60
