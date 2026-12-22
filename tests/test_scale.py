from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
SCALE = ROOT / "configs" / "scale.yaml"
EXAMPLE_SCALE = (
    ROOT / "openspec/changes/build-situational-dataset/examples/scale.yaml"
)
runner = CliRunner()


def _base_raw(tmp_path: Path, **updates) -> dict:
    models = tmp_path / "models"
    (models / "e5-small").mkdir(parents=True, exist_ok=True)
    (models / "tokenizer").mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(EXAMPLE_SCALE.read_text(encoding="utf-8"))
    raw["target_cases"] = 1000
    raw["max_candidates"] = 10000
    raw["splits"] = {"train": 800, "validation": 100, "test": 100}
    raw["dedup"]["model_path"] = str(models / "e5-small")
    raw["export"]["tokenizer_path"] = str(models / "tokenizer")
    raw.update(updates)
    return raw


def _config(tmp_path: Path, **updates):
    from qwen_sg.config import Config

    return Config.model_validate(_base_raw(tmp_path, **updates))


def test_scale_config_file_matches_example_schema() -> None:
    from qwen_sg.config import Config, load_config

    assert SCALE.exists(), "configs/scale.yaml must be created from examples/scale.yaml"
    example = yaml.safe_load(EXAMPLE_SCALE.read_text(encoding="utf-8"))
    loaded = yaml.safe_load(SCALE.read_text(encoding="utf-8"))
    assert set(loaded) == set(example)
    config = load_config(SCALE)
    assert isinstance(config, Config)
    assert config.target_cases == 50000
    assert config.max_cases_per_group == 10
    assert config.splits == {"train": 40000, "validation": 5000, "test": 5000}
    assert config.status_weights == {
        "ready": 80,
        "clarification_required": 10,
        "blocked": 10,
    }


def test_preflight_valid_config_reports_quotas_capacity_and_no_requests(
    tmp_path: Path,
) -> None:
    from qwen_sg.quotas import preflight

    report = preflight(_config(tmp_path))
    assert report.ok, report.errors
    assert report.network_requests == 0
    assert report.split_quotas == {"train": 800, "validation": 100, "test": 100}
    # Largest remainder on 80/10/10 of 800: 640/80/80; of 100: 80/10/10.
    assert report.status_quotas["train"] == {
        "blocked": 80,
        "clarification_required": 80,
        "ready": 640,
    }
    assert report.status_quotas["test"] == {
        "blocked": 10,
        "clarification_required": 10,
        "ready": 80,
    }
    # ready difficulty 25/45/30 of 640 = 160/288/192.
    assert report.difficulty_quotas["train"] == {
        "complex": 192,
        "intermediate": 288,
        "simple": 160,
    }
    # Event minimums use ceil: ceil(640*20/100)=128 etc.
    assert report.event_min["train"]["branch_switch"] == 128
    assert report.event_min["train"]["planner_switch"] == 96
    assert report.event_min["train"]["continuation"] == 64
    assert report.event_min["train"]["strict_order"] == 64
    # 20% of test 100 = 20 test-only cases.
    assert report.test_only_min == {"test": 20, "validation": 0, "train": 0}
    assert report.required_groups == 100
    assert report.available_groups >= report.required_groups
    assert report.capacity_total >= 1000


def test_preflight_rejects_invalid_split_sum_and_weights(tmp_path: Path) -> None:
    from qwen_sg.quotas import preflight

    bad_sum = _config(tmp_path, splits={"train": 700, "validation": 100, "test": 100})
    report = preflight(bad_sum)
    assert not report.ok
    assert any("split_sum" in error for error in report.errors)

    bad_weights = _config(
        tmp_path,
        status_weights={"ready": 70, "clarification_required": 10, "blocked": 10},
    )
    report2 = preflight(bad_weights)
    assert not report2.ok
    assert any("weights_sum:status_weights" in error for error in report2.errors)

    raw = _base_raw(tmp_path)
    raw["budget"] = {"max_usd": -1}
    from pydantic import ValidationError

    from qwen_sg.config import Config

    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_preflight_rejects_missing_tariff_and_unknown_local_tariff(
    tmp_path: Path,
) -> None:
    from qwen_sg.quotas import preflight

    raw = _base_raw(tmp_path)
    del raw["providers"]["remote"]["usd_per_million"]
    from qwen_sg.config import Config

    cfg = Config.model_validate(raw)
    report = preflight(cfg)
    assert not report.ok
    assert any(
        "metered_billing_without_tariff" in error for error in report.errors
    ), report.errors

    raw2 = _base_raw(tmp_path)
    del raw2["providers"]["local"]["usd_per_million"]
    cfg2 = Config.model_validate(raw2)
    report2 = preflight(cfg2)
    assert not report2.ok
    assert any("local_tariff_not_explicit" in error for error in report2.errors)
    # Paid local tariff is not a local zero tariff.
    raw3 = _base_raw(tmp_path)
    raw3["providers"]["local"]["usd_per_million"] = {"input": 1, "output": 1}
    report3 = preflight(Config.model_validate(raw3))
    assert not report3.ok
    assert any("local_tariff_must_be_zero" in error for error in report3.errors)


def test_preflight_detects_quota_conflicts(tmp_path: Path) -> None:
    from qwen_sg.quotas import preflight

    report = preflight(
        _config(tmp_path, min_families_per_split=4)
    )
    assert not report.ok
    assert any("quota_conflict:min_families_per_split" in error for error in report.errors)

    # Family weights must match configured families and sum to 100.
    report2 = preflight(
        _config(
            tmp_path,
            ready_family_weights={"handover": 50, "tool_use": 30, "unknown": 20},
        )
    )
    assert not report2.ok
    assert any("family_weights" in error for error in report2.errors)

    # Test-only percentage without any test-only recipe is a conflict.
    report3 = preflight(_config(tmp_path, test_only_recipes=[]))
    assert not report3.ok
    assert any("test_only" in error for error in report3.errors)


def test_preflight_reports_insufficient_groups_capacity_100x10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qwen_sg import quotas
    from qwen_sg.scenarios import StructuralCapacity

    # 100 structural groups with a limit of 10 cases per group can hold only
    # 1 000 cases, not 50 000. Renaming objects does not change groups.
    def fake_capacity(config):
        return StructuralCapacity(
            groups=100,
            by_status={"ready": 60, "blocked": 20, "clarification_required": 20},
            by_family={"handover": 40, "tool_use": 30, "simple_placement": 30},
            by_difficulty={"simple": 40, "intermediate": 35, "complex": 25},
            by_events={
                "branch_switch": 10,
                "planner_switch": 10,
                "continuation": 10,
                "strict_order": 10,
            },
            test_only_groups=10,
            by_split_family={
                split: {
                    "handover": 40,
                    "tool_use": 30,
                    "simple_placement": 30,
                }
                for split in ("train", "validation", "test")
            },
        )

    monkeypatch.setattr(quotas, "structural_capacity", fake_capacity)
    raw = _base_raw(tmp_path)
    raw["target_cases"] = 50000
    raw["max_candidates"] = 500000
    raw["splits"] = {"train": 40000, "validation": 5000, "test": 5000}
    from qwen_sg.config import Config

    report = quotas.preflight(Config.model_validate(raw))
    assert not report.ok
    assert report.available_groups == 100
    assert report.required_groups == 5000
    assert report.capacity_total == 1000
    assert any("insufficient_groups" in error for error in report.errors)
    assert any("insufficient_capacity" in error for error in report.errors)


def test_largest_remainder_ties_by_name_and_minimums_round_up(
    tmp_path: Path,
) -> None:
    from qwen_sg.quotas import largest_remainder, quota_for_percent

    # Equal remainders resolve by name ascending.
    assert largest_remainder(5, {"b": 1, "a": 1, "c": 1}) == {
        "a": 2,
        "b": 2,
        "c": 1,
    }
    assert largest_remainder(10, {"x": 30, "y": 30, "z": 40}) == {
        "x": 3,
        "y": 3,
        "z": 4,
    }
    assert quota_for_percent(640, 20) == 128
    assert quota_for_percent(7, 15) == 2  # ceil(1.05)
    assert quota_for_percent(0, 50) == 0


def test_preflight_cli_scale_config_no_network_no_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qwen_sg.llm.api as api_mod
    import qwen_sg.llm.cli as cli_mod
    from qwen_sg.cli import app

    def forbidden(*args, **kwargs):  # pragma: no cover
        raise AssertionError("preflight must not create network/CLI calls")

    monkeypatch.setattr(api_mod, "build_api_provider", forbidden)
    monkeypatch.setattr(cli_mod, "build_cli_provider", forbidden)
    result = runner.invoke(app, ["preflight", "--config", str(SCALE)])
    assert "Traceback" not in result.output
    payload = json.loads(result.output)
    assert payload["network_requests"] == 0
    assert payload["generation_started"] is False
    assert payload["target_cases"] == 50000
    assert payload["split_quotas"] == {
        "train": 40000,
        "validation": 5000,
        "test": 5000,
    }
    assert payload["required_groups"] == 5000
    # Config points at absent local model weights; preflight must not download
    # them and must report this honestly (possibly with exit code 1).
    assert any("local_resource" in error for error in payload["errors"])


def _scale_generation_config(tmp_path: Path, **updates):
    from qwen_sg.config import Config

    models = tmp_path / "models"
    (models / "e5-small").mkdir(parents=True, exist_ok=True)
    (models / "tokenizer").mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(EXAMPLE_SCALE.read_text(encoding="utf-8"))
    raw.update(
        {
            "target_cases": 5,
            "max_candidates": 5,
            "splits": {"train": 3, "validation": 1, "test": 1},
            "providers": {
                "offline": {
                    "driver": "offline",
                    "auth": "none",
                    "billing": "local",
                    "model": "offline-fixture",
                }
            },
            "routes": {
                stage: ["offline"]
                for stage in (
                    "task",
                    "task_check",
                    "program",
                    "rationale",
                    "rationale_check",
                )
            },
            "workers": 1,
            "database_path": str(tmp_path / "runs.sqlite3"),
            "budget": {
                "max_usd": 100,
                "max_total_tokens": 1_000_000_000,
                "max_input_per_call": 8192,
                "max_output_per_call": 4096,
                "max_attempts_per_stage": 3,
            },
        }
    )
    raw["dedup"]["model_path"] = str(models / "e5-small")
    raw["export"]["tokenizer_path"] = str(models / "tokenizer")
    raw.update(updates)
    return Config.model_validate(raw)


def test_structural_families_cover_objects_graphs_tools_reactions_and_difficulty(
    tmp_path: Path,
) -> None:
    from qwen_sg.models import Case
    from qwen_sg.scenarios import iter_structural_scenarios, structural_template_counts
    from qwen_sg.split import classify_difficulty, quota_stats

    counts = structural_template_counts()
    for required in (
        "handover1",
        "handover2_independent",
        "handover2_strict",
        "handover3_strict",
        "handover_continuation",
        "tool_same",
        "tool_change",
        "placement_plain",
        "placement_mark",
        "blocked",
        "clarification_intent",
        "clarification_identity",
        "clarification_profile",
        "testonly_kit2",
        "testonly_kit3",
        "testonly_mark_place",
    ):
        assert counts[required] > 0, required
    scenarios = iter_structural_scenarios(120, seed=42)
    assert len({s.id for s in scenarios}) == len(scenarios)
    assert len({s.group_id for s in scenarios}) == len(scenarios)
    families = {s.family for s in scenarios}
    assert families == {"handover", "tool_use", "simple_placement"}
    statuses = {s.status for s in scenarios}
    assert statuses == {"ready", "blocked", "clarification_required"}
    cases = [Case.from_scenario(s) for s in scenarios if s.status == "ready"]
    # All ready structural cases are planned and have confirmed traces.
    assert cases
    difficulties = {classify_difficulty(c) for c in cases}
    assert difficulties == {"simple", "intermediate", "complex"}
    stats = quota_stats(cases)
    assert stats["status"]["ready"] == len(cases)
    assert set(stats["difficulty"]) == {"simple", "intermediate", "complex"}
    # Object/graph/tool/reaction variation is structural: extra object type
    # sequences and precedence graphs produce distinct group ids.
    assert any("extra_obj_" in c.public.model_dump_json() for c in cases)
    assert any(c.public.technology.dependencies for c in cases if c.status == "ready")
    assert any(c.test_only for c in cases)


def test_planner_fills_most_deficient_compatible_stratum_with_seeded_ties(
    tmp_path: Path,
) -> None:
    from qwen_sg.scenarios import StructuralPlanner

    config = _scale_generation_config(
        tmp_path,
        target_cases=20,
        max_candidates=20,
        ready_min_percent={
            "branch_switch": 0,
            "planner_switch": 0,
            "continuation": 100,
            "strict_order": 0,
        },
    )
    planner1 = StructuralPlanner(config, seed=42)
    planner2 = StructuralPlanner(config, seed=42)
    c1 = planner1.next_candidate([])
    c2 = planner2.next_candidate([])
    assert c1 is not None and c2 is not None
    assert c1.scenario.id == c2.scenario.id
    assert c1.template == c2.template
    # Continuation quota is the most deficient compatible stratum here.
    assert "continuation" in c1.template
    # Advancing candidates keeps a deterministic seeded order and ordinal.
    c3 = planner1.next_candidate([])
    assert c3 is not None and c3.ordinal == 1


def test_scale_stop_without_publication_when_unique_accepted_cases_short(
    tmp_path: Path,
) -> None:
    from qwen_sg.export import ExportError, export_run
    from qwen_sg.llm.base import ProviderResult, ProviderRunnable, StageRequest
    from qwen_sg.offline import OfflineProvider
    from qwen_sg.providers import Profile
    from qwen_sg.store import Store

    config = _scale_generation_config(tmp_path)
    rejected_once = {"done": False}

    def factory(profile: Profile) -> ProviderRunnable:
        base = OfflineProvider(profile)

        class Flaky(ProviderRunnable):
            async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
                if request.stage == "program" and not rejected_once["done"]:
                    rejected_once["done"] = True
                    return ProviderResult(
                        text="not-json",
                        provider="offline",
                        model=profile.model,
                        profile=profile.name or "",
                    )
                return await base.ainvoke(request, config=config, **kwargs)

        return Flaky()

    summary = generate_scale(config, "short-unique", provider_factory=factory)
    assert summary.status == "failed"
    assert summary.error_class == "max_candidates_reached"
    assert summary.accepted <= 4
    store = Store(config.database_path)
    try:
        assert store.count_candidates("short-unique") == 5
        assert len(store.candidates_for_run("short-unique")) == 5
        rejected = [
            c for c in store.list_cases("short-unique") if c["status"] == "rejected"
        ]
        assert rejected
    finally:
        store.close()
    out = tmp_path / "export-short"
    with pytest.raises(ExportError):
        export_run("short-unique", out, database_path=config.database_path)
    assert not out.exists()

    # max_candidates is preserved on resume and not reset.
    from qwen_sg.pipeline import resume

    before_candidates = 5
    again = resume(None, "short-unique", database_path=config.database_path)
    assert again.status == "failed"
    store = Store(config.database_path)
    try:
        assert store.count_candidates("short-unique") == before_candidates
        assert store.get_run("short-unique")["status"] == "failed"
    finally:
        store.close()


def test_quota_stats_count_only_accepted_unique_cases() -> None:
    from qwen_sg.dedup import DedupIndex
    from qwen_sg.models import Case
    from qwen_sg.scenarios import _bracket_key_scenario
    from qwen_sg.split import quota_stats, validate_corpus

    base = Case.from_scenario(_bracket_key_scenario())
    dup = base.model_copy(
        update={
            "case_id": "dup_bracket",
            "group_id": "dup_bracket",
            "public": base.public.model_copy(
                update={"task": "Передай мне кронштейн и ручной ключ."}
            ),
        }
    )
    index = DedupIndex()
    index.add_cases([base, dup])
    assert index.decisions["dup_bracket"].status == "duplicate"
    report = validate_corpus(
        [base, dup],
        assignment={base.group_id: "train", "dup_bracket": "test"},
        enforce_quotas=False,
    )
    assert not report.passed
    assert report.semantic_duplicates == 1
    assert report.unique_cases == 1
    assert any("semantic_duplicate" in e for e in report.errors)
    stats = quota_stats([base])
    assert sum(stats["status"].values()) == 1


def generate_scale(config, run_id: str, **kwargs):
    from qwen_sg.pipeline import generate

    return generate(config, run_id, **kwargs)
