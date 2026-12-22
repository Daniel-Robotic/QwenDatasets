from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen_sg.config import Config
from qwen_sg.models import parse_answer
from qwen_sg.registry import (
    MOVIT_BENCHMARK_IDS,
    CapabilitySnapshot,
    canonical_pipeline_id,
    normalize_pair_id,
)
from qwen_sg.sg2_corpus import (
    assign_sg2_groups,
    load_sg2_cases,
    sg2_pilot_quotas,
)
from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios
from qwen_sg.store import Store
from qwen_sg.variants import serialize_pair


def load_cases(db: str | Path, run_id: str) -> list[Any]:
    store = Store(db)
    try:
        return load_sg2_cases(store, run_id)
    finally:
        store.close()


def pilot_assignment(config: Config) -> Any:
    scenarios = build_sg2_pilot_scenarios()
    return assign_sg2_groups(
        scenarios,
        seed=config.seed,
        quotas=sg2_pilot_quotas(config.target_cases, config=config),
    )


def get_test_cases(db: str | Path, run_id: str, config: Config) -> list[Any]:
    assignment = pilot_assignment(config)
    return sorted(
        (
            case
            for case in load_cases(db, run_id)
            if case.decision == "accepted"
            and assignment[case.case_id] == "test"
        ),
        key=lambda case: case.case_id,
    )


def reference_content(case: Any, variant: str = "direct") -> str:
    if variant == "direct":
        return str(case.answer_json)
    answer = parse_answer(case.answer_json)
    return serialize_pair(answer, str(case.rationale)).reasoning


def reference_records(cases: list[Any], variant: str = "direct") -> dict[str, str]:
    return {case.case_id: reference_content(case, variant) for case in cases}


def write_predictions(
    path: Path,
    records: dict[str, str] | list[dict[str, Any]],
) -> Path:
    path = Path(path)
    if isinstance(records, dict):
        lines = [
            json.dumps(
                {"case_id": case_id, "content": content},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for case_id, content in sorted(records.items())
        ]
    else:
        lines = [
            json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for item in records
        ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def answer_dict(case: Any) -> dict[str, Any]:
    return copy.deepcopy(json.loads(case.answer_json))


def dump_answer(data: dict[str, Any]) -> str:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def first_move_step(data: dict[str, Any]) -> dict[str, Any]:
    for task in data.get("tasks", []):
        for step in task.get("steps", []):
            if step.get("motion"):
                return step
    raise AssertionError("no motion step")


def all_steps(data: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for task in data.get("tasks", []):
        out.extend(task.get("steps", []))
    return out


def pick_case(cases: list[Any], **filters: Any) -> Any:
    for case in cases:
        if all(getattr(case, key) == value for key, value in filters.items()):
            return case
    raise AssertionError(f"no case matching {filters} among {[c.case_id for c in cases]}")


def synthetic_snapshot(
    tmp_path: Path,
    *,
    coverage: str = "full",
    omit_pair: str | None = None,
    profile_version: str | None = None,
) -> tuple[Path, CapabilitySnapshot]:
    import yaml
    from sg2_corpus_support import snapshot_raw

    raw = snapshot_raw()
    pairs = dict(raw["pairs"])
    existing = {normalize_pair_id(key)[0] for key in pairs}
    for pair_id in MOVIT_BENCHMARK_IDS:
        canonical, pipeline, planner = normalize_pair_id(pair_id)
        if canonical in existing or canonical == omit_pair:
            continue
        existing.add(canonical)
        pairs[canonical] = {
            "pipeline": canonical_pipeline_id(pipeline),
            "planner": planner,
            "original_pipeline_id": pipeline,
            "original_pair_id": canonical,
            "supported_goals": ["pose"],
            "capabilities": ["plan"],
            "parameters": [],
        }
    if omit_pair is not None:
        for key in list(pairs):
            if normalize_pair_id(key)[0] == omit_pair:
                pairs.pop(key)
                break
    raw["pairs"] = pairs
    raw["coverage"] = coverage
    raw["gaps"] = []
    raw["profile_version"] = profile_version or (
        "cobot-test-full-1" if coverage == "full" else "cobot-test-partial-1"
    )
    raw.pop("hash", None)
    snapshot = CapabilitySnapshot.model_validate(raw).with_computed_hash()
    path = tmp_path / f"snapshot_{coverage}_{snapshot.hash[:8]}.yaml"
    path.write_text(
        yaml.safe_dump(
            snapshot.model_dump(mode="json"),
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path, snapshot


def force_run_profile(
    db: str | Path,
    run_id: str,
    *,
    profile_version: str,
    profile_hash: str,
) -> None:
    import sqlite3

    conn = sqlite3.connect(str(db))
    try:
        conn.execute(
            "UPDATE runs SET profile_version=?, profile_hash=? WHERE run_id=?",
            (profile_version, profile_hash, run_id),
        )
        conn.execute(
            "UPDATE cases SET profile_version=?, profile_hash=? WHERE run_id=?",
            (profile_version, profile_hash, run_id),
        )
        conn.commit()
    finally:
        conn.close()
