"""sg-2 corpus helpers: profile loading, quotas, split, coverage, preflight.

All operations are offline and deterministic.  No Cobot/MoveIt/ROS API is
queried; the local snapshot file is the only capability source.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.assembly import ALL_FAMILIES
from qwen_sg.catalog import Catalog, load_catalog
from qwen_sg.compile import compile_program
from qwen_sg.config import Config
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import (
    AnswerParseError,
    StrictModel,
    parse_answer,
)
from qwen_sg.prompt import render
from qwen_sg.quotas import largest_remainder as _split_largest_remainder
from qwen_sg.registry import (
    ALL_GOAL_TYPES,
    CapabilitySnapshot,
    CoverageError,
    RecipeMotionRequirement,
    RegistryError,
    assert_full_release_allowed,
    assert_pilot_allowed,
    canonical_pipeline_id,
    compare_registry_coverage,
    load_registry,
    normalize_pair_id,
    pair_supports_goal,
    verify_snapshot_hash,
)
from qwen_sg.sg2_models import (
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2PublicCase,
    Sg2Ready,
)
from qwen_sg.sg2_release import FullReleaseReport, full_release_check
from qwen_sg.sg2_scenarios import (
    build_sg2_pilot_scenarios,
)
from qwen_sg.split import (
    SPLITS,
    STATUSES,
    SplitAssignment,
    SplitError,
    SplitQuotas,
)


class Sg2ProfileError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class Sg2Case(StrictModel):
    """Stored sg-2 case (separate from the sg-1 ``Case`` contract)."""

    case_id: str
    group_id: str
    family: str
    status: Literal["ready", "blocked", "clarification_required"]
    public: Sg2PublicCase
    answer_json: str | None = None
    program_json: str | None = None
    rationale: str | None = None
    patterns: list[str] = Field(default_factory=list)
    test_only: bool = False
    operation: str | None = None
    secondary_family: str | None = None
    traces: list[dict[str, Any]] = Field(default_factory=list)
    checks: list[dict[str, Any]] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None
    decision: Literal["accepted", "rejected"] = "accepted"
    contract_version: Literal["sg-2"] = "sg-2"
    profile_version: str | None = None
    profile_hash: str | None = None
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"

    @property
    def task(self) -> str:
        return self.public.task

    @property
    def answer(self) -> Any:
        if not self.answer_json:
            return None
        return parse_answer(self.answer_json)

    @classmethod
    def from_store_row(
        cls,
        row: dict[str, Any],
        *,
        traces: list[dict[str, Any]] | None = None,
        checks: list[dict[str, Any]] | None = None,
    ) -> Sg2Case:
        if not row.get("public_json"):
            raise ValueError(f"case {row.get('case_id')!r} has no public_json")
        public = Sg2PublicCase.model_validate_json(row["public_json"])
        patterns: list[str] = []
        if row.get("patterns_json"):
            try:
                loaded = json.loads(row["patterns_json"])
                if isinstance(loaded, list):
                    patterns = [str(item) for item in loaded]
            except (TypeError, ValueError, json.JSONDecodeError):
                patterns = []
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                loaded_meta = json.loads(row["meta_json"])
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta
            except (TypeError, ValueError, json.JSONDecodeError):
                meta = {}
        answer_status = row.get("answer_status") or meta.get("status")
        if answer_status not in {"ready", "blocked", "clarification_required"}:
            raise ValueError(f"case {row.get('case_id')!r} has no valid answer status")
        return cls(
            case_id=row["case_id"],
            group_id=row["group_id"],
            family=row["family"],
            status=answer_status,
            public=public,
            answer_json=row.get("answer_json"),
            program_json=row.get("program_json"),
            rationale=row.get("rationale"),
            patterns=patterns,
            test_only=bool(row.get("test_only") or meta.get("test_only")),
            operation=row.get("operation") or meta.get("operation"),
            secondary_family=row.get("secondary_family") or meta.get("secondary_family"),
            traces=list(traces or []),
            checks=list(checks or []),
            meta=meta,
            reason=row.get("reason"),
            decision="accepted" if row.get("status") == "accepted" else "rejected",
            profile_version=row.get("profile_version") or meta.get("profile_version"),
            profile_hash=row.get("profile_hash") or meta.get("profile_hash"),
            binding_status=(
                "binding_verified"
                if (row.get("binding_status") == "binding_verified")
                else "binding_unverified"
            ),
        )


def load_sg2_cases(store: Any, run_id: str) -> list[Sg2Case]:
    cases: list[Sg2Case] = []
    for row in store.list_sg2_cases(run_id):
        trace_rows = store.traces_for_case(run_id, row["case_id"])
        traces = []
        for trace_row in trace_rows:
            try:
                payload = json.loads(trace_row["payload_json"])
            except (TypeError, ValueError):
                payload = {}
            traces.append(
                {
                    "trace_id": trace_row["trace_id"],
                    "passed": bool(trace_row["passed"]),
                    "terminal": trace_row["terminal"],
                    "payload": payload,
                }
            )
        check_rows = store.assembly_checks_for_case(run_id, row["case_id"])
        checks = []
        for check_row in check_rows:
            try:
                payload = json.loads(check_row["payload_json"])
            except (TypeError, ValueError):
                payload = {}
            checks.append(
                {
                    "check_id": check_row["check_id"],
                    "passed": bool(check_row["passed"]),
                    "payload": payload,
                }
            )
        try:
            case = Sg2Case.from_store_row(row, traces=traces, checks=checks)
        except (ValueError, AnswerParseError):
            continue
        cases.append(case)
    return cases


# ---------------------------------------------------------------------------
# Profile / snapshot
# ---------------------------------------------------------------------------


def resolve_snapshot_path(config: Config) -> Path:
    raw = config.registry_snapshot or ""
    path = Path(raw)
    if path.is_absolute():
        return path
    candidates: list[Path] = []
    candidates.append(Path.cwd() / path)
    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / path)
    package_catalogs = Path(__file__).resolve().parent / "catalogs"
    candidates.append(package_catalogs / path)
    candidates.append(package_catalogs / path.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1] if candidates else path


def load_sg2_snapshot(config: Config) -> tuple[CapabilitySnapshot, Path]:
    path = resolve_snapshot_path(config)
    if not path.exists():
        raise Sg2ProfileError(
            "local_resource_missing",
            f"registry snapshot not found: {path}",
        )
    try:
        snapshot = load_registry(path)
    except Exception as exc:  # noqa: BLE001
        raise Sg2ProfileError(
            "invalid_registry_snapshot", f"{type(exc).__name__}: {exc}"
        ) from None
    if not verify_snapshot_hash(snapshot):
        raise Sg2ProfileError(
            "snapshot_hash_mismatch",
            f"embedded hash {snapshot.hash!r} does not match snapshot content",
        )
    expected_hash = config.registry_hash
    if not expected_hash:
        raise Sg2ProfileError("snapshot_hash_missing", "config.registry_hash is required")
    if expected_hash != snapshot.hash:
        raise Sg2ProfileError(
            "snapshot_hash_mismatch",
            f"config hash {expected_hash!r} != snapshot hash {snapshot.hash!r}",
        )
    if config.profile_version and config.profile_version != snapshot.profile_version:
        raise Sg2ProfileError(
            "profile_version_mismatch",
            f"config profile {config.profile_version!r} != snapshot {snapshot.profile_version!r}",
        )
    if config.coverage is not None and config.coverage != snapshot.coverage:
        raise Sg2ProfileError(
            "coverage_mismatch",
            f"config coverage {config.coverage!r} != snapshot {snapshot.coverage!r}",
        )
    try:
        assert_pilot_allowed(snapshot)
    except CoverageError as exc:
        raise Sg2ProfileError(exc.code, exc.message) from None
    return snapshot, path


def load_sg2_catalog(config: Config) -> tuple[Catalog, Path]:
    name = config.motion_catalog
    path = Path(__file__).resolve().parent / "catalogs" / f"{name}.yaml"
    if not path.exists():
        # allow configured absolute/relative path too
        candidate = Path(name)
        if candidate.exists():
            path = candidate
        else:
            raise Sg2ProfileError(
                "local_resource_missing",
                f"motion catalog not found: {name}",
            )
    try:
        return load_catalog(path), path
    except Exception as exc:  # noqa: BLE001
        raise Sg2ProfileError(
            "invalid_motion_catalog", f"{type(exc).__name__}: {exc}"
        ) from None


# ---------------------------------------------------------------------------
# Quotas, split assignment
# ---------------------------------------------------------------------------


_DEFAULT_SG2_SPLITS = {"train": 36, "validation": 12, "test": 12}
_DEFAULT_SG2_STATUS = {"ready": 40, "blocked": 10, "clarification_required": 10}
_DEFAULT_SG2_FAMILIES_TOTAL = {"handover": 20, "tool_use": 12, "simple_placement": 8}
_DEFAULT_SG2_FAMILIES_BY_SPLIT = {
    "train": {"handover": 12, "tool_use": 7, "simple_placement": 5},
    "validation": {"handover": 4, "tool_use": 3, "simple_placement": 1},
    "test": {"handover": 4, "tool_use": 2, "simple_placement": 2},
}


def sg2_pilot_quotas(total_cases: int = 60, *, config: Config | None = None) -> SplitQuotas:
    if total_cases == 60:
        split_sizes = dict(_DEFAULT_SG2_SPLITS)
        if config is not None and config.splits is not None:
            split_sizes = {split: int(config.splits.get(split, 0)) for split in SPLITS}
        status = {
            "train": {"ready": 24, "blocked": 6, "clarification_required": 6},
            "validation": {"ready": 8, "blocked": 2, "clarification_required": 2},
            "test": {"ready": 8, "blocked": 2, "clarification_required": 2},
        }
        families = copy.deepcopy(_DEFAULT_SG2_FAMILIES_BY_SPLIT)
    else:
        if config is not None and config.splits is not None:
            split_sizes = {split: int(config.splits.get(split, 0)) for split in SPLITS}
        else:
            split_sizes = _split_largest_remainder(
                total_cases, {"train": 3, "validation": 1, "test": 1}
            )
        status = {}
        for split in SPLITS:
            counts = _split_largest_remainder(
                int(split_sizes.get(split, 0)),
                {"ready": 80, "blocked": 10, "clarification_required": 10},
            )
            status[split] = {key: counts.get(key, 0) for key in STATUSES}
        families = {}
        for split in SPLITS:
            ready = status[split]["ready"]
            counts = _split_largest_remainder(
                ready, {"handover": 50, "tool_use": 30, "simple_placement": 20}
            )
            families[split] = {key: counts.get(key, 0) for key in ALL_FAMILIES}
    return SplitQuotas(
        total_cases=total_cases,
        split_sizes=split_sizes,
        status=status,
        families_ready=families,
        metric_min={split: {} for split in SPLITS},
        patterns_train=[],
    )


def _group_profiles(group: list[Any]) -> tuple[dict[str, int], dict[str, int]]:
    status: dict[str, int] = {}
    families: dict[str, int] = {}
    for item in group:
        status[item.status] = status.get(item.status, 0) + 1
        if item.status == "ready":
            families[item.family] = families.get(item.family, 0) + 1
    return status, families


def assign_sg2_groups(
    scenarios: list[Any],
    seed: int = 0,
    *,
    quotas: SplitQuotas | None = None,
) -> SplitAssignment:
    """Assign whole variant groups to splits before answers are generated."""
    if quotas is None:
        quotas = sg2_pilot_quotas(len(scenarios))
    groups: dict[str, list[Any]] = {}
    case_groups: dict[str, str] = {}
    for scenario in scenarios:
        groups.setdefault(scenario.group_id, []).append(scenario)
        case_groups[scenario.id] = scenario.group_id
    capacities: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        capacities[split] = {
            "total": int(quotas.split_sizes.get(split, 0)),
            "status": dict(quotas.status.get(split, {})),
            "families": dict(quotas.families_ready.get(split, {})),
        }

    def fits(gid: str, split: str) -> bool:
        cap = capacities[split]
        if len(groups[gid]) > cap["total"]:
            return False
        status, families = _group_profiles(groups[gid])
        for key, count in status.items():
            if count > cap["status"].get(key, 0):
                return False
        for key, count in families.items():
            if count > cap["families"].get(key, 0):
                return False
        return True

    def take(gid: str, split: str) -> None:
        cap = capacities[split]
        cap["total"] -= len(groups[gid])
        status, families = _group_profiles(groups[gid])
        for key, count in status.items():
            cap["status"][key] = cap["status"].get(key, 0) - count
        for key, count in families.items():
            cap["families"][key] = cap["families"].get(key, 0) - count

    group_splits: dict[str, str] = {}
    forced_test = [
        gid
        for gid, group in groups.items()
        if any(bool(getattr(item, "test_only", False)) for item in group)
    ]
    for gid in sorted(forced_test):
        if not fits(gid, "test"):
            errors = [f"test_only_overflow:{gid}"]
            raise SplitError("test_only groups do not fit test split", errors, {})
        group_splits[gid] = "test"
        take(gid, "test")

    remaining = [gid for gid in groups if gid not in group_splits]
    remaining.sort(
        key=lambda gid: (
            -len(groups[gid]),
            hashlib.sha256(f"{seed}:{gid}".encode()).hexdigest(),
            gid,
        )
    )
    # Seeded deterministic swap attempts; first-fit sorted order is stable.
    attempts = 0
    while remaining and attempts < len(remaining) * 4:
        gid = remaining[attempts % len(remaining)]
        options = [split for split in SPLITS if fits(gid, split)]
        if not options:
            raise SplitError(
                f"cannot place group {gid} in any split",
                [f"assign.no_capacity:{gid}"],
                {f"assign.{gid}": 1},
            )
        # Prefer a split with the largest remaining capacity for this group.
        options.sort(
            key=lambda split: (
                -capacities[split]["total"],
                SPLITS.index(split),
            )
        )
        chosen = options[0]
        group_splits[gid] = chosen
        take(gid, chosen)
        remaining.remove(gid)
        attempts += 1
    if remaining:
        for gid in remaining:
            options = [split for split in SPLITS if fits(gid, split)]
            if not options:
                raise SplitError(f"cannot place group {gid}", [f"assign.no_capacity:{gid}"], {})
            split = options[0]
            group_splits[gid] = split
            take(gid, split)
    # Validate exact fill.
    deficits: dict[str, int] = {}
    for split in SPLITS:
        cap = capacities[split]
        if cap["total"] > 0:
            deficits[f"{split}.total"] = cap["total"]
        for status, value in cap["status"].items():
            if value > 0:
                deficits[f"{split}.status.{status}"] = value
        for family, value in cap["families"].items():
            if value > 0:
                deficits[f"{split}.ready_family.{family}"] = value
    if deficits:
        raise SplitError(
            "sg-2 group assignment left quotas unfilled: "
            + ", ".join(sorted(deficits)),
            [f"deficit:{key}:+{value}" for key, value in sorted(deficits.items())],
            deficits,
        )
    return SplitAssignment(group_splits, case_groups)


# ---------------------------------------------------------------------------
# Coverage from actual confirmed traces
# ---------------------------------------------------------------------------


class Sg2CoverageReport(StrictModel):
    version: Literal["sg2-coverage-1"] = "sg2-coverage-1"
    contract_version: Literal["sg-2"] = "sg-2"
    profile_version: str | None = None
    profile_hash: str | None = None
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    coverage: Literal["partial", "full"] | None = None
    gaps: list[str] = Field(default_factory=list)
    gaps_count: int = 0
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    total_cases: int = 0
    accepted_cases: int = 0
    status_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    families_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    tags: dict[str, int] = Field(default_factory=dict)
    operations: dict[str, int] = Field(default_factory=dict)
    test_only_by_split: dict[str, int] = Field(default_factory=dict)
    planners: dict[str, int] = Field(default_factory=dict)
    planners_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    selected_pairs: dict[str, int] = Field(default_factory=dict)
    selected_pairs_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    selected_goal_types_by_pair: dict[str, list[str]] = Field(default_factory=dict)
    goal_types: dict[str, int] = Field(default_factory=dict)
    goal_types_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    segment_motions: dict[str, int] = Field(default_factory=dict)
    actions: dict[str, int] = Field(default_factory=dict)
    special_modes: dict[str, int] = Field(default_factory=dict)
    special_modes_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    mandatory_traces: dict[str, dict[str, int]] = Field(default_factory=dict)
    mandatory_traces_by_split: dict[str, dict[str, dict[str, int]]] = Field(
        default_factory=dict
    )
    mandatory_trace_inapplicable_reasons: dict[str, int] = Field(
        default_factory=dict
    )
    variants: dict[str, int] = Field(default_factory=dict)
    full_release_allowed: bool = False
    full_release_reasons: list[str] = Field(default_factory=list)
    full_release_deficits: dict[str, int] = Field(default_factory=dict)
    full_release: FullReleaseReport | None = None
    errors: list[str] = Field(default_factory=list)


def _inc(mapping: dict[str, int], key: str, amount: int = 1) -> None:
    mapping[key] = mapping.get(key, 0) + amount


def _inc_nested(
    mapping: dict[str, dict[str, int]], outer: str, key: str, amount: int = 1
) -> None:
    mapping.setdefault(outer, {})
    _inc(mapping[outer], key, amount)


def _split_for(case: Any, assignment: Any | None) -> str:
    if assignment is not None:
        try:
            split = assignment[case.case_id]
            if split in SPLITS:
                return split
        except (KeyError, TypeError):
            pass
        group = getattr(case, "group_id", None)
        if group is not None:
            try:
                split = assignment[group]
                if split in SPLITS:
                    return split
            except (KeyError, TypeError):
                pass
    meta = getattr(case, "meta", {}) or {}
    split = meta.get("split")
    if split in SPLITS:
        return split
    return "unknown"


def _branch_keys_for_case(
    case: Sg2Case,
    program: Any,
    catalog: Catalog,
) -> tuple[set[tuple[Any, ...]], dict[tuple[str, int], list[tuple[Any, ...]]]]:
    proposed: set[tuple[Any, ...]] = set()
    by_stage: dict[tuple[str, int], list[tuple[Any, ...]]] = {}
    for task in program.tasks:
        for stage_index, stage in enumerate(task.stages):
            keys: list[tuple[Any, ...]] = []
            for opt_index, option in enumerate(stage.intent.motion):
                if option.kind == "parallel":
                    branch_key = (
                        case.case_id,
                        task.id,
                        stage_index,
                        opt_index,
                        "parallel",
                        tuple(option.planners),
                    )
                    proposed.add(branch_key)
                    keys.append(branch_key)
                    for pair_id in option.planners:
                        candidate_key = (
                            case.case_id,
                            task.id,
                            stage_index,
                            opt_index,
                            "candidate",
                            pair_id,
                        )
                        proposed.add(candidate_key)
                        keys.append(candidate_key)
                else:
                    branch_key = (
                        case.case_id,
                        task.id,
                        stage_index,
                        opt_index,
                        "plan",
                        option.goal_type,
                        option.goal_ref,
                        option.pipeline,
                        option.planner,
                    )
                    proposed.add(branch_key)
                    keys.append(branch_key)
            by_stage[(task.id, stage_index)] = keys
    return proposed, by_stage


def _match_plan_keys(
    case_id: str,
    plan: dict[str, Any],
    by_stage: dict[tuple[str, int], list[tuple[Any, ...]]],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    selected: list[tuple[Any, ...]] = []
    failed: list[tuple[Any, ...]] = []
    task_id = plan.get("task_id")
    stage_index = plan.get("stage_index")
    options = by_stage.get((task_id, stage_index), [])
    if plan.get("planners"):
        plan_planners = list(plan.get("planners") or [])
        for key in options:
            if key[4] == "parallel" and list(key[5]) == plan_planners:
                selected.append(key)
            elif key[4] == "candidate":
                candidates = {
                    c.get("pair_id"): c.get("status")
                    for c in (plan.get("candidates") or [])
                }
                if candidates.get(key[5]) == "succeeded":
                    selected.append(key)
                elif key[5] in candidates:
                    failed.append(key)
        return selected, failed
    planner = plan.get("planner")
    pipeline = plan.get("pipeline")
    goal_type = plan.get("goal_type")
    goal_ref = plan.get("goal_ref")
    for key in options:
        if key[4] != "plan":
            continue
        if (
            key[5] == goal_type
            and key[6] == goal_ref
            and key[7] == pipeline
            and key[8] == planner
        ):
            selected.append(key)
            break
    return selected, failed


def compute_sg2_coverage(
    cases: list[Sg2Case],
    *,
    registry: CapabilitySnapshot | None = None,
    catalog: Catalog | None = None,
    assignment: Any | None = None,
) -> Sg2CoverageReport:
    """Count coverage strictly from actual compiled answers and passed traces."""
    cat = catalog or load_catalog(
        Path(__file__).resolve().parent / "catalogs" / "cobot_v2.yaml"
    )
    planners: dict[str, int] = {}
    planners_by_split: dict[str, dict[str, int]] = {}
    selected_pairs: dict[str, int] = {}
    selected_pairs_by_split: dict[str, dict[str, int]] = {}
    selected_goal_types_by_pair: dict[str, set[str]] = {}
    goal_types: dict[str, int] = {}
    goal_types_by_split: dict[str, dict[str, int]] = {}
    segment_motions: dict[str, int] = {}
    actions: dict[str, int] = {}
    special_modes: dict[str, int] = {}
    special_modes_by_split: dict[str, dict[str, int]] = {}
    status_by_split: dict[str, dict[str, int]] = {}
    families_by_split: dict[str, dict[str, int]] = {}
    tags: dict[str, int] = {}
    operations: dict[str, int] = {}
    test_only_by_split: dict[str, int] = {}
    mandatory_traces: dict[str, dict[str, int]] = {}
    mandatory_traces_by_split: dict[str, dict[str, dict[str, int]]] = {}
    inapplicable_reasons: dict[str, int] = {}

    def _mt_bucket(split: str, requirement: str, key: str, amount: int = 1) -> None:
        split_map = mandatory_traces_by_split.setdefault(split, {})
        bucket = split_map.setdefault(
            requirement,
            {"applicable": 0, "passed": 0, "failed": 0, "inapplicable": 0},
        )
        top = mandatory_traces.setdefault(
            requirement,
            {"applicable": 0, "passed": 0, "failed": 0, "inapplicable": 0},
        )
        bucket[key] = bucket.get(key, 0) + amount
        top[key] = top.get(key, 0) + amount

    proposed_keys: set[tuple[Any, ...]] = set()
    selected_keys: set[tuple[Any, ...]] = set()
    rejected_keys: set[tuple[Any, ...]] = set()
    compiled_cases = 0
    for case in cases:
        split = _split_for(case, assignment)
        if case.decision != "accepted":
            continue
        _inc_nested(status_by_split, split, case.status)
        if case.status == "ready":
            _inc_nested(families_by_split, split, case.family)
        if case.status == "blocked":
            _inc(special_modes, "blocked")
            _inc_nested(special_modes_by_split, split, "blocked")
        if case.status == "clarification_required":
            _inc(special_modes, "clarification_required")
            _inc_nested(special_modes_by_split, split, "clarification_required")
        for pattern in case.patterns:
            _inc(tags, str(pattern))
        if case.operation:
            _inc(operations, str(case.operation))
        if case.test_only or bool((case.meta or {}).get("test_only_base")):
            _inc(test_only_by_split, split)
        seen_mandatory: set[str] = set()
        for trace in case.traces:
            payload = trace.get("payload") or {}
            requirement = (
                payload.get("requirement")
                if isinstance(payload, dict) and payload.get("requirement")
                else trace.get("trace_id") or "unknown"
            )
            requirement = str(requirement)
            applicable = bool(payload.get("applicable", True)) if isinstance(payload, dict) else True
            if not applicable:
                _mt_bucket(split, requirement, "inapplicable")
                continue
            seen_mandatory.add(requirement)
            _mt_bucket(split, requirement, "applicable")
            if trace.get("passed"):
                _mt_bucket(split, requirement, "passed")
            else:
                _mt_bucket(split, requirement, "failed")
        for entry in (case.meta or {}).get("mandatory_traces", []) or []:
            requirement = str(entry.get("requirement") or entry.get("id") or "unknown")
            if entry.get("applicable", True):
                if requirement not in seen_mandatory:
                    _mt_bucket(split, requirement, "applicable")
                    _mt_bucket(split, requirement, "failed")
            else:
                _mt_bucket(split, requirement, "inapplicable")
                reason = str(entry.get("reason") or "unspecified")
                _inc(inapplicable_reasons, f"{requirement}:{reason}")
        program = None
        by_stage: dict[tuple[str, int], list[tuple[Any, ...]]] = {}
        if case.answer_json:
            try:
                answer = parse_answer(case.answer_json)
                if isinstance(answer, Sg2Ready):
                    program = compile_program(
                        answer,
                        case.public,
                        cat,
                        registry=registry,
                    )
                    compiled_cases += 1
                    proposed, by_stage = _branch_keys_for_case(case, program, cat)
                    proposed_keys.update(proposed)
            except Exception as exc:  # noqa: BLE001
                # Coverage must not hide un-compilable cases.
                _inc(special_modes, "coverage_compile_error")
                del exc
        case_selected: set[tuple[Any, ...]] = set()
        passed_traces = [tr for tr in case.traces if tr.get("passed")]
        for trace in passed_traces:
            payload = trace.get("payload") or {}
            trace_data = payload.get("trace") if isinstance(payload, dict) else {}
            if not isinstance(trace_data, dict):
                trace_data = {}
            plan_records = trace_data.get("plans") or []
            records = trace_data.get("records") or []
            for plan in plan_records:
                if not isinstance(plan, dict):
                    continue
                goal_type = plan.get("goal_type")
                if isinstance(goal_type, str):
                    _inc(goal_types, goal_type)
                    _inc_nested(goal_types_by_split, split, goal_type)
                if plan.get("planners"):
                    _inc(special_modes, "parallel")
                    _inc_nested(special_modes_by_split, split, "parallel")
                planner = plan.get("planner")
                pipeline = plan.get("pipeline")
                if isinstance(planner, str) and planner:
                    _inc(planners, planner)
                    _inc_nested(planners_by_split, split, planner)
                    pair_id = (
                        f"{canonical_pipeline_id(str(pipeline))}/{planner}"
                        if pipeline
                        else planner
                    )
                    _inc(selected_pairs, pair_id)
                    _inc_nested(selected_pairs_by_split, split, pair_id)
                    if isinstance(goal_type, str):
                        selected_goal_types_by_pair.setdefault(pair_id, set()).add(goal_type)
                if goal_type == "sequence":
                    _inc(special_modes, "sequence_goal")
                    _inc_nested(special_modes_by_split, split, "sequence_goal")
                if goal_type == "circular":
                    _inc(special_modes, "circular_goal")
                    _inc_nested(special_modes_by_split, split, "circular_goal")
                for segment in plan.get("segments") or []:
                    if not isinstance(segment, dict):
                        continue
                    motion = segment.get("motion")
                    if isinstance(motion, str):
                        _inc(segment_motions, motion)
                        if motion == "circ":
                            _inc(special_modes, "circ_segment")
                            _inc_nested(special_modes_by_split, split, "circ_segment")
                matched, failed = _match_plan_keys(case.case_id, plan, by_stage)
                case_selected.update(matched)
                rejected_keys.update(failed)
            for record in records:
                if not isinstance(record, dict):
                    continue
                kind = record.get("kind")
                action = record.get("action")
                details = record.get("details") or {}
                if isinstance(action, str) and action:
                    _inc(actions, action)
                    if action.startswith("trajectory_"):
                        _inc(special_modes, "trajectory")
                        _inc_nested(special_modes_by_split, split, "trajectory")
                    if action.startswith("servo_"):
                        _inc(special_modes, "servo")
                        _inc_nested(special_modes_by_split, split, "servo")
                if not isinstance(kind, str):
                    continue
                if kind == "planning_started":
                    goal = details.get("goal")
                    if goal == "compare":
                        _inc(special_modes, "parallel")
                        _inc_nested(special_modes_by_split, split, "parallel")
                elif kind == "stop_requested":
                    stop_kind = details.get("kind")
                    if stop_kind == "cancel":
                        _inc(special_modes, "cancel")
                        _inc_nested(special_modes_by_split, split, "cancel")
                    elif stop_kind == "stop":
                        _inc(special_modes, "stop")
                        _inc_nested(special_modes_by_split, split, "stop")
                    elif stop_kind == "stop_and_lock":
                        _inc(special_modes, "stop_and_lock")
                        _inc_nested(special_modes_by_split, split, "stop_and_lock")
                    elif stop_kind == "servo_stop":
                        _inc(special_modes, "servo_stop")
                        _inc_nested(special_modes_by_split, split, "servo_stop")
                        _inc(actions, "servo_stop")
                elif kind == "task_canceled":
                    _inc(special_modes, "cancel")
                    _inc_nested(special_modes_by_split, split, "cancel")
                elif kind == "reset_applied":
                    _inc(special_modes, "reset")
                    _inc_nested(special_modes_by_split, split, "reset")
                elif kind == "uncertain" or kind == "link_lost":
                    _inc(special_modes, "feedback_loss")
                    _inc_nested(special_modes_by_split, split, "feedback_loss")
                elif kind in {"servo_started", "servo_packet_accepted", "servo_status"}:
                    _inc(special_modes, "servo")
                    _inc_nested(special_modes_by_split, split, "servo")
                elif kind == "trajectory_imported":
                    _inc(special_modes, "trajectory")
                    _inc_nested(special_modes_by_split, split, "trajectory")
        selected_keys.update(case_selected)
        # Blocks/actions not selected in a trace remain unselected proposals.
        if program is not None and not passed_traces:
            rejected_keys.update(
                key for key in proposed_keys if key[0] == case.case_id and key not in case_selected
            )
    selected_real = selected_keys & proposed_keys
    unselected_real = proposed_keys - selected_keys
    variants = {
        "proposed": len(proposed_keys),
        "checked": len(proposed_keys),
        "selected": len(selected_real),
        "rejected": len(unselected_real),
    }
    first_case = cases[0] if cases else None
    report = Sg2CoverageReport(
        profile_version=(
            registry.profile_version
            if registry is not None
            else (first_case.profile_version if first_case is not None else None)
        ),
        profile_hash=(
            registry.hash
            if registry is not None
            else (first_case.profile_hash if first_case is not None else None)
        ),
        binding_status=(
            first_case.binding_status
            if first_case is not None
            else "binding_unverified"
        ),
        coverage=registry.coverage if registry is not None else None,
        gaps=list(registry.gaps) if registry is not None else [],
        gaps_count=len(registry.gaps) if registry is not None else 0,
        total_cases=len(cases),
        accepted_cases=sum(1 for c in cases if c.decision == "accepted"),
        status_by_split=status_by_split,
        families_by_split=families_by_split,
        tags=tags,
        operations=operations,
        test_only_by_split=test_only_by_split,
        planners=planners,
        planners_by_split=planners_by_split,
        selected_pairs=selected_pairs,
        selected_pairs_by_split=selected_pairs_by_split,
        selected_goal_types_by_pair={
            key: sorted(value) for key, value in sorted(selected_goal_types_by_pair.items())
        },
        goal_types=goal_types,
        goal_types_by_split=goal_types_by_split,
        segment_motions=segment_motions,
        actions=actions,
        special_modes=special_modes,
        special_modes_by_split=special_modes_by_split,
        mandatory_traces=mandatory_traces,
        mandatory_traces_by_split=mandatory_traces_by_split,
        mandatory_trace_inapplicable_reasons=inapplicable_reasons,
        variants=variants,
    )
    full_release = full_release_check(
        registry,
        cat,
        coverage=report,
        require_coverage=True,
    )
    return report.model_copy(
        update={
            "full_release": full_release,
            "full_release_allowed": full_release.allowed,
            "full_release_reasons": full_release.reasons,
            "full_release_deficits": full_release.deficits,
        }
    )


# ---------------------------------------------------------------------------
# Corpus validation with version/profile isolation
# ---------------------------------------------------------------------------


class Sg2CorpusReport(StrictModel):
    version: Literal["sg2-corpus-1"] = "sg2-corpus-1"
    contract_version: Literal["sg-2"] = "sg-2"
    run_id: str | None = None
    passed: bool
    errors: list[str] = Field(default_factory=list)
    deficits: dict[str, int] = Field(default_factory=dict)
    unique_cases: int = 0
    unique_groups: int = 0
    profile_version: str | None = None
    profile_hash: str | None = None
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    registry_coverage: Literal["partial", "full"] | None = None
    semantic_duplicates: int = 0
    cross_split_duplicates: int = 0
    test_only_in_test: int = 0
    acceptance_errors: dict[str, int] = Field(default_factory=dict)
    coverage: Sg2CoverageReport
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


def _normalize_public_key(case: Sg2Case, catalog: Catalog) -> str:
    messages = render(case.public, catalog)
    return hashlib.sha256(
        canonical_json([m.model_dump(mode="json") for m in messages]).encode("utf-8")
    ).hexdigest()


def _normalize_task_text(text: str) -> str:
    return " ".join(
        "".join(
            ch
            for ch in text.casefold().replace("ё", "е")
            if ch.isalnum() or ch.isspace()
        ).split()
    )


def validate_sg2_corpus(
    cases: list[Sg2Case],
    assignment: Any,
    *,
    config: Config,
    registry: CapabilitySnapshot | None = None,
    catalog: Catalog | None = None,
    run_id: str | None = None,
) -> Sg2CorpusReport:
    cat = catalog or load_catalog(
        Path(__file__).resolve().parent / "catalogs" / "cobot_v2.yaml"
    )
    snapshot = registry
    if snapshot is None:
        try:
            snapshot, _ = load_sg2_snapshot(config)
        except Sg2ProfileError:
            snapshot = None
    quotas = sg2_pilot_quotas(config.target_cases, config=config)
    errors: list[str] = []
    deficits: dict[str, int] = {}
    accepted = [c for c in cases if c.decision == "accepted"]
    seen_public: dict[str, list[Sg2Case]] = {}
    seen_task: dict[str, list[Sg2Case]] = {}
    group_splits: dict[str, str] = {}
    split_stats: dict[str, dict[str, Any]] = {}
    test_only_in_test = 0
    for case in cases:
        if case.decision != "accepted":
            errors.append(f"rejected_case:{case.case_id}:{case.reason or 'unknown'}")
            continue
        if case.contract_version != config.contract_version:
            errors.append(f"mixed_contract_version:{case.case_id}")
        if config.profile_version and case.profile_version not in {None, config.profile_version}:
            errors.append(f"mixed_profile_version:{case.case_id}:{case.profile_version}")
        if (
            config.registry_hash
            and case.profile_hash is not None
            and case.profile_hash != config.registry_hash
        ):
            errors.append(f"mixed_profile_hash:{case.case_id}")
        split = _split_for(case, assignment)
        technique_test_only = bool(case.test_only) or bool(
            (case.meta or {}).get("test_only_base")
        )
        if technique_test_only:
            if split != "test":
                errors.append(f"test_only_route_in_forbidden_split:{case.case_id}:{split}")
            else:
                test_only_in_test += 1
        existing = group_splits.get(case.group_id)
        if existing is None:
            group_splits[case.group_id] = split
        elif existing != split:
            errors.append(
                f"group_split_leak:{case.group_id}:{existing}:{split}:{case.case_id}"
            )
        public_key = _normalize_public_key(case, cat)
        seen_public.setdefault(public_key, []).append(case)
        normalized_task = _normalize_task_text(case.public.task)
        seen_task.setdefault(normalized_task, []).append(case)
        if split not in SPLITS:
            errors.append(f"case_without_split:{case.case_id}")
            continue
        stats = split_stats.setdefault(
            split,
            {"total": 0, "status": {}, "families": {}},
        )
        stats["total"] += 1
        _inc(stats["status"], case.status)
        if case.status == "ready":
            _inc(stats["families"], case.family)
        if case.status == "ready" and not case.traces:
            errors.append(f"missing_traces:{case.case_id}")
        if case.status == "ready":
            trace_ids = {trace.get("trace_id") for trace in case.traces}
            mandatory_entries = (case.meta or {}).get("mandatory_traces")
            if not isinstance(mandatory_entries, list) or not mandatory_entries:
                errors.append(f"missing_mandatory_trace_plan:{case.case_id}")
            else:
                for entry in mandatory_entries:
                    if not isinstance(entry, dict):
                        continue
                    if entry.get("applicable", True):
                        if entry.get("id") not in trace_ids:
                            errors.append(
                                f"missing_mandatory_trace:{case.case_id}:{entry.get('id')}"
                            )
                    elif not entry.get("reason"):
                        errors.append(
                            f"mandatory_trace_inapplicable_reason_missing:{case.case_id}:{entry.get('id')}"
                        )
        for trace in case.traces:
            if trace.get("passed") is False:
                errors.append(f"failed_trace:{case.case_id}:{trace.get('trace_id')}")
    # Duplicates normalized across corpus/splits.
    for ids in seen_public.values():
        if len(ids) > 1:
            names = ",".join(sorted(c.case_id for c in ids))
            errors.append(f"duplicate_public_request:{names}")
    for ids in seen_task.values():
        if len(ids) > 1:
            names = ",".join(sorted(c.case_id for c in ids))
            errors.append(f"duplicate_normalized_public_task:{names}")
    # Semantic dedup through the shared index, with version/profile key.
    if accepted:
        from qwen_sg.dedup import DedupIndex

        index = DedupIndex()
        try:
            decisions = index.add_cases(accepted)
        except ValueError as exc:
            errors.append(f"dedup_version_conflict:{exc}")
            decisions = []
        for decision in decisions:
            if decision.status in {"duplicate", "quarantine"}:
                errors.append(
                    f"semantic_duplicate:{decision.case_id}:{decision.duplicate_of}:{decision.reason}"
                )
                if decision.duplicate_of:
                    other = next(
                        (c for c in accepted if c.case_id == decision.duplicate_of), None
                    )
                    if other is not None and _split_for(
                        other, assignment
                    ) != _split_for(
                        next(c for c in accepted if c.case_id == decision.case_id),
                        assignment,
                    ):
                        errors.append(
                            f"cross_split_duplicate:{other.case_id}:{decision.case_id}"
                        )
    # Exact quotas per split/status/ready family.
    for split in SPLITS:
        expected = int(quotas.split_sizes.get(split, 0))
        info = split_stats.get(split, {"total": 0, "status": {}, "families": {}})
        if info["total"] < expected:
            deficits[f"{split}.total"] = expected - info["total"]
        elif info["total"] > expected:
            errors.append(f"excess:{split}.total:{info['total']}>{expected}")
        for status in STATUSES:
            need = int(quotas.status.get(split, {}).get(status, 0))
            actual = int(info["status"].get(status, 0))
            if actual < need:
                deficits[f"{split}.status.{status}"] = need - actual
            elif actual > need:
                errors.append(f"excess:{split}.status.{status}:{actual}>{need}")
        if quotas.families_ready:
            for family, need in quotas.families_ready.get(split, {}).items():
                actual = int(info["families"].get(family, 0))
                if actual < need:
                    deficits[f"{split}.ready_family.{family}"] = need - actual
                elif actual > need:
                    errors.append(
                        f"excess:{split}.ready_family.{family}:{actual}>{need}"
                    )
    for key, value in sorted(deficits.items()):
        errors.append(f"deficit:{key}:+{value}")
    # Coverage criteria from actual traces.
    coverage = compute_sg2_coverage(
        cases,
        registry=snapshot,
        catalog=cat,
        assignment=assignment,
    )
    for split in SPLITS:
        split_planners = coverage.planners_by_split.get(split, {})
        for required in ("PTP", "LIN", "RRTConnect"):
            if split_planners.get(required, 0) <= 0:
                errors.append(f"deficit:{split}.planner.{required}:+1")
                deficits[f"{split}.planner.{required}"] = 1
        split_pairs = coverage.selected_pairs_by_split.get(split, {})
        for required_pair in ("pilz/PTP", "pilz/LIN", "ompl/RRTConnect"):
            if split_pairs.get(required_pair, 0) <= 0:
                deficits[f"{split}.pair.{required_pair}"] = 1
                errors.append(f"deficit:{split}.pair.{required_pair}:+1")
    for goal_type in ALL_GOAL_TYPES:
        if coverage.goal_types.get(goal_type, 0) <= 0:
            errors.append(f"deficit:coverage.goal_type.{goal_type}:+1")
            deficits[f"coverage.goal_type.{goal_type}"] = 1
    for mode in (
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
        if coverage.special_modes.get(mode, 0) <= 0:
            errors.append(f"deficit:coverage.mode.{mode}:+1")
            deficits[f"coverage.mode.{mode}"] = 1
    for action in (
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
    ):
        if coverage.actions.get(action, 0) <= 0:
            errors.append(f"deficit:coverage.action.{action}:+1")
            deficits[f"coverage.action.{action}"] = 1
    # Selected pair/goal compatibility with the immutable snapshot.
    if snapshot is not None:
        for pair_id, goal_types in coverage.selected_goal_types_by_pair.items():
            try:
                canonical, _, _ = normalize_pair_id(pair_id)
            except RegistryError:
                errors.append(f"selected_pair_invalid:{pair_id}")
                continue
            if canonical not in snapshot.pairs:
                errors.append(f"selected_pair_not_in_snapshot:{pair_id}")
                continue
            for goal_type in goal_types:
                ok, code = pair_supports_goal(snapshot, canonical, goal_type)
                if not ok:
                    errors.append(
                        f"selected_pair_goal_unsupported:{canonical}:{goal_type}:{code}"
                    )
    if config.coverage == "full" or config.target_cases > 60:
        full = coverage.full_release
        if full is None or not full.allowed:
            reasons = list(full.reasons) if full is not None else ["full_release_check_missing"]
            for reason in reasons:
                errors.append(f"full_release_forbidden:{reason}")
            if full is not None:
                for key, value in full.deficits.items():
                    deficits[f"full_release.{key}"] = value
    report = Sg2CorpusReport(
        run_id=run_id,
        passed=not errors and not deficits,
        errors=errors,
        deficits=deficits,
        unique_cases=len(accepted),
        unique_groups=len(group_splits),
        profile_version=config.profile_version,
        profile_hash=config.registry_hash,
        binding_status=config.binding_status,
        registry_coverage=snapshot.coverage if snapshot is not None else config.coverage,
        test_only_in_test=test_only_in_test,
        coverage=coverage,
    )
    return report


# ---------------------------------------------------------------------------
# Offline preflight for sg-2
# ---------------------------------------------------------------------------


def preflight_sg2(config: Config) -> Any:
    from qwen_sg.quotas import CapacityReport

    errors: list[str] = []
    warnings: list[str] = []
    deficits: dict[str, int] = {}
    full_release_allowed: bool | None = None
    full_release_reasons: list[str] = []
    full_release_deficits: dict[str, int] = {}
    snapshot: CapabilitySnapshot | None = None
    snapshot_path: Path | None = None
    snapshot_verified = False
    gaps: list[str] = []
    profile_version = config.profile_version
    snapshot_hash = config.registry_hash
    try:
        snapshot, snapshot_path = load_sg2_snapshot(config)
        snapshot_verified = True
        gaps = list(snapshot.gaps)
        profile_version = snapshot.profile_version
        snapshot_hash = snapshot.hash
    except Sg2ProfileError as exc:
        errors.append(f"{exc.code}:{exc.message}")
        snapshot_path = resolve_snapshot_path(config)
    if snapshot is not None:
        cov = compare_registry_coverage(snapshot)
        gaps = sorted(set(cov.gaps) | set(gaps))
        if cov.coverage != "full" and (
            config.target_cases > 60 or config.coverage == "full"
        ):
            try:
                assert_full_release_allowed(snapshot)
            except CoverageError as exc:
                errors.append(
                    f"full_release_forbidden:partial_snapshot:{exc.code}:separate_profile_required"
                )
        if snapshot.coverage == "partial":
            warnings.append("partial_snapshot_pilot_only")
            warnings.append("cobot_api_not_queried_offline_snapshot_only")
        else:
            warnings.append("cobot_api_not_queried_offline_snapshot_only")
    # Catalog resource.
    catalog_obj: Catalog | None = None
    try:
        catalog_obj, catalog_path = load_sg2_catalog(config)
        resources_catalog = catalog_path
    except Sg2ProfileError as exc:
        errors.append(f"{exc.code}:{exc.message}")
        resources_catalog = Path(config.motion_catalog)
    # Quotas: exact counts/splits/families checks.
    target = int(config.target_cases)
    splits = dict(config.splits) if config.splits is not None else dict(_DEFAULT_SG2_SPLITS)
    if set(splits) != set(SPLITS):
        errors.append(
            "quota_conflict:split_keys:expected_train_validation_test:got_"
            + ",".join(sorted(splits))
        )
    split_total = 0
    for split in SPLITS:
        value = splits.get(split, 0)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append(f"quota_conflict:split_negative:{split}")
            value = 0
        split_total += value
    if split_total != target:
        errors.append(
            f"quota_conflict:split_sum:{split_total}!=target_cases:{target}"
        )
    status_counts = (
        dict(config.status_counts)
        if config.status_counts is not None
        else _split_largest_remainder(
            target, {"ready": 80, "blocked": 10, "clarification_required": 10}
        )
    )
    for status in status_counts:
        if status not in STATUSES:
            errors.append(f"quota_conflict:status_unknown:{status}")
        elif not isinstance(status_counts[status], int) or isinstance(
            status_counts[status], bool
        ) or status_counts[status] < 0:
            errors.append(f"quota_conflict:status_negative:{status}")
    if set(status_counts) != set(STATUSES):
        missing = sorted(set(STATUSES) - set(status_counts))
        errors.append("quota_conflict:status_missing:" + ",".join(missing))
    if sum(int(v) for v in status_counts.values() if isinstance(v, int)) != target:
        errors.append(
            f"quota_conflict:status_sum:{sum(int(v) for v in status_counts.values() if isinstance(v, int))}!=target_cases:{target}"
        )
    family_counts = (
        dict(config.ready_family_counts)
        if config.ready_family_counts is not None
        else _split_largest_remainder(
            int(status_counts.get("ready", 0)),
            {"handover": 50, "tool_use": 30, "simple_placement": 20},
        )
    )
    for family in family_counts:
        if family not in ALL_FAMILIES:
            errors.append(f"quota_conflict:family_unknown:{family}")
        elif not isinstance(family_counts[family], int) or isinstance(
            family_counts[family], bool
        ) or family_counts[family] < 0:
            errors.append(f"quota_conflict:family_negative:{family}")
    missing_families = sorted(set(ALL_FAMILIES) - set(family_counts))
    if missing_families:
        errors.append(
            "quota_conflict:family_missing:" + ",".join(missing_families)
        )
    ready_total = int(status_counts.get("ready", 0)) if isinstance(status_counts.get("ready", 0), int) else 0
    if sum(
        int(v) for v in family_counts.values() if isinstance(v, int) and not isinstance(v, bool)
    ) != ready_total:
        errors.append(
            f"quota_conflict:family_sum:!=ready_count:{ready_total}"
        )
    if target == 60 and splits != _DEFAULT_SG2_SPLITS:
        errors.append("quota_conflict:split_counts:expected_36/12/12_for_pilot")
    if target == 60 and config.status_counts is not None and status_counts != _DEFAULT_SG2_STATUS:
        errors.append("quota_conflict:status_counts:expected_40/10/10_for_pilot")
    if target == 60 and config.ready_family_counts is not None and family_counts != _DEFAULT_SG2_FAMILIES_TOTAL:
        errors.append("quota_conflict:ready_family_counts:expected_20/12/8_for_pilot")
    quotas_obj = sg2_pilot_quotas(target, config=config)
    # Capacity from the deterministic pilot scenario library.
    pilot_scenarios = build_sg2_pilot_scenarios()
    available_groups = len({s.group_id for s in pilot_scenarios})
    avail_status: dict[str, int] = {}
    avail_family: dict[str, int] = {}
    avail_test_only = 0
    for scenario in pilot_scenarios:
        _inc(avail_status, scenario.status)
        if scenario.status == "ready":
            _inc(avail_family, scenario.family)
        if scenario.test_only:
            avail_test_only += 1
    required_groups = len(pilot_scenarios)
    if target > len(pilot_scenarios):
        errors.append(
            f"insufficient_groups:target_cases:{target}>available_groups:{len(pilot_scenarios)}"
        )
        deficits["groups"] = target - len(pilot_scenarios)
    cap_status = dict(avail_status)
    cap_family = dict(avail_family)
    for status, need in status_counts.items():
        have = cap_status.get(status, 0)
        if isinstance(need, int) and have < need:
            deficits[f"capacity.status.{status}"] = need - have
            errors.append(
                f"insufficient_capacity:status.{status}:need:{need}>have:{have}"
            )
    for family, need in family_counts.items():
        have = cap_family.get(family, 0)
        if isinstance(need, int) and have < need:
            deficits[f"capacity.family.{family}"] = need - have
            errors.append(
                f"insufficient_capacity:family.{family}:need:{need}>have:{have}"
            )
    # Registry must contain every pair/goal combination used by the pilot.
    requirements = [
        ("pilz/PTP", "joints"),
        ("pilz/PTP", "named"),
        ("pilz/PTP", "pose"),
        ("pilz/PTP", "relative"),
        ("pilz/LIN", "pose"),
        ("pilz/CIRC", "circular"),
        ("pilz/SEQUENCE", "sequence"),
        ("ompl/RRTConnect", "pose"),
        ("ompl/RRTConnect", "cartesian"),
    ]
    if snapshot is not None:
        for pair_id, goal_type in requirements:
            ok, code = pair_supports_goal(snapshot, pair_id, goal_type)
            if not ok:
                errors.append(
                    f"registry_recipe_incompatible:{pair_id}:{goal_type}:{code}"
                )
                deficits[f"registry.{pair_id}:{goal_type}"] = 1
    resources = [
        {
            "name": "registry_snapshot",
            "path": str(snapshot_path),
            "exists": bool(snapshot_path and snapshot_path.exists()),
            "required": True,
        },
        {
            "name": "motion_catalog",
            "path": str(resources_catalog),
            "exists": Path(resources_catalog).exists(),
            "required": True,
        },
        {
            "name": "cobot_api",
            "exists": None,
            "required": False,
            "note": "no Cobot/MoveIt/ROS API request is made offline",
        },
    ]
    if snapshot is not None and catalog_obj is not None:
        full = full_release_check(
            snapshot,
            catalog_obj,
            coverage=None,
            require_coverage=False,
        )
        full_release_allowed = full.allowed
        full_release_reasons = list(full.reasons)
        full_release_deficits = dict(full.deficits)
        if (target > 60 or config.coverage == "full") and not full.allowed:
            for reason in full.reasons:
                label = f"full_release_forbidden:{reason}"
                if label not in errors:
                    errors.append(label)
            for key, value in full.deficits.items():
                deficits[f"full_release.{key}"] = value
    return CapacityReport(
        ok=not errors and not deficits,
        errors=errors,
        warnings=warnings,
        deficits=deficits,
        target_cases=target,
        max_candidates=int(config.max_candidates),
        max_cases_per_group=1,
        split_quotas=quotas_obj.split_sizes,
        status_quotas=quotas_obj.status,
        difficulty_quotas={split: {} for split in SPLITS},
        family_quotas=quotas_obj.families_ready,
        event_min={split: {} for split in SPLITS},
        test_only_min={"test": 0, "validation": 0, "train": 0},
        required_groups=required_groups,
        available_groups=available_groups,
        capacity_total=len(pilot_scenarios),
        capacity_by_status=cap_status,
        capacity_by_family=cap_family,
        capacity_by_difficulty={},
        capacity_by_event={},
        capacity_test_only=avail_test_only,
        profile_checks=[],
        local_resources=resources,
        network_requests=0,
        generation_started=False,
        contract_version=config.contract_version,
        profile_version=profile_version,
        snapshot_hash=snapshot_hash,
        snapshot_path=str(snapshot_path) if snapshot_path is not None else None,
        coverage=config.coverage,
        binding_status=config.binding_status,
        gaps=gaps,
        snapshot_verified=snapshot_verified,
        full_release_allowed=full_release_allowed,
        full_release_reasons=full_release_reasons,
        full_release_deficits=full_release_deficits,
        registry_gaps_count=(
            len(snapshot.gaps) if snapshot is not None else len(gaps)
        ),
        physical_feasibility="not_evaluated",
    )


# ---------------------------------------------------------------------------
# sg-1 recipe migration (candidates only; never rewrites old artifacts)
# ---------------------------------------------------------------------------


class MigrationRejection(StrictModel):
    status: Literal["rejected"] = "rejected"
    code: str
    reason: str
    case_id: str | None = None


def _sg2_public_from_sg1(public_case: Any) -> Sg2PublicCase:
    raw = public_case.model_dump(mode="json", exclude={"task"})
    source = {
        "version": "sg-2",
        "task": public_case.task,
        "catalog": "cobot_v2",
        "objects": raw["objects"],
        "robot": raw.get("robot", {}),
        "technology": raw.get("technology", {}),
        "execution_state": raw.get("execution_state"),
    }
    return Sg2PublicCase.from_raw({"public": source})


def _migrate_goal_ref(
    action: str,
    target: str | None,
    catalog: Catalog,
    *,
    explicit_goal_type: str | None = None,
) -> tuple[str, str] | None:
    spec = catalog.actions.get(action)
    if spec is None or not spec.goal_types:
        return None
    allowed_actions = lambda t: (not t.allowed_actions or action in t.allowed_actions)
    candidates = [
        (name, t)
        for name, t in catalog.targets.items()
        if t.kind in {"motion", "named_position"}
        and t.goal_type in spec.goal_types
        and allowed_actions(t)
        and (t.object is None or (target is not None and t.object == target))
    ]
    if explicit_goal_type:
        candidates = [item for item in candidates if item[1].goal_type == explicit_goal_type]
    if not candidates:
        return None
    # Object-specific target wins if uniquely compatible.
    object_specific = [item for item in candidates if item[1].object == target and target]
    if len(object_specific) == 1:
        name, tgt = object_specific[0]
        return str(tgt.goal_type), name
    if len(object_specific) > 1:
        goal_types = {t.goal_type for _, t in object_specific}
        if len(goal_types) == 1:
            name, tgt = min(object_specific)
            return str(tgt.goal_type), name
        return None
    # Variable or generic actions have a clear default when one target applies.
    if action == "ascend":
        return "pose", "lift_pose"
    if action == "retreat":
        return "pose", "lift_pose"
    if action == "move_to":
        if target is not None and target == "station":
            return "pose", "transfer_pose"
        return "pose", "seat_pose"
    if action in {"move_above", "descend"} and (
        target is None or (isinstance(target, str) and target.startswith("$"))
    ):
        return "pose", "generic_pose"
    if action == "dispense_path":
        return "pose", "generic_pose"
    # Otherwise require a unique goal type across matching targets.
    goal_types = {t.goal_type for _, t in candidates}
    if len(goal_types) == 1:
        # Prefer a stable generic target over many equivalent poses.
        preferred = ["generic_pose", "lift_pose", "transfer_pose", "seat_pose"]
        for name in preferred:
            for candidate_name, tgt in candidates:
                if candidate_name == name:
                    return str(tgt.goal_type), candidate_name
        name, tgt = min(candidates)
        return str(tgt.goal_type), name
    return None


_PLANNER_MAP = {
    "ptp": ("pilz", "PTP"),
    "lin": ("pilz", "LIN"),
    "rrt_connect": ("ompl", "RRTConnect"),
}


def migrate_sg1_recipe(
    answer: Any,
    public_case: Any,
    *,
    catalog: Catalog | None = None,
    registry: CapabilitySnapshot | None = None,
    case_id: str | None = None,
    requirements: dict[str, str] | None = None,
) -> Sg2Ready | Sg2Blocked | Sg2ClarificationRequired | MigrationRejection:
    """Convert an sg-1 answer to a candidate sg-2 answer or reject it.

    The function is pure: it does not mutate the sg-1 answer, public case,
    stored run or JSONL files.  Planners are translated only as candidates and
    must pass action/goal/profile/pair checks; ambiguous recipes are rejected
    for independent re-labelling.
    """
    cat = catalog or load_catalog(
        Path(__file__).resolve().parent / "catalogs" / "cobot_v2.yaml"
    )
    reg = registry or load_registry(
        Path(__file__).resolve().parent / "catalogs" / "cobot_registry_partial.yaml"
    )
    data = (
        answer.model_dump(mode="json")
        if hasattr(answer, "model_dump")
        else copy.deepcopy(answer)
    )
    status = data.get("status")
    if status == "blocked":
        try:
            return Sg2Blocked.model_validate(
                {
                    "version": "sg-2",
                    "status": "blocked",
                    "reason": data.get("reason", ""),
                    "evidence": data.get("evidence", []),
                }
            )
        except Exception as exc:  # noqa: BLE001
            return MigrationRejection(
                code="INVALID_BLOCKED", reason=str(exc), case_id=case_id
            )
    if status == "clarification_required":
        try:
            return Sg2ClarificationRequired.model_validate(
                {
                    "version": "sg-2",
                    "status": "clarification_required",
                    "question": data.get("question", ""),
                    "missing": data.get("missing", []),
                }
            )
        except Exception as exc:  # noqa: BLE001
            return MigrationRejection(
                code="INVALID_CLARIFICATION", reason=str(exc), case_id=case_id
            )
    if status != "ready":
        return MigrationRejection(
            code="UNSUPPORTED_STATUS",
            reason=f"status {status!r} is not supported by sg-2 migration",
            case_id=case_id,
        )
    hints = requirements or {}

    def convert_motion(
        action: str,
        target: str | None,
        options: list[dict[str, Any]] | None,
        path: str,
    ) -> tuple[list[dict[str, Any]] | None, MigrationRejection | None]:
        if options is None:
            return None, None
        converted: list[dict[str, Any]] = []
        for index, option in enumerate(options or []):
            raw_planner = option.get("planner")
            if raw_planner not in _PLANNER_MAP:
                return None, MigrationRejection(
                    code="UNKNOWN_PLANNER",
                    reason=f"planner {raw_planner!r} has no sg-2 candidate mapping",
                    case_id=case_id,
                )
            pipeline, planner = _PLANNER_MAP[raw_planner]
            spec = cat.actions.get(action)
            if spec is None:
                return None, MigrationRejection(
                    code="UNKNOWN_ACTION",
                    reason=f"action {action!r} is absent from sg2 catalog",
                    case_id=case_id,
                )
            canonical_pair = f"{pipeline}/{planner}"
            if spec.planners and canonical_pair not in spec.planners and planner not in spec.planners:
                return None, MigrationRejection(
                    code="PLANNER_NOT_ALLOWED",
                    reason=f"{canonical_pair} is not allowed for action {action!r}",
                    case_id=case_id,
                )
            explicit = hints.get(path) or hints.get(action)
            goal = _migrate_goal_ref(action, target, cat, explicit_goal_type=explicit)
            if goal is None:
                return None, MigrationRejection(
                    code="AMBIGUOUS_GOAL_TYPE",
                    reason=(
                        f"action {action!r} target {target!r} admits several goal "
                        "types; requires independent re-labelling"
                    ),
                    case_id=case_id,
                )
            goal_type, goal_ref = goal
            if spec.goal_types and goal_type not in spec.goal_types:
                return None, MigrationRejection(
                    code="ACTION_GOAL_UNSUPPORTED",
                    reason=f"goal_type {goal_type!r} not allowed for {action!r}",
                    case_id=case_id,
                )
            target_spec = cat.targets.get(goal_ref)
            if target_spec is None or (
                target_spec.allowed_actions and action not in target_spec.allowed_actions
            ):
                return None, MigrationRejection(
                    code="TARGET_ACTION_NOT_ALLOWED",
                    reason=f"target {goal_ref!r} is not allowed for {action!r}",
                    case_id=case_id,
                )
            if "normal" not in reg.profiles:
                return None, MigrationRejection(
                    code="UNKNOWN_PROFILE",
                    reason="profile 'normal' is absent from registry snapshot",
                    case_id=case_id,
                )
            ok, code = (
                (False, "UNKNOWN_PAIR")
                if canonical_pair not in reg.pairs
                else (
                    True,
                    "OK",
                )
            )
            if ok:
                from qwen_sg.registry import check_pair_for_recipe

                ok, code = check_pair_for_recipe(
                    reg,
                    canonical_pair,
                    RecipeMotionRequirement(
                        goal_type=goal_type, pipeline=pipeline, planner=planner
                    ),
                )
            if not ok:
                return None, MigrationRejection(
                    code="PAIR_INCOMPATIBLE",
                    reason=f"{canonical_pair} cannot serve {goal_type!r}: {code}",
                    case_id=case_id,
                )
            converted.append(
                {
                    "kind": "plan",
                    "goal_type": goal_type,
                    "goal_ref": goal_ref,
                    "pipeline": pipeline,
                    "planner": planner,
                    "profile": "normal",
                    "when": list(option.get("when") or []),
                }
            )
        return converted, None

    def convert_steps(
        steps: list[dict[str, Any]] | None, prefix: str
    ) -> tuple[list[dict[str, Any]] | None, MigrationRejection | None]:
        if steps is None:
            return None, None
        out: list[dict[str, Any]] = []
        for index, step in enumerate(steps):
            step_path = f"{prefix}.{action_label(step)}.{index}"
            action = str(step.get("action"))
            target = step.get("target")
            motion, rejection = convert_motion(
                action,
                target,
                step.get("motion"),
                step_path,
            )
            if rejection is not None:
                return None, rejection
            stage: dict[str, Any] = {
                "action": action,
                "motion": motion,
                "on_failure": step.get("on_failure", "replan"),
                "params": dict(step.get("params") or {}),
            }
            if target is not None:
                stage["target"] = target
            out.append(stage)
        return out, None

    def action_label(step: dict[str, Any]) -> str:
        return str(step.get("action"))

    procedures: dict[str, dict[str, Any]] = {}
    for name, raw_proc in (data.get("procedures") or {}).items():
        proc = dict(raw_proc)
        if proc.get("steps") is not None:
            converted, rejection = convert_steps(
                proc["steps"], f"procedures.{name}"
            )
            if rejection is not None:
                return rejection
            proc["steps"] = converted
        procedures[name] = proc
    tasks: list[dict[str, Any]] = []
    for task in data.get("tasks") or []:
        raw_task = dict(task)
        if raw_task.get("steps") is not None:
            converted, rejection = convert_steps(
                raw_task["steps"], f"tasks.{raw_task.get('id')}"
            )
            if rejection is not None:
                return rejection
            raw_task["steps"] = converted
        tasks.append(raw_task)
    raw_ready = {
        "version": "sg-2",
        "status": "ready",
        "goals": list(data.get("goals") or []),
        "procedures": procedures,
        "tasks": tasks,
        "on_idle": dict(data.get("on_idle") or {"wait_ticks": 10, "then": "replan"}),
    }
    try:
        candidate = Sg2Ready.model_validate(raw_ready)
        parsed = parse_answer(canonical_json(candidate.model_dump(mode="json")))
        if not isinstance(parsed, Sg2Ready):
            raise TypeError("candidate is not ready")
        public = (
            public_case
            if isinstance(public_case, Sg2PublicCase)
            else _sg2_public_from_sg1(public_case)
        )
        compile_program(parsed, public, cat, registry=reg)
        return parsed
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", "VALIDATION_ERROR")
        return MigrationRejection(
            code=f"COMPILE_FAILED:{code}",
            reason=str(exc),
            case_id=case_id,
        )


__all__ = [
    "MigrationRejection",
    "Sg2Case",
    "Sg2CorpusReport",
    "Sg2CoverageReport",
    "Sg2ProfileError",
    "SplitAssignment",
    "assign_sg2_groups",
    "compute_sg2_coverage",
    "load_sg2_cases",
    "load_sg2_catalog",
    "load_sg2_snapshot",
    "migrate_sg1_recipe",
    "preflight_sg2",
    "resolve_snapshot_path",
    "sg2_pilot_quotas",
    "validate_sg2_corpus",
]
