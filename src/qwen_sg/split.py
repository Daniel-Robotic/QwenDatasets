"""Group-aware deterministic train/validation/test splitting and corpus checks."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field

from qwen_sg.assembly import (
    ALL_FAMILIES,
    ALL_PATTERNS,
    AssemblyCatalog,
    load_default_assembly_catalog,
)
from qwen_sg.catalog import Catalog, load_default_catalog
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import Case, SplitName, StrictModel
from qwen_sg.predicates import PredicateError, parse_predicate
from qwen_sg.prompt import render
from qwen_sg.store import Store

SPLITS: tuple[SplitName, ...] = ("train", "validation", "test")
STATUSES: tuple[str, ...] = ("ready", "blocked", "clarification_required")
_METRICS: tuple[str, ...] = (
    "branch_switch",
    "planner_switch",
    "continuation",
    "strict_order",
)


class SplitError(ValueError):
    def __init__(self, message: str, errors: list[str] | None = None, deficits: dict[str, int] | None = None) -> None:
        super().__init__(message)
        self.errors = list(errors or [])
        self.deficits = dict(deficits or {})


class SplitAssignment(dict[str, str]):
    """Mapping group_id -> split that also resolves case_id lookups."""

    def __init__(self, group_splits: dict[str, str], case_groups: dict[str, str]) -> None:
        super().__init__(group_splits)
        self._case_groups = dict(case_groups)

    def _resolve(self, key: str) -> str:
        if dict.__contains__(self, key):
            return key
        group = self._case_groups.get(key)
        if group is not None and dict.__contains__(self, group):
            return group
        raise KeyError(key)

    def __getitem__(self, key: str) -> str:
        return dict.__getitem__(self, self._resolve(key))

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if dict.__contains__(self, key):
            return True
        group = self._case_groups.get(key)
        return group is not None and dict.__contains__(self, group)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default


class SplitStats(StrictModel):
    total: int = 0
    ready: int = 0
    blocked: int = 0
    clarification_required: int = 0
    families: dict[str, int] = Field(default_factory=dict)
    patterns: dict[str, int] = Field(default_factory=dict)
    structures: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, int] = Field(default_factory=dict)


class CorpusReport(StrictModel):
    version: Literal["split-1"] = "split-1"
    run_id: str | None = None
    passed: bool
    errors: list[str] = Field(default_factory=list)
    acceptance_errors: dict[str, int] = Field(default_factory=dict)
    deficits: dict[str, int] = Field(default_factory=dict)
    unique_cases: int = 0
    unique_groups: int = 0
    splits: dict[str, SplitStats] = Field(default_factory=dict)
    classes: dict[str, int] = Field(default_factory=dict)
    structures: dict[str, int] = Field(default_factory=dict)
    patterns: dict[str, int] = Field(default_factory=dict)
    metrics: dict[str, int] = Field(default_factory=dict)
    difficulties: dict[str, int] = Field(default_factory=dict)
    test_only_routes: dict[str, int] = Field(default_factory=dict)
    semantic_duplicates: int = 0
    cross_split_duplicates: int = 0
    quarantined: int = 0
    dedup_vector_source: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


class SplitQuotas(StrictModel):
    total_cases: int
    split_sizes: dict[str, int] = Field(default_factory=dict)
    status: dict[str, dict[str, int]] = Field(default_factory=dict)
    families_ready: dict[str, dict[str, int]] = Field(default_factory=dict)
    metric_min: dict[str, dict[str, int]] = Field(default_factory=dict)
    patterns_train: list[str] = Field(default_factory=list)


def _largest_remainder(total: int, shares: dict[str, int]) -> dict[str, int]:
    if total <= 0:
        return {key: 0 for key in shares}
    share_sum = sum(shares.values())
    exact = {key: total * value / share_sum for key, value in shares.items()}
    base = {key: math.floor(value) for key, value in exact.items()}
    remaining = total - sum(base.values())
    order = sorted(
        exact,
        key=lambda key: (-(exact[key] - base[key]), key),
    )
    for key in order[:remaining]:
        base[key] += 1
    return base


def pilot_quotas(
    total_cases: int = 60, catalog: AssemblyCatalog | None = None
) -> SplitQuotas:
    if total_cases == 60:
        split_sizes = {"train": 36, "validation": 12, "test": 12}
    else:
        split_sizes = _largest_remainder(
            total_cases, {"train": 3, "validation": 1, "test": 1}
        )
    status: dict[str, dict[str, int]] = {}
    metric_min: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        size = split_sizes[split]
        if total_cases == 60:
            counts = {"ready": 24, "blocked": 6, "clarification_required": 6} if split == "train" else {"ready": 8, "blocked": 2, "clarification_required": 2}
        else:
            counts = _largest_remainder(
                size,
                {
                    "ready": 4,
                    "blocked": 1,
                    "clarification_required": 1,
                },
            )
        status[split] = {"ready": counts.get("ready", 0), "blocked": counts.get("blocked", 0), "clarification_required": counts.get("clarification_required", 0)}
        ready = status[split]["ready"]
        metric_min[split] = {
            "branch_switch": math.ceil(ready * 2 / 8) if ready else 0,
            "planner_switch": math.ceil(ready * 1 / 8) if ready else 0,
            "continuation": math.ceil(ready * 1 / 8) if ready else 0,
            "strict_order": math.ceil(ready * 1 / 8) if ready else 0,
        }
    families_ready: dict[str, dict[str, int]] = {}
    if total_cases == 60:
        cat = catalog or load_default_assembly_catalog()
        for split in SPLITS:
            families_ready[split] = {
                family: int(cat.pilot_ready.get(split, {}).get(family, 0))
                for family in ALL_FAMILIES
            }
    return SplitQuotas(
        total_cases=total_cases,
        split_sizes=split_sizes,
        status=status,
        families_ready=families_ready,
        metric_min=metric_min,
        patterns_train=list(ALL_PATTERNS),
    )


def _payloads(trace: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    payload: dict[str, Any] = {}
    raw = trace.get("payload")
    if isinstance(raw, dict):
        payload = raw
    elif isinstance(trace.get("payload_json"), str):
        try:
            loaded = json.loads(trace["payload_json"])
            if isinstance(loaded, dict):
                payload = loaded
        except (TypeError, ValueError):
            payload = {}
    inner = payload.get("trace") if isinstance(payload.get("trace"), dict) else {}
    expected = trace.get("expected")
    if not isinstance(expected, dict):
        expected = {}
    return inner, expected


def metrics_for_case(case: Case) -> set[str]:
    found: set[str] = set()
    public = case.public
    if public.execution_state is not None:
        found.add("continuation")
    if public.technology.dependencies:
        found.add("strict_order")
    for trace in case.traces:
        inner, expected = _payloads(trace)
        pauses = inner.get("pauses")
        if pauses is None:
            pauses = expected.get("pauses")
        if isinstance(pauses, int) and pauses > 0:
            found.add("branch_switch")
        if expected.get("pauses"):
            found.add("branch_switch")
        records = inner.get("records") if isinstance(inner.get("records"), list) else []
        for record in records:
            if not isinstance(record, dict):
                continue
            if record.get("decision") == "pause":
                found.add("branch_switch")
            if record.get("algorithm") == "rrt_connect":
                found.add("planner_switch")
            if record.get("decision") == "replan_required":
                found.add("replan")
        commands = inner.get("commands") if isinstance(inner.get("commands"), list) else []
        for command in commands:
            if not isinstance(command, dict):
                continue
            if command.get("planner") == "rrt_connect":
                found.add("planner_switch")
            if command.get("action") == "controlled_stop":
                found.add("recovery")
        if inner.get("first_planner") == "rrt_connect" or expected.get("first_planner") == "rrt_connect":
            found.add("planner_switch")
        terminal = inner.get("terminal") or expected.get("terminal")
        if terminal == "replan_required":
            found.add("replan")
        if terminal == "operator_required":
            found.add("recovery")
    if "recovery" in case.patterns:
        found.add("recovery")
    if "conditional" in case.patterns and (
        "branch_switch" in found or "planner_switch" in found
    ):
        found.add("branch_switch")
    return found


def patterns_for_case(case: Case) -> set[str]:
    patterns = set(case.patterns)
    if not patterns and isinstance(case.meta.get("patterns"), list):
        patterns = {str(p) for p in case.meta["patterns"]}
    return patterns


def _answer_data(case: Case) -> dict[str, Any]:
    if not case.answer_json:
        return {}
    try:
        loaded = json.loads(case.answer_json)
        return loaded if isinstance(loaded, dict) else {}
    except (TypeError, ValueError):
        return {}


def classify_difficulty(case: Case) -> Literal["simple", "intermediate", "complex"]:
    """Classify complexity by the independent task, not model preference.

    complex: continuation, subtask switch (confirmed branch/pause), or >=3
    subtasks; intermediate: multiple subtasks, mandatory dependency or
    planner switch; simple otherwise.  Confirmed traces feed the metrics.
    """
    if case.public.execution_state is not None:
        return "complex"
    metrics = metrics_for_case(case)
    if "branch_switch" in metrics:
        return "complex"
    meta = case.meta or {}
    required = meta.get("required")
    answer_goals = _answer_data(case).get("goals") or []
    if isinstance(required, list) and required:
        subtasks = len(required)
    elif isinstance(answer_goals, list):
        subtasks = len(answer_goals)
    else:
        subtasks = 0
    patterns = patterns_for_case(case)
    if subtasks <= 1 and "tool_change" in patterns:
        subtasks = 2
    if subtasks >= 3:
        return "complex"
    mandatory_dependency = bool(case.public.technology.dependencies) or (
        "strict_order" in metrics
    )
    if subtasks >= 2 or mandatory_dependency or "planner_switch" in metrics:
        return "intermediate"
    return "simple"


def quota_stats(cases: list[Case]) -> dict[str, Any]:
    """Count accepted unique confirmed cases per quota stratum."""
    status: Counter[str] = Counter()
    family: Counter[str] = Counter()
    difficulty: Counter[str] = Counter()
    events: Counter[str] = Counter()
    test_only = 0
    for case in cases:
        if case.decision != "accepted":
            continue
        status[case.status] += 1
        if case.test_only:
            test_only += 1
        if case.status == "ready":
            if not case.traces:
                continue
            if any(trace.get("passed") is False for trace in case.traces):
                continue
            family[case.family] += 1
            difficulty[classify_difficulty(case)] += 1
            for event in metrics_for_case(case):
                if event in _METRICS:
                    events[event] += 1
    return {
        "status": dict(status),
        "family": dict(family),
        "difficulty": dict(difficulty),
        "events": dict(events),
        "test_only": test_only,
    }


def structure_signature(case: Case) -> str:
    data = _answer_data(case)
    stages: list[str] = []
    for procedure in (data.get("procedures") or {}).values():
        if isinstance(procedure, dict):
            for step in procedure.get("steps") or []:
                if isinstance(step, dict):
                    stages.append(str(step.get("action")))
    for task in data.get("tasks") or []:
        if isinstance(task, dict):
            for step in task.get("steps") or []:
                if isinstance(step, dict):
                    stages.append(str(step.get("action")))
            if isinstance(task.get("call"), str):
                stages.append(f"call:{task['call']}")
    result_names: list[str] = []
    for goal in data.get("goals") or []:
        try:
            call = parse_predicate(str(goal))
            result_names.append(f"{call.name}/{len(call.args)}")
        except PredicateError:
            result_names.append("invalid")
    payload = {
        "family": case.family,
        "status": case.status,
        "patterns": sorted(patterns_for_case(case)),
        "stages": stages,
        "results": sorted(result_names),
        "deps": len(case.public.technology.dependencies),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:12]
    return f"{case.family}:{case.status}:{digest}"


def _norm_task(text: str) -> str:
    return " ".join(
        "".join(ch for ch in text.casefold().replace("ё", "е") if ch.isalnum() or ch.isspace()).split()
    )


def detect_deferred_route(
    case: Case, catalog: AssemblyCatalog | None = None
) -> str | None:
    cat = catalog or load_default_assembly_catalog()
    kit_name = "kit_after_signal" if "kit_after_signal" in cat.test_only_recipes else None
    mark_name = (
        "mark_then_place" if "mark_then_place" in cat.test_only_recipes else None
    )
    task = _norm_task(case.public.task)
    patterns = patterns_for_case(case)
    if kit_name is not None and (
        (
            "скоб" in task
            and "ключ" in task
            and ("сигнал" in task or "после" in task or "по одной" in task)
        )
        or (
            case.family == "handover"
            and "repeated_items" in patterns
            and "wait_for_operator" in patterns
        )
        or (case.test_only and case.family == "handover")
    ):
        return kit_name
    if mark_name is not None and (
        (
            ("отмет" in task or "метк" in task)
            and (
                "полож" in task
                or "помест" in task
                or "установ" in task
                or "уклад" in task
            )
            and ("маркер" in task or "верни" in task)
        )
        or (
            case.family == "simple_placement"
            and case.status == "ready"
            and (
                case.secondary_family == "tool_use"
                or case.operation == "mark_point"
                or "tool_change" in patterns
            )
        )
        or (case.test_only and case.family == "simple_placement")
    ):
        return mark_name
    if case.test_only:
        recipe = cat.test_only_recipes.get(case.family)
        if recipe is not None:
            return case.family
        return next(iter(cat.test_only_recipes), "test_only")
    return None


def is_test_fixture(case: Case) -> bool:
    if case.public.catalog == "handover_v1":
        return True
    if any(obj.type == "cube" for obj in case.public.objects):
        return True
    task = _norm_task(case.public.task)
    return "кубик" in task


def resolve_catalog(
    public: Any, assembly: AssemblyCatalog | None = None
) -> Catalog:
    name = getattr(public, "catalog", "assembly_v1")
    if name == "handover_v1":
        return load_default_catalog("handover_v1")
    if name == "cobot_v2":
        return load_default_catalog("cobot_v2")
    assembly = assembly or load_default_assembly_catalog()
    return assembly.sg1_catalog()


def request_messages(case: Case, assembly: AssemblyCatalog | None = None) -> list[Any]:
    return render(case.public, resolve_catalog(case.public, assembly))


def context_hash(case: Case, assembly: AssemblyCatalog | None = None) -> str:
    messages = request_messages(case, assembly)
    payload = [message.model_dump(mode="json") for message in messages]
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def answer_hash(case: Case) -> str:
    return hashlib.sha256((case.answer_json or "").encode("utf-8")).hexdigest()


def program_hash(case: Case) -> str:
    return hashlib.sha256((case.program_json or case.answer_json or "").encode("utf-8")).hexdigest()


def _group_profiles(group_cases: list[Case]) -> tuple[Counter[tuple[str, str]], Counter[str]]:
    status_family: Counter[tuple[str, str]] = Counter()
    ready_family: Counter[str] = Counter()
    for case in group_cases:
        status_family[(case.status, case.family)] += 1
        if case.status == "ready":
            ready_family[case.family] += 1
    return status_family, ready_family


def _fits(
    group_cases: list[Case],
    split: str,
    remaining: dict[str, dict[str, Any]],
) -> bool:
    cap = remaining[split]
    if len(group_cases) > cap["total"]:
        return False
    status_family, ready_family = _group_profiles(group_cases)
    for (status, _family), count in status_family.items():
        if count > cap["status"].get(status, 0):
            return False
    for family, count in ready_family.items():
        if count > cap["families"].get(family, 0):
            return False
    return True


def _take(group_cases: list[Case], split: str, remaining: dict[str, dict[str, Any]]) -> None:
    cap = remaining[split]
    cap["total"] -= len(group_cases)
    for case in group_cases:
        cap["status"][case.status] = cap["status"].get(case.status, 0) - 1
        if case.status == "ready":
            cap["families"][case.family] = cap["families"].get(case.family, 0) - 1


def _requirements_deficit(
    groups: dict[str, list[Case]],
    group_splits: dict[str, str],
    quotas: SplitQuotas,
    catalog: AssemblyCatalog | None,
) -> tuple[dict[str, int], set[str]]:
    deficits: dict[str, int] = {}
    train_patterns: set[str] = set()
    for split in SPLITS:
        ready_cases = [
            case
            for gid, gcases in groups.items()
            if group_splits.get(gid) == split
            for case in gcases
            if case.status == "ready" and case.decision == "accepted"
        ]
        metric_counts = {
            metric: sum(metric in metrics_for_case(c) for c in ready_cases)
            for metric in _METRICS
        }
        for metric, need in quotas.metric_min.get(split, {}).items():
            if metric_counts.get(metric, 0) < need:
                deficits[f"{split}.metric.{metric}"] = need - metric_counts.get(metric, 0)
        if split == "train":
            train_patterns = {
                pattern
                for case in ready_cases
                for pattern in patterns_for_case(case)
            }
            for pattern in quotas.patterns_train:
                if pattern not in train_patterns:
                    deficits[f"train.pattern.{pattern}"] = 1
    return deficits, train_patterns


def _eligible_split(
    case: Case,
    effective_test_only: bool,
) -> list[str]:
    if effective_test_only:
        return ["test"]
    return list(SPLITS)


def _remaining_for_quotas(q: SplitQuotas, cases: list[Case]) -> dict[str, dict[str, Any]]:
    family_totals = {
        family: sum(
            1
            for case in cases
            if case.status == "ready" and case.family == family
        )
        for family in ALL_FAMILIES
    }
    return {
        split: {
            "total": q.split_sizes.get(split, 0),
            "status": dict(q.status.get(split, {})),
            "families": (
                dict(q.families_ready.get(split, {}))
                if q.families_ready
                else dict(family_totals)
            ),
        }
        for split in SPLITS
    }


def _assign_groups_large(
    groups: dict[str, list[Case]],
    effective_test_only: dict[str, bool],
    case_groups: dict[str, str],
    q: SplitQuotas,
    seed: int,
) -> SplitAssignment:
    """Linear-time deterministic placement for large corpora.

    Keeps whole groups and all quotas/search constraints.  It avoids the
    per-group deficit recalculation used for the 60-case pilot repair loop,
    and biases each split towards missing ready families so every split gets
    every family early.  Deficits are still reported by ``validate_corpus``.
    """
    rng = random.Random(seed * 1009)
    all_cases = [case for gcases in groups.values() for case in gcases]
    remaining = _remaining_for_quotas(q, all_cases)
    group_splits: dict[str, str] = {}
    placed_families: dict[str, set[str]] = {split: set() for split in SPLITS}

    def place(gid: str, split: str) -> None:
        group_splits[gid] = split
        cap = remaining[split]
        cap["total"] -= len(groups[gid])
        for case in groups[gid]:
            cap["status"][case.status] = cap["status"].get(case.status, 0) - 1
            if case.status == "ready":
                cap["families"][case.family] = (
                    cap["families"].get(case.family, 0) - 1
                )
                placed_families[split].add(case.family)

    for gid in sorted(g for g in groups if effective_test_only[g]):
        if not _fits(groups[gid], "test", remaining):
            # Keep test-only cases in test; validation reports any overflow.
            place(gid, "test")
        else:
            place(gid, "test")

    rest = [gid for gid in sorted(groups) if gid not in group_splits]
    rng.shuffle(rest)
    for gid in rest:
        gcases = groups[gid]
        options = [split for split in SPLITS if _fits(gcases, split, remaining)]
        if not options:
            # Best-effort placement; validate_corpus will report the deficit.
            options = sorted(
                SPLITS,
                key=lambda split: (
                    remaining[split]["total"],
                    -sum(
                        1
                        for case in gcases
                        if remaining[split]["status"].get(case.status, 0) < 0
                    ),
                ),
                reverse=True,
            )
        group_ready_families = {
            case.family for case in gcases if case.status == "ready"
        }
        scored: list[tuple[float, str]] = []
        for split in options:
            cap = remaining[split]
            size = max(q.split_sizes.get(split, 1), 1)
            score = cap["total"] / size
            missing = group_ready_families - placed_families[split]
            if missing:
                score += 2.0 * len(missing)
            score += rng.random() * 1e-6
            scored.append((score, split))
        scored.sort(key=lambda item: (-item[0], item[1]))
        place(gid, scored[0][1])
    return SplitAssignment(group_splits, case_groups)


def assign_groups(
    cases: list[Case],
    seed: int,
    *,
    catalog: AssemblyCatalog | None = None,
    quotas: SplitQuotas | None = None,
    enforce_quotas: bool | None = None,
) -> SplitAssignment:
    cat = catalog or load_default_assembly_catalog()
    total = len(cases)
    strict = total == 60 if enforce_quotas is None else enforce_quotas
    q = quotas or pilot_quotas(total, cat)
    groups: dict[str, list[Case]] = {}
    case_groups: dict[str, str] = {}
    for case in cases:
        groups.setdefault(case.group_id, []).append(case)
        case_groups[case.case_id] = case.group_id

    effective_test_only: dict[str, bool] = {}
    fixture_errors: list[str] = []
    for gid, gcases in groups.items():
        for case in gcases:
            if is_test_fixture(case):
                fixture_errors.append(f"test_fixture_in_corpus:{case.case_id}")
        effective_test_only[gid] = any(
            case.test_only or detect_deferred_route(case, cat) is not None
            for case in gcases
        )
    if strict and fixture_errors:
        raise SplitError("; ".join(fixture_errors), fixture_errors, {})
    if not strict and len(groups) > 64:
        return _assign_groups_large(
            groups, effective_test_only, case_groups, q, seed
        )

    # The very common accepted pilot has singleton groups; multiple cases in one
    # group remain together throughout every attempt.
    base_order = sorted(groups)
    last_group_splits: dict[str, str] = {}
    last_deficits: dict[str, int] = {}
    attempts = 300 if strict else 1
    for attempt in range(attempts):
        rng = random.Random(seed * 1009 + attempt)
        shuffled = list(base_order)
        rng.shuffle(shuffled)

        remaining = {
            split: {
                "total": q.split_sizes.get(split, 0),
                "status": dict(q.status.get(split, {})),
                "families": dict(q.families_ready.get(split, {}))
                if q.families_ready
                else {
                    family: sum(
                        1
                        for case in cases
                        if case.status == "ready" and case.family == family
                    )
                    for family in ALL_FAMILIES
                },
            }
            for split in SPLITS
        }
        group_splits: dict[str, str] = {}

        # Forced test groups first.
        failed = False
        for gid in sorted(g for g in base_order if effective_test_only[g]):
            if not _fits(groups[gid], "test", remaining):
                failed = True
                break
            group_splits[gid] = "test"
            _take(groups[gid], "test", remaining)
        if failed:
            last_deficits = {"assign.test_only_overflow": 1}
            continue

        remaining_ids = [gid for gid in shuffled if gid not in group_splits]
        # Rare train patterns and metric providers first.
        def priority(gid: str) -> tuple[int, int, int]:
            gcases = groups[gid]
            patterns = set().union(*(patterns_for_case(c) for c in gcases))
            metrics = set().union(*(metrics_for_case(c) for c in gcases))
            rare_patterns = len(patterns & set(q.patterns_train))
            return (-rare_patterns, -len(metrics), 0)

        remaining_ids.sort(key=priority)
        rng.shuffle(remaining_ids)
        remaining_ids.sort(key=lambda gid: priority(gid)[0])
        for gid in remaining_ids:
            gcases = groups[gid]
            options = [split for split in SPLITS if _fits(gcases, split, remaining)]
            if not options:
                failed = True
                last_deficits = {f"assign.no_capacity:{gid}": 1}
                break
            great = set().union(*(patterns_for_case(c) for c in gcases))
            gmetrics = set().union(*(metrics_for_case(c) for c in gcases))
            # Current deficiencies used to bias placement.
            deficits_before, _ = _requirements_deficit(
                {g: groups[g] for g in group_splits}, group_splits, q, cat
            )
            scored: list[tuple[float, str, str]] = []
            for split in options:
                score = 0.0
                if split == "train":
                    missing_patterns = {
                        p
                        for p in q.patterns_train
                        if f"train.pattern.{p}" in deficits_before
                    }
                    score += 50.0 * len(great & missing_patterns)
                for metric in gmetrics:
                    if f"{split}.metric.{metric}" in deficits_before:
                        score += 20.0
                # Keep large capacities balanced and avoid early family
                # lock-in; tiny deterministic jitter breaks ties.
                cap = remaining[split]
                score += cap["total"] / max(q.split_sizes.get(split, 1), 1)
                if gcases and gcases[0].status == "ready":
                    family = gcases[0].family
                    if cap["families"].get(family, 0) == 0:
                        score -= 100.0
                score += rng.random() * 0.01
                scored.append((score, split, gid))
            scored.sort(reverse=True)
            chosen = scored[0][1]
            group_splits[gid] = chosen
            _take(gcases, chosen, remaining)

        if failed:
            continue

        # Repair metric/pattern deficits with same-profile swaps.
        max_repairs = 120
        for _ in range(max_repairs):
            deficits, _patterns = _requirements_deficit(groups, group_splits, q, cat)
            if not deficits:
                break
            req_key = min(deficits)
            parts = req_key.split(".")
            target_split = parts[0]
            kind = parts[1]
            metric = parts[2] if len(parts) > 2 else ""
            if kind == "metric":
                donor_candidates = [
                    gid
                    for gid, split in group_splits.items()
                    if split != target_split
                    and not effective_test_only[gid]
                    and any(
                        metric in metrics_for_case(c)
                        for c in groups[gid]
                        if c.status == "ready"
                    )
                ]
            else:
                donor_candidates = [
                    gid
                    for gid, split in group_splits.items()
                    if split != target_split
                    and not effective_test_only[gid]
                    and any(
                        metric in patterns_for_case(c)
                        for c in groups[gid]
                        if c.status == "ready"
                    )
                ]
            # Prefer donors whose split keeps its own minimum after removal.
            improved = False
            rng.shuffle(donor_candidates)
            for donor in donor_candidates:
                collector_profile = _group_profiles(groups[donor])
                targets = [
                    gid
                    for gid, split in group_splits.items()
                    if split == target_split
                    and not effective_test_only[gid]
                    and _group_profiles(groups[gid]) == collector_profile
                ]
                rng.shuffle(targets)
                for receiver in targets:
                    before = deficits
                    group_splits[donor], group_splits[receiver] = (
                        target_split,
                        group_splits[donor],
                    )
                    after, _ = _requirements_deficit(
                        groups, group_splits, q, cat
                    )
                    if sum(after.values()) < sum(before.values()):
                        improved = True
                        break
                    group_splits[donor], group_splits[receiver] = (
                        group_splits[receiver],
                        group_splits[donor],
                    )
                if improved:
                    break
            if not improved:
                break
        deficits, _patterns = _requirements_deficit(groups, group_splits, q, cat)
        last_group_splits = dict(group_splits)
        last_deficits = dict(deficits)
        if not deficits:
            break

    if strict and (not last_group_splits or last_deficits):
        errors = [f"deficit:{key}:+{value}" for key, value in sorted(last_deficits.items())]
        raise SplitError(
            "cannot satisfy split quotas: " + ", ".join(sorted(last_deficits)),
            errors,
            last_deficits,
        )

    if not last_group_splits:
        # Non-strict fallback: put forced cases in test, distribute groups.
        group_splits = {}
        counter = 0
        for gid in sorted(groups):
            if effective_test_only[gid]:
                group_splits[gid] = "test"
            else:
                group_splits[gid] = SPLITS[counter % len(SPLITS)]
                counter += 1
        last_group_splits = group_splits
    return SplitAssignment(last_group_splits, case_groups)


def _split_of(assignment: Mapping[str, str], case: Case) -> str | None:
    if case.case_id in assignment:
        return assignment[case.case_id]
    if case.group_id in assignment:
        return assignment[case.group_id]
    return None


def _increment(counter: Counter[str] | dict[str, int], key: str, amount: int = 1) -> None:
    counter[key] = counter.get(key, 0) + amount  # type: ignore[index]


def validate_corpus(
    cases: list[Case],
    assignment: Mapping[str, str] | None = None,
    *,
    catalog: AssemblyCatalog | None = None,
    target_cases: int | None = None,
    enforce_quotas: bool = True,
    run_id: str | None = None,
) -> CorpusReport:
    cat = catalog or load_default_assembly_catalog()
    if assignment is None:
        assignment = assign_groups(cases, seed=0, catalog=cat, enforce_quotas=False)
    errors: list[str] = []
    acceptance_errors: Counter[str] = Counter()
    deficits: dict[str, int] = {}
    group_splits: dict[str, str] = {}
    seen_context: dict[str, list[Case]] = defaultdict(list)
    classes: Counter[str] = Counter()
    structures: Counter[str] = Counter()
    patterns: Counter[str] = Counter()
    metrics: Counter[str] = Counter()
    difficulties: Counter[str] = Counter()
    test_only_routes: Counter[str] = Counter()
    split_counts = {
        split: {
            "total": 0,
            "ready": 0,
            "blocked": 0,
            "clarification_required": 0,
            "families": Counter(),
            "patterns": Counter(),
            "structures": Counter(),
            "metrics": Counter(),
            "cases": [],
        }
        for split in SPLITS
    }
    accepted_cases = [case for case in cases if case.decision == "accepted"]
    from qwen_sg.dedup import DedupIndex

    dedup_index = DedupIndex()
    dedup_index.add_cases(accepted_cases)
    case_by_id = {case.case_id: case for case in cases}
    semantic_duplicates = 0
    cross_split_duplicates = 0
    quarantined = 0
    for case in cases:
        if case.decision != "accepted":
            key = f"rejected:{case.reason or 'unknown'}"
            acceptance_errors[key] += 1
            errors.append(f"rejected_case:{case.case_id}:{case.reason or 'unknown'}")
            continue
        split = _split_of(assignment, case)
        if split not in SPLITS:
            errors.append(f"case_without_split:{case.case_id}")
            continue
        context = context_hash(case, cat)
        if is_test_fixture(case):
            errors.append(f"test_fixture_in_corpus:{case.case_id}")
            acceptance_errors["test_fixture_in_corpus"] += 1
        route = detect_deferred_route(case, cat)
        if route is not None:
            test_only_routes[route] += 1
            if split != "test":
                errors.append(
                    f"test_only_route_in_forbidden_split:{route}:{case.case_id}:{split}"
                )
                acceptance_errors["test_only_route_in_forbidden_split"] += 1
        dedup_decision = dedup_index.decisions.get(case.case_id)
        if dedup_decision is not None and dedup_decision.status in {
            "duplicate",
            "quarantine",
        }:
            if dedup_decision.status == "duplicate":
                semantic_duplicates += 1
                errors.append(
                    f"semantic_duplicate:{dedup_decision.duplicate_of}:{case.case_id}:"
                    f"{dedup_decision.reason}"
                )
                acceptance_errors["semantic_duplicate"] += 1
                if dedup_decision.duplicate_of in case_by_id:
                    other = case_by_id[dedup_decision.duplicate_of]
                    other_split = _split_of(assignment, other)
                    if other_split is not None and other_split != split:
                        cross_split_duplicates += 1
                        errors.append(
                            f"cross_split_duplicate:{other.case_id}:{case.case_id}"
                        )
                        acceptance_errors["cross_split_duplicate"] += 1
            elif dedup_decision.status == "quarantine":
                quarantined += 1
                errors.append(
                    f"quarantine:{dedup_decision.reason}:{case.case_id}"
                )
                acceptance_errors["quarantine"] += 1
            # Quotas are counted only for accepted unique cases; keep the
            # context map for the exact-public-request conflict check below.
            seen_context[context].append(case)
            continue
        existing = group_splits.get(case.group_id)
        if existing is None:
            group_splits[case.group_id] = split
        elif existing != split:
            errors.append(f"group_split_leak:{case.group_id}:{existing}:{split}")
            acceptance_errors["group_split_leak"] += 1

        split_info = split_counts[split]
        split_info["total"] += 1
        split_info[case.status] += 1
        if case.status == "ready":
            split_info["families"][case.family] += 1
        case_patterns = sorted(patterns_for_case(case))
        case_metrics = metrics_for_case(case)
        if split == "train" and case.status == "ready" and case.traces:
            for pattern in case_patterns:
                split_info["patterns"][pattern] += 1
        all_patterns_entry = case_patterns
        structure = structure_signature(case)
        split_info["structures"][structure] += 1
        if case.status == "ready":
            for metric in case_metrics:
                split_info["metrics"][metric] += 1
                metrics[metric] += 1
            if not case.traces:
                errors.append(f"missing_traces:{case.case_id}")
                acceptance_errors["missing_traces"] += 1
            else:
                for trace in case.traces:
                    if trace.get("passed") is False:
                        errors.append(f"failed_trace:{case.case_id}")
                        acceptance_errors["failed_trace"] += 1
        if case.status == "ready":
            classes[case.family] += 1
            difficulties[classify_difficulty(case)] += 1
        structures[structure] += 1
        for pattern in all_patterns_entry:
            patterns[pattern] += 1

        seen_context[context].append(case)

    for context, same in seen_context.items():
        if len(same) < 2:
            continue
        answer_hashes = {answer_hash(case) for case in same}
        ids = ",".join(sorted(case.case_id for case in same))
        if len(answer_hashes) > 1:
            errors.append(f"conflicting_answers_same_context:{ids}")
            acceptance_errors["conflicting_answers_same_context"] += 1
        else:
            errors.append(f"duplicate_public_request:{ids}")
            acceptance_errors["duplicate_public_request"] += 1

    if enforce_quotas:
        total_for_quota = target_cases
        if total_for_quota is None:
            total_for_quota = 60 if len(accepted_cases) == 60 else len(accepted_cases)
        q = pilot_quotas(total_for_quota, cat)
        for split in SPLITS:
            info = split_counts[split]
            expected = q.split_sizes.get(split, 0)
            if info["total"] < expected:
                deficits[f"{split}.total"] = expected - info["total"]
            elif info["total"] > expected:
                errors.append(
                    f"excess:{split}.total: expected {expected}, got {info['total']}"
                )
            for status in STATUSES:
                need = q.status.get(split, {}).get(status, 0)
                actual = int(info[status])
                if actual < need:
                    deficits[f"{split}.status.{status}"] = need - actual
                elif actual > need:
                    errors.append(
                        f"excess:{split}.status.{status}: expected {need}, got {actual}"
                    )
            if q.families_ready:
                for family, need in q.families_ready.get(split, {}).items():
                    actual = int(info["families"].get(family, 0))
                    if actual < need:
                        deficits[f"{split}.ready_family.{family}"] = need - actual
                    elif actual > need:
                        errors.append(
                            f"excess:{split}.ready_family.{family}: expected {need}, got {actual}"
                        )
            for metric, need in q.metric_min.get(split, {}).items():
                actual = int(info["metrics"].get(metric, 0))
                if actual < need:
                    deficits[f"{split}.metric.{metric}"] = need - actual
            if split == "test" and info["total"] == 0:
                errors.append("deficit:test.total:empty test split")
        for pattern in q.patterns_train:
            if int(split_counts["train"]["patterns"].get(pattern, 0)) == 0:
                deficits[f"train.pattern.{pattern}"] = 1
        for key, value in sorted(deficits.items()):
            errors.append(f"deficit:{key}:+{value}")

    for split in SPLITS:
        info = split_counts[split]
        for status in STATUSES:
            if info[status] < 0:
                errors.append(f"negative_count:{split}.{status}")
        # ensure required families exist in each split
        if enforce_quotas:
            ready_families = set(info["families"])
            missing_families = set(ALL_FAMILIES) - ready_families
            if missing_families:
                errors.append(
                    f"missing_families:{split}:{','.join(sorted(missing_families))}"
                )

    split_stats: dict[str, SplitStats] = {}
    for split in SPLITS:
        info = split_counts[split]
        split_stats[split] = SplitStats(
            total=int(info["total"]),
            ready=int(info["ready"]),
            blocked=int(info["blocked"]),
            clarification_required=int(info["clarification_required"]),
            families=dict(info["families"]),
            patterns=dict(info["patterns"]),
            structures=dict(info["structures"]),
            metrics=dict(info["metrics"]),
        )

    return CorpusReport(
        run_id=run_id,
        passed=not errors and not deficits,
        errors=errors,
        acceptance_errors=dict(acceptance_errors),
        deficits=deficits,
        unique_cases=max(
            len(accepted_cases) - semantic_duplicates - quarantined, 0
        ),
        unique_groups=len(group_splits),
        splits=split_stats,
        classes=dict(classes),
        structures=dict(structures),
        patterns=dict(patterns),
        metrics=dict(metrics),
        difficulties=dict(difficulties),
        test_only_routes=dict(test_only_routes),
        semantic_duplicates=semantic_duplicates,
        cross_split_duplicates=cross_split_duplicates,
        quarantined=quarantined,
        dedup_vector_source=dedup_index.vector_source,
    )


def load_case(store: Store, run_id: str, case_id: str) -> Case | None:
    row = store.get_case(run_id, case_id)
    if row is None:
        return None
    trace_rows = store.traces_for_case(run_id, case_id)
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
    check_rows = store.assembly_checks_for_case(run_id, case_id)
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
        return Case.from_store_row(row, traces=traces, checks=checks)
    except ValueError:
        return None


def load_cases(store: Store, run_id: str) -> list[Case]:
    cases: list[Case] = []
    for row in store.list_cases(run_id):
        case = load_case(store, run_id, row["case_id"])
        if case is not None:
            cases.append(case)
    return cases


__all__ = [
    "SPLITS",
    "CorpusReport",
    "SplitAssignment",
    "SplitError",
    "SplitQuotas",
    "SplitStats",
    "answer_hash",
    "assign_groups",
    "classify_difficulty",
    "context_hash",
    "detect_deferred_route",
    "is_test_fixture",
    "load_case",
    "load_cases",
    "metrics_for_case",
    "patterns_for_case",
    "pilot_quotas",
    "program_hash",
    "quota_stats",
    "request_messages",
    "resolve_catalog",
    "structure_signature",
    "validate_corpus",
]
