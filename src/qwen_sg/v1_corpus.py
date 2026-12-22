"""v1 corpus: quotas, whole-group split, validation, coverage and preflight.

All operations are offline and deterministic.  Corpus validation executes the
accepted graphs on the closed event descriptions, checks every ready/blocked/
clarification decision, validates linked replan continuations and checks that
split groups are whole.  Coverage counts only actually selected branches on
verified traces (a catalog mention or an unused branch does not count).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.config import Config
from qwen_sg.llm.base import V1_STAGES, StageName, canonical_json
from qwen_sg.models import StrictModel
from qwen_sg.quotas import largest_remainder
from qwen_sg.v1_task_compat import (
    validate_blocked_reason_public,
    validate_clarification_question_public,
)
from qwen_sg.v1_catalog import (
    Vocabulary,
    classify_capabilities,
    get_vocabulary,
)
from qwen_sg.v1_graph import validate_graph
from qwen_sg.v1_models import (
    V1Answer,
    V1Blocked,
    V1ClarificationRequired,
    V1PublicCase,
    V1Ready,
    V1ValidationError,
    load_cube_example,
    parse_v1_answer,
    parse_v1_public,
)
from qwen_sg.v1_planner import plan_answer_v1
from qwen_sg.v1_planner_guide import (
    GUIDE_VERSION,
    V1_TEACHING_CASES,
    find_group_split_leaks,
    load_control_scenes,
    missing_guide_requirements,
    validate_catalog_pairs,
    validate_control_scene_set,
    validate_guide,
    validate_public_catalog,
    validate_teaching_cases,
    v1_planner_guide_hash,
)
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    prompt_set_hash,
    render_program,
)
from qwen_sg.v1_registry import (
    PREFERENCE_RULES_VERSION,
    V1_PAIR_IDS,
    V1_PAIR_SET,
    V1_REGISTRY_VERSION,
    compare_v1_pair_set,
    pair_supports_goal_type,
    select_planners,
    selection_kwargs_from_public,
)
from qwen_sg.v1_runtime import (
    ClosedTraceEventSource,
    V1EventSource,
    V1Trace,
    SymbolicExecutor,
    evaluate_predicate,
    target_zone_for_instruction,
)
from qwen_sg.v1_scenarios import (
    V1ClosedEvent,
    V1Scenario,
    build_v1_pilot_scenarios,
)
from qwen_sg.v1_traces import (
    make_event_source,
    validate_replan_continuation,
)
from qwen_sg.split import (
    SPLITS,
    STATUSES,
    SplitAssignment,
    SplitError,
    SplitQuotas,
)
from qwen_sg.store import Store

V1_FAMILIES = ("transfer", "handover", "tool_use", "composite")
V1_MANDATORY_EVENTS = (
    "nominal",
    "human_blocks_direct_only",
    "no_stop_confirmation",
    "destination_occupied_then_clear",
    "grasp_failed_once",
    "lost_and_located",
    "direct_plan_failed",
    "confirmed_replacement",
)
V1_PROFILE_VERSION = "iiwa_arm_31-1.0"


class V1ProfileError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class V1Case(StrictModel):
    case_id: str
    group_id: str
    episode_id: str | None = None
    parent_case_id: str | None = None
    source_trace_id: str | None = None
    split: str | None = None
    mode: str | None = None
    family: str
    status: Literal["ready", "blocked", "clarification_required"]
    public: V1PublicCase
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
    contract_version: Literal["v1"] = "v1"
    profile_version: str | None = None
    profile_hash: str | None = None
    vocabulary: str | None = None
    rules_version: str | None = None
    preference: dict[str, Any] = Field(default_factory=dict)
    hidden_checks: dict[str, Any] = Field(default_factory=dict)

    @property
    def answer(self) -> Any:
        if not self.answer_json:
            return None
        return parse_v1_answer(self.answer_json)

    @classmethod
    def from_store_row(
        cls,
        row: dict[str, Any],
        *,
        traces: list[dict[str, Any]] | None = None,
        checks: list[dict[str, Any]] | None = None,
    ) -> V1Case:
        public = parse_v1_public(json.loads(row["public_json"]))
        patterns = []
        if row.get("patterns_json"):
            try:
                loaded = json.loads(row["patterns_json"])
                if isinstance(loaded, list):
                    patterns = [str(item) for item in loaded]
            except Exception:  # noqa: BLE001
                patterns = []
        meta: dict[str, Any] = {}
        if row.get("meta_json"):
            try:
                loaded = json.loads(row["meta_json"])
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:  # noqa: BLE001
                meta = {}
        preference: dict[str, Any] = {}
        if row.get("preference_json"):
            try:
                loaded = json.loads(row["preference_json"])
                if isinstance(loaded, dict):
                    preference = loaded
            except Exception:  # noqa: BLE001
                preference = {}
        hidden_checks: dict[str, Any] = {}
        if row.get("hidden_checks_json"):
            try:
                loaded = json.loads(row["hidden_checks_json"])
                if isinstance(loaded, dict):
                    hidden_checks = loaded
            except Exception:  # noqa: BLE001
                hidden_checks = {}
        answer_status = row.get("answer_status") or meta.get("status")
        if answer_status not in STATUSES:
            if row.get("status") == "rejected":
                # Rejected candidates without a parsed answer (for example
                # provider/JSON/static failures) still belong to the
                # evaluated batch and its acceptance denominator.  Their
                # verdict is not changed; a public placeholder keeps the
                # case loadable for corpus/acceptance accounting.
                expected = meta.get("expected_status")
                answer_status = expected if expected in STATUSES else "ready"
            else:
                raise ValueError(f"case {row.get('case_id')!r} has no valid status")
        return cls(
            case_id=row["case_id"],
            group_id=row["group_id"],
            episode_id=row.get("episode_id") or meta.get("episode_id"),
            parent_case_id=row.get("parent_case_id") or meta.get("parent_case_id"),
            source_trace_id=row.get("source_trace_id") or meta.get("source_trace_id"),
            split=row.get("split") or meta.get("split"),
            mode=row.get("mode") or public.mode,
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
            vocabulary=row.get("vocabulary") or meta.get("vocabulary"),
            rules_version=row.get("rules_version") or meta.get("rules_version"),
            preference=preference,
            hidden_checks=hidden_checks,
        )


def load_v1_cases(store: Any, run_id: str) -> list[V1Case]:
    cases: list[V1Case] = []
    for row in store.list_v1_cases(run_id):
        trace_rows = store.traces_for_case(run_id, row["case_id"])
        traces = []
        for trace_row in trace_rows:
            try:
                payload = json.loads(trace_row["payload_json"])
            except Exception:  # noqa: BLE001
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
            except Exception:  # noqa: BLE001
                payload = {}
            checks.append(
                {
                    "check_id": check_row["check_id"],
                    "passed": bool(check_row["passed"]),
                    "payload": payload,
                }
            )
        try:
            cases.append(
                V1Case.from_store_row(row, traces=traces, checks=checks)
            )
        except Exception:  # noqa: BLE001
            continue
    return cases


# ---------------------------------------------------------------------------
# Quotas and whole-group split
# ---------------------------------------------------------------------------


def _v1_default_status_counts(total_cases: int) -> dict[str, int]:
    counts = largest_remainder(
        total_cases,
        {"ready": 10, "blocked": 1, "clarification_required": 1},
    )
    return {key: int(counts.get(key, 0)) for key in STATUSES}


def v1_pilot_quotas(total_cases: int = 60, *, config: Config | None = None) -> SplitQuotas:
    if config is not None and config.splits is not None:
        split_sizes = {split: int(config.splits.get(split, 0)) for split in SPLITS}
    else:
        split_sizes = largest_remainder(
            total_cases, {"train": 3, "validation": 1, "test": 1}
        )
    if (
        config is not None
        and config.status_counts is not None
        and sum(int(v) for v in config.status_counts.values()) == total_cases
    ):
        remaining_status = {
            key: int(config.status_counts.get(key, 0)) for key in STATUSES
        }
    else:
        remaining_status = _v1_default_status_counts(total_cases)
    status: dict[str, dict[str, int]] = {}
    for index, split in enumerate(SPLITS):
        size = int(split_sizes.get(split, 0))
        if index == len(SPLITS) - 1:
            counts = dict(remaining_status)
        else:
            counts = largest_remainder(
                size,
                {
                    key: max(1, remaining_status[key])
                    for key in STATUSES
                    if remaining_status[key] > 0
                },
            ) if size > 0 and any(v > 0 for v in remaining_status.values()) else {
                key: 0 for key in STATUSES
            }
        status[split] = {key: int(counts.get(key, 0)) for key in STATUSES}
        for key in STATUSES:
            remaining_status[key] = max(
                0, remaining_status[key] - status[split][key]
            )
    total_ready = sum(status[split]["ready"] for split in SPLITS)
    if (
        config is not None
        and config.ready_family_counts is not None
        and sum(int(v) for v in config.ready_family_counts.values()) == total_ready
    ):
        remaining_families = {
            key: int(config.ready_family_counts.get(key, 0))
            for key in V1_FAMILIES
        }
    else:
        fam_totals = largest_remainder(
            total_ready,
            {"transfer": 40, "handover": 20, "tool_use": 20, "composite": 20},
        )
        remaining_families = {
            key: int(fam_totals.get(key, 0)) for key in V1_FAMILIES
        }
    families: dict[str, dict[str, int]] = {}
    for index, split in enumerate(SPLITS):
        ready = status[split]["ready"]
        if index == len(SPLITS) - 1:
            fam = dict(remaining_families)
        else:
            fam = largest_remainder(
                ready,
                {
                    key: max(1, remaining_families[key])
                    for key in V1_FAMILIES
                    if remaining_families[key] > 0
                },
            ) if ready else {key: 0 for key in V1_FAMILIES}
        families[split] = {key: int(fam.get(key, 0)) for key in V1_FAMILIES}
        for key in V1_FAMILIES:
            remaining_families[key] = max(
                0, remaining_families[key] - families[split][key]
            )
    return SplitQuotas(
        total_cases=total_cases,
        split_sizes=split_sizes,
        status=status,
        families_ready=families,
        metric_min={split: {} for split in SPLITS},
        patterns_train=[],
    )


def _group_profile(group: list[Any]) -> tuple[dict[str, int], dict[str, int]]:
    status: dict[str, int] = {}
    families: dict[str, int] = {}
    for item in group:
        status[item.status] = status.get(item.status, 0) + 1
        if item.status == "ready":
            families[item.family] = families.get(item.family, 0) + 1
    return status, families


def assign_v1_groups(
    scenarios: list[Any],
    seed: int = 42,
    *,
    quotas: SplitQuotas | None = None,
) -> SplitAssignment:
    """Assign complete groups to splits satisfying exact status/family quotas."""
    if quotas is None:
        quotas = v1_pilot_quotas(len(scenarios))
    groups: dict[str, list[Any]] = {}
    case_groups: dict[str, str] = {}
    for scenario in scenarios:
        groups.setdefault(scenario.group_id, []).append(scenario)
        case_groups[scenario.id] = scenario.group_id

    # Validate total capacities.
    pilot_block_constraints = quotas.total_cases == 60

    def _paired_profile(group: list[Any]) -> dict[str, int]:
        if not any(getattr(item, "parent_case_id", None) for item in group):
            return {}
        out: dict[str, int] = {}
        for item in group:
            if getattr(item, "status", None) == "ready":
                out[item.family] = 1
        return out

    capacities: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        paired_caps = {fam: 0 for fam in V1_FAMILIES}
        if pilot_block_constraints:
            for fam in V1_FAMILIES:
                paired_caps[fam] = 3 if split == "train" else 1
        capacities[split] = {
            "total": int(quotas.split_sizes.get(split, 0)),
            "status": {status: int(quotas.status.get(split, {}).get(status, 0)) for status in STATUSES},
            "families": {
                fam: int(quotas.families_ready.get(split, {}).get(fam, 0))
                for fam in V1_FAMILIES
            },
            "paired": paired_caps,
        }
    group_splits: dict[str, str] = {}

    def fits(group: list[Any], split: str) -> bool:
        cap = capacities[split]
        if len(group) > cap["total"]:
            return False
        status, families = _group_profile(group)
        for key, count in status.items():
            if count > cap["status"].get(key, 0):
                return False
        for key, count in families.items():
            if count > cap["families"].get(key, 0):
                return False
        if pilot_block_constraints:
            for key, count in _paired_profile(group).items():
                if count > cap["paired"].get(key, 0):
                    return False
        return True

    def take(group: list[Any], split: str) -> None:
        cap = capacities[split]
        cap["total"] -= len(group)
        status, families = _group_profile(group)
        for key, count in status.items():
            cap["status"][key] = cap["status"].get(key, 0) - count
        for key, count in families.items():
            cap["families"][key] = cap["families"].get(key, 0) - count
        if pilot_block_constraints:
            for key, count in _paired_profile(group).items():
                cap["paired"][key] = cap["paired"].get(key, 0) - count

    def give_back(group: list[Any], split: str) -> None:
        cap = capacities[split]
        cap["total"] += len(group)
        status, families = _group_profile(group)
        for key, count in status.items():
            cap["status"][key] = cap["status"].get(key, 0) + count
        for key, count in families.items():
            cap["families"][key] = cap["families"].get(key, 0) + count
        if pilot_block_constraints:
            for key, count in _paired_profile(group).items():
                cap["paired"][key] = cap["paired"].get(key, 0) + count

    forced_test = sorted(
        gid
        for gid, group in groups.items()
        if any(bool(getattr(item, "test_only", False)) for item in group)
    )
    for gid in forced_test:
        if not fits(groups[gid], "test"):
            raise SplitError(
                f"test_only group {gid!r} does not fit test split",
                [f"test_only_overflow:{gid}"],
                {},
            )
        group_splits[gid] = "test"
        take(groups[gid], "test")

    # Large synthetic/accumulation corpora use a deterministic greedy whole-
    # group assignment instead of exponential backtracking or deep recursion.
    if not pilot_block_constraints and len(groups) > 200:
        ordered = sorted(
            groups,
            key=lambda gid: (
                -len(groups[gid]),
                -sum(_group_profile(groups[gid])[1].values()),
                hashlib.sha256(f"{seed}:{gid}".encode()).hexdigest(),
                gid,
            ),
        )
        for gid in ordered:
            group = groups[gid]
            options = [split for split in SPLITS if fits(group, split)]
            if not options:
                raise SplitError(
                    f"v1 group assignment cannot place group {gid!r}",
                    [f"deficit:unplaced:{gid}"],
                    {"unplaced_groups": 1},
                )
            def _greedy_score(split: str) -> tuple[Any, ...]:
                cap = capacities[split]
                status, families = _group_profile(group)
                slack = cap["total"] - len(group)
                for key, count in status.items():
                    slack = min(slack, cap["status"].get(key, 0) - count)
                for key, count in families.items():
                    slack = min(slack, cap["families"].get(key, 0) - count)
                return (-slack, -cap["total"], SPLITS.index(split))
            options.sort(key=_greedy_score)
            split = options[0]
            group_splits[gid] = split
            take(group, split)
        deficits_greedy: dict[str, int] = {}
        for split in SPLITS:
            cap = capacities[split]
            if cap["total"] != 0:
                deficits_greedy[f"{split}.total"] = cap["total"]
            for key, value in cap["status"].items():
                if value != 0:
                    deficits_greedy[f"{split}.status.{key}"] = value
            for key, value in cap["families"].items():
                if value != 0:
                    deficits_greedy[f"{split}.ready_family.{key}"] = value
        if deficits_greedy:
            raise SplitError(
                "v1 group assignment left quotas unfilled: "
                + ", ".join(sorted(deficits_greedy)),
                [f"deficit:{k}:+{v}" for k, v in sorted(deficits_greedy.items())],
                deficits_greedy,
            )
        return SplitAssignment(group_splits, case_groups)

    # Pilot scenario library is built from 12-case blocks; preserving whole
    # blocks is the cleanest whole-group assignment (3 train / 1 / 1), with
    # seeded block order so different seeds produce different splits.
    blocks: dict[Any, list[str]] = {}
    if pilot_block_constraints and all(
        isinstance(getattr(item, "meta", {}).get("block"), int)
        for item in scenarios
    ):
        block_cases: dict[Any, int] = {}
        for scenario in scenarios:
            block = scenario.meta.get("block")
            blocks.setdefault(block, [])
            blocks[block].append(scenario.id)
            block_cases[block] = block_cases.get(block, 0) + 1
        if len(blocks) == 5 and all(count == 12 for count in block_cases.values()):
            block_order = sorted(
                blocks,
                key=lambda b: (
                    hashlib.sha256(f"{seed}:block:{b}".encode()).hexdigest(),
                    b,
                ),
            )
            block_splits = {
                block_order[0]: "train",
                block_order[1]: "train",
                block_order[2]: "train",
                block_order[3]: "validation",
                block_order[4]: "test",
            }
            block_groups = {
                block: [gid for gid, group in groups.items() if any(member.id in blocks[block] for member in group)]
                for block in blocks
            }
            placed_ok = True
            for block, split in block_splits.items():
                block_group_ids = block_groups[block]
                block_all = [item for gid in block_group_ids for item in groups[gid]]
                status, families = _group_profile(block_all)
                cap = capacities[split]
                if (
                    len(block_all) > cap["total"]
                    or any(count > cap["status"].get(k, 0) for k, count in status.items())
                    or any(count > cap["families"].get(k, 0) for k, count in families.items())
                ):
                    placed_ok = False
                    break
                for gid in block_group_ids:
                    group_splits[gid] = split
                    take(groups[gid], split)
            if placed_ok:
                deficits_block: dict[str, int] = {}
                for split in SPLITS:
                    cap = capacities[split]
                    if cap["total"] != 0:
                        deficits_block[f"{split}.total"] = cap["total"]
                    for key, value in cap["status"].items():
                        if value != 0:
                            deficits_block[f"{split}.status.{key}"] = value
                    for key, value in cap["families"].items():
                        if value != 0:
                            deficits_block[f"{split}.ready_family.{key}"] = value
                    for key, value in cap["paired"].items():
                        if value != 0:
                            deficits_block[f"{split}.paired.{key}"] = value
                if not deficits_block:
                    return SplitAssignment(group_splits, case_groups)
            # Roll back a partial block attempt before generic solve.
            group_splits.clear()
            for split in SPLITS:
                capacities[split] = {
                    "total": int(quotas.split_sizes.get(split, 0)),
                    "status": {status: int(quotas.status.get(split, {}).get(status, 0)) for status in STATUSES},
                    "families": {
                        fam: int(quotas.families_ready.get(split, {}).get(fam, 0))
                        for fam in V1_FAMILIES
                    },
                    "paired": {
                        fam: (3 if split == "train" else 1) if pilot_block_constraints else 0
                        for fam in V1_FAMILIES
                    },
                }

    remaining = [gid for gid in groups if gid not in group_splits]
    remaining.sort(
        key=lambda gid: (
            -len(groups[gid]),
            -sum(_group_profile(groups[gid])[1].values()),
            -len(_group_profile(groups[gid])[0]),
            hashlib.sha256(f"{seed}:{gid}".encode()).hexdigest(),
            gid,
        )
    )

    # Bounded deterministic backtracking over whole groups.  Group categories
    # are small in pilot; capacity pruning keeps this fast.
    def solve(index: int, steps: list[int]) -> bool:
        if index == len(remaining):
            return True
        gid = remaining[index]
        group = groups[gid]
        options = [split for split in SPLITS if fits(group, split)]
        if not options:
            return False
        # Prefer splits with most remaining capacity for this group's profile.
        def score(split: str) -> tuple[Any, ...]:
            cap = capacities[split]
            status, families = _group_profile(group)
            slack = cap["total"] - len(group)
            for key, count in status.items():
                slack = min(slack, cap["status"].get(key, 0) - count)
            for key, count in families.items():
                slack = min(slack, cap["families"].get(key, 0) - count)
            if pilot_block_constraints:
                for key, count in _paired_profile(group).items():
                    slack = min(slack, cap["paired"].get(key, 0) - count)
            return (-slack, -(cap["total"]), SPLITS.index(split))

        options.sort(key=score)
        for split in options:
            # Symmetry break: equivalent empty splits only need one try.
            if steps and split in steps[-1:]:
                pass
            group_splits[gid] = split
            take(group, split)
            if solve(index + 1, [*steps, split]):
                return True
            give_back(group, split)
            group_splits.pop(gid, None)
        return False

    if not solve(0, []):
        deficits: dict[str, int] = {}
        for split in SPLITS:
            cap = capacities[split]
            if cap["total"] > 0:
                deficits[f"{split}.total"] = cap["total"]
            for status, value in cap["status"].items():
                if value > 0:
                    deficits[f"{split}.status.{status}"] = value
            for fam, value in cap["families"].items():
                if value > 0:
                    deficits[f"{split}.ready_family.{fam}"] = value
        raise SplitError(
            "v1 group assignment left quotas unfilled: "
            + ", ".join(sorted(deficits)),
            [f"deficit:{k}:+{v}" for k, v in sorted(deficits.items())],
            deficits,
        )
    # Verify exact fill.
    deficits = {}
    for split in SPLITS:
        cap = capacities[split]
        if cap["total"] != 0:
            deficits[f"{split}.total"] = cap["total"]
        for key, value in cap["status"].items():
            if value != 0:
                deficits[f"{split}.status.{key}"] = value
        for key, value in cap["families"].items():
            if value != 0:
                deficits[f"{split}.ready_family.{key}"] = value
        if pilot_block_constraints:
            for key, value in cap["paired"].items():
                if value != 0:
                    deficits[f"{split}.paired.{key}"] = value
    if deficits:
        raise SplitError(
            "v1 group assignment produced quota deficits",
            [f"deficit:{k}:{v}" for k, v in sorted(deficits.items())],
            deficits,
        )
    return SplitAssignment(group_splits, case_groups)


# ---------------------------------------------------------------------------
# Profile helpers
# ---------------------------------------------------------------------------


def v1_profile_hash() -> str:
    payload = {
        "profile_version": V1_PROFILE_VERSION,
        "registry_version": V1_REGISTRY_VERSION,
        "pairs": list(V1_PAIR_IDS),
        "preference_rules_version": PREFERENCE_RULES_VERSION,
        "guide_version": GUIDE_VERSION,
        "guide_hash": v1_planner_guide_hash(),
        "prompt_version": PROMPT_VERSION,
        "prompt_set_hash": prompt_set_hash(),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_v1_vocabulary(config: Config | None = None) -> tuple[Vocabulary, str]:
    name = (config.vocabulary if config is not None and config.vocabulary else "v1-families-1")
    try:
        return get_vocabulary(name), name
    except KeyError:
        raise V1ProfileError(
            "unknown_vocabulary", f"vocabulary {name!r} is not registered"
        ) from None


def public_input_hash(public: V1PublicCase) -> str:
    """Canonical hash of the public observation/instruction (no hidden data)."""
    return hashlib.sha256(
        canonical_json(public.public_dict()).encode("utf-8")
    ).hexdigest()


def _event_spec_from_dict(data: dict[str, Any]) -> V1ClosedEvent:
    return V1ClosedEvent.model_validate(data)


def event_source_for_case(
    case: V1Case,
    event: V1ClosedEvent | dict[str, Any],
    answer: V1Ready | None = None,
) -> ClosedTraceEventSource:
    spec = (
        event
        if isinstance(event, V1ClosedEvent)
        else _event_spec_from_dict(dict(event))
    )
    graph = answer or case.answer
    if not isinstance(graph, V1Ready):
        raise ValueError("event source requires a ready graph")
    if spec.after:
        anchor = spec.after.split(".", 1)[0]
    else:
        action = spec.anchor_action or {
            "grasp_failed_once": "grasp",
            "direct_plan_failed": "transfer",
            "confirmed_replacement": "transfer",
        }.get(spec.event, "transfer")
        anchor = graph.entry
        for node in graph.nodes:
            if getattr(node, "action", None) == action and (
                spec.anchor_target is None
                or getattr(node, "target", None) == spec.anchor_target
            ):
                anchor = node.id
                break
        if spec.event == "confirmed_replacement" and spec.anchor_action == "mark_point":
            # Tool/resource replacement anchor.
            pass
    zone_ids = {zone.id for zone in case.public.scene.zones}
    destination_zone = (
        spec.anchor_target
        if spec.anchor_target and spec.anchor_target in zone_ids
        else target_zone_for_instruction(case.public)
    )
    new_zone = spec.overrides.get("new_zone")
    return make_event_source(
        graph,
        event=spec.event,
        after=anchor,
        destination_zone=destination_zone,
        new_zone=str(new_zone) if new_zone else None,
        overrides=spec.overrides,
    )


def _trace_from_record(payload: dict[str, Any]) -> V1Trace | None:
    trace_data = payload.get("trace") if isinstance(payload, dict) else None
    if not isinstance(trace_data, dict):
        return None
    try:
        return V1Trace.model_validate(trace_data)
    except Exception:  # noqa: BLE001
        return None


def case_trace_reports(
    case: V1Case,
) -> list[dict[str, Any]]:
    """Return stored/executed closed-trace records for coverage/evaluation."""
    if case.traces:
        normalized: list[dict[str, Any]] = []
        for item in case.traces:
            payload = item.get("payload") or {}
            if not isinstance(payload, dict):
                payload = {}
            event_name = (
                item.get("event")
                or payload.get("closed_event")
                or (str(item.get("trace_id") or "").split(":", 1)[0])
            )
            expected = item.get("expected_terminal")
            if expected is None:
                expected = payload.get("expected_terminal")
            normalized.append(
                {
                    **item,
                    "event": event_name,
                    "expected_terminal": expected,
                }
            )
        return normalized
    if not isinstance(case.answer, V1Ready):
        return []
    events = case.meta.get("closed_events") or []
    if not events:
        events = [{"id": "nominal", "event": "nominal", "expected_terminal": "success"}]
    reports: list[dict[str, Any]] = []
    for raw_event in events:
        spec = _event_spec_from_dict(dict(raw_event))
        try:
            source = event_source_for_case(case, spec)
            trace = SymbolicExecutor(
                case.answer, case.public, event_source=source, case_id=case.case_id
            ).run()
            terminal = trace.terminal
            expected = spec.expected_terminal
            passed = expected is None or terminal == expected
            reports.append(
                {
                    "trace_id": f"{spec.id}:{spec.event}",
                    "event": spec.event,
                    "expected_terminal": expected,
                    "passed": passed,
                    "terminal": terminal,
                    "payload": {
                        "closed_event": spec.event,
                        "expected_terminal": expected,
                        "trace": trace.model_dump(mode="json"),
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001
            reports.append(
                {
                    "trace_id": f"{spec.id}:{spec.event}",
                    "event": spec.event,
                    "expected_terminal": spec.expected_terminal,
                    "passed": False,
                    "terminal": "error",
                    "payload": {
                        "closed_event": spec.event,
                        "expected_terminal": spec.expected_terminal,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                }
            )
    return reports


# ---------------------------------------------------------------------------
# Coverage and validation
# ---------------------------------------------------------------------------


class V1Score(StrictModel):
    numerator: int
    denominator: int
    percentage: float | None

    @classmethod
    def of(cls, numerator: int, denominator: int) -> V1Score:
        return cls(
            numerator=numerator,
            denominator=denominator,
            percentage=None if denominator == 0 else round(numerator / denominator * 100.0, 4),
        )


class V1PairGoalMetric(StrictModel):
    pair_id: str
    goal_type: str
    trials: int = 0
    allowed_choices: int = 0
    preferred_matches: int = 0
    constraint_violations: int = 0
    unconfirmed_explanations: int = 0
    preference_undetermined: int = 0
    executed_branches: int = 0


class V1PairStageMetric(StrictModel):
    pair_id: str
    catalog_present_cases: int = 0
    available_cases: int = 0
    compatible_cases: int = 0
    admissible_cases: int = 0
    preferred_cases: int = 0
    chosen_in_graph_cases: int = 0
    executed_trace_cases: int = 0
    executed_cases: int = 0
    goal_types: list[str] = Field(default_factory=list)
    executed_branches: int = 0


class V1CoverageReport(StrictModel):
    version: Literal["v1-coverage-1"] = "v1-coverage-1"
    contract_version: Literal["v1"] = "v1"
    profile_version: str = V1_PROFILE_VERSION
    profile_hash: str = ""
    registry_version: str = V1_REGISTRY_VERSION
    preference_rules_version: str = PREFERENCE_RULES_VERSION
    prompt_version: str = PROMPT_VERSION
    guide_version: str = GUIDE_VERSION
    guide_hash: str = v1_planner_guide_hash()
    vocabulary_version: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    total_cases: int = 0
    accepted_cases: int = 0
    status_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    families_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    modes_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    actions: dict[str, int] = Field(default_factory=dict)
    operations: dict[str, int] = Field(default_factory=dict)
    selected_pairs: dict[str, int] = Field(default_factory=dict)
    selected_pairs_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    executed_pairs: dict[str, int] = Field(default_factory=dict)
    executed_pairs_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    executed_goal_types_by_pair: dict[str, list[str]] = Field(default_factory=dict)
    pair_controls: dict[str, dict[str, bool]] = Field(default_factory=dict)
    catalog_available_pairs: list[str] = Field(default_factory=list)
    catalog_available_pairs_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    goal_types_by_pair: dict[str, list[str]] = Field(default_factory=dict)
    by_pair_goal: dict[str, dict[str, V1PairGoalMetric]] = Field(default_factory=dict)
    pair_stages: dict[str, V1PairStageMetric] = Field(default_factory=dict)
    goal_types_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    planners: dict[str, int] = Field(default_factory=dict)
    planners_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    special_modes: dict[str, int] = Field(default_factory=dict)
    special_modes_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    mandatory_traces: dict[str, dict[str, int]] = Field(default_factory=dict)
    mandatory_traces_by_split: dict[str, dict[str, dict[str, int]]] = Field(default_factory=dict)
    branch_coverage: dict[str, Any] = Field(default_factory=dict)
    valid_graph: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    planner_valid: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    planner_preferred: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    preference_undetermined_cases: int = 0
    status_accuracy: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    episode_success: V1Score = Field(default_factory=lambda: V1Score.of(0, 0))
    unnecessary_replans: int = 0
    state_violations: dict[str, int] = Field(default_factory=dict)
    state_violations_total: int = 0
    paired_families_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    complete_pairs: int = 0
    prepared_continuations: int = 0
    full_release_allowed: bool = False
    full_release_reasons: list[str] = Field(default_factory=list)
    full_release_deficits: dict[str, int] = Field(default_factory=dict)
    full_release: dict[str, Any] | None = None
    coverage_deficits: dict[str, int] = Field(default_factory=dict)
    knowledge: dict[str, Any] = Field(default_factory=dict)
    control_scenes: list[dict[str, Any]] = Field(default_factory=list)
    preference_undetermined_by_pair_goal: dict[str, dict[str, int]] = Field(
        default_factory=dict
    )
    errors: list[str] = Field(default_factory=list)


V1_ACCEPTANCE_THRESHOLD_PERCENT = 98
V1_ACCEPTANCE_THRESHOLD_NUMERATOR = 98
V1_ACCEPTANCE_THRESHOLD_DENOMINATOR = 100


def is_v1_accumulation_config(config: Config | None) -> bool:
    """Whether a v1 run accumulates candidates (explicit or automatic target)."""
    if config is None:
        return False
    return bool(
        config.run_mode != "smoke"
        and (config.accumulation or config.target_cases != 60)
    )


class V1AcceptanceGate(StrictModel):
    """Single implementation of the v1 release acceptance fraction.

    The fraction is exact integer arithmetic without rounding.  Program
    versions and retries are not separate candidates; unique task identity is
    used for both numerator and denominator, and rejected candidates remain in
    the denominator across top-ups, resumes and shard/split partitions.

    In accumulation mode (explicit ``accumulation`` or a non-pilot target) the
    >=98/100 threshold is informational once the requested number of unique
    accepted cases is reached: the actual fraction, rejections and a visible
    warning are retained, but the share alone does not block validate,
    release-check or export.  The fixed pilot keeps the mandatory threshold.
    Empty, unfinished and uncertain batches stay blocking in both modes.
    """

    version: Literal["v1-acceptance-gate-1"] = "v1-acceptance-gate-1"
    threshold_percent: int = V1_ACCEPTANCE_THRESHOLD_PERCENT
    threshold_fraction: str = "98/100"
    accepted_unique: int = 0
    evaluated_unique: int = 0
    rejected_unique: int = 0
    duplicate_evaluated_excluded: int = 0
    fraction: str = "0/0"
    meets_threshold: bool = False
    sufficient_data: bool = False
    allowed: bool = False
    accumulation: bool = False
    target_cases: int | None = None
    target_reached: bool = False
    threshold_informational: bool = False
    run_status: str | None = None
    uncertain_requests: int = 0
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    repair_effect: dict[str, Any] = Field(default_factory=dict)


def _acceptance_case_parts(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        case_id = str(item.get("case_id") or "")
        status = str(item.get("status") or "")
        if status in {"accepted", "rejected"}:
            accepted = status == "accepted"
        else:
            accepted = str(item.get("decision") or "") == "accepted"
        public = None
        raw_public = item.get("public_json")
        if isinstance(item.get("public"), V1PublicCase):
            public = item["public"]
        elif isinstance(raw_public, str) and raw_public:
            try:
                public = parse_v1_public(json.loads(raw_public))
            except Exception:  # noqa: BLE001
                public = None
        elif isinstance(raw_public, dict):
            try:
                public = parse_v1_public(raw_public)
            except Exception:  # noqa: BLE001
                public = None
        meta: dict[str, Any] = {}
        if isinstance(item.get("meta"), dict):
            meta = dict(item["meta"])
        elif item.get("meta_json"):
            try:
                loaded = json.loads(item["meta_json"])
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:  # noqa: BLE001
                meta = {}
        return {
            "case_id": case_id,
            "accepted": accepted,
            "public": public,
            "group_id": item.get("group_id"),
            "meta": meta,
        }
    case = item
    meta = dict(getattr(case, "meta", {}) or {})
    return {
        "case_id": str(getattr(case, "case_id", "")),
        "accepted": str(getattr(case, "decision", "accepted")) == "accepted",
        "public": getattr(case, "public", None),
        "group_id": getattr(case, "group_id", None),
        "meta": meta,
    }


def evaluate_v1_acceptance(
    cases: list[Any],
    *,
    run_status: str | None = None,
    uncertain_requests: int = 0,
    require_completed: bool = False,
    accumulation: bool = False,
    target_cases: int | None = None,
) -> V1AcceptanceGate:
    """Compute the v1 release acceptance fraction from persisted cases."""
    parts = [_acceptance_case_parts(item) for item in (cases or [])]
    parts = [part for part in parts if part["case_id"]]
    # Deduplicate repeated rows of the same case (resume/retry windows) and
    # sort accepted first so an accepted task dominates a rejected retry of
    # the same public task.
    seen_case_ids: set[str] = set()
    unique_parts: list[dict[str, Any]] = []
    for part in parts:
        if part["case_id"] in seen_case_ids:
            continue
        seen_case_ids.add(part["case_id"])
        unique_parts.append(part)
    unique_parts.sort(key=lambda part: (0 if part["accepted"] else 1, part["case_id"]))
    index = V1DedupIndex()
    accepted_keys: set[str] = set()
    evaluated_keys: set[str] = set()
    first_attempt_keys: set[str] = set()
    after_program_repair_keys: set[str] = set()
    after_rationale_repair_keys: set[str] = set()
    duplicate_excluded = 0
    for part in unique_parts:
        public = part["public"]
        if public is None:
            continue
        decision = index.decide(
            part["case_id"], public, group_id=part["group_id"]
        )
        if decision.status in {"duplicate", "suspect"} and decision.duplicate_of:
            key = str(decision.duplicate_of)
        else:
            key = part["case_id"]
        if key in evaluated_keys:
            duplicate_excluded += 1
        evaluated_keys.add(key)
        if part["accepted"]:
            accepted_keys.add(key)
            meta = part["meta"]
            program_repairs = int(meta.get("repairs") or 0)
            rationale_repairs = int(meta.get("rationale_repairs") or 0)
            if program_repairs > 0:
                after_program_repair_keys.add(key)
            elif rationale_repairs > 0:
                after_rationale_repair_keys.add(key)
            else:
                first_attempt_keys.add(key)
    accepted_unique = len(accepted_keys)
    evaluated_unique = len(evaluated_keys)
    rejected_unique = max(0, evaluated_unique - accepted_unique)
    reasons: list[str] = []
    warnings: list[str] = []
    sufficient_data = evaluated_unique > 0 and accepted_unique > 0
    meets_threshold = bool(
        evaluated_unique > 0
        and accepted_unique * V1_ACCEPTANCE_THRESHOLD_DENOMINATOR
        >= V1_ACCEPTANCE_THRESHOLD_NUMERATOR * evaluated_unique
    )
    effective_target = (
        int(target_cases)
        if target_cases is not None and int(target_cases) > 0
        else None
    )
    target_reached = bool(
        accumulation
        and effective_target is not None
        and accepted_unique >= effective_target
    )
    threshold_informational = bool(target_reached)
    if evaluated_unique == 0 or not unique_parts:
        reasons.append("acceptance_insufficient_data:empty_batch")
    elif accepted_unique == 0:
        reasons.append(
            f"acceptance_below_threshold:0/{evaluated_unique}<98/100"
        )
    elif not meets_threshold:
        if threshold_informational:
            warnings.append(
                f"acceptance_below_threshold_informational:"
                f"{accepted_unique}/{evaluated_unique}<98/100"
            )
        else:
            reasons.append(
                f"acceptance_below_threshold:{accepted_unique}/{evaluated_unique}<98/100"
            )
    if require_completed and run_status is not None and run_status != "completed":
        reasons.append(f"acceptance_run_not_completed:{run_status}")
    if int(uncertain_requests or 0) > 0:
        reasons.append(f"acceptance_uncertain_requests:{int(uncertain_requests)}")
    fraction = f"{accepted_unique}/{evaluated_unique}"
    allowed = bool(
        sufficient_data
        and (meets_threshold or threshold_informational)
        and not reasons
    )
    repair_effect = {
        "first_attempt_accepted_unique": len(first_attempt_keys),
        "accepted_after_program_repair_unique": len(after_program_repair_keys),
        "accepted_after_rationale_repair_unique": len(after_rationale_repair_keys),
        "accepted_after_any_repair_unique": len(
            after_program_repair_keys | after_rationale_repair_keys
        ),
        "first_attempt_fraction": (
            f"{len(first_attempt_keys)}/{evaluated_unique}"
        ),
        "accepted_fraction": fraction,
        "fraction_delta_numerator": len(
            after_program_repair_keys | after_rationale_repair_keys
        ),
        "duplicate_candidates_excluded": duplicate_excluded,
    }
    return V1AcceptanceGate(
        accepted_unique=accepted_unique,
        evaluated_unique=evaluated_unique,
        rejected_unique=rejected_unique,
        duplicate_evaluated_excluded=duplicate_excluded,
        fraction=fraction,
        meets_threshold=meets_threshold,
        sufficient_data=sufficient_data,
        allowed=allowed,
        accumulation=bool(accumulation),
        target_cases=effective_target,
        target_reached=target_reached,
        threshold_informational=threshold_informational,
        run_status=run_status,
        uncertain_requests=int(uncertain_requests or 0),
        reasons=reasons,
        warnings=warnings,
        repair_effect=repair_effect,
    )


class V1CorpusReport(StrictModel):
    version: Literal["v1-corpus-1"] = "v1-corpus-1"
    contract_version: Literal["v1"] = "v1"
    run_id: str | None = None
    passed: bool = True
    errors: list[str] = Field(default_factory=list)
    acceptance_errors: dict[str, int] = Field(default_factory=dict)
    deficits: dict[str, int] = Field(default_factory=dict)
    unique_cases: int = 0
    unique_tasks: int = 0
    duplicate_tasks: int = 0
    complete_pairs: int = 0
    prepared_continuations: int = 0
    unique_groups: int = 0
    splits: dict[str, dict[str, int]] = Field(default_factory=dict)
    status_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    families_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    modes_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    patterns: dict[str, int] = Field(default_factory=dict)
    coverage: V1CoverageReport = Field(default_factory=V1CoverageReport)
    profile_version: str = V1_PROFILE_VERSION
    profile_hash: str = ""
    coverage_mode: Literal["pilot", "partial", "full"] = "pilot"
    full_release_allowed: bool = False
    full_release_reasons: list[str] = Field(default_factory=list)
    full_release_deficits: dict[str, int] = Field(default_factory=dict)
    acceptance_gate: V1AcceptanceGate = Field(default_factory=V1AcceptanceGate)
    acceptance_fraction: str = "0/0"
    acceptance_threshold_met: bool = False
    acceptance_reasons: list[str] = Field(default_factory=list)
    acceptance_warnings: list[str] = Field(default_factory=list)
    accumulation: dict[str, Any] | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


def _split_for(case: V1Case, assignment: Any | None) -> str:
    if assignment is not None:
        try:
            split = assignment[case.case_id]
            if split in SPLITS:
                return split
        except Exception:  # noqa: BLE001
            pass
    if case.split in SPLITS:
        return str(case.split)
    meta_split = case.meta.get("split")
    if meta_split in SPLITS:
        return str(meta_split)
    return "unknown"


def _selected_motion_nodes(trace: V1Trace, answer: V1Ready) -> list[tuple[Any, V1Trace]]:
    nodes = answer.node_map()
    out = []
    for record in trace.records:
        node = nodes.get(record.node_id)
        if node is not None and node.type == "motion" and record.outcome == "done":
            out.append((node, trace))
    return out


def _trace_nominal(case: V1Case) -> V1Trace | None:
    reports = case_trace_reports(case)
    for item in reports:
        if item.get("event") == "nominal" or "nominal" in str(item.get("trace_id", "")):
            trace = _trace_from_record(item.get("payload") or {})
            if trace is not None:
                return trace
    # fallback execute nominal
    if isinstance(case.answer, V1Ready):
        try:
            return SymbolicExecutor(case.answer, case.public, case_id=case.case_id).run()
        except Exception:  # noqa: BLE001
            return None
    return None


def _covered_edges(answer: V1Ready, public: V1PublicCase, traces: list[V1Trace]) -> tuple[set[str], set[str]]:
    vocab = get_vocabulary(public.catalog.vocabulary)
    from qwen_sg.v1_graph import node_outcomes

    nodes = answer.node_map()
    admitted = {n.id: set(node_outcomes(n, public, vocab)) for n in answer.nodes}
    all_edges: set[str] = set()
    for idx, edge in enumerate(answer.edges):
        if edge.from_ == "*":
            for node in answer.nodes:
                if edge.on in admitted[node.id] and node.type not in {"success", "failure", "operator", "replan"}:
                    key = f"{node.id}->{edge.on}->{edge.to}#{idx}"
                    all_edges.add(key)
        else:
            key = f"{edge.from_}->{edge.on}->{edge.to}#{idx}"
            all_edges.add(key)
    visited: set[str] = set()
    for trace in traces:
        for record in trace.records:
            edge = record.chosen_edge
            if not isinstance(edge, dict):
                continue
            idx = edge.get("index")
            source = record.node_id
            key = f"{source}->{edge.get('on')}->{edge.get('to')}#{idx}"
            if key in all_edges:
                visited.add(key)
            else:
                # equivalent key without index if trace stored expanded edge
                for candidate in all_edges:
                    if candidate.startswith(f"{source}->{edge.get('on')}->{edge.get('to')}#"):
                        visited.add(candidate)
                        break
    return visited, all_edges


def evaluate_guide_knowledge() -> dict[str, Any]:
    """Validate the guide, teaching cases and independent control scenes."""
    guide_report = validate_guide()
    teaching_report = validate_teaching_cases()
    control = load_control_scenes()
    control_validation = validate_control_scene_set(control)
    teaching_pairs = {case.pair_id for case in V1_TEACHING_CASES}
    positive_pairs = {
        case.pair_id for case in V1_TEACHING_CASES if case.kind == "positive"
    }
    negative_pairs = {
        case.pair_id
        for case in V1_TEACHING_CASES
        if case.kind == "counterexample"
    }
    results: list[dict[str, Any]] = []
    for scene in control.scenes:
        restriction = scene.catalog_restriction
        pairs = list(V1_PAIR_IDS)
        if restriction:
            removed = set(restriction.get("removed_pairs") or [])
            pairs = [pair for pair in pairs if pair not in removed]
        catalog_report = validate_catalog_pairs(
            pairs, case_id=scene.id, restriction=restriction
        )
        selection = select_planners(
            action=scene.action,
            goal_type=scene.goal_type,
            available_pairs=pairs,
            **scene.conditions,
        )
        expected = scene.expected
        mismatches: list[str] = []
        if not catalog_report.ok:
            mismatches.append("catalog_invalid:" + ",".join(catalog_report.codes))
        admissible = set(selection.admissible_pairs)
        if "admissible_exact" in expected:
            if admissible != set(expected["admissible_exact"]):
                mismatches.append("admissible_exact")
        for pair in expected.get("admissible_includes", []):
            if pair not in admissible:
                mismatches.append(f"admissible_missing:{pair}")
        for pair in expected.get("admissible_excludes", []):
            if pair in admissible:
                mismatches.append(f"admissible_unexpected:{pair}")
        if "preferred_pairs" in expected:
            if sorted(selection.preferred_pairs) != sorted(expected.get("preferred_pairs") or []):
                mismatches.append("preferred_pairs")
        if "preference_determined" in expected:
            if selection.preference_determined != bool(expected["preference_determined"]):
                mismatches.append("preference_determined")
        if "matched_rules" in expected:
            if sorted(selection.matched_rules) != sorted(expected.get("matched_rules") or []):
                mismatches.append("matched_rules")
        if "notes" in expected:
            if sorted(selection.notes) != sorted(expected.get("notes") or []):
                mismatches.append("notes")
        if "lazy_planners_highlighted" in expected:
            if sorted(selection.lazy_planners_highlighted) != sorted(
                expected.get("lazy_planners_highlighted") or []
            ):
                mismatches.append("lazy_planners_highlighted")
        if expected.get("blocked") is True and selection.admissible_pairs:
            mismatches.append("expected_blocked_not_blocked")
        for pair in expected.get("equal_admissible_pairs", []):
            if pair not in admissible:
                mismatches.append(f"equal_pair_not_admissible:{pair}")
        for pair, reasons in (expected.get("rejected_reasons") or {}).items():
            actual_reasons = selection.rejected_pairs.get(pair) or []
            if sorted(actual_reasons) != sorted(reasons):
                mismatches.append(f"rejected_reasons:{pair}")
        actual_guide_missing: dict[str, list[str]] = {}
        if "guide_missing_requirements" in expected:
            for pair in expected["guide_missing_requirements"]:
                facts = (scene.guide_facts or {}).get(pair, {})
                actual_guide_missing[pair] = missing_guide_requirements(pair, facts)
            if actual_guide_missing != expected["guide_missing_requirements"]:
                mismatches.append("guide_missing_requirements")
        baseline_signature = (
            tuple(sorted(selection.admissible_pairs)),
            tuple(sorted(selection.preferred_pairs)),
            selection.preference_determined,
            tuple(sorted(selection.matched_rules)),
            tuple(sorted(selection.notes)),
            tuple(sorted(selection.lazy_planners_highlighted)),
        )
        order_ok = True
        for permutation in (
            list(reversed(V1_PAIR_IDS)),
            list(V1_PAIR_IDS[7:]) + list(V1_PAIR_IDS[:7]),
        ):
            perm_pairs = list(permutation)
            if restriction:
                removed = set(restriction.get("removed_pairs") or [])
                perm_pairs = [pair for pair in perm_pairs if pair not in removed]
            perm_selection = select_planners(
                action=scene.action,
                goal_type=scene.goal_type,
                available_pairs=perm_pairs,
                **scene.conditions,
            )
            perm_signature = (
                tuple(sorted(perm_selection.admissible_pairs)),
                tuple(sorted(perm_selection.preferred_pairs)),
                perm_selection.preference_determined,
                tuple(sorted(perm_selection.matched_rules)),
                tuple(sorted(perm_selection.notes)),
                tuple(sorted(perm_selection.lazy_planners_highlighted)),
            )
            if perm_signature != baseline_signature:
                order_ok = False
                break
        if not order_ok:
            mismatches.append("pair_order_not_invariant")
        results.append(
            {
                "scene_id": scene.id,
                "base_scene_id": scene.base_scene_id,
                "group_id": scene.group_id,
                "action": scene.action,
                "goal_type": scene.goal_type,
                "catalog_mode": catalog_report.mode,
                "passed": not mismatches,
                "mismatches": mismatches,
                "pair_list_order_invariant": order_ok,
                "actual": {
                    "admissible_pairs": list(selection.admissible_pairs),
                    "preferred_pairs": list(selection.preferred_pairs),
                    "preference_determined": selection.preference_determined,
                    "matched_rules": list(selection.matched_rules),
                    "notes": list(selection.notes),
                    "lazy_planners_highlighted": list(
                        selection.lazy_planners_highlighted
                    ),
                    "guide_missing_requirements": actual_guide_missing,
                },
            }
        )
    group_by_id = {scene.id: scene.group_id for scene in control.scenes}
    base_by_id = {scene.id: scene.base_scene_id for scene in control.scenes}
    group_leaks = {}
    base_leaks = {}
    try:
        group_leaks = find_group_split_leaks(group_by_id, control.split_plan)
        base_leaks = find_group_split_leaks(base_by_id, control.split_plan)
    except KeyError as exc:
        group_leaks = {"__error__": [str(exc)]}
    group_sizes: dict[str, int] = defaultdict(int)
    for scene in control.scenes:
        group_sizes[scene.group_id] += 1
    changed_groups = sorted(group for group, size in group_sizes.items() if size > 1)
    changed_results = [r for r in results if r["group_id"] in changed_groups]
    failed = [r["scene_id"] for r in results if not r["passed"]]
    return {
        "version": "v1-knowledge-1",
        "guide_version": GUIDE_VERSION,
        "guide_hash": v1_planner_guide_hash(),
        "guide_valid": guide_report.valid,
        "guide_issues": guide_report.codes,
        "teaching_valid": teaching_report.valid,
        "teaching_issues": teaching_report.codes,
        "teaching_positive_count": teaching_report.positive_count,
        "teaching_counterexample_count": teaching_report.counterexample_count,
        "teaching_pairs_covered": sorted(teaching_pairs),
        "teaching_missing_positive_pairs": sorted(
            set(V1_PAIR_IDS) - positive_pairs
        ),
        "teaching_missing_counterexample_pairs": sorted(
            set(V1_PAIR_IDS) - negative_pairs
        ),
        "control_scene_validation_valid": control_validation.valid,
        "control_scene_validation_issues": control_validation.codes,
        "control_scenes_total": len(control.scenes),
        "control_scenes_passed": len(results) - len(failed),
        "control_scenes_failed": failed,
        "control_scene_results": results,
        "changed_condition_groups": changed_groups,
        "changed_condition_scenes": [r["scene_id"] for r in changed_results],
        "changed_conditions_passed": all(r["passed"] for r in changed_results),
        "split_plan": {k: list(v) for k, v in sorted(control.split_plan.items())},
        "group_split_leaks": group_leaks,
        "base_scene_split_leaks": base_leaks,
        "pair_list_order_invariant": all(
            bool(result.get("pair_list_order_invariant")) for result in results
        ),
        "teaching_by_expected": dict(
            sorted(
                Counter(case.expected for case in V1_TEACHING_CASES).items()
            )
        ),
        "teaching_by_pair": {
            pair: {
                "positive": any(
                    case.pair_id == pair and case.kind == "positive"
                    for case in V1_TEACHING_CASES
                ),
                "counterexample": any(
                    case.pair_id == pair and case.kind == "counterexample"
                    for case in V1_TEACHING_CASES
                ),
            }
            for pair in V1_PAIR_IDS
        },
        "teaching_groups": {
            group: sorted(
                case.id for case in V1_TEACHING_CASES if case.group_id == group
            )
            for group in sorted({case.group_id for case in V1_TEACHING_CASES})
        },
        "condition_change_results": {
            group: [
                result["scene_id"]
                for result in results
                if result["group_id"] == group
            ]
            for group in changed_groups
        },
        "missing_examples": sorted(
            set(V1_PAIR_IDS) - teaching_pairs
        ),
        "note": "pilot/fixture results validate the pipeline and knowledge artifacts, not model quality",
    }


def _planner_selection_for_node(node: Any, public: V1PublicCase) -> Any:
    facts = selection_kwargs_from_public(public)
    return select_planners(
        action=node.action,
        goal_type=node.goal_type,
        available_pairs=public.catalog.pairs,
        requirements=public.requirements.model_dump(mode="json"),
        detour_required=(
            node.action in {"transfer", "handover"}
            and node.pipeline in {"ompl", "chomp", "stomp"}
        ),
        preference=public.requirements.preference,
        mandatory_linear=(
            node.action in set(public.requirements.linear)
            or node.action in {"descend", "lift", "lower"}
        ),
        **{key: value for key, value in facts.items() if key != "detour_required"},
    )


# ---------------------------------------------------------------------------
# Task identity, semantic duplicate detection and scalable accumulation
# ---------------------------------------------------------------------------

_V1_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+")
_V1_SYNONYM_GROUPS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("перенес", "перенос", "перемест", "перестав", "передвин", "подвин", "перемещ"), "move"),
    (("постав", "полож", "уклад", "установ", "размест", "опуст"), "place"),
    (("возьм", "схват", "захват", "бер", "подбер", "подним"), "take"),
    (("перед", "переда", "отда", "вруч", "выда", "дай"), "deliver"),
    (("обход", "обойти", "обвод", "объезд"), "detour"),
    (("прям", "линей", "лини"), "linear"),
    (("быстр", "скор", "ускор"), "fast"),
    (("точк", "метк", "отмет"), "mark"),
    (("детал", "предмет", "объект"), "part"),
    (("кубик", "куб"), "cube"),
    (("зон", "област", "мест"), "zone"),
    (("человек", "работник", "оператор", "рабоч"), "human"),
    (("красн",), "red"),
    (("син",), "blue"),
    (("зелен", "зелён"), "green"),
    (("желт", "жёлт"), "yellow"),
    (("бел",), "white"),
    (("черн", "чёрн"), "black"),
)
_V1_STOPWORDS = frozenset({
    "и", "в", "во", "на", "с", "со", "по", "а", "но", "для", "от", "до", "к",
    "ко", "не", "как", "что", "это", "этот", "эту", "этот", "the", "a", "an",
    "to", "of", "in", "into", "and", "or", "его", "ее", "её", "если", "при",
    "через", "строго", "нужно", "надо", "пожалуйста", "можно", "сделай",
})
_V1_CONDITION_KEYS = (
    "configured_pilz_pipeline",
    "configured_ompl_pipeline",
    "configured_chomp_pipeline",
    "configured_stomp_pipeline",
    "cartesian_limits",
    "projection_available",
    "state_space_metric",
    "cost_function_available",
    "initial_trajectory_available",
    "map_persistence_available",
    "path_shortening_support",
    "sampling_batch_budget",
    "reverse_goal_available",
    "iteration_budget_available",
    "lazy_validation_allowed",
)


def _v1_semantic_token(word: str) -> str | None:
    low = word.casefold().replace("ё", "е")
    if low in _V1_STOPWORDS:
        return None
    for prefixes, mapped in _V1_SYNONYM_GROUPS:
        if any(low.startswith(prefix) for prefix in prefixes):
            return mapped
    if low.isdigit():
        return f"num:{low}"
    if len(low) > 4:
        return low[:5]
    return low


def _v1_semantic_tokens(text: str, replacements: dict[str, str]) -> list[str]:
    low = text.casefold().replace("ё", "е")
    for original in sorted(replacements, key=len, reverse=True):
        low = re.sub(
            rf"(?<![A-Za-zА-Яа-я0-9_-]){re.escape(original.casefold().replace('ё', 'е'))}(?![A-Za-zА-Яа-я0-9_-])",
            f" {replacements[original]} ",
            low,
        )
    tokens: list[str] = []
    for word in _V1_TOKEN_RE.findall(low):
        token = _v1_semantic_token(word)
        if token is not None:
            tokens.append(token)
    return tokens


def _v1_id_maps(public: V1PublicCase) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    object_map = {
        obj.id: f"obj{i}" for i, obj in enumerate(public.scene.objects)
    }
    zone_map = {zone.id: f"zone{i}" for i, zone in enumerate(public.scene.zones)}
    tool_map = {tool.id: f"tool{i}" for i, tool in enumerate(public.tools)}
    all_map = {**object_map, **zone_map, **tool_map}
    return object_map, zone_map, tool_map, all_map


def _v1_norm_id(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, str):
        return mapping.get(value, value)
    return value


def _v1_normalize_public_parts(public: V1PublicCase) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    object_map, zone_map, tool_map, all_map = _v1_id_maps(public)
    scene = public.scene
    objects = [
        {
            "id": object_map[obj.id],
            "type": obj.type,
            "zone": zone_map.get(obj.zone, obj.zone),
            "color": obj.color,
            "name": obj.name,
            "label": obj.label,
            "graspable": obj.graspable,
            "available": obj.available,
            "installed": obj.installed,
            "reachable": obj.reachable,
            "held": obj.held,
            "role": obj.role,
            "properties": obj.properties,
        }
        for obj in scene.objects
    ]
    zones = [
        {"id": zone_map[zone.id], "occupied": zone.occupied, "clear": zone.clear}
        for zone in scene.zones
    ]
    relations = [
        {
            "from": zone_map.get(rel.from_, rel.from_),
            "to": zone_map.get(rel.to, rel.to),
            "direct": rel.direct,
            "detour": rel.detour,
            "shared": rel.shared,
            "clearance": rel.clearance,
            "obstacle": rel.obstacle,
            "fresh": rel.fresh,
            "temporary_reason": rel.temporary_reason,
        }
        for rel in scene.relations
    ]
    robot = public.robot
    tools = [
        {
            "id": tool_map[tool.id],
            "available": tool.available,
            "installed": tool.installed,
            "capabilities": sorted(tool.capabilities),
            "change_method": tool.change_method,
            "change_permission": tool.change_permission,
            "shared_mount": tool.shared_mount,
        }
        for tool in public.tools
    ]
    catalog = public.catalog
    goals = []
    for ref, entry in catalog.goals.items():
        normalized_ref = ref
        for old, new in all_map.items():
            normalized_ref = normalized_ref.replace(old, new)
        normalized_entry = [
            entry[0],
            _v1_norm_id(entry[1], all_map),
            *[
                _v1_norm_id(item, all_map)
                for item in entry[2:]
            ],
        ]
        goals.append([normalized_ref, normalized_entry])
    goals.sort(key=lambda item: canonical_json(item))
    mark_points = sorted(
        [
            {
                "id": _v1_norm_id(point.id, all_map),
                "detail": _v1_norm_id(point.detail, all_map),
                "point": _v1_norm_id(point.point, all_map),
                "frame": _v1_norm_id(point.frame, all_map),
            }
            for point in (catalog.mark_points or [])
        ],
        key=lambda item: canonical_json(item),
    )
    caps = catalog.planning_capabilities
    capabilities: dict[str, Any] = {}
    if caps is not None:
        for key in _V1_CONDITION_KEYS:
            capabilities[key] = getattr(caps, key, "unknown")
        capabilities["source"] = caps.source
    reqs = public.requirements
    facts = reqs.planning_facts
    planning_facts: dict[str, Any] = {}
    if facts is not None:
        for key in (
            "path_shape",
            "sufficient_time",
            "single_query",
            "repeated_queries",
            "same_scene",
            "expensive_validation_checks",
            "detour_allowed",
            "detour_required",
            "zero_start_velocity",
        ):
            planning_facts[key] = getattr(facts, key, "unknown")
        planning_facts["source"] = facts.source
    progress = None
    if public.progress is not None:
        prog = public.progress
        progress = {
            "mode": public.mode,
            "completed": sorted(
                canonical_json(fact).replace('"', "")
                for fact in prog.completed
            ),
            "holding": _v1_norm_id(prog.holding, object_map),
            "remaining": sorted(
                canonical_json(fact).replace('"', "")
                for fact in prog.remaining
            ),
            "changes": sorted(
                [
                    [
                        change.type,
                        _v1_norm_id(change.from_, all_map),
                        _v1_norm_id(change.to, all_map),
                    ]
                    for change in prog.changes
                ],
                key=lambda item: canonical_json(item),
            ),
            "remaining_replans": prog.remaining_replans,
        }
    structure = {
        "mode": public.mode,
        "scene": {
            "revision": scene.revision if public.mode == "initial" else None,
            "fresh": scene.fresh,
            "objects": objects,
            "zones": zones,
            "relations": relations,
        },
        "robot": {
            "state": robot.state,
            "holding": _v1_norm_id(robot.holding, object_map),
            "active_tool": _v1_norm_id(robot.active_tool, tool_map),
            "motion_permitted": robot.motion_permitted,
        },
        "tools": tools,
        "catalog": {
            "vocabulary": catalog.vocabulary,
            "pairs": sorted(catalog.pairs),
            "actions": sorted(catalog.actions),
            "goals": goals,
            "mark_points": mark_points,
            "planning_capabilities": capabilities,
        },
        "requirements": {
            "linear": sorted(reqs.linear),
            "preference": reqs.preference,
            "planning_facts": planning_facts,
        },
        "progress": progress,
    }
    tokens = _v1_semantic_tokens(public.instruction, all_map)
    base_scene = {
        "scene": structure["scene"],
        "goal_shape": [
            [ref, entry[0], entry[-1]]
            for ref, entry in goals
        ],
        "mode": public.mode,
    }
    return structure, tokens, base_scene


def _v1_identity_bundle(public: V1PublicCase) -> dict[str, Any]:
    structure, tokens, base_scene = _v1_normalize_public_parts(public)
    structure_json = canonical_json(structure)
    return {
        "exact": hashlib.sha256(
            canonical_json(public.public_dict()).encode("utf-8")
        ).hexdigest(),
        "structure": hashlib.sha256(structure_json.encode("utf-8")).hexdigest(),
        "semantic": hashlib.sha256(
            canonical_json(
                {
                    "structure": structure,
                    "instruction_tokens": sorted(set(tokens)),
                }
            ).encode("utf-8")
        ).hexdigest(),
        "base": hashlib.sha256(
            canonical_json(base_scene).encode("utf-8")
        ).hexdigest(),
        "tokens": set(tokens),
    }


def v1_public_fingerprint(public: V1PublicCase) -> str:
    """Exact canonical public-input fingerprint (case/group ids excluded)."""
    return _v1_identity_bundle(public)["exact"]


def v1_structure_fingerprint(public: V1PublicCase) -> str:
    return _v1_identity_bundle(public)["structure"]


def v1_semantic_fingerprint(public: V1PublicCase) -> str:
    """Fingerprint insensitive to renamed ids, order and simple paraphrases."""
    return _v1_identity_bundle(public)["semantic"]


def v1_base_scene_fingerprint(public: V1PublicCase) -> str:
    return _v1_identity_bundle(public)["base"]


def v1_instruction_tokens(public: V1PublicCase) -> set[str]:
    return set(_v1_identity_bundle(public)["tokens"])


_PROTECTED_SAMPLE_INDEX: dict[str, Any] | None = None


def _strip_demo_service_labels(
    raw: dict[str, Any], *, strip_instruction: bool, strip_property: bool
) -> dict[str, Any]:
    data = copy.deepcopy(raw)
    if strip_instruction:
        instruction = str(data.get("instruction") or "")
        data["instruction"] = re.sub(
            r"^\s*Демонстрация\s+[^:]+:\s*", "", instruction
        )
    if strip_property:
        for obj in data.get("scene", {}).get("objects", []) or []:
            if not isinstance(obj, dict):
                continue
            props = obj.get("properties")
            if isinstance(props, dict):
                props.pop("demo_kind", None)
                if not props:
                    obj.pop("properties", None)
    return data


def _protected_sample_index() -> dict[str, Any]:
    global _PROTECTED_SAMPLE_INDEX
    if _PROTECTED_SAMPLE_INDEX is not None:
        return _PROTECTED_SAMPLE_INDEX
    from qwen_sg.v1_examples import (
        load_v1_demonstrations,
        load_verified_examples,
    )

    exact: set[str] = set()
    semantic: set[str] = set()
    by_structure: dict[str, list[tuple[str, set[str]]]] = {}
    control_ids: set[str] = set()
    control_groups: set[str] = set()
    control_bases: set[str] = set()

    def add_profile(label: str, public: V1PublicCase) -> None:
        bundle = _v1_identity_bundle(public)
        exact.add(bundle["exact"])
        semantic.add(bundle["semantic"])
        by_structure.setdefault(bundle["structure"], []).append(
            (label, set(bundle["tokens"]))
        )
        control_bases.add(bundle["base"])

    for family, item in sorted(load_verified_examples().items()):
        add_profile(f"verified:{family}", item["public"])
    for kind, demo in sorted(load_v1_demonstrations().items()):
        control_ids.add(str(demo.id))
        control_groups.add(str(demo.group_id))
        raw = demo.public.public_dict()
        variants = (
            (f"demo:{kind}", raw),
            (
                f"demo:{kind}:no-property",
                _strip_demo_service_labels(
                    raw, strip_instruction=False, strip_property=True
                ),
            ),
            (
                f"demo:{kind}:no-prefix",
                _strip_demo_service_labels(
                    raw, strip_instruction=True, strip_property=False
                ),
            ),
            (
                f"demo:{kind}:stripped",
                _strip_demo_service_labels(
                    raw, strip_instruction=True, strip_property=True
                ),
            ),
        )
        for label, variant_raw in variants:
            add_profile(label, parse_v1_public(variant_raw))
    _PROTECTED_SAMPLE_INDEX = {
        "exact": exact,
        "semantic": semantic,
        "by_structure": by_structure,
        "control_ids": control_ids,
        "control_groups": control_groups,
        "control_bases": control_bases,
    }
    return _PROTECTED_SAMPLE_INDEX


def _sample_token_similarity(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def protected_sample_reason(public: V1PublicCase) -> str | None:
    index = _protected_sample_index()
    bundle = _v1_identity_bundle(public)
    if bundle["exact"] in index["exact"]:
        return "protected_exact"
    if bundle["semantic"] in index["semantic"]:
        return "protected_semantic"
    for label, ref_tokens in index["by_structure"].get(
        bundle["structure"], []
    ):
        similarity = _sample_token_similarity(
            set(bundle["tokens"]), ref_tokens
        )
        if similarity >= 0.72:
            return f"protected_similarity:{label}:{round(similarity, 4)}"
    return None


def protected_control_identifiers() -> dict[str, set[str]]:
    index = _protected_sample_index()
    return {
        "ids": set(index["control_ids"]),
        "groups": set(index["control_groups"]),
        "bases": set(index["control_bases"]),
    }


class V1DuplicateDecision(StrictModel):
    status: Literal["new", "duplicate", "suspect", "contrast"] = "new"
    duplicate_of: str | None = None
    reason: str | None = None
    exact: bool = False
    semantic: bool = False
    group_id: str | None = None
    base_scene_id: str | None = None
    similarity: float | None = None


class V1DedupIndex:
    """O(1) exact/semantic fingerprint index with a quarantine bucket."""

    def __init__(self) -> None:
        self.exact: dict[str, str] = {}
        self.semantic: dict[str, str] = {}
        self.structures: dict[str, list[str]] = {}
        self.structure_token_index: dict[str, dict[str, set[str]]] = {}
        self._registration_order: dict[str, int] = {}
        self.tokens: dict[str, set[str]] = {}
        self.publics: dict[str, V1PublicCase] = {}
        self.public_hashes: dict[str, str] = {}
        self.groups: dict[str, str] = {}
        self.base_scene_groups: dict[str, str] = {}
        self.base_cases: dict[str, list[str]] = {}
        self.decisions: dict[str, V1DuplicateDecision] = {}

    def _similarity(self, left: set[str], right: set[str]) -> float:
        if not left and not right:
            return 1.0
        union = left | right
        if not union:
            return 1.0
        return len(left & right) / len(union)

    def decide(
        self,
        case_id: str,
        public: V1PublicCase,
        *,
        group_id: str | None = None,
        register: bool = True,
    ) -> V1DuplicateDecision:
        identity = _v1_identity_bundle(public)
        exact_fp = identity["exact"]
        semantic_fp = identity["semantic"]
        structure_fp = identity["structure"]
        base_fp = identity["base"]
        tokens = identity["tokens"]
        existing_base_group = self.base_scene_groups.get(base_fp)
        effective_group = group_id or existing_base_group
        if exact_fp in self.exact:
            decision = V1DuplicateDecision(
                status="duplicate",
                duplicate_of=self.exact[exact_fp],
                reason="exact_public_duplicate",
                exact=True,
                semantic=True,
                group_id=self.groups.get(self.exact[exact_fp]),
                base_scene_id=base_fp,
                similarity=1.0,
            )
            self.decisions[case_id] = decision
            return decision
        if semantic_fp in self.semantic:
            other_id = self.semantic[semantic_fp]
            decision = V1DuplicateDecision(
                status="duplicate",
                duplicate_of=other_id,
                reason="semantic_duplicate",
                exact=False,
                semantic=True,
                group_id=self.groups.get(other_id),
                base_scene_id=base_fp,
                similarity=1.0,
            )
            self.decisions[case_id] = decision
            return decision
        # Same normalized structure with a close paraphrase is a semantic
        # duplicate; high lexical overlap across different structure in the
        # same base bucket is a suspect pair sent to review.
        suspect: tuple[str, float] | None = None
        structure_bucket = self.structures.get(structure_fp, [])
        if tokens and structure_fp in self.structure_token_index:
            candidate_ids: set[str] = set()
            postings = self.structure_token_index[structure_fp]
            for token in tokens:
                candidate_ids.update(postings.get(token, ()))
            ordered_candidates = sorted(
                candidate_ids,
                key=lambda item: self._registration_order.get(item, 0),
            )
        else:
            ordered_candidates = list(structure_bucket)
        for other_id in ordered_candidates:
            sim = self._similarity(tokens, self.tokens.get(other_id, set()))
            if sim >= 0.72:
                decision = V1DuplicateDecision(
                    status="duplicate",
                    duplicate_of=other_id,
                    reason="paraphrase_duplicate",
                    exact=False,
                    semantic=True,
                    group_id=self.groups.get(other_id),
                    base_scene_id=base_fp,
                    similarity=round(sim, 4),
                )
                self.decisions[case_id] = decision
                return decision
            if 0.55 <= sim < 0.72 and suspect is None:
                suspect = (other_id, sim)
        # Different normalized structure on the same base scene is a
        # meaningful contrast (e.g. restricted catalog vs full catalog), not
        # an accidental duplicate; it stays linked to the same base scene.
        status = "new"
        reason = None
        duplicate_of = None
        similarity = None
        if suspect is not None:
            other_id, sim = suspect
            status = "suspect"
            reason = "semantic_overlap_requires_review"
            duplicate_of = other_id
            similarity = sim
        elif existing_base_group is not None:
            if effective_group is None:
                effective_group = existing_base_group
            status = "contrast"
        if effective_group is None:
            effective_group = group_id or f"v1-auto-{case_id}"
        decision = V1DuplicateDecision(
            status=status,
            duplicate_of=duplicate_of,
            reason=reason,
            exact=False,
            semantic=status in {"duplicate", "suspect"},
            group_id=effective_group,
            base_scene_id=base_fp,
            similarity=round(similarity, 4) if similarity is not None else None,
        )
        self.decisions[case_id] = decision
        if register and status in {"new", "contrast"}:
            self.register(
                case_id,
                public,
                group_id=decision.group_id,
                group_explicit=group_id is not None or existing_base_group is not None,
                identity=identity,
            )
        return decision

    def _structure_for_case(self, case_id: str) -> str:
        public = self.publics.get(case_id)
        if public is None:
            return ""
        return v1_structure_fingerprint(public)

    def base_scene_cases(self, base_fp: str) -> list[str]:
        out: list[str] = []
        for case_id, public in self.publics.items():
            if v1_base_scene_fingerprint(public) == base_fp:
                out.append(case_id)
        return out

    def register(
        self,
        case_id: str,
        public: V1PublicCase,
        *,
        group_id: str | None = None,
        group_explicit: bool = True,
        identity: dict[str, Any] | None = None,
    ) -> None:
        bundle = identity or _v1_identity_bundle(public)
        exact_fp = bundle["exact"]
        semantic_fp = bundle["semantic"]
        structure_fp = bundle["structure"]
        base_fp = bundle["base"]
        tokens = bundle["tokens"]
        self.exact.setdefault(exact_fp, case_id)
        self.semantic.setdefault(semantic_fp, case_id)
        self.structures.setdefault(structure_fp, []).append(case_id)
        self.tokens[case_id] = tokens
        self._registration_order.setdefault(case_id, len(self._registration_order))
        self.publics[case_id] = public
        self.public_hashes[case_id] = exact_fp
        self.base_cases.setdefault(base_fp, []).append(case_id)
        bucket = self.structures[structure_fp]
        postings = self.structure_token_index.get(structure_fp)
        if postings is not None:
            for token in tokens:
                postings.setdefault(token, set()).add(case_id)
        elif len(bucket) >= 128:
            postings = {}
            for other_id in bucket:
                for token in self.tokens.get(other_id, set()):
                    postings.setdefault(token, set()).add(other_id)
            self.structure_token_index[structure_fp] = postings
        chosen_group = group_id or f"v1-auto-{case_id}"
        self.groups[case_id] = chosen_group
        if group_explicit or base_fp not in self.base_scene_groups:
            self.base_scene_groups.setdefault(base_fp, chosen_group)
        self.decisions.setdefault(
            case_id,
            V1DuplicateDecision(
                status="new",
                group_id=chosen_group,
                base_scene_id=base_fp,
            ),
        )

    def check(self, case_id: str, public: V1PublicCase, *, group_id: str | None = None):
        return self.decide(case_id, public, group_id=group_id)

    def add(self, case_id: str, public: V1PublicCase, *, group_id: str | None = None) -> None:
        self.register(case_id, public, group_id=group_id)

    def load_cases(self, cases: list[V1Case]) -> None:
        for case in cases:
            if case.decision != "accepted":
                continue
            self.register(case.case_id, case.public, group_id=case.group_id)


def group_v1_cases(cases: list[V1Case]) -> dict[str, str]:
    """Return stable group ids keeping derived base scenes together."""
    index = V1DedupIndex()
    groups: dict[str, str] = {}
    base_to_group: dict[str, str] = {}
    for case in cases:
        public = case.public
        base_fp = v1_base_scene_fingerprint(public)
        group = case.group_id
        if case.parent_case_id:
            parent = next((c for c in cases if c.case_id == case.parent_case_id), None)
            if parent is not None:
                group = groups.get(parent.case_id, parent.group_id)
        if base_fp in base_to_group and group not in {
            base_to_group[base_fp],
        }:
            # Different group ids for the same base scene: keep one group.
            group = base_to_group[base_fp]
        groups[case.case_id] = group
        base_to_group.setdefault(base_fp, group)
        index.register(case.case_id, public, group_id=group)
    return groups


def deduplicate_v1_cases(
    cases: list[V1Case],
) -> tuple[list[V1Case], list[V1DuplicateDecision]]:
    index = V1DedupIndex()
    unique: list[V1Case] = []
    duplicates: list[V1DuplicateDecision] = []
    for case in cases:
        decision = index.decide(case.case_id, case.public, group_id=case.group_id)
        if decision.status in {"new", "contrast"}:
            unique.append(case)
        else:
            duplicates.append(decision)
    return unique, duplicates


def v1_unique_task_keys(cases: list[V1Case]) -> list[str]:
    index = V1DedupIndex()
    keys: list[str] = []
    for case in cases:
        decision = index.decide(case.case_id, case.public, group_id=case.group_id)
        if decision.status in {"new", "contrast"}:
            keys.append(case.case_id)
    return keys


def v1_case_identity_from_rows(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute unique task counts from stored case rows without network."""
    accepted = [row for row in rows if row.get("status") == "accepted"]
    index = V1DedupIndex()
    duplicates = 0
    unique = 0
    for row in accepted:
        try:
            public = parse_v1_public(json.loads(row["public_json"]))
        except Exception:  # noqa: BLE001
            continue
        decision = index.decide(
            str(row.get("case_id")),
            public,
            group_id=row.get("group_id"),
        )
        if decision.status in {"new", "contrast"}:
            unique += 1
        else:
            duplicates += 1
    return {
        "accepted_cases": len(accepted),
        "unique_tasks": unique,
        "duplicate_accepted": duplicates,
    }


class V1AccumulationReport(StrictModel):
    version: Literal["v1-accumulation-1"] = "v1-accumulation-1"
    contract_version: Literal["v1"] = "v1"
    status: Literal["running", "reached", "exhausted"] = "running"
    stop_reason: str | None = None
    target_cases: int
    max_candidates: int
    accepted_unique: int = 0
    considered: int = 0
    duplicate_candidates: int = 0
    rejected_candidates: int = 0
    remaining: int = 0
    deficits: dict[str, int] = Field(default_factory=dict)
    next_categories: list[str] = Field(default_factory=list)
    quotas: dict[str, Any] = Field(default_factory=dict)
    unique_public_hashes: dict[str, str] = Field(default_factory=dict)


class V1CorpusAccumulator:
    """Scalable accumulator with quota deficits and O(1) dedup state."""

    def __init__(
        self,
        *,
        target_cases: int,
        max_candidates: int,
        quotas: SplitQuotas | None = None,
        config: Config | None = None,
        seed: int = 42,
    ) -> None:
        self.target_cases = int(target_cases)
        self.max_candidates = int(max_candidates)
        self.quotas = quotas or v1_pilot_quotas(self.target_cases, config=config)
        self.config = config
        self.seed = seed
        self.index = V1DedupIndex()
        self.accepted_unique = 0
        self.considered = 0
        self.duplicate_candidates = 0
        self.rejected_candidates = 0
        self.status: Literal["running", "reached", "exhausted"] = "running"
        self.stop_reason: str | None = None
        self.counts: dict[str, int] = {}
        self.accepted_ids: set[str] = set()
        self.duplicate_reasons: dict[str, int] = {}
        self.rejection_reasons: dict[str, int] = {}

    def remaining(self) -> int:
        return max(0, self.target_cases - self.accepted_unique)

    def _category_keys(self, split: str, status: str, family: str | None) -> list[str]:
        keys = [f"{split}.total", f"{split}.status.{status}"]
        if status == "ready" and family:
            keys.append(f"{split}.ready_family.{family}")
        return keys

    def deficits(self) -> dict[str, int]:
        expected: dict[str, int] = {}
        for split in SPLITS:
            expected[f"{split}.total"] = int(self.quotas.split_sizes.get(split, 0))
            for status in STATUSES:
                expected[f"{split}.status.{status}"] = int(
                    self.quotas.status.get(split, {}).get(status, 0)
                )
            for family in V1_FAMILIES:
                expected[f"{split}.ready_family.{family}"] = int(
                    self.quotas.families_ready.get(split, {}).get(family, 0)
                )
        out: dict[str, int] = {}
        # Track total/status/family counts separately to avoid double counting.
        total_counts: dict[str, int] = {}
        status_counts: dict[str, int] = {}
        family_counts: dict[str, int] = {}
        for key, count in self.counts.items():
            bucket, _, rest = key.partition("::")
            if bucket == "total":
                total_counts[rest] = count
            elif bucket == "status":
                status_counts[rest] = count
            elif bucket == "family":
                family_counts[rest] = count
        for key, want in expected.items():
            if key.endswith(".total"):
                got = total_counts.get(key[: -len(".total")], 0)
            elif ".status." in key:
                got = status_counts.get(key, 0)
            elif ".ready_family." in key:
                got = family_counts.get(key, 0)
            else:
                got = 0
            if want - got > 0:
                out[key] = want - got
        return out

    def next_categories(self) -> list[str]:
        return [
            key
            for key, value in sorted(
                self.deficits().items(),
                key=lambda item: (-item[1], item[0]),
            )
            if value > 0
        ]

    def can_continue(self) -> bool:
        self._update_status()
        return (
            self.status == "running"
            and self.accepted_unique < self.target_cases
            and self.considered < self.max_candidates
        )

    def _update_status(self) -> None:
        if self.accepted_unique >= self.target_cases:
            self.status = "reached"
            self.stop_reason = self.stop_reason or "target_cases_reached"
        elif self.considered >= self.max_candidates:
            self.status = "exhausted"
            self.stop_reason = self.stop_reason or "max_candidates_exhausted"

    def _add_counts(self, split: str, status: str, family: str | None) -> None:
        def add(key: str) -> None:
            self.counts[key] = self.counts.get(key, 0) + 1
        add(f"total::{split}")
        add(f"status::{split}.status.{status}")
        if status == "ready" and family:
            add(f"family::{split}.ready_family.{family}")

    def consider_accepted(
        self,
        case_id: str,
        public: V1PublicCase,
        *,
        split: str,
        status: str,
        family: str | None,
        group_id: str | None = None,
        prechecked_decision: V1DuplicateDecision | None = None,
    ) -> V1DuplicateDecision:
        decision = prechecked_decision or self.index.decide(
            case_id, public, group_id=group_id
        )
        self.considered += 1
        if decision.status in {"duplicate", "suspect"}:
            self.duplicate_candidates += 1
            reason = decision.reason or decision.status
            self.duplicate_reasons[reason] = self.duplicate_reasons.get(reason, 0) + 1
            self._update_status()
            return decision
        if case_id not in self.accepted_ids:
            if case_id not in self.index.publics:
                self.index.register(
                    case_id,
                    public,
                    group_id=group_id or decision.group_id,
                )
            self.accepted_ids.add(case_id)
            self.accepted_unique += 1
            self._add_counts(split, status, family)
        self._update_status()
        return decision

    def record_accepted(
        self,
        case_id: str,
        public: V1PublicCase,
        *,
        split: str,
        status: str,
        family: str | None,
        group_id: str | None = None,
    ) -> None:
        self.index.register(case_id, public, group_id=group_id)
        self.considered += 1
        if case_id not in self.accepted_ids:
            self.accepted_ids.add(case_id)
            self.accepted_unique += 1
            self._add_counts(split, status, family)
        self._update_status()

    def record_rejected_only(self, reason: str | None = None) -> None:
        self.considered += 1
        self.rejected_candidates += 1
        key = str(reason or "rejected")
        self.rejection_reasons[key] = self.rejection_reasons.get(key, 0) + 1
        self._update_status()

    def record_duplicate_only(self, reason: str | None = None) -> None:
        self.considered += 1
        self.duplicate_candidates += 1
        key = str(reason or "duplicate")
        self.duplicate_reasons[key] = self.duplicate_reasons.get(key, 0) + 1
        self._update_status()

    def record_duplicate(
        self, case_id: str, public: V1PublicCase, *, group_id: str | None = None
    ) -> V1DuplicateDecision:
        decision = self.index.decide(case_id, public, group_id=group_id)
        self.considered += 1
        self.duplicate_candidates += 1
        reason = decision.reason or "duplicate"
        self.duplicate_reasons[reason] = self.duplicate_reasons.get(reason, 0) + 1
        self._update_status()
        return decision

    def record_rejected(
        self,
        case_id: str,
        public: V1PublicCase,
        *,
        reason: str | None = None,
        group_id: str | None = None,
    ) -> None:
        # Rejected candidates do not occupy the unique accepted counter, and
        # are not added to accepted uniqueness index; remember them as seen.
        self.index.decisions.setdefault(
            case_id,
            V1DuplicateDecision(
                status="new",
                reason="rejected_candidate",
                group_id=group_id,
            ),
        )
        self.considered += 1
        self.rejected_candidates += 1
        key = str(reason or "rejected")
        self.rejection_reasons[key] = self.rejection_reasons.get(key, 0) + 1
        self._update_status()

    def add_accepted(self, *args, **kwargs):
        return self.record_accepted(*args, **kwargs)

    def add_duplicate(self, *args, **kwargs):
        return self.record_duplicate(*args, **kwargs)

    def add_rejected(self, *args, **kwargs):
        return self.record_rejected(*args, **kwargs)

    def quota_deficits(self):
        return self.deficits()

    def next_deficit_categories(self):
        return self.next_categories()

    def as_report(self):
        return self.snapshot()

    def snapshot(self) -> V1AccumulationReport:
        self._update_status()
        return V1AccumulationReport(
            status=self.status,
            stop_reason=self.stop_reason,
            target_cases=self.target_cases,
            max_candidates=self.max_candidates,
            accepted_unique=self.accepted_unique,
            considered=self.considered,
            duplicate_candidates=self.duplicate_candidates,
            rejected_candidates=self.rejected_candidates,
            remaining=self.remaining(),
            deficits=self.deficits(),
            next_categories=self.next_categories(),
            quotas={
                "split_sizes": dict(self.quotas.split_sizes),
                "status": {
                    k: dict(v) for k, v in self.quotas.status.items()
                },
                "families_ready": {
                    k: dict(v) for k, v in self.quotas.families_ready.items()
                },
            },
            unique_public_hashes={
                case_id: self.index.public_hashes.get(case_id)
                or v1_public_fingerprint(self.index.publics[case_id])
                for case_id in sorted(self.index.publics)
            },
        )


def check_v1_accumulation_feasible(config: Config) -> list[str]:
    """Return known infeasible quota combinations before any API call."""
    errors: list[str] = []
    if config.max_candidates < config.target_cases:
        errors.append("max_candidates_below_target_cases")
    if config.splits is not None:
        if set(config.splits) != set(SPLITS):
            errors.append("split_keys_invalid")
        if any(int(v) < 0 for v in config.splits.values()):
            errors.append("split_size_negative")
        if sum(int(v) for v in config.splits.values()) != config.target_cases:
            errors.append("split_sum_mismatch")
    if config.status_counts is not None:
        if set(config.status_counts) != set(STATUSES):
            missing = sorted(set(STATUSES) - set(config.status_counts))
            if missing:
                errors.append("status_counts_keys_missing:" + ",".join(missing))
            unexpected = sorted(set(config.status_counts) - set(STATUSES))
            if unexpected:
                errors.append("status_counts_keys_invalid:" + ",".join(unexpected))
        if any(int(v) < 0 for v in config.status_counts.values()):
            errors.append("status_counts_negative")
        if sum(int(v) for v in config.status_counts.values()) != config.target_cases:
            errors.append("status_counts_sum_mismatch")
    default_ready = _v1_default_status_counts(config.target_cases).get("ready", 0)
    expected_ready = (
        int((config.status_counts or {}).get("ready", default_ready))
        if config.status_counts is not None
        and set(config.status_counts) == set(STATUSES)
        and sum(int(v) for v in config.status_counts.values()) == config.target_cases
        else int(default_ready)
    )
    if config.ready_family_counts is not None:
        if set(config.ready_family_counts) != set(V1_FAMILIES):
            errors.append("ready_family_counts_keys_invalid")
        if any(int(v) < 0 for v in config.ready_family_counts.values()):
            errors.append("ready_family_counts_negative")
        if sum(int(v) for v in config.ready_family_counts.values()) != expected_ready:
            errors.append("ready_family_counts_sum_mismatch")
    try:
        quotas = v1_pilot_quotas(config.target_cases, config=config)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"quota_error:{type(exc).__name__}:{exc}")
        return errors
    if sum(int(quotas.split_sizes.get(split, 0)) for split in SPLITS) != config.target_cases:
        errors.append("quota_split_total_mismatch")
    global_status = {key: 0 for key in STATUSES}
    global_families = {key: 0 for key in V1_FAMILIES}
    for split in SPLITS:
        total = int(quotas.split_sizes.get(split, 0))
        if total < 0:
            errors.append(f"negative_split_size:{split}")
        status_map = quotas.status.get(split, {}) or {}
        family_map = quotas.families_ready.get(split, {}) or {}
        if set(status_map) != set(STATUSES):
            errors.append(f"split_status_keys_invalid:{split}")
        if set(family_map) != set(V1_FAMILIES):
            errors.append(f"split_family_keys_invalid:{split}")
        for status in STATUSES:
            value = int(status_map.get(status, 0))
            if value < 0:
                errors.append(f"negative_status_count:{split}:{status}")
            global_status[status] += value
        status_sum = sum(int(status_map.get(status, 0)) for status in STATUSES)
        if status_sum != total:
            errors.append(f"split_status_sum_mismatch:{split}")
        ready_expected = int(status_map.get("ready", 0))
        family_sum = sum(int(family_map.get(key, 0)) for key in V1_FAMILIES)
        if family_sum != ready_expected:
            errors.append(f"split_family_sum_mismatch:{split}")
        for family in V1_FAMILIES:
            value = int(family_map.get(family, 0))
            if value < 0:
                errors.append(f"negative_family_count:{split}:{family}")
            global_families[family] += value
    if sum(global_status.values()) != config.target_cases:
        errors.append("quota_status_total_mismatch")
    if sum(global_families.values()) != global_status.get("ready", 0):
        errors.append("quota_family_total_mismatch")
    if config.status_counts is not None and global_status != {
        key: int(config.status_counts.get(key, 0)) for key in STATUSES
    }:
        errors.append("status_counts_mismatch_quota")
    if config.ready_family_counts is not None and global_families != {
        key: int(config.ready_family_counts.get(key, 0)) for key in V1_FAMILIES
    }:
        errors.append("ready_family_counts_mismatch_quota")
    return errors


def compute_v1_coverage(
    cases: list[V1Case],
    *,
    assignment: Any | None = None,
    config: Config | None = None,
    acceptance: Any | None = None,
) -> V1CoverageReport:
    from qwen_sg.v1_planner import validate_rationale_v1_local

    accepted = [case for case in cases if case.decision == "accepted"]
    errors: list[str] = []
    status_by_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    families_by_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    modes_by_split: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    selected_pairs: Counter[str] = Counter()
    selected_pairs_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    planners: Counter[str] = Counter()
    planners_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    goal_types_by_pair: dict[str, set[str]] = defaultdict(set)
    executed_goal_types_by_pair: dict[str, set[str]] = defaultdict(set)
    executed_pairs_counter: Counter[str] = Counter()
    executed_pairs_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    catalog_available_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    pair_goal_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "trials": 0,
                "allowed_choices": 0,
                "preferred_matches": 0,
                "constraint_violations": 0,
                "unconfirmed_explanations": 0,
                "preference_undetermined": 0,
                "executed_branches": 0,
            }
        )
    )
    pair_stage_counts: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "catalog_present_cases": 0,
            "compatible_cases": 0,
            "admissible_cases": 0,
            "preferred_cases": 0,
            "chosen_in_graph_cases": 0,
            "executed_trace_cases": 0,
            "goal_types": set(),
            "executed_branches": 0,
        }
    )
    for pair_id in V1_PAIR_IDS:
        pair_stage_counts[pair_id]
    goal_types_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    actions: Counter[str] = Counter()
    special_modes: Counter[str] = Counter()
    special_modes_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    mandatory_traces: dict[str, dict[str, int]] = {}
    mandatory_traces_by_split: dict[str, dict[str, dict[str, int]]] = {}
    paired_families_by_split: dict[str, Counter[str]] = defaultdict(Counter)
    planner_valid_num = planner_valid_den = 0
    planner_pref_num = planner_pref_den = 0
    preference_undetermined_cases = 0
    unnecessary_replans = 0
    state_violation_counter: Counter[str] = Counter()
    visited_all: set[str] = set()
    all_edges_all: set[str] = set()
    episode_expected = episode_ok = 0
    status_num = status_den = 0
    cases_by_id = {case.case_id: case for case in accepted}
    complete_pairs = sum(
        1 for case in accepted
        if case.parent_case_id and case.parent_case_id in cases_by_id
        and (case.meta.get("pair_status") in {None, "complete_pair"})
    )
    prepared_continuations = sum(
        1 for case in accepted
        if case.parent_case_id and (
            case.parent_case_id not in cases_by_id
            or case.meta.get("pair_status") == "prepared_continuation"
        )
    )
    all_reports: list[dict[str, Any]] = []
    knowledge = evaluate_guide_knowledge()
    corpus_split_items: dict[str, list[str]] = defaultdict(list)
    base_group_by_case: dict[str, str] = {}
    for case in accepted:
        corpus_split_items[_split_for(case, assignment)].append(case.case_id)
        base_group_by_case[case.case_id] = str(
            case.meta.get("base_scene_id") or case.group_id
        )
    corpus_base_leaks = find_group_split_leaks(base_group_by_case, corpus_split_items)
    knowledge["corpus_base_scene_split_leaks"] = corpus_base_leaks
    if corpus_base_leaks:
        errors.extend(
            f"split_base_scene_leak:{group}:{','.join(splits)}"
            for group, splits in sorted(corpus_base_leaks.items())
        )
    if not knowledge["guide_valid"]:
        errors.append("knowledge_guide_invalid")
    if not knowledge["teaching_valid"]:
        errors.append("knowledge_teaching_invalid")
    if not knowledge["control_scene_validation_valid"]:
        errors.append("knowledge_control_scene_validation_invalid")
    if knowledge["control_scenes_failed"]:
        errors.append("knowledge_control_scenes_failed")
    if knowledge["group_split_leaks"] or knowledge["base_scene_split_leaks"]:
        errors.append("knowledge_control_scene_split_leak")
    for case in accepted:
        split = _split_for(case, assignment)
        status_by_split[split][case.status] += 1
        if case.status == "ready":
            families_by_split[split][case.family] += 1
        modes_by_split[split][case.public.mode] += 1
        status_den += 1
        if case.status == case.meta.get("expected_status", case.status):
            status_num += 1
        reports = case_trace_reports(case)
        all_reports.extend(reports)
        ready_answer = case.answer if isinstance(case.answer, V1Ready) else None
        # Stage metrics: catalog presence and goal compatibility per case.
        catalog_goal_types = {
            entry[0]
            for entry in case.public.catalog.goals.values()
            if isinstance(entry, list) and len(entry) >= 1
        }
        split_key = _split_for(case, assignment)
        for catalog_pair in case.public.catalog.pairs:
            stage = pair_stage_counts[catalog_pair]
            stage["catalog_present_cases"] += 1
            catalog_available_by_split[split_key][catalog_pair] += 1
            if any(
                pair_supports_goal_type(catalog_pair, goal_type)[0]
                for goal_type in catalog_goal_types
            ):
                stage["compatible_cases"] += 1
        if case.status == "ready":
            if ready_answer is None:
                errors.append(f"ready_case_without_ready_answer:{case.case_id}")
                continue
            graph_report = validate_graph(ready_answer, case.public)
            graph_contract_ok = not any(
                item.code
                in {
                    "GOAL_TYPE_INCOMPATIBLE",
                    "PAIR_UNAVAILABLE",
                    "UNKNOWN_PAIR",
                    "projection_unavailable",
                    "state_space_metric_unavailable",
                    "cost_function_unavailable",
                    "initial_trajectory_required",
                    "path_shortening_support_unavailable",
                    "sampling_batch_budget_unavailable",
                    "reverse_goal_unavailable",
                    "iteration_budget_unavailable",
                    "lazy_validation_unavailable",
                }
                for item in graph_report.issues
            )
            rationale_issues = (
                validate_rationale_v1_local(
                    case.rationale, ready_answer, case.public
                )
                if case.rationale
                else []
            )
            selection_by_node: dict[str, Any] = {}
            admissible_by_node: dict[str, bool] = {}
            chosen_pairs_case: set[str] = set()
            admissible_pairs_case: set[str] = set()
            preferred_pairs_case: set[str] = set()
            for node in ready_answer.nodes:
                if node.type != "motion":
                    continue
                pair_id = f"{node.pipeline}/{node.planner}"
                selection = _planner_selection_for_node(node, case.public)
                selection_by_node[node.id] = selection
                admissible = bool(
                    graph_contract_ok and pair_id in selection.admissible_pairs
                )
                admissible_by_node[node.id] = admissible
                stage = pair_stage_counts[pair_id]
                stage["goal_types"].add(node.goal_type)
                if pair_id not in chosen_pairs_case:
                    stage["chosen_in_graph_cases"] += 1
                    chosen_pairs_case.add(pair_id)
                if admissible:
                    admissible_pairs_case.add(pair_id)
                if (
                    selection.preference_determined
                    and pair_id in selection.preferred_pairs
                ):
                    preferred_pairs_case.add(pair_id)
                metric = pair_goal_counts[pair_id][node.goal_type]
                metric["trials"] += 1
                if admissible:
                    metric["allowed_choices"] += 1
                else:
                    metric["constraint_violations"] += 1
                if selection.preference_determined:
                    if pair_id in selection.preferred_pairs:
                        metric["preferred_matches"] += 1
                else:
                    metric["preference_undetermined"] += 1
                if rationale_issues:
                    metric["unconfirmed_explanations"] += 1
            for pair_id in admissible_pairs_case:
                pair_stage_counts[pair_id]["admissible_cases"] += 1
            for pair_id in preferred_pairs_case:
                pair_stage_counts[pair_id]["preferred_cases"] += 1
            traces: list[V1Trace] = []
            expected_ok = True
            has_trace = False
            executed_pairs_case: set[str] = set()
            for item in reports:
                has_trace = True
                trace = _trace_from_record(item.get("payload") or {})
                if trace is not None:
                    traces.append(trace)
                if not item.get("passed"):
                    expected_ok = False
                event = item.get("event")
                if trace is not None:
                    event_key = str(event or "")
                    if event_key and event_key != "confirmed_replacement" and trace.model_calls:
                        unnecessary_replans += trace.model_calls
                    for violation in trace.state_violations:
                        state_violation_counter[violation] += 1
                    for record in trace.records:
                        if record.action:
                            actions[record.action] += 1
                            operation = case.meta.get("operation")
                            if operation:
                                actions.setdefault(operation, 0) if False else None
                            # counts by actual action kind/family
                        node_exec = ready_answer.node_map().get(record.node_id)
                        if (
                            node_exec is not None
                            and node_exec.type == "motion"
                            and record.outcome == "done"
                        ):
                            pair_id = f"{node_exec.pipeline}/{node_exec.planner}"
                            stage = pair_stage_counts[pair_id]
                            stage["executed_branches"] += 1
                            stage["goal_types"].add(node_exec.goal_type)
                            pair_goal_counts[pair_id][node_exec.goal_type][
                                "executed_branches"
                            ] += 1
                            executed_pairs_case.add(pair_id)
                            executed_goal_types_by_pair[pair_id].add(
                                node_exec.goal_type
                            )
                        if record.node_type == "parallel":
                            special_modes["parallel"] += 1
                            special_modes_by_split[split]["parallel"] += 1
                        action = record.action or ""
                        if action.startswith("servo_"):
                            special_modes["servo"] += 1
                            special_modes_by_split[split]["servo"] += 1
                        if action.startswith("trajectory_"):
                            special_modes["trajectory"] += 1
                            special_modes_by_split[split]["trajectory"] += 1
                        if action in {"cancel_task", "stop_motion", "stop_and_lock"}:
                            special_modes["cancel"] += 1
                            special_modes_by_split[split]["cancel"] += 1
                        if action in {"request_handover", "wait_for_receiver", "handover", "release_to_human", "confirm_handover"}:
                            special_modes["handover"] += 1
                            special_modes_by_split[split]["handover"] += 1
                        if action in {"change_tool", "mount_tool", "dismount_tool", "mark_point", "dispense_path", "scan_label", "apply_tool"}:
                            special_modes["tool_use"] += 1
                            special_modes_by_split[split]["tool_use"] += 1
                    if item.get("event") == "nominal":
                        for node, trace_obj in _selected_motion_nodes(trace, ready_answer):
                            pair_id = f"{node.pipeline}/{node.planner}"
                            selected_pairs[pair_id] += 1
                            selected_pairs_by_split[split][pair_id] += 1
                            planners[node.planner] += 1
                            planners_by_split[split][node.planner] += 1
                            goal_types_by_pair[pair_id].add(node.goal_type)
                            goal_types_by_split[split][node.goal_type] += 1
                            selection = selection_by_node.get(node.id) or _planner_selection_for_node(
                                node, case.public
                            )
                            planner_valid_den += 1
                            if admissible_by_node.get(node.id, False):
                                planner_valid_num += 1
                            if selection.preference_determined and len(selection.admissible_pairs) >= 2:
                                planner_pref_den += 1
                                if pair_id in selection.preferred_pairs:
                                    planner_pref_num += 1
                            else:
                                preference_undetermined_cases += 1
            for executed_pair in executed_pairs_case:
                pair_stage_counts[executed_pair]["executed_trace_cases"] += 1
                executed_pairs_counter[executed_pair] += 1
                executed_pairs_by_split[split][executed_pair] += 1
            if not has_trace:
                expected_ok = False
                errors.append(f"no_closed_trace:{case.case_id}")
            if case.operation in {"servo", "trajectory", "control"}:
                special_modes[case.operation] += 1
                special_modes_by_split[split][case.operation] += 1
            if has_trace:
                episode_expected += 1
                if expected_ok:
                    episode_ok += 1
            visited, edges = _covered_edges(ready_answer, case.public, traces)
            visited_all.update(f"{case.case_id}:{key}" for key in visited)
            all_edges_all.update(f"{case.case_id}:{key}" for key in edges)
            if case.parent_case_id and case.parent_case_id in cases_by_id:
                parent = cases_by_id[case.parent_case_id]
                if parent.family == case.family:
                    paired_families_by_split[split][case.family] += 1
        for event in V1_MANDATORY_EVENTS:
            bucket = mandatory_traces.setdefault(event, {"passed": 0, "failed": 0, "inapplicable": 0})
            split_bucket = mandatory_traces_by_split.setdefault(split, {}).setdefault(
                event, {"passed": 0, "failed": 0, "inapplicable": 0}
            )
            matching = [r for r in reports if r.get("event") == event]
            if not matching:
                bucket["inapplicable"] += 1
                split_bucket["inapplicable"] += 1
            else:
                if all(r.get("passed") for r in matching):
                    bucket["passed"] += 1
                    split_bucket["passed"] += 1
                else:
                    bucket["failed"] += 1
                    split_bucket["failed"] += 1
    pairs_without_executed_choice = sorted(
        pair
        for pair in V1_PAIR_IDS
        if int(pair_stage_counts[pair]["executed_trace_cases"]) == 0
    )
    knowledge["coverage_pairs_without_executed_choice"] = pairs_without_executed_choice
    knowledge["coverage_pair_stages_evaluated"] = len(pair_stage_counts)
    total_edges = len(all_edges_all)
    visited_count = len(visited_all)
    uncovered = sorted(all_edges_all - visited_all)
    coverage_mode: Literal["pilot", "partial", "full"] = "pilot"
    if config is not None:
        if config.coverage == "full":
            coverage_mode = "full"
        elif config.coverage == "partial":
            coverage_mode = "partial"
    report = V1CoverageReport(
        profile_hash=v1_profile_hash(),
        vocabulary_version=(
            config.vocabulary if config is not None and config.vocabulary else "v1-families-1"
        ),
        total_cases=len(cases),
        accepted_cases=len(accepted),
        status_by_split={k: dict(v) for k, v in sorted(status_by_split.items())},
        families_by_split={k: dict(v) for k, v in sorted(families_by_split.items())},
        modes_by_split={k: dict(v) for k, v in sorted(modes_by_split.items())},
        actions=dict(sorted(actions.items())),
        operations=dict(sorted(actions.items())),
        selected_pairs=dict(sorted(selected_pairs.items())),
        selected_pairs_by_split={
            split: dict(sorted(counter.items()))
            for split, counter in sorted(selected_pairs_by_split.items())
        },
        executed_pairs=dict(sorted(executed_pairs_counter.items())),
        executed_pairs_by_split={
            split: dict(sorted(counter.items()))
            for split, counter in sorted(executed_pairs_by_split.items())
        },
        executed_goal_types_by_pair={
            pair: sorted(types)
            for pair, types in sorted(executed_goal_types_by_pair.items())
        },
        pair_controls={
            pair: {
                "positive": bool(
                    (knowledge.get("teaching_by_pair", {}).get(pair, {}) or {}).get("positive")
                ),
                "counterexample": bool(
                    (knowledge.get("teaching_by_pair", {}).get(pair, {}) or {}).get("counterexample")
                ),
            }
            for pair in V1_PAIR_IDS
        },
        catalog_available_pairs=list(V1_PAIR_IDS),
        catalog_available_pairs_by_split={
            split: dict(sorted(counter.items()))
            for split, counter in sorted(catalog_available_by_split.items())
        },
        goal_types_by_pair={
            pair: sorted(types) for pair, types in sorted(goal_types_by_pair.items())
        },
        by_pair_goal={
            pair: {
                goal_type: V1PairGoalMetric(
                    pair_id=pair, goal_type=goal_type, **counts
                )
                for goal_type, counts in sorted(goals.items())
            }
            for pair, goals in sorted(pair_goal_counts.items())
        },
        pair_stages={
            pair: V1PairStageMetric(
                pair_id=pair,
                catalog_present_cases=int(stage["catalog_present_cases"]),
                available_cases=int(stage["catalog_present_cases"]),
                compatible_cases=int(stage["compatible_cases"]),
                admissible_cases=int(stage["admissible_cases"]),
                preferred_cases=int(stage["preferred_cases"]),
                chosen_in_graph_cases=int(stage["chosen_in_graph_cases"]),
                executed_trace_cases=int(stage["executed_trace_cases"]),
                executed_cases=int(stage["executed_trace_cases"]),
                goal_types=sorted(stage["goal_types"]),
                executed_branches=int(stage["executed_branches"]),
            )
            for pair, stage in sorted(pair_stage_counts.items())
        },
        preference_undetermined_by_pair_goal={
            pair: {
                goal_type: counts["preference_undetermined"]
                for goal_type, counts in sorted(goals.items())
            }
            for pair, goals in sorted(pair_goal_counts.items())
        },
        knowledge=knowledge,
        control_scenes=list(knowledge["control_scene_results"]),
        goal_types_by_split={
            split: dict(sorted(counter.items()))
            for split, counter in sorted(goal_types_by_split.items())
        },
        planners=dict(sorted(planners.items())),
        planners_by_split={
            split: dict(sorted(counter.items()))
            for split, counter in sorted(planners_by_split.items())
        },
        special_modes=dict(sorted(special_modes.items())),
        special_modes_by_split={
            split: dict(sorted(counter.items()))
            for split, counter in sorted(special_modes_by_split.items())
        },
        mandatory_traces=mandatory_traces,
        mandatory_traces_by_split={
            split: buckets for split, buckets in sorted(mandatory_traces_by_split.items())
        },
        branch_coverage={
            "numerator": visited_count,
            "denominator": total_edges,
            "visited": visited_count,
            "total": total_edges,
            "percentage": None if total_edges == 0 else round(visited_count / total_edges * 100.0, 4),
            "uncovered": uncovered[:500],
            "uncovered_count": len(uncovered),
        },
        valid_graph=V1Score.of(
            sum(
                1
                for case in accepted
                if case.status == "ready"
                and isinstance(case.answer, V1Ready)
                and validate_graph(case.answer, case.public).valid
            ),
            sum(1 for case in accepted if case.status == "ready"),
        ),
        planner_valid=V1Score.of(planner_valid_num, planner_valid_den),
        planner_preferred=V1Score.of(planner_pref_num, planner_pref_den),
        preference_undetermined_cases=preference_undetermined_cases,
        status_accuracy=V1Score.of(status_num, status_den),
        episode_success=V1Score.of(episode_ok, episode_expected),
        unnecessary_replans=unnecessary_replans,
        state_violations=dict(sorted(state_violation_counter.items())),
        state_violations_total=sum(state_violation_counter.values()),
        paired_families_by_split={
            split: dict(counter) for split, counter in sorted(paired_families_by_split.items())
        },
        complete_pairs=complete_pairs,
        prepared_continuations=prepared_continuations,
        errors=errors,
    )
    if config is not None:
        try:
            from qwen_sg.v1_release import full_release_check

            if acceptance is None:
                accumulation = is_v1_accumulation_config(config)
                acceptance = evaluate_v1_acceptance(
                    cases,
                    accumulation=accumulation,
                    target_cases=(
                        config.target_cases if accumulation else None
                    ),
                )
            full = full_release_check(
                config=config,
                coverage=report,
                vocabulary=get_vocabulary(config.vocabulary or "v1-families-1"),
                acceptance=acceptance,
            )
            coverage_deficits = dict(full.deficits)
            if not knowledge["guide_valid"]:
                coverage_deficits["knowledge_guide_invalid"] = 1
            if not knowledge["teaching_valid"]:
                coverage_deficits["knowledge_teaching_invalid"] = 1
            if knowledge["control_scenes_failed"]:
                coverage_deficits["knowledge_control_scenes_failed"] = len(
                    knowledge["control_scenes_failed"]
                )
            if pairs_without_executed_choice:
                coverage_deficits["pairs_without_executed_choice"] = len(
                    pairs_without_executed_choice
                )
            if (
                knowledge["group_split_leaks"]
                or knowledge["base_scene_split_leaks"]
                or knowledge["corpus_base_scene_split_leaks"]
            ):
                coverage_deficits["knowledge_split_leak"] = 1
            report = report.model_copy(
                update={
                    "full_release_allowed": full.allowed,
                    "full_release_reasons": full.reasons,
                    "full_release_deficits": full.deficits,
                    "full_release": full.model_dump(mode="json"),
                    "coverage_deficits": coverage_deficits,
                }
            )
        except Exception as exc:  # noqa: BLE001
            report = report.model_copy(
                update={
                    "full_release_allowed": False,
                    "full_release_reasons": [f"full_release_check_error:{exc}"],
                    "coverage_deficits": {"full_release_check_error": 1},
                }
            )
    return report


def validate_v1_corpus(
    cases: list[V1Case],
    assignment: Any | None,
    *,
    config: Config | None = None,
    vocabulary: Vocabulary | None = None,
    run_id: str | None = None,
    run_status: str | None = None,
    uncertain_requests: int = 0,
) -> V1CorpusReport:
    errors: list[str] = []
    acceptance: Counter[str] = Counter()
    deficits: dict[str, int] = {}
    accepted = [case for case in cases if case.decision == "accepted"]
    accumulation_validation = is_v1_accumulation_config(config)
    for case in cases:
        if case.decision != "accepted":
            reason = case.reason or "unknown"
            acceptance[f"rejected:{reason}"] += 1
            if not accumulation_validation:
                errors.append(f"rejected_case:{case.case_id}:{reason}")
        if case.contract_version != "v1":
            errors.append(f"contract_version_isolation:{case.case_id}")
    # Public-input uniqueness, semantic duplicates and contradictory status.
    public_statuses: dict[str, set[str]] = defaultdict(set)
    for case in accepted:
        key = canonical_json(case.public.public_dict())
        public_statuses[key].add(case.status)
    for key, statuses in public_statuses.items():
        if len(statuses) > 1:
            errors.append("contradictory_status_for_same_public_input")
            acceptance["contradictory_status"] += 1
    dedup_index = V1DedupIndex()
    unique_tasks = 0
    duplicate_tasks = 0
    # Group/split integrity includes canonical base scenes, not only labels.
    group_splits: dict[str, set[str]] = defaultdict(set)
    base_splits: dict[str, set[str]] = defaultdict(set)
    accepted_by_id = {case.case_id: case for case in accepted}
    for case in accepted:
        label_leak = (
            case.meta.get("is_demo")
            or case.meta.get("demo")
            or case.meta.get("demonstration")
            or case.meta.get("example")
            or case.meta.get("is_example")
            or str(case.group_id).startswith("v1-demo-isolated-")
            or bool({"demonstration", "example", "demo"} & set(case.patterns))
        )
        public_leak = protected_sample_reason(case.public)
        if label_leak or public_leak:
            errors.append(f"demonstration_case_exported:{case.case_id}")
            acceptance["demonstration_exported"] += 1
        decision = dedup_index.decide(
            case.case_id, case.public, group_id=case.group_id
        )
        if decision.status in {"duplicate", "suspect"}:
            duplicate_tasks += 1
            errors.append(
                f"duplicate_task:{case.case_id}:{decision.duplicate_of}:{decision.reason}"
            )
            acceptance[
                "duplicate_task" if decision.status == "duplicate" else "suspect_duplicate"
            ] += 1
        else:
            unique_tasks += 1
        split = _split_for(case, assignment)
        group_splits[case.group_id].add(split)
        if case.parent_case_id:
            parent = accepted_by_id.get(case.parent_case_id)
            base_key = f"episode:{parent.group_id if parent is not None else case.group_id}"
        else:
            base_key = str(
                case.meta.get("base_scene_id")
                or v1_base_scene_fingerprint(case.public)
            )
        base_splits[base_key].add(split)
        if split == "unknown":
            errors.append(f"case_missing_split:{case.case_id}")
    for group, splits in group_splits.items():
        if len(splits) > 1:
            errors.append(f"split_group_intersection:{group}")
            acceptance["split_intersection"] += 1
    for base_key, splits in base_splits.items():
        if len(splits) > 1:
            errors.append(
                f"base_scene_split_intersection:{base_key}:{','.join(sorted(splits))}"
            )
            acceptance["base_scene_split_intersection"] += 1
    # Quotas.
    total_expected = config.target_cases if config is not None else len(cases)
    quotas = v1_pilot_quotas(total_expected, config=config) if config is not None else v1_pilot_quotas(len(cases))
    actual_status: dict[str, Counter[str]] = defaultdict(Counter)
    actual_families: dict[str, Counter[str]] = defaultdict(Counter)
    actual_total: Counter[str] = Counter()
    for case in accepted:
        split = _split_for(case, assignment)
        actual_total[split] += 1
        actual_status[split][case.status] += 1
        if case.status == "ready":
            actual_families[split][case.family] += 1
    for split in SPLITS:
        expected_total = int(quotas.split_sizes.get(split, 0))
        if actual_total.get(split, 0) != expected_total:
            key = f"{split}.total"
            deficits[key] = expected_total - actual_total.get(split, 0)
        for status in STATUSES:
            expected = int(quotas.status.get(split, {}).get(status, 0))
            actual = actual_status[split].get(status, 0)
            if actual != expected:
                key = f"{split}.status.{status}"
                deficits[key] = expected - actual
        for family in V1_FAMILIES:
            expected = int(quotas.families_ready.get(split, {}).get(family, 0))
            if expected == 0 and quotas.total_cases != 60:
                continue
            actual = actual_families[split].get(family, 0)
            if actual != expected:
                key = f"{split}.ready_family.{family}"
                deficits[key] = expected - actual
    # Per split linked pair per family for pilot-like corpora.
    if quotas.total_cases == 60:
        for split in SPLITS:
            for family in V1_FAMILIES:
                linked = [
                    c for c in accepted
                    if _split_for(c, assignment) == split
                    and c.family == family
                    and c.parent_case_id is not None
                    and c.parent_case_id in {p.case_id for p in accepted}
                ]
                if len(linked) < (3 if split == "train" else 1):
                    deficits[f"{split}.linked_pair.{family}"] = 1
    for key, value in sorted(deficits.items()):
        if value > 0:
            errors.append(f"deficit:{key}:{value}")
            acceptance["quota_deficit"] += 1
    # Per-case validation.
    by_id = {case.case_id: case for case in accepted}
    complete_pairs = 0
    prepared_continuations = 0
    case_traces_cache: dict[str, list[dict[str, Any]]] = {}
    for case in accepted:
        if case.status != "ready":
            if case.answer_json:
                try:
                    answer = parse_v1_answer(case.answer_json)
                    if isinstance(answer, V1Ready):
                        errors.append(f"non_ready_case_has_graph:{case.case_id}")
                    elif case.status == "blocked" and not isinstance(answer, V1Blocked):
                        errors.append(f"status_answer_mismatch:{case.case_id}")
                    elif case.status == "clarification_required" and not isinstance(
                        answer, V1ClarificationRequired
                    ):
                        errors.append(f"status_answer_mismatch:{case.case_id}")
                    if isinstance(answer, V1Blocked):
                        basis = validate_blocked_reason_public(
                            case.public, answer.reason
                        )
                        if not basis.ok:
                            acceptance["blocked_reason_mismatch"] += 1
                            errors.append(
                                f"blocked_reason_mismatch:{case.case_id}:{basis.code}"
                            )
                    elif isinstance(answer, V1ClarificationRequired):
                        basis = validate_clarification_question_public(
                            case.public, answer.question
                        )
                        if not basis.ok:
                            acceptance["clarification_question_mismatch"] += 1
                            errors.append(
                                f"clarification_question_mismatch:{case.case_id}:{basis.code}"
                            )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"invalid_answer:{case.case_id}:{exc}")
            continue
        if not case.answer_json:
            errors.append(f"missing_answer:{case.case_id}")
            continue
        try:
            answer = parse_v1_answer(case.answer_json)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid_answer:{case.case_id}:{exc}")
            acceptance["invalid_answer"] += 1
            continue
        if not isinstance(answer, V1Ready):
            errors.append(f"ready_case_answer_status:{case.case_id}:{answer.status}")
            continue
        report = validate_graph(answer, case.public)
        if not report.valid:
            for issue in report.issues:
                errors.append(
                    f"graph_invalid:{case.case_id}:{issue.code}:{issue.path}:{issue.message}"
                )
            acceptance["graph_invalid"] += 1
            continue
        reports = case_trace_reports(case)
        case_traces_cache[case.case_id] = reports
        for item in reports:
            if not item.get("passed"):
                errors.append(
                    f"trace_failed:{case.case_id}:{item.get('trace_id')}:{item.get('terminal')}"
                )
                acceptance["trace_failed"] += 1
            payload = item.get("payload") or {}
            trace = _trace_from_record(payload)
            if trace is None:
                errors.append(f"trace_missing:{case.case_id}:{item.get('trace_id')}")
                acceptance["trace_missing"] += 1
                continue
            if trace.state_violations:
                errors.append(
                    f"state_violation:{case.case_id}:{','.join(trace.state_violations)}"
                )
                acceptance["state_violation"] += 1
            event = str(item.get("event") or payload.get("closed_event") or "")
            if event != "confirmed_replacement" and trace.model_calls:
                errors.append(f"unnecessary_replan:{case.case_id}:{event}")
                acceptance["unnecessary_replan"] += 1
        # Parent graph with replan must have at least one successful trace
        # without a new model call.
        if any(child.parent_case_id == case.case_id for child in accepted):
            if not any(
                item.get("passed") and item.get("terminal") == "success" and item.get("event") == "nominal"
                for item in reports
            ):
                errors.append(f"parent_missing_success_trace:{case.case_id}")
                acceptance["parent_success_trace_missing"] += 1
        # Continuation linkage.
        if case.parent_case_id:
            parent = by_id.get(case.parent_case_id)
            if parent is None:
                all_by_id = {c.case_id: c for c in cases}
                original_parent = all_by_id.get(case.parent_case_id)
                if original_parent is not None and original_parent.decision == "rejected":
                    # Prepared continuation: kept separate from full pairs and
                    # never counted as a reproduced accepted transition.
                    prepared_continuations += 1
                    continue
                errors.append(f"missing_parent_case:{case.case_id}")
                acceptance["missing_parent"] += 1
                continue
            parent_reports = case_traces_cache.get(parent.case_id) or case_trace_reports(parent)
            parent_trace = None
            for item in parent_reports:
                if item.get("event") == "confirmed_replacement":
                    parent_trace = _trace_from_record(item.get("payload") or {})
                    if parent_trace is not None and parent_trace.terminal == "replan":
                        break
            if parent_trace is None:
                errors.append(f"missing_parent_replan_trace:{case.case_id}")
                acceptance["missing_parent_trace"] += 1
            else:
                link = validate_replan_continuation(
                    parent.answer,  # type: ignore[arg-type]
                    parent.public,
                    parent_trace,
                    case.public,
                    parent_case_id=parent.case_id,
                    continuation_case_id=case.case_id,
                    parent_group_id=parent.group_id,
                    continuation_group_id=case.group_id,
                    parent_episode_id=parent.episode_id,
                    continuation_episode_id=case.episode_id,
                    parent_split=_split_for(parent, assignment),
                    continuation_split=_split_for(case, assignment),
                )
                if not link.ok:
                    for item in link.errors:
                        errors.append(f"continuation_link:{case.case_id}:{item}")
                    acceptance["continuation_link_failed"] += 1
                elif case.meta.get("pair_status") in {None, "complete_pair"}:
                    complete_pairs += 1
    acceptance_gate = evaluate_v1_acceptance(
        cases,
        run_status=run_status,
        uncertain_requests=uncertain_requests,
        require_completed=run_status is not None,
        accumulation=accumulation_validation,
        target_cases=(
            config.target_cases
            if accumulation_validation and config is not None
            else None
        ),
    )
    coverage = compute_v1_coverage(
        accepted,
        assignment=assignment,
        config=config,
        acceptance=acceptance_gate,
    )
    if coverage.errors:
        errors.extend(coverage.errors)
    if coverage.state_violations_total:
        acceptance["state_violations"] += coverage.state_violations_total
    status_counts: dict[str, dict[str, int]] = {}
    families_counts: dict[str, dict[str, int]] = {}
    modes_counts: dict[str, dict[str, int]] = {}
    split_totals: dict[str, dict[str, int]] = {}
    patterns: Counter[str] = Counter()
    for case in accepted:
        split = _split_for(case, assignment)
        status_counts.setdefault(split, {s: 0 for s in STATUSES})
        status_counts[split][case.status] = status_counts[split].get(case.status, 0) + 1
        families_counts.setdefault(split, {f: 0 for f in V1_FAMILIES})
        if case.status == "ready":
            families_counts[split][case.family] = families_counts[split].get(case.family, 0) + 1
        modes_counts.setdefault(split, {})
        modes_counts[split][case.public.mode] = modes_counts[split].get(case.public.mode, 0) + 1
        split_totals[split] = {
            "total": actual_total.get(split, 0),
            "ready": actual_status[split].get("ready", 0),
            "blocked": actual_status[split].get("blocked", 0),
            "clarification_required": actual_status[split].get("clarification_required", 0),
        }
        for pattern in case.patterns:
            patterns[pattern] += 1
    full_allowed = coverage.full_release_allowed
    full_reasons = list(coverage.full_release_reasons)
    full_deficits = dict(coverage.full_release_deficits)
    if config is not None and (config.coverage == "full" or config.target_cases > 60):
        if not full_allowed:
            full_reasons = full_reasons or ["full_release_check_failed"]
            for reason in full_reasons:
                errors.append(f"full_release_forbidden:{reason}")
            acceptance["full_release_forbidden"] += 1
    for reason in acceptance_gate.reasons:
        if reason not in errors:
            errors.append(reason)
        key = reason.split(":", 1)[0]
        acceptance[key] += 1
    passed = not errors and not any(v > 0 for v in deficits.values())
    return V1CorpusReport(
        run_id=run_id,
        passed=passed,
        errors=errors,
        acceptance_errors=dict(acceptance),
        deficits={k: v for k, v in deficits.items() if v > 0},
        unique_cases=len({case.case_id for case in accepted}),
        unique_tasks=unique_tasks,
        duplicate_tasks=duplicate_tasks,
        unique_groups=len({case.group_id for case in accepted}),
        complete_pairs=complete_pairs,
        prepared_continuations=prepared_continuations,
        splits=split_totals,
        status_by_split=status_counts,
        families_by_split=families_counts,
        modes_by_split=modes_counts,
        patterns=dict(sorted(patterns.items())),
        coverage=coverage,
        profile_hash=v1_profile_hash(),
        coverage_mode=(
            "full" if config is not None and config.coverage == "full"
            else "partial" if config is not None and config.coverage == "partial"
            else "pilot"
        ),
        full_release_allowed=full_allowed,
        full_release_reasons=full_reasons,
        full_release_deficits=full_deficits,
        acceptance_gate=acceptance_gate,
        acceptance_fraction=acceptance_gate.fraction,
        acceptance_threshold_met=acceptance_gate.meets_threshold,
        acceptance_reasons=list(acceptance_gate.reasons),
        acceptance_warnings=list(acceptance_gate.warnings),
    )


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


class V1PreflightReport(StrictModel):
    version: Literal["v1-preflight-1"] = "v1-preflight-1"
    ok: bool
    contract_version: Literal["v1"] = "v1"
    profile_version: str = V1_PROFILE_VERSION
    profile_hash: str = V1_PROFILE_VERSION
    registry_version: str = V1_REGISTRY_VERSION
    vocabulary: str | None = None
    prompt_version: str = PROMPT_VERSION
    preference_rules_version: str = PREFERENCE_RULES_VERSION
    target_cases: int = 60
    split_quotas: dict[str, int] = Field(default_factory=dict)
    status_quotas: dict[str, dict[str, int]] = Field(default_factory=dict)
    family_quotas: dict[str, dict[str, int]] = Field(default_factory=dict)
    pair_set: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    deficits: dict[str, int] = Field(default_factory=dict)
    network_requests: int = 0
    generation_started: bool = False
    full_release_allowed: bool = False
    full_release_reasons: list[str] = Field(default_factory=list)
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


def preflight_v1(config: Config) -> V1PreflightReport:
    errors: list[str] = []
    warnings: list[str] = []
    if config.contract_version != "v1":
        errors.append("contract_version_not_v1")
    if config.prompt_version != PROMPT_VERSION:
        errors.append(
            f"prompt_version_mismatch:{config.prompt_version}!={PROMPT_VERSION}"
        )
    required_routes = set(V1_STAGES) - set(config.routes)
    if required_routes:
        errors.append("routes_missing:" + ",".join(sorted(required_routes)))
    for stage in V1_STAGES:
        for name in config.routes.get(stage, []):
            if name not in config.providers:
                errors.append(f"route_unknown_profile:{stage}:{name}")
    vocabulary_name = config.vocabulary or "v1-families-1"
    try:
        vocab = get_vocabulary(vocabulary_name)
    except KeyError:
        vocab = None
        errors.append(f"unknown_vocabulary:{vocabulary_name}")
    pair_cmp = compare_v1_pair_set(V1_PAIR_IDS)
    if not pair_cmp.exact:
        errors.append("registry_pair_set_not_exact")
    try:
        quotas = v1_pilot_quotas(config.target_cases, config=config)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"quota_error:{type(exc).__name__}:{exc}")
        quotas = v1_pilot_quotas(60)
        deficits = {}
    else:
        deficits = {}
    if config.splits is not None:
        if set(config.splits) != set(SPLITS):
            errors.append("split_keys_invalid")
        if sum(int(v) for v in config.splits.values()) != config.target_cases:
            errors.append("split_sum_mismatch")
    if config.status_counts is not None:
        for key in ("ready", "blocked", "clarification_required"):
            if key not in config.status_counts:
                errors.append(f"status_counts_missing:{key}")
        if sum(config.status_counts.values()) != config.target_cases:
            errors.append("status_counts_sum_mismatch")
    if config.ready_family_counts is not None:
        if set(config.ready_family_counts) != set(V1_FAMILIES):
            errors.append("ready_family_counts_keys_invalid")
        calculated_ready = sum(
            int(quotas.status.get(split, {}).get("ready", 0))
            for split in SPLITS
        )
        if sum(config.ready_family_counts.values()) != calculated_ready:
            errors.append("ready_family_counts_sum_mismatch")
    # Providers: only static checks, zero calls.
    active_profiles: list[str] = []
    for stage in V1_STAGES:
        for name in config.routes.get(stage, []):
            if name not in active_profiles:
                active_profiles.append(name)
    for name in active_profiles:
        profile = config.providers.get(name)
        if profile is None:
            continue
        if profile.billing == "metered" and config.budget.max_output_per_call is None:
            errors.append(f"paid_call_without_output_bound:{name}")
        if profile.billing == "metered" and config.budget.max_usd is None:
            errors.append(f"paid_call_without_budget:{name}")
    # Check all quota shapes per split before any network/provider call.
    for error in check_v1_accumulation_feasible(config):
        if error not in errors:
            errors.append(error)
    if config.target_cases == 60:
        try:
            scenarios = build_v1_pilot_scenarios(config.seed)
            assign_v1_groups(scenarios, seed=config.seed, quotas=quotas)
        except SplitError as exc:
            errors.append("quota_assignment_failed")
            for key, value in exc.deficits.items():
                deficits[key] = value
        except Exception as exc:  # noqa: BLE001
            errors.append(f"scenario_preflight_failed:{type(exc).__name__}:{exc}")
    full_allowed = False
    full_reasons: list[str] = []
    if config.coverage == "full" or config.target_cases > 60:
        # Full release requires the acceptance check; preflight only rejects
        # partial/pilot configurations without pretending to validate them.
        full_reasons.append("full_release_requires_release_check")
    return V1PreflightReport(
        ok=not errors,
        profile_version=config.profile_version or V1_PROFILE_VERSION,
        profile_hash=v1_profile_hash(),
        vocabulary=vocabulary_name,
        target_cases=config.target_cases,
        split_quotas={split: int(quotas.split_sizes.get(split, 0)) for split in SPLITS},
        status_quotas={split: dict(quotas.status.get(split, {})) for split in SPLITS},
        family_quotas={split: dict(quotas.families_ready.get(split, {})) for split in SPLITS},
        pair_set=pair_cmp.model_dump(mode="json"),
        errors=errors,
        warnings=warnings,
        deficits=deficits,
        full_release_allowed=full_allowed,
        full_release_reasons=full_reasons,
    )


__all__ = [
    "V1_ACCEPTANCE_THRESHOLD_PERCENT",
    "V1AcceptanceGate",
    "V1_FAMILIES",
    "V1_MANDATORY_EVENTS",
    "V1_PROFILE_VERSION",
    "V1Case",
    "V1CorpusReport",
    "V1CoverageReport",
    "V1PreflightReport",
    "V1ProfileError",
    "V1Score",
    "assign_v1_groups",
    "case_trace_reports",
    "compute_v1_coverage",
    "evaluate_v1_acceptance",
    "event_source_for_case",
    "is_v1_accumulation_config",
    "load_v1_cases",
    "load_v1_vocabulary",
    "preflight_v1",
    "public_input_hash",
    "v1_pilot_quotas",
    "v1_profile_hash",
    "validate_v1_corpus",
]
