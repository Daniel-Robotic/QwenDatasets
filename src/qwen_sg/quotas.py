"""Scale-profile quotas and zero-request preflight capacity checks.

Implements design §5: largest-remainder integer quotas with minimums rounded
up, intersecting event quotas, capacity checks over structural scenario groups
and explicit tariff/auth/resource validation.  ``preflight`` never sends a
network request, never starts a CLI and never creates an SDK client.
"""

from __future__ import annotations

import itertools
import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.config import Config
from qwen_sg.llm.base import STAGES
from qwen_sg.models import StrictModel
from qwen_sg.providers import (
    Profile,
    _static_issue,
    catalog_path_for_name,
    check_profile,
)
from qwen_sg.scenarios import StructuralCapacity, structural_capacity

SPLITS: tuple[str, ...] = ("train", "validation", "test")
STATUSES: tuple[str, ...] = ("ready", "blocked", "clarification_required")
DIFFICULTIES: tuple[str, ...] = ("simple", "intermediate", "complex")
EVENTS: tuple[str, ...] = (
    "branch_switch",
    "planner_switch",
    "continuation",
    "strict_order",
)
FAMILIES: tuple[str, ...] = ("handover", "tool_use", "simple_placement")

_DEFAULT_SPLIT_WEIGHTS = {"train": 3, "validation": 1, "test": 1}
_DEFAULT_STATUS_WEIGHTS = {
    "ready": 80,
    "blocked": 10,
    "clarification_required": 10,
}
_DEFAULT_DIFFICULTY_WEIGHTS = {"simple": 25, "intermediate": 45, "complex": 30}
_DEFAULT_FAMILY_WEIGHTS = {"handover": 50, "tool_use": 30, "simple_placement": 20}


class CapacityReport(StrictModel):
    version: Literal["capacity-1"] = "capacity-1"
    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    deficits: dict[str, int] = Field(default_factory=dict)
    target_cases: int
    max_candidates: int
    max_cases_per_group: int
    split_quotas: dict[str, int] = Field(default_factory=dict)
    status_quotas: dict[str, dict[str, int]] = Field(default_factory=dict)
    difficulty_quotas: dict[str, dict[str, int]] = Field(default_factory=dict)
    family_quotas: dict[str, dict[str, int]] = Field(default_factory=dict)
    event_min: dict[str, dict[str, int]] = Field(default_factory=dict)
    test_only_min: dict[str, int] = Field(default_factory=dict)
    required_groups: int = 0
    available_groups: int = 0
    capacity_total: int = 0
    capacity_by_status: dict[str, int] = Field(default_factory=dict)
    capacity_by_family: dict[str, int] = Field(default_factory=dict)
    capacity_by_difficulty: dict[str, int] = Field(default_factory=dict)
    capacity_by_event: dict[str, int] = Field(default_factory=dict)
    capacity_test_only: int = 0
    profile_checks: list[dict[str, Any]] = Field(default_factory=list)
    local_resources: list[dict[str, Any]] = Field(default_factory=list)
    network_requests: int = 0
    generation_started: bool = False
    # sg-2 profile/snapshot fields (defaults keep sg-1 reports compatible).
    contract_version: str = "sg-1"
    profile_version: str | None = None
    snapshot_hash: str | None = None
    snapshot_path: str | None = None
    coverage: str | None = None
    binding_status: str | None = None
    gaps: list[str] = Field(default_factory=list)
    snapshot_verified: bool | None = None
    full_release_allowed: bool | None = None
    full_release_reasons: list[str] = Field(default_factory=list)
    full_release_deficits: dict[str, int] = Field(default_factory=dict)
    registry_gaps_count: int = 0
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


def largest_remainder(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` by integer weights using largest remainder.

    Remainders equal by ``total * weight mod sum`` are resolved by key name
    ascending (deterministic and independent of mapping order).
    """
    keys = sorted(weights)
    if total <= 0 or not keys:
        return {key: 0 for key in keys}
    cleaned = {key: max(int(weights[key]), 0) for key in keys}
    weight_sum = sum(cleaned.values())
    if weight_sum <= 0:
        return {key: 0 for key in keys}
    base: dict[str, int] = {}
    remainders: dict[str, int] = {}
    for key in keys:
        numerator = total * cleaned[key]
        base[key] = numerator // weight_sum
        remainders[key] = numerator % weight_sum
    remaining = total - sum(base.values())
    order = sorted(keys, key=lambda key: (-remainders[key], key))
    for key in order[:remaining]:
        base[key] += 1
    return base


def quota_for_percent(total: int, percent: int) -> int:
    """Minimum integer count for a percentage quota (rounded up)."""
    if total <= 0 or percent <= 0:
        return 0
    return math.ceil(total * percent / 100)


def _validate_weights(
    name: str,
    weights: Mapping[str, Any],
    allowed: Iterable[str],
    errors: list[str],
) -> dict[str, int]:
    allowed_set = set(allowed)
    cleaned: dict[str, int] = {}
    for key, value in weights.items():
        if key not in allowed_set:
            errors.append(f"{name}_unknown_key:{key}")
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            errors.append(f"{name}_negative:{key}")
            continue
        cleaned[key] = value
    if any(isinstance(v, bool) for v in weights.values()):
        errors.append(f"{name}_invalid:bool")
    if set(weights) != allowed_set:
        missing = sorted(allowed_set - set(weights))
        if missing:
            errors.append(f"{name}_missing_keys:{','.join(missing)}")
    if sum(cleaned.values()) != 100:
        errors.append(f"weights_sum:{name}:{sum(cleaned.values())} != 100")
    return cleaned


def _compute_quotas(
    config: Config,
    errors: list[str],
) -> dict[str, Any]:
    target = config.target_cases
    max_cases = config.max_cases_per_group or 1
    if config.splits is None:
        split_quotas = largest_remainder(target, _DEFAULT_SPLIT_WEIGHTS)
    else:
        if set(config.splits) != set(SPLITS):
            errors.append(
                "split_keys: expected train/validation/test, got "
                + ",".join(sorted(config.splits))
            )
        split_quotas = {}
        for split in SPLITS:
            value = config.splits.get(split)
            if value is None:
                split_quotas[split] = 0
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                errors.append(f"split_negative:{split}")
                value = 0
            split_quotas[split] = value
        if sum(split_quotas.values()) != target:
            errors.append(
                f"split_sum:{sum(split_quotas.values())} != target_cases:{target}"
            )

    status_weights_raw = config.status_weights or _DEFAULT_STATUS_WEIGHTS
    status_weights = _validate_weights(
        "status_weights", status_weights_raw, STATUSES, errors
    )
    difficulty_weights_raw = (
        config.ready_difficulty_weights or _DEFAULT_DIFFICULTY_WEIGHTS
    )
    difficulty_weights = _validate_weights(
        "ready_difficulty_weights", difficulty_weights_raw, DIFFICULTIES, errors
    )
    families = list(config.families) if config.families is not None else list(FAMILIES)
    if len(families) != len(set(families)):
        errors.append("families_repeat")
    for family in families:
        if family not in FAMILIES:
            errors.append(f"families_unknown:{family}")
    family_weights_raw = config.ready_family_weights or _DEFAULT_FAMILY_WEIGHTS
    if config.ready_family_weights is not None:
        unknown_family_keys = sorted(set(family_weights_raw) - set(families))
        if unknown_family_keys:
            errors.append(
                "family_weights_unknown:" + ",".join(unknown_family_keys)
            )
        missing_family_keys = sorted(set(families) - set(family_weights_raw))
        if missing_family_keys:
            errors.append(
                "family_weights_missing:" + ",".join(missing_family_keys)
            )
    family_weights = _validate_weights(
        "ready_family_weights", family_weights_raw, families, errors
    )

    min_percent_raw = config.ready_min_percent or {}
    min_percent: dict[str, int] = {}
    for metric, value in min_percent_raw.items():
        if metric not in EVENTS:
            errors.append(f"ready_min_percent_unknown:{metric}")
            continue
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 100:
            errors.append(f"ready_min_percent_range:{metric}")
            continue
        min_percent[metric] = value

    status_quotas: dict[str, dict[str, int]] = {}
    difficulty_quotas: dict[str, dict[str, int]] = {}
    family_quotas: dict[str, dict[str, int]] = {}
    event_min: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        size = max(split_quotas.get(split, 0), 0)
        status_split = largest_remainder(size, status_weights)
        # Every status key is present in the report even with zero quota.
        for status in STATUSES:
            status_split.setdefault(status, 0)
        status_quotas[split] = status_split
        ready = status_split.get("ready", 0)
        diff_split = largest_remainder(ready, difficulty_weights)
        for key in DIFFICULTIES:
            diff_split.setdefault(key, 0)
        difficulty_quotas[split] = diff_split
        fam_split = largest_remainder(ready, family_weights)
        for family in families:
            fam_split.setdefault(family, 0)
        family_quotas[split] = fam_split
        event_min[split] = {
            metric: quota_for_percent(ready, percent)
            for metric, percent in min_percent.items()
        }

    test_only_pct = config.min_test_only_percent_in_test or 0
    test_only_min = {
        split: (
            quota_for_percent(split_quotas.get("test", 0), test_only_pct)
            if split == "test"
            else 0
        )
        for split in SPLITS
    }
    if test_only_pct > 0 and not (config.test_only_recipes or []):
        errors.append("test_only_percent_without_recipes")

    min_families = config.min_families_per_split
    if min_families is not None and min_families > 0:
        positive_families = sum(1 for value in family_weights.values() if value > 0)
        if min_families > positive_families:
            errors.append(
                f"quota_conflict:min_families_per_split:{min_families} > "
                f"positive_family_weights:{positive_families}"
            )
        for split in SPLITS:
            ready = status_quotas[split].get("ready", 0)
            if ready < min_families:
                errors.append(
                    f"quota_conflict:min_families_per_split:{split}:"
                    f"ready_quota:{ready} < {min_families}"
                )

    for split in SPLITS:
        ready = status_quotas[split].get("ready", 0)
        if ready == 0 and any(v > 0 for v in event_min[split].values()):
            errors.append(f"quota_conflict:events_without_ready:{split}")
        if sum(difficulty_quotas[split].values()) != ready:
            errors.append(f"quota_conflict:difficulty_sum:{split}")
        if sum(family_quotas[split].values()) != ready:
            errors.append(f"quota_conflict:family_sum:{split}")

    return {
        "max_cases": max_cases,
        "split_quotas": split_quotas,
        "status_quotas": status_quotas,
        "difficulty_quotas": difficulty_quotas,
        "family_quotas": family_quotas,
        "event_min": event_min,
        "test_only_min": test_only_min,
        "families": families,
    }


def _route_transition_forbidden(prev: Profile, nxt: Profile) -> str | None:
    cli_drivers = {"codex_cli", "claude_cli", "gemini_cli"}
    api_drivers = {"openai", "openai_compatible", "anthropic", "google_genai"}
    if prev.driver in cli_drivers and nxt.driver in api_drivers:
        return "cli_to_api"
    if (
        prev.driver == "openai_compatible"
        and nxt.driver == "openai_compatible"
        and "opencode.ai/inference/go" in (prev.base_url or "")
        and "opencode.ai/inference/openai" in (nxt.base_url or "")
    ):
        return "go_to_console"
    return None


def _check_profiles_and_resources(
    config: Config,
    errors: list[str],
    warnings: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    active: list[str] = []
    for stage in STAGES:
        for name in config.routes.get(stage, []):
            if name not in active:
                active.append(name)
    profile_checks: list[dict[str, Any]] = []
    env = os.environ
    for name in active:
        profile = config.providers[name]
        issue = _static_issue(profile)
        if issue is not None:
            errors.append(f"profile_unsupported:{name}:{issue}")
        if profile.billing == "local":
            if profile.usd_per_million is None:
                errors.append(f"local_tariff_not_explicit:{name}")
            elif (
                Decimal(str(profile.usd_per_million.input)) != 0
                or Decimal(str(profile.usd_per_million.output)) != 0
            ):
                errors.append(f"local_tariff_must_be_zero:{name}")
        elif profile.billing == "metered":
            if profile.usd_per_million is None:
                errors.append(f"metered_billing_without_tariff:{name}")
            if config.budget.max_output_per_call is None:
                errors.append(f"paid_call_without_output_bound:{name}")
        if profile.model.strip().upper().startswith("REPLACE_"):
            errors.append(f"placeholder_model:{name}:{profile.model}")
        check = check_profile(profile, env=env)
        if check.status == "unsupported" and issue is None:
            errors.append(f"profile_unsupported:{name}:{check.reason}")
        elif check.status in {"auth_required", "missing_cli"}:
            warnings.append(f"profile_{check.status}:{name}:{check.reason}")
        elif check.status == "unverified":
            warnings.append(f"profile_unverified:{name}:{check.reason}")
        profile_checks.append(
            {
                "profile": name,
                "driver": profile.driver,
                "billing": profile.billing,
                "auth": profile.auth,
                "model": profile.model,
                "status": check.status,
                "reason": check.reason,
                "login_hint": check.login_hint,
                "tariff_explicit": profile.usd_per_million is not None,
            }
        )

    for stage in STAGES:
        route = list(config.routes.get(stage, []))
        if not route:
            errors.append(f"route_empty:{stage}")
            continue
        if len(route) != len(set(route)):
            errors.append(f"route_repeat:{stage}")
        for index, name in enumerate(route):
            if name not in config.providers:
                errors.append(f"route_unknown_profile:{stage}:{name}")
                continue
            if index > 0:
                profile = config.providers[name]
                if profile.billing == "metered" and not config.allow_metered_fallback:
                    errors.append(
                        f"metered_fallback_not_allowed:{stage}:{name}"
                    )
        for prev_name, next_name in itertools.pairwise(route):
            if prev_name not in config.providers or next_name not in config.providers:
                continue
            prev = config.providers[prev_name]
            nxt = config.providers[next_name]
            if nxt.billing == "metered" and not config.allow_metered_fallback:
                errors.append(
                    f"metered_fallback_not_allowed:{stage}:{next_name}"
                )
            forbidden = _route_transition_forbidden(prev, nxt)
            if forbidden is not None and not (
                config.allow_metered_fallback
                and nxt.billing == "metered"
                and nxt.usd_per_million is not None
            ):
                errors.append(f"forbidden_implicit_fallback:{stage}:{forbidden}")

    resources: list[dict[str, Any]] = []
    assembly = Path(config.assembly_catalog)
    if not assembly.exists():
        assembly = catalog_path_for_name(config.assembly_catalog)
    assembly_ok = assembly.exists()
    resources.append(
        {
            "name": "assembly_catalog",
            "path": str(assembly),
            "exists": assembly_ok,
            "required": True,
        }
    )
    if not assembly_ok:
        errors.append(f"local_resource_missing:assembly_catalog:{assembly}")
    if config.dedup is not None and config.dedup.model_path:
        path = Path(config.dedup.model_path)
        exists = path.exists()
        resources.append(
            {
                "name": "dedup.model_path",
                "path": str(path),
                "exists": exists,
                "required": True,
            }
        )
        if not exists:
            errors.append(f"local_resource_missing:dedup.model_path:{path}")
    if config.export.tokenizer_path:
        path = Path(config.export.tokenizer_path)
        exists = path.exists()
        resources.append(
            {
                "name": "export.tokenizer_path",
                "path": str(path),
                "exists": exists,
                "required": True,
            }
        )
        if not exists:
            errors.append(f"local_resource_missing:export.tokenizer_path:{path}")
    resources.append(
        {
            "name": "remote_model_versions",
            "exists": None,
            "required": False,
            "note": "remote model versions are not verified by offline preflight",
        }
    )
    warnings.append("model_versions_not_verified_offline")
    return profile_checks, resources


def _capacity_checks(
    config: Config,
    quotas: dict[str, Any],
    errors: list[str],
    deficits: dict[str, int],
) -> dict[str, Any]:
    target = config.target_cases
    max_cases = int(quotas["max_cases"])
    capacity: StructuralCapacity = structural_capacity(config)
    available_groups = int(capacity.groups)
    required_groups = math.ceil(target / max_cases)
    capacity_total = available_groups * max_cases
    if available_groups < required_groups:
        missing = required_groups - available_groups
        deficits["groups"] = missing
        errors.append(
            f"insufficient_groups: required {required_groups}, available "
            f"{available_groups} (capacity {capacity_total} < {target})"
        )

    def cap_map(values: Mapping[str, int]) -> dict[str, int]:
        return {key: int(value) * max_cases for key, value in values.items()}

    cap_status = cap_map(capacity.by_status)
    ready_family_map = (
        capacity.by_ready_family
        if getattr(capacity, "by_ready_family", None)
        else capacity.by_family
    )
    cap_ready_family = cap_map(ready_family_map)
    cap_difficulty = cap_map(capacity.by_difficulty)
    cap_event = cap_map(capacity.by_events)
    cap_test_only = int(capacity.test_only_groups) * max_cases

    needed_status: Counter[str] = Counter()
    needed_family: Counter[str] = Counter()
    needed_difficulty: Counter[str] = Counter()
    needed_event: Counter[str] = Counter()
    for split in SPLITS:
        for status, value in quotas["status_quotas"][split].items():
            needed_status[status] += value
        for family, value in quotas["family_quotas"][split].items():
            needed_family[family] += value
        for difficulty, value in quotas["difficulty_quotas"][split].items():
            needed_difficulty[difficulty] += value
        for event, value in quotas["event_min"][split].items():
            needed_event[event] += value

    for status, need in needed_status.items():
        have = cap_status.get(status, 0)
        if have < need:
            deficits[f"capacity.status.{status}"] = need - have
            errors.append(
                f"insufficient_capacity:status:{status}: need {need}, have {have}"
            )
    for family, need in needed_family.items():
        have = cap_ready_family.get(family, 0)
        if have < need:
            deficits[f"capacity.family.{family}"] = need - have
            errors.append(
                f"insufficient_capacity:family:{family}: need {need}, have {have}"
            )
    for difficulty, need in needed_difficulty.items():
        have = cap_difficulty.get(difficulty, 0)
        if have < need:
            deficits[f"capacity.difficulty.{difficulty}"] = need - have
            errors.append(
                f"insufficient_capacity:difficulty:{difficulty}: need {need}, "
                f"have {have}"
            )
    for event, need in needed_event.items():
        have = cap_event.get(event, 0)
        if have < need:
            deficits[f"capacity.event.{event}"] = need - have
            errors.append(
                f"insufficient_capacity:event:{event}: need {need}, have {have}"
            )
    need_test_only = quotas["test_only_min"].get("test", 0)
    if cap_test_only < need_test_only:
        deficits["capacity.test_only"] = need_test_only - cap_test_only
        errors.append(
            f"insufficient_capacity:test_only: need {need_test_only}, "
            f"have {cap_test_only}"
        )
    non_test_only_capacity = max(available_groups - int(capacity.test_only_groups), 0) * max_cases
    train_validation_need = (
        quotas["split_quotas"].get("train", 0)
        + quotas["split_quotas"].get("validation", 0)
    )
    if non_test_only_capacity < train_validation_need:
        deficits["capacity.non_test_only"] = (
            train_validation_need - non_test_only_capacity
        )
        errors.append(
            "insufficient_capacity:non_test_only: "
            f"need {train_validation_need}, have {non_test_only_capacity}"
        )
    # Test-only structural groups are excluded from train/validation, and test
    # capacity must still cover the whole test split.
    if cap_test_only > quotas["split_quotas"].get("test", 0) * max_cases:
        # Not an error by itself; just reported through capacities.
        pass

    return {
        "required_groups": required_groups,
        "available_groups": available_groups,
        "capacity_total": capacity_total,
        "capacity_by_status": cap_status,
        "capacity_by_family": cap_ready_family,
        "capacity_by_difficulty": cap_difficulty,
        "capacity_by_event": cap_event,
        "capacity_test_only": cap_test_only,
    }


def compute_quotas(config: Config) -> dict[str, Any]:
    """Return computed integer quotas (raising nothing; caller validates errors)."""
    errors: list[str] = []
    return _compute_quotas(config, errors)


def quota_needs(config: Config) -> dict[str, Any]:
    """Aggregate quota needs across splits for deficit-driven candidate planning."""
    errors: list[str] = []
    quotas = _compute_quotas(config, errors)
    status: dict[str, int] = {}
    family: dict[str, int] = {}
    difficulty: dict[str, int] = {}
    events: dict[str, int] = {}
    for split in SPLITS:
        for key, value in quotas["status_quotas"][split].items():
            status[key] = status.get(key, 0) + value
        for key, value in quotas["family_quotas"][split].items():
            family[key] = family.get(key, 0) + value
        for key, value in quotas["difficulty_quotas"][split].items():
            difficulty[key] = difficulty.get(key, 0) + value
        for key, value in quotas["event_min"][split].items():
            events[key] = events.get(key, 0) + value
    return {
        "target_cases": config.target_cases,
        "status": status,
        "family": family,
        "difficulty": difficulty,
        "events": events,
        "test_only": sum(quotas["test_only_min"].values()),
    }


def preflight(config: Config) -> CapacityReport:
    """Validate scale configuration arithmetic and structural capacity offline."""
    if config.contract_version == "sg-2":
        from qwen_sg.sg2_corpus import preflight_sg2

        return preflight_sg2(config)
    errors: list[str] = []
    warnings: list[str] = []
    deficits: dict[str, int] = {}
    quotas = _compute_quotas(config, errors)
    profile_checks, resources = _check_profiles_and_resources(
        config, errors, warnings
    )
    capacity = _capacity_checks(config, quotas, errors, deficits)
    return CapacityReport(
        ok=not errors and not deficits,
        errors=errors,
        warnings=warnings,
        deficits=deficits,
        target_cases=config.target_cases,
        max_candidates=config.max_candidates,
        max_cases_per_group=int(quotas["max_cases"]),
        split_quotas=quotas["split_quotas"],
        status_quotas=quotas["status_quotas"],
        difficulty_quotas=quotas["difficulty_quotas"],
        family_quotas=quotas["family_quotas"],
        event_min=quotas["event_min"],
        test_only_min=quotas["test_only_min"],
        required_groups=int(capacity["required_groups"]),
        available_groups=int(capacity["available_groups"]),
        capacity_total=int(capacity["capacity_total"]),
        capacity_by_status=capacity["capacity_by_status"],
        capacity_by_family=capacity["capacity_by_family"],
        capacity_by_difficulty=capacity["capacity_by_difficulty"],
        capacity_by_event=capacity["capacity_by_event"],
        capacity_test_only=int(capacity["capacity_test_only"]),
        profile_checks=profile_checks,
        local_resources=resources,
        network_requests=0,
        generation_started=False,
    )


__all__ = [
    "DIFFICULTIES",
    "EVENTS",
    "FAMILIES",
    "SPLITS",
    "STATUSES",
    "CapacityReport",
    "compute_quotas",
    "largest_remainder",
    "preflight",
    "quota_for_percent",
    "quota_needs",
]
