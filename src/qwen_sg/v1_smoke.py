"""Fixed eight-input smoke run selection and per-family decision report.

The sample is fixed by stable pilot case identifiers before any provider
request.  It is not a replacement for the 60-input pilot and never grants
full release or training export.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from qwen_sg.models import StrictModel

SMOKE_FAMILIES: tuple[str, ...] = (
    "transfer",
    "handover",
    "tool_use",
    "composite",
)

V1_SMOKE_CASE_IDS: tuple[str, ...] = tuple(
    case_id
    for family, prefix in (
        ("transfer", "transfer"),
        ("handover", "handover"),
        ("tool_use", "tool"),
        ("composite", "composite"),
    )
    for case_id in (
        f"v1-{prefix}-b0-parent",
        f"v1-{prefix}-b0-continuation",
    )
)


class V1SmokeFamilyPair(StrictModel):
    family: str
    initial_case_id: str
    replan_case_id: str
    initial_status: str | None = None
    replan_status: str | None = None
    initial_accepted: bool = False
    replan_accepted: bool = False
    repairs: int = 0
    reasons: list[str] = Field(default_factory=list)


class V1SmokeReport(StrictModel):
    version: str = "v1-smoke-1"
    run_id: str
    contract_version: str = "v1"
    model: str | None = None
    profile: str | None = None
    prompt_version: str | None = None
    sample_case_ids: list[str] = Field(default_factory=lambda: list(V1_SMOKE_CASE_IDS))
    fixed_before_request: bool = True
    pairs: list[V1SmokeFamilyPair] = Field(default_factory=list)
    accepted: int = 0
    rejected: int = 0
    total: int = 0
    first_attempt_accepted: int = 0
    accepted_after_repair: int = 0
    repairs: int = 0
    uncertain_requests: int = 0
    cost_usd: str = "0"
    tokens: int = 0
    cost_estimated: bool = False
    passed: bool = False
    reasons: list[str] = Field(default_factory=list)
    not_full_pilot: bool = True
    training_export_allowed: bool = False
    full_release_allowed: bool = False
    diagnostic_summary: dict[str, Any] = Field(default_factory=dict)


def select_smoke_scenarios(scenarios: list[Any]) -> list[Any]:
    """Select the fixed smoke sample by id, preserving fixed pair order."""
    by_id = {str(getattr(item, "id", "")): item for item in scenarios}
    missing = [case_id for case_id in V1_SMOKE_CASE_IDS if case_id not in by_id]
    if missing:
        raise ValueError(
            "smoke sample is missing fixed pilot cases: " + ",".join(missing)
        )
    return [by_id[case_id] for case_id in V1_SMOKE_CASE_IDS]


def build_smoke_report(
    *,
    run_id: str,
    scenarios: list[Any],
    case_rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    versions: list[dict[str, Any]],
    config: Any,
) -> V1SmokeReport:
    by_case = {str(row["case_id"]): row for row in case_rows}
    repairs_by_case: dict[str, int] = {}
    for version in versions:
        if str(version.get("variant") or "").startswith("repair"):
            case_id = str(version["case_id"])
            repairs_by_case[case_id] = repairs_by_case.get(case_id, 0) + 1
    pairs: list[V1SmokeFamilyPair] = []
    for family, prefix in (
        ("transfer", "transfer"),
        ("handover", "handover"),
        ("tool_use", "tool"),
        ("composite", "composite"),
    ):
        initial_id = f"v1-{prefix}-b0-parent"
        replan_id = f"v1-{prefix}-b0-continuation"
        initial = by_case.get(initial_id, {})
        replan = by_case.get(replan_id, {})
        reasons = sorted(
            {
                str(row.get("reason"))
                for row in (initial, replan)
                if row.get("status") == "rejected" and row.get("reason")
            }
        )
        pairs.append(
            V1SmokeFamilyPair(
                family=family,
                initial_case_id=initial_id,
                replan_case_id=replan_id,
                initial_status=initial.get("status"),
                replan_status=replan.get("status"),
                initial_accepted=initial.get("status") == "accepted",
                replan_accepted=replan.get("status") == "accepted",
                repairs=repairs_by_case.get(initial_id, 0)
                + repairs_by_case.get(replan_id, 0),
                reasons=reasons,
            )
        )
    reasons: list[str] = []
    if any(case_id not in by_case for case_id in V1_SMOKE_CASE_IDS):
        reasons.append("incomplete_smoke_sample")
    for pair in pairs:
        family_accepted = int(pair.initial_accepted) + int(pair.replan_accepted)
        if family_accepted == 0:
            reasons.append(f"zero_accepted:{pair.family}")
    if int(metrics.get("uncertain_requests") or 0) > 0:
        reasons.append("unresolved_uncertain")
    profile_names = sorted(
        {
            name
            for names in getattr(config, "routes", {}).values()
            for name in names
        }
    )
    selected_profile = (
        config.providers.get(profile_names[0]) if profile_names else None
    )
    from qwen_sg.v1_prompts import PROMPT_VERSION

    return V1SmokeReport(
        run_id=run_id,
        model=getattr(selected_profile, "model", None),
        profile=profile_names[0] if len(profile_names) == 1 else ",".join(profile_names),
        prompt_version=PROMPT_VERSION,
        pairs=pairs,
        accepted=int(metrics.get("accepted") or 0),
        rejected=int(metrics.get("rejected") or 0),
        total=len(by_case),
        first_attempt_accepted=int(metrics.get("first_attempt_accepted") or 0),
        accepted_after_repair=int(metrics.get("accepted_after_repair") or 0),
        repairs=int(metrics.get("repair_count") or 0),
        uncertain_requests=int(metrics.get("uncertain_requests") or 0),
        cost_usd=str(metrics.get("cost_usd") or "0"),
        tokens=int(metrics.get("tokens") or 0),
        cost_estimated=bool(metrics.get("cost_estimated")),
        passed=not reasons,
        reasons=reasons,
        diagnostic_summary=dict(metrics.get("diagnostic_summary") or {}),
    )


__all__ = [
    "SMOKE_FAMILIES",
    "V1_SMOKE_CASE_IDS",
    "V1SmokeFamilyPair",
    "V1SmokeReport",
    "build_smoke_report",
    "select_smoke_scenarios",
]
