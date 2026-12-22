"""Public instruction destination resolution for v1.

The destination zone is derived only from the public instruction, the
versioned section progress and the public catalog goals.  It never consults a
candidate answer graph or hidden scenario data.  Ambiguous destinations are
reported as such instead of picking an arbitrary zone by list order.
"""

from __future__ import annotations

import re
from typing import Any

_DESTINATION_PURPOSES = frozenset({"transfer", "lower", "place_part", "handover"})


def _fact_args(fact: str) -> list[str]:
    if "(" not in fact or not fact.endswith(")"):
        return []
    inner = fact[fact.find("(") + 1 : -1]
    return [part.strip() for part in inner.split(",") if part.strip()]


def zone_mentions(instruction: str, zone_ids: set[str]) -> list[str]:
    """Ordered zone mentions with sentence punctuation removed.

    Identifiers are matched whole: ``H1.`` and ``H1,`` mention ``H1`` while
    ``H10`` never matches ``H1``.  Internal dots/dashes remain part of an id.
    """
    if not zone_ids:
        return []
    out: list[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_.-]*", instruction):
        candidates = [token]
        stripped = token.rstrip(".,;:!?")
        if stripped != token:
            candidates.append(stripped)
        for candidate in candidates:
            if candidate in zone_ids:
                if candidate not in out:
                    out.append(candidate)
                break
    return out


def resolve_instruction_destination(public: Any) -> dict[str, Any]:
    """Return ``zone``, ``status`` and candidates for the public destination."""
    zone_ids = {zone.id for zone in public.scene.zones}
    # Continuation progress.remaining is the confirmed current goal and keeps
    # priority over instruction wording.
    progress = getattr(public, "progress", None)
    if progress is not None and progress.remaining:
        progress_zones: list[str] = []
        for fact in progress.remaining:
            for arg in _fact_args(fact):
                if arg in zone_ids and arg not in progress_zones:
                    progress_zones.append(arg)
        if len(progress_zones) == 1:
            return {
                "zone": progress_zones[0],
                "status": "resolved",
                "candidates": [progress_zones[0]],
            }
        if len(progress_zones) > 1:
            candidates = sorted(progress_zones)
            return {"zone": None, "status": "ambiguous", "candidates": candidates}
    explicit = zone_mentions(public.instruction, zone_ids)
    goals = sorted(
        {
            entry[1]
            for entry in public.catalog.goals.values()
            if len(entry) == 3
            and entry[2] in _DESTINATION_PURPOSES
            and entry[1] in zone_ids
        }
    )
    if goals:
        if len(goals) == 1:
            return {"zone": goals[0], "status": "resolved", "candidates": goals}
        goal_set = set(goals)
        explicit_goals = [zone for zone in explicit if zone in goal_set]
        unique_explicit = sorted(set(explicit_goals))
        if len(unique_explicit) == 1:
            return {
                "zone": unique_explicit[0],
                "status": "resolved",
                "candidates": unique_explicit,
            }
        if len(unique_explicit) > 1:
            return {
                "zone": None,
                "status": "ambiguous",
                "candidates": unique_explicit,
            }
        return {"zone": None, "status": "ambiguous", "candidates": goals}
    if explicit:
        return {"zone": explicit[-1], "status": "resolved", "candidates": [explicit[-1]]}
    return {"zone": None, "status": "missing", "candidates": []}


def target_zone_for_instruction(public: Any) -> str | None:
    return resolve_instruction_destination(public)["zone"]


__all__ = [
    "resolve_instruction_destination",
    "target_zone_for_instruction",
    "zone_mentions",
]
