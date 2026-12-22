"""Shared placement-zone semantics for v1 public observations and runtime."""

from __future__ import annotations

from typing import Any, Mapping


def target_zone_accepts_placed_object(
    zone_id: str,
    zone: Mapping[str, Any] | None,
    object_id: str,
    objects: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Whether a zone occupancy is consistent with ``object_id`` placed there.

    ``unknown`` never confirms placement.  An explicitly free zone does.  An
    occupied zone is also consistent when the only object present there is the
    placed object itself (an already-satisfied contrast scene); an occupant
    other than the target keeps the zone unavailable.
    """
    if zone is None:
        return False
    occupied = zone.get("occupied")
    if occupied is False:
        return True
    if occupied is True:
        return not any(
            other_id != object_id and other.get("zone") == zone_id
            for other_id, other in objects.items()
        )
    return False


__all__ = ["target_zone_accepts_placed_object"]
