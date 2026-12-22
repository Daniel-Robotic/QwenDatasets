from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from qwen_sg.models import FactValue, PublicCase, StrictModel
from qwen_sg.predicates import parse_predicate


def canonical_fact(text: str) -> str:
    return parse_predicate(text).canonical()


class Event(StrictModel):
    at: str | int
    set: str | None = None
    value: FactValue | None = None
    signal: Literal["protective_stop"] | None = None
    command_id: str | int | None = None
    revision: int | None = None

    @field_validator("at")
    @classmethod
    def _at(cls, value: str | int) -> str | int:
        if isinstance(value, int) and not isinstance(value, bool):
            if value < 0:
                raise ValueError("event tick must be non-negative")
            return value
        if not isinstance(value, str) or not value.strip():
            raise ValueError("event phase must be a non-empty string or tick")
        return value

    @field_validator("set")
    @classmethod
    def _set(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return canonical_fact(value)

    @model_validator(mode="after")
    def _shape(self) -> Event:
        if self.set is not None and self.value is None:
            raise ValueError("event.set requires event.value")
        if self.set is None and self.value is not None:
            raise ValueError("event.value requires event.set")
        if self.set is None and self.signal is None:
            raise ValueError("event must define set or signal")
        if self.set is not None and self.signal is not None:
            raise ValueError("event cannot define both set and signal")
        return self


class World(StrictModel):
    profile: Literal["handover_v1"] = "handover_v1"
    facts: dict[str, FactValue] = Field(default_factory=dict)

    @field_validator("facts")
    @classmethod
    def _facts(cls, values: dict[str, FactValue]) -> dict[str, FactValue]:
        out: dict[str, FactValue] = {}
        for key, value in values.items():
            out[canonical_fact(key)] = value
        return out

    @classmethod
    def handover_v1(cls, case: PublicCase) -> World:
        facts: dict[str, FactValue] = {}
        for obj in case.objects:
            if obj.type not in {"human", "handover_zone"}:
                facts[f"available({obj.id})"] = True
                facts[f"ptp_allowed({obj.id})"] = True
                facts[f"linear_clear({obj.id})"] = True
                facts[f"detour_allowed({obj.id})"] = False
                facts[f"pose_known({obj.id})"] = True
            elif obj.type == "handover_zone":
                facts[f"ptp_allowed({obj.id})"] = True
        facts["gripper_empty()"] = True
        facts["lift_clear()"] = True
        facts["retreat_clear()"] = True
        return cls(profile="handover_v1", facts=facts)

    def with_facts(self, updates: dict[str, FactValue]) -> World:
        merged: dict[str, FactValue] = dict(self.facts)
        for key, value in updates.items():
            merged[canonical_fact(key)] = value
        return World(profile=self.profile, facts=merged)

    def truth(self, expression: str) -> bool | Literal["unknown"]:
        key = canonical_fact(expression)
        return self.facts.get(key, "unknown")

    def set_fact(self, expression: str, value: FactValue) -> None:
        key = canonical_fact(expression)
        if value is True or value is False or value == "unknown":
            self.facts[key] = value
        else:
            raise ValueError("fact value must be true, false or 'unknown'")
