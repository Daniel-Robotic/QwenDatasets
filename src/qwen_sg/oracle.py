from __future__ import annotations

from typing import Literal

from pydantic import Field

from qwen_sg.engine import Trace
from qwen_sg.models import StrictModel


class Expected(StrictModel):
    terminal: Literal["completed", "replan_required", "operator_required"]
    order: list[str] = Field(default_factory=list)
    first_planner: str | None = None
    pauses: int | None = None
    holding: str | None = None


class Verdict(StrictModel):
    passed: bool
    errors: list[str] = Field(default_factory=list)
    actual_terminal: str
    actual_order: list[str] = Field(default_factory=list)
    actual_first_planner: str | None = None
    actual_pauses: int = 0
    actual_holding: str | None = None
    expected_terminal: str | None = None
    expected_order: list[str] = Field(default_factory=list)
    family: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"
    checks: dict[str, bool] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.passed

    @property
    def accepted(self) -> bool:
        return self.passed


def check(trace: Trace, expected: Expected) -> Verdict:
    errors: list[str] = []
    if trace.terminal != expected.terminal:
        errors.append(
            f"terminal: expected {expected.terminal}, got {trace.terminal}"
        )
    if trace.order != expected.order:
        errors.append(f"order: expected {expected.order}, got {trace.order}")
    if expected.first_planner is not None and trace.first_planner != expected.first_planner:
        errors.append(
            f"first_planner: expected {expected.first_planner}, got {trace.first_planner}"
        )
    if expected.pauses is not None and trace.pauses != expected.pauses:
        errors.append(f"pauses: expected {expected.pauses}, got {trace.pauses}")
    actual_holding = trace.final_state.holding
    if expected.holding is not None and actual_holding != expected.holding:
        errors.append(f"holding: expected {expected.holding}, got {actual_holding}")
    return Verdict(
        passed=not errors,
        errors=errors,
        actual_terminal=trace.terminal,
        actual_order=list(trace.order),
        actual_first_planner=trace.first_planner,
        actual_pauses=trace.pauses,
        actual_holding=actual_holding,
        expected_terminal=expected.terminal,
        expected_order=list(expected.order),
    )


def __getattr__(name: str):
    if name in {"Recipe", "check_assembly"}:
        from qwen_sg import assembly

        return getattr(assembly, name)
    raise AttributeError(name)
