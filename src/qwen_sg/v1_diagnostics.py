"""Structured, redacted diagnostics for v1 cases and attempts.

Each validator violation is stored as its own additive record with stage,
attempt, path and public message.  Summary counts are deduplicated per
(case, stage, attempt, code) while every individual record remains available
for inspection.  No API keys or authorization headers are retained.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from pydantic import Field

from qwen_sg.llm.base import redact_secrets
from qwen_sg.models import StrictModel

_SECRET_FIELD_RE = re.compile(
    r"(?i)\b(api[_-]?key|authorization|password|passwd|secret|token)\b"
    r"\s*[:=]\s*[^\s,;]+"
)


class V1Diagnostic(StrictModel):
    case_id: str
    family: str
    stage: str
    attempt: int = Field(ge=1)
    artifact: str
    code: str
    path: list[str | int] = Field(default_factory=list)
    message: str
    node_id: str | None = None
    edge_index: int | None = None


def sanitize_diagnostic_text(value: Any) -> str:
    text = redact_secrets(str(value))
    return _SECRET_FIELD_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)


def _safe_path(path: Iterable[Any] | None) -> list[str | int]:
    out: list[str | int] = []
    for item in path or []:
        if isinstance(item, bool):
            out.append(str(item))
        elif isinstance(item, (int, str)):
            out.append(item)
        else:
            out.append(str(item))
    return out


def graph_report_diagnostics(
    *,
    case_id: str,
    family: str,
    stage: str,
    attempt: int,
    report: Any,
    artifact: str = "graph_static",
) -> list[V1Diagnostic]:
    records: list[V1Diagnostic] = []
    for issue in getattr(report, "issues", []) or []:
        records.append(
            V1Diagnostic(
                case_id=case_id,
                family=family,
                stage=stage,
                attempt=max(1, int(attempt)),
                artifact=artifact,
                code=str(issue.code),
                path=_safe_path(issue.path),
                message=sanitize_diagnostic_text(issue.message),
                node_id=issue.node_id,
                edge_index=issue.edge_index,
            )
        )
    return records


def check_result_diagnostics(
    *,
    case_id: str,
    family: str,
    stage: str,
    attempt: int,
    artifact: str,
    issues: Iterable[dict[str, Any]],
) -> list[V1Diagnostic]:
    records: list[V1Diagnostic] = []
    for index, issue in enumerate(issues or []):
        records.append(
            V1Diagnostic(
                case_id=case_id,
                family=family,
                stage=stage,
                attempt=max(1, int(attempt)),
                artifact=artifact,
                code=str(issue.get("code") or "validator_issue"),
                path=_safe_path(issue.get("path", [index])),
                message=sanitize_diagnostic_text(
                    issue.get("message") or issue.get("evidence") or "validator issue"
                ),
                node_id=issue.get("node_id"),
                edge_index=issue.get("edge_index"),
            )
        )
    return records


def diagnostic_details(
    records: list[dict[str, Any]],
    *,
    known_attempts: dict[tuple[str, str], list[int]] | None = None,
) -> list[dict[str, Any]]:
    attempts_by_case_stage: dict[tuple[str, str], list[int]] = defaultdict(list)
    for key, values in (known_attempts or {}).items():
        for value in values:
            if int(value) not in attempts_by_case_stage[key]:
                attempts_by_case_stage[key].append(int(value))
    for record in records:
        key = (str(record["case_id"]), str(record["stage"]))
        attempt = int(record["attempt"])
        if attempt not in attempts_by_case_stage[key]:
            attempts_by_case_stage[key].append(attempt)
    for values in attempts_by_case_stage.values():
        values.sort()
    details: list[dict[str, Any]] = []
    for record in sorted(
        records,
        key=lambda r: (
            str(r["case_id"]),
            str(r["stage"]),
            int(r["attempt"]),
            int(r.get("diagnostic_index", 0)),
        ),
    ):
        key = (str(record["case_id"]), str(record["stage"]))
        attempts = attempts_by_case_stage[key]
        attempt = int(record["attempt"])
        details.append(
            {
                "case_id": str(record["case_id"]),
                "family": str(record.get("family") or "unknown"),
                "stage": str(record["stage"]),
                "attempt": attempt,
                "version_role": (
                    "only"
                    if len(attempts) == 1
                    else "initial"
                    if attempt == attempts[0]
                    else "final"
                    if attempt == attempts[-1]
                    else "intermediate"
                ),
                "is_initial": attempt == attempts[0],
                "is_final": attempt == attempts[-1],
                "artifact": str(record.get("artifact") or "validator"),
                "code": str(record["code"]),
                "path": list(record.get("path") or []),
                "message": sanitize_diagnostic_text(record.get("message") or ""),
                "node_id": record.get("node_id"),
                "edge_index": record.get("edge_index"),
            }
        )
    return details


def summarize_diagnostics(
    records: list[dict[str, Any]],
    *,
    known_attempts: dict[tuple[str, str], list[int]] | None = None,
) -> dict[str, Any]:
    """Deduplicate codes once per (case, stage, attempt) for summaries.

    Complete detail records remain separate and are never truncated.
    """
    groups: dict[tuple[str, str, int], dict[str, Any]] = {}
    for record in records:
        key = (str(record["case_id"]), str(record["stage"]), int(record["attempt"]))
        group = groups.setdefault(
            key,
            {
                "case_id": key[0],
                "family": str(record.get("family") or "unknown"),
                "stage": key[1],
                "attempt": key[2],
                "codes": set(),
                "records": 0,
            },
        )
        group["codes"].add(str(record["code"]))
        group["records"] += 1
    attempts_by_case_stage: dict[tuple[str, str], list[int]] = defaultdict(list)
    for key, values in (known_attempts or {}).items():
        for value in values:
            if int(value) not in attempts_by_case_stage[key]:
                attempts_by_case_stage[key].append(int(value))
    for case_id, stage, attempt in groups:
        if attempt not in attempts_by_case_stage[(case_id, stage)]:
            attempts_by_case_stage[(case_id, stage)].append(attempt)
    for values in attempts_by_case_stage.values():
        values.sort()
    by_code: dict[str, int] = defaultdict(int)
    by_stage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    final_by_code: dict[str, int] = defaultdict(int)
    initial_by_code: dict[str, int] = defaultdict(int)
    for (case_id, stage, attempt), group in sorted(groups.items()):
        family = group["family"]
        attempts = attempts_by_case_stage[(case_id, stage)]
        for code in sorted(group["codes"]):
            by_code[code] += 1
            by_stage[stage][code] += 1
            by_family[family][code] += 1
            if attempt == attempts[-1]:
                final_by_code[code] += 1
            if attempt == attempts[0]:
                initial_by_code[code] += 1
    return {
        "by_code": dict(sorted(by_code.items())),
        "by_stage": {
            stage: dict(sorted(codes.items()))
            for stage, codes in sorted(by_stage.items())
        },
        "by_family": {
            family: dict(sorted(codes.items()))
            for family, codes in sorted(by_family.items())
        },
        "final_by_code": dict(sorted(final_by_code.items())),
        "initial_by_code": dict(sorted(initial_by_code.items())),
        "case_attempt_groups": len(groups),
        "records": len(records),
    }


__all__ = [
    "V1Diagnostic",
    "check_result_diagnostics",
    "diagnostic_details",
    "graph_report_diagnostics",
    "sanitize_diagnostic_text",
    "summarize_diagnostics",
]
