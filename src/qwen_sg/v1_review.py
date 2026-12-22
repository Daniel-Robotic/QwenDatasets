"""Local review reports for v1 runs (read-only SQLite/non-provider).

The command/function reads stored run rows without modifying SQLite, preview/
or export directories and writes only the report-owned layout:

runs/<run-id>/review.md
runs/<run-id>/cases/<case-id>/{review.md,input.json,answer.json,rationale.txt,
validation.json,graph.svg,traces/<trace-id>.json}

Old saved answers are re-checked locally with the current rules and clearly
marked as a separate revalidation, never as part of the original run.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

from qwen_sg.v1_assurance import (
    ASSURANCE_VERSION,
    branch_applicability,
    required_continuation_events,
    run_closed_traces,
)
from qwen_sg.v1_diagnostics import sanitize_diagnostic_text
from qwen_sg.v1_graph import validate_graph, validate_v1_answer
from qwen_sg.v1_graph_svg import render_graph_svg
from qwen_sg.v1_models import (
    V1Answer,
    V1PublicCase,
    V1Ready,
    parse_v1_answer,
    parse_v1_public,
)
from qwen_sg.v1_planner import (
    generate_rationale_v1,
    validate_rationale_v1_local,
)
from qwen_sg.v1_prompts import PROMPT_VERSION, prompt_set_hash
from qwen_sg.v1_runtime import V1Trace
from qwen_sg.v1_scenarios import V1ClosedEvent, V1Scenario, build_v1_pilot_scenarios
from qwen_sg.v1_reporting import v1_run_metrics
from qwen_sg.v1_smoke import V1_SMOKE_CASE_IDS
from qwen_sg.llm.base import redact_secrets

REVIEW_VERSION = "v1-review-2"
VALIDATION_VERSION = "v1-review-validation-2"
GENERATOR_ID = "qwen_sg.v1_review"
MANIFEST_NAME = ".qwen_sg_review_owned.json"
_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_.-]")


class ReviewError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def safe_component(value: Any) -> str:
    text = str(value or "")
    cleaned = _SAFE_COMPONENT_RE.sub("_", text).strip(".")
    if not cleaned or cleaned in {".", ".."}:
        cleaned = "_" + cleaned
    return cleaned[:180]


def _check_not_symlink(path: Path) -> None:
    try:
        if path.is_symlink():
            raise ReviewError(
                "unsafe_symlink", f"report path component is a symlink: {path}"
            )
    except OSError as exc:
        raise ReviewError("unsafe_report_path", f"cannot inspect path {path}: {exc}") from None


def _safe_path(root: Path, *parts: str) -> Path:
    for part in parts:
        if not part or part in {".", ".."} or "/" in part or "\\" in part:
            raise ReviewError("unsafe_report_path", f"unsafe report path component: {part!r}")
    base = Path(root)
    _check_not_symlink(base)
    candidate = base
    for part in parts:
        candidate = candidate / part
        _check_not_symlink(candidate)
    # Ensure no traversal even after symlink resolution of existing parents.
    base_resolved = base.resolve()
    resolved = candidate.resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        raise ReviewError("unsafe_report_path", f"path escapes report root: {candidate}")
    return candidate


def _ensure_dir(root: Path, *parts: str) -> Path:
    target = _safe_path(root, *parts)
    if target.exists() and not target.is_dir():
        raise ReviewError("unsafe_report_path", f"report path is not a directory: {target}")
    target.mkdir(exist_ok=True)
    _check_not_symlink(target)
    return target


def _redact_obj(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_diagnostic_text(value)
    if isinstance(value, list):
        return [_redact_obj(item) for item in value]
    if isinstance(value, dict):
        return {
            sanitize_diagnostic_text(str(k)): _redact_obj(v)
            for k, v in value.items()
        }
    return value


def _read_owned_files(case_dir: Path) -> set[str] | None:
    """Return explicitly owned relative paths, or None if no manifest exists."""
    manifest_path = _safe_path(case_dir, MANIFEST_NAME)
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ReviewError(
            "unowned_report_file",
            f"invalid ownership manifest {manifest_path}: {type(exc).__name__}",
        ) from None
    if (
        not isinstance(data, dict)
        or data.get("generator") != GENERATOR_ID
        or not isinstance(data.get("files"), list)
    ):
        raise ReviewError(
            "unowned_report_file", f"foreign ownership manifest {manifest_path}"
        )
    owned: set[str] = set()
    for item in data["files"]:
        if not isinstance(item, str) or not item or item.startswith("/"):
            raise ReviewError("unowned_report_file", f"invalid owned path in {manifest_path}")
        rel = Path(item)
        if ".." in rel.parts or rel.is_absolute():
            raise ReviewError("unowned_report_file", f"unsafe owned path in {manifest_path}")
        owned.add(item)
    return owned


def _write_owned_text(case_dir: Path, relative: str, text: str) -> None:
    parts = Path(relative).parts
    if not parts:
        raise ReviewError("unsafe_report_path", "empty relative report path")
    target = _safe_path(case_dir, *parts)
    if target.exists() and not target.is_file():
        raise ReviewError("unowned_report_file", f"report target is not a regular file: {target}")
    if target.is_symlink():
        raise ReviewError("unsafe_symlink", f"report target is a symlink: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    # Re-check parent components after creation.
    _safe_path(case_dir, *parts)
    target.write_text(text, encoding="utf-8")


def _pretty_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _read_db(database_path: Path, run_id: str) -> dict[str, Any]:
    db = Path(database_path)
    if not db.exists():
        raise ReviewError("database_not_found", f"database not found: {db}")
    uri = "file:" + quote(str(db.resolve())) + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=2.0)
    con.row_factory = sqlite3.Row
    try:
        try:
            con.execute("PRAGMA query_only=ON")
        except sqlite3.Error:
            pass
        run_row = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if run_row is None:
            raise ReviewError("run_not_found", f"run not found: {run_id}")
        tables = {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }

        def rows(table: str, order: str) -> list[dict[str, Any]]:
            if table not in tables:
                return []
            return [
                dict(row)
                for row in con.execute(
                    f"SELECT * FROM {table} WHERE run_id=? ORDER BY {order}", (run_id,)
                ).fetchall()
            ]

        return {
            "run": dict(run_row),
            "cases": rows("cases", "case_id"),
            "traces": rows("traces", "case_id, trace_id"),
            "checks": rows("assembly_checks", "case_id, check_id"),
            "attempts": rows("attempts", "case_id, stage, attempt"),
            "reservations": rows("reservations", "reservation_id"),
            "diagnostics": rows("v1_diagnostics", "case_id, stage, attempt, diagnostic_index"),
            "versions": rows("v1_program_versions", "case_id, attempt"),
            "smoke_reports": rows("v1_smoke_reports", "run_id"),
        }
    finally:
        con.close()


def _parse_json(text: Any) -> Any:
    if not isinstance(text, str) or not text:
        return None
    try:
        return json.loads(text)
    except Exception:  # noqa: BLE001
        return None


def _data_source(run_row: dict[str, Any]) -> dict[str, Any]:
    config = _parse_json(run_row.get("config_json")) or {}
    providers = config.get("providers") or {}
    routes = config.get("routes") or {}
    active = sorted({name for names in routes.values() if isinstance(names, list) for name in names})
    drivers = [str((providers.get(name) or {}).get("driver") or "unknown") for name in active]
    if active and all(driver == "offline" for driver in drivers):
        return {
            "kind": "fixtures",
            "label": "локальные детерминированные фикстуры (offline)",
            "profiles": active,
            "models": [],
        }
    if active:
        models = [
            f"{name}:{((providers.get(name) or {}).get('model') or 'unknown')}"
            for name in active
        ]
        return {
            "kind": "api",
            "label": "внешний API: " + ", ".join(
                f"{name} ({(providers.get(name) or {}).get('driver', '?')})" for name in active
            ),
            "profiles": active,
            "models": models,
        }
    return {"kind": "unknown", "label": "источник не указан в конфигурации", "profiles": [], "models": []}


def _historical_metadata(
    row: dict[str, Any] | None,
    run_row: dict[str, Any],
) -> dict[str, Any]:
    """Return only persisted historical metadata; unknown is explicit."""
    config = _parse_json(run_row.get("config_json")) or {}
    meta = _parse_json((row or {}).get("meta_json")) or {}

    def choose(field: str, candidates: list[tuple[str, Any]]) -> tuple[Any, str]:
        for source, value in candidates:
            if isinstance(value, str) and value.strip():
                return value, source
        return "unknown", "unknown"

    fields: dict[str, Any] = {}
    sources: dict[str, str] = {}
    candidates_map = {
        "contract_version": [
            ("case_row", (row or {}).get("contract_version")),
            ("run_row", run_row.get("contract_version")),
            ("run_config", config.get("contract_version")),
        ],
        "profile_version": [
            ("case_row", (row or {}).get("profile_version")),
            ("case_meta", meta.get("profile_version")),
            ("run_row", run_row.get("profile_version")),
            ("run_config", config.get("profile_version")),
        ],
        "profile_hash": [
            ("case_row", (row or {}).get("profile_hash")),
            ("case_meta", meta.get("profile_hash")),
            ("run_row", run_row.get("profile_hash")),
        ],
        "vocabulary": [
            ("case_row", (row or {}).get("vocabulary")),
            ("case_meta", meta.get("vocabulary")),
            ("run_config", config.get("vocabulary")),
        ],
        "rules_version": [
            ("case_row", (row or {}).get("rules_version")),
            ("case_meta", meta.get("rules_version")),
            ("run_config", config.get("preference_rules_version")),
        ],
        "prompt_version": [
            ("case_meta", meta.get("prompt_version")),
            ("run_config", config.get("prompt_version")),
        ],
        "prompt_set_hash": [
            ("case_meta", meta.get("prompt_set_hash")),
            ("run_row_template_hash", run_row.get("template_hash")),
        ],
    }
    for field, candidates in candidates_map.items():
        value, source = choose(field, candidates)
        fields[field] = value
        sources[field] = source
    unknown = sorted(field for field, value in fields.items() if value == "unknown")
    return {
        **fields,
        "unknown_fields": unknown,
        "sources": sources,
    }


def _revalidation_rules_metadata() -> dict[str, Any]:
    return {
        "label": (
            "Текущие правила локальной повторной проверки; не являются "
            "историческими метаданными прогона."
        ),
        "prompt_version": PROMPT_VERSION,
        "prompt_set_hash": prompt_set_hash(),
        "assurance_version": ASSURANCE_VERSION,
    }


def _scenario_for_case(
    row: dict[str, Any],
    public: V1PublicCase | None,
    pilot: dict[str, V1Scenario],
) -> V1Scenario | None:
    case_id = str(row["case_id"])
    if case_id in pilot and public is not None:
        base = pilot[case_id]
        if base.public.mode == public.mode:
            return base.model_copy(update={"public": public})
    if public is None:
        return None
    meta = _parse_json(row.get("meta_json")) or {}
    closed: list[V1ClosedEvent] = []
    for item in meta.get("closed_events") or []:
        try:
            closed.append(V1ClosedEvent.model_validate(item))
        except Exception:  # noqa: BLE001
            continue
    if not closed and public.mode == "replan":
        closed = [
            V1ClosedEvent(
                id="nominal", event="nominal", expected_terminal="success"
            )
        ]
    status = str(row.get("answer_status") or meta.get("expected_status") or "ready")
    if status not in {"ready", "blocked", "clarification_required"}:
        status = "ready"
    return V1Scenario(
        id=case_id,
        group_id=str(row.get("group_id") or case_id),
        episode_id=str(row.get("episode_id") or meta.get("episode_id") or case_id),
        parent_case_id=row.get("parent_case_id"),
        source_trace_id=row.get("source_trace_id"),
        family=str(row.get("family") or "transfer"),
        operation=str(row.get("operation") or "pick_place"),
        status=status,  # type: ignore[arg-type]
        mode=public.mode,
        public=public,
        closed_events=closed,
        meta=meta,
        expected_reason=meta.get("expected_reason"),
        expected_question=meta.get("expected_question"),
    )


def _edge_coverage(answer: V1Ready, traces: list[V1Trace]) -> dict[str, Any]:
    used: dict[int, int] = {}
    for trace in traces:
        for record in trace.records:
            edge = record.chosen_edge
            if isinstance(edge, dict) and isinstance(edge.get("index"), int):
                idx = int(edge["index"])
                if 0 <= idx < len(answer.edges):
                    used[idx] = used.get(idx, 0) + 1
    total = len(answer.edges)
    untested = []
    for idx, edge in enumerate(answer.edges):
        if idx not in used:
            untested.append(
                {
                    "index": idx,
                    "from": edge.from_,
                    "on": edge.on,
                    "to": edge.to,
                    "priority": edge.priority,
                    "when": list(edge.when or []),
                    "max_visits": edge.max_visits,
                }
            )
    return {
        "visited_edges": len(used),
        "total_edges": total,
        "visited_edge_indices": sorted(used),
        "untested_edges": untested,
    }


def _trace_from_payload(payload: dict[str, Any]) -> V1Trace | None:
    data = payload.get("trace")
    if not isinstance(data, dict):
        return None
    try:
        return V1Trace.model_validate(data)
    except Exception:  # noqa: BLE001
        return None


def _revalidate_case(
    row: dict[str, Any],
    public: V1PublicCase | None,
    answer: V1Answer | None,
    rationale: str | None,
    scenario: V1Scenario | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": (
            "Локальная повторная проверка по новым правилам; не является частью "
            "исходного прогона и не меняет его вердикт."
        ),
        "performed": False,
        "static_valid": None,
        "static_issues": [],
        "status_valid": None,
        "traces": [],
        "trace_failures": [],
        "rationale_issues": [],
        "accepted_under_new_rules": False,
        "acceptance_status": "insufficient_evidence",
        "acceptance_evidence": {
            "public_present": public is not None,
            "answer_present": answer is not None,
            "scenario_present": scenario is not None,
            "rationale_present": rationale is not None,
            "required_traces_present": False,
            "required_traces_passed": False,
            "required_events": [],
            "required_tested": 0,
            "required_passed": 0,
        },
        "branch_coverage": {},
        "missing_data": [],
    }
    if public is None:
        result["missing_data"].append("public_input")
    if answer is None:
        result["missing_data"].append("answer")
    if rationale is None:
        result["missing_data"].append("rationale")
    if scenario is None:
        result["missing_data"].append("scenario")
    if answer is None:
        return result
    result["performed"] = True
    if public is not None:
        status_valid = validate_v1_answer(answer, public).valid
        result["status_valid"] = status_valid
    else:
        status_valid = None
        result["status_valid"] = None
    if isinstance(answer, V1Ready) and public is not None:
        report = validate_graph(answer, public)
        result["static_valid"] = report.valid
        result["static_issues"] = [
            {
                "code": issue.code,
                "path": list(issue.path),
                "message": sanitize_diagnostic_text(issue.message),
                "node_id": issue.node_id,
            }
            for issue in report.issues
        ]
    elif isinstance(answer, V1Ready) and public is None:
        result["static_valid"] = None
    else:
        result["static_valid"] = status_valid
    rationale_checked = False
    if rationale is not None and public is not None:
        rationale_issues = validate_rationale_v1_local(rationale, answer, public)
        rationale_checked = True
        result["rationale_issues"] = [
            {
                "code": item.get("code"),
                "evidence": sanitize_diagnostic_text(item.get("evidence")),
                "node_id": item.get("node_id"),
            }
            for item in rationale_issues
        ]
    elif rationale is not None and public is None:
        result["missing_data"].append("rationale_check_without_public")
    traces_executed = False
    required_events: list[str] = []
    required_tested = 0
    required_passed = 0
    if isinstance(answer, V1Ready):
        if public is not None and scenario is not None:
            try:
                traces, failures, hidden = run_closed_traces(scenario, answer, public)
            except Exception as exc:  # noqa: BLE001
                traces, failures, hidden = [], [f"revalidation_error:{type(exc).__name__}:{exc}"], {}
            result["trace_failures"] = list(failures)
            traces_executed = True
            for item in traces:
                payload = _parse_json(item.get("payload_json")) or {}
                assurance = payload.get("assurance") or {}
                result["traces"].append(
                    {
                        "trace_id": item.get("trace_id"),
                        "event": item.get("event"),
                        "passed": bool(item.get("passed")),
                        "terminal": item.get("terminal"),
                        "fired": assurance.get("fired"),
                        "selected_edges": assurance.get("selected_edges") or [],
                        "outcome": assurance.get("outcome") or {},
                    }
                )
            result["branch_coverage"] = (
                (hidden.get("assurance") or {}).get("branch_coverage") or {}
            )
            required_events = list(
                (hidden.get("assurance") or {}).get("required_events") or []
            )
            coverage = result["branch_coverage"]
            required_tested = int(coverage.get("tested_required") or 0)
            required_passed = int(coverage.get("passed_required") or 0)
            if not traces:
                result["missing_data"].append("required_traces")
            if required_events and required_tested < len(required_events):
                result["missing_data"].append("required_traces_not_tested")
            if required_events and required_passed < len(required_events):
                result["missing_data"].append("required_traces_not_passed")
        else:
            result["missing_data"].append("closed_traces_source")
    result["acceptance_evidence"].update(
        {
            "required_traces_present": bool(traces_executed and required_events),
            "required_traces_passed": bool(
                traces_executed
                and required_events
                and required_tested == len(required_events)
                and required_passed == len(required_events)
            ),
            "required_events": required_events,
            "required_tested": required_tested,
            "required_passed": required_passed,
        }
    )
    ready = isinstance(answer, V1Ready)
    evidence_ok = (
        not result["missing_data"]
        and public is not None
        and scenario is not None
        and rationale is not None
        and rationale_checked
        and status_valid is True
        and not result["trace_failures"]
        and not result["rationale_issues"]
        and (
            not ready
            or (
                result["static_valid"] is True
                and traces_executed
                and bool(required_events)
                and required_tested == len(required_events)
                and required_passed == len(required_events)
            )
        )
    )
    result["accepted_under_new_rules"] = bool(evidence_ok)
    result["acceptance_status"] = (
        "accepted" if evidence_ok
        else "rejected" if (
            (result["status_valid"] is False)
            or (result["static_valid"] is False)
            or bool(result["trace_failures"])
            or bool(result["rationale_issues"])
        )
        else "insufficient_evidence"
    )
    return result

def _case_markdown(case: dict[str, Any]) -> str:
    row = case["row"]
    public = case["public"]
    answer = case["answer"]
    validation = case["validation"]
    case_id = row["case_id"]
    lines: list[str] = [f"# Случай `{case_id}`", ""]
    lines.extend(
        [
            f"- Семейство: `{row.get('family') or 'unknown'}`, режим: "
            f"`{(public.mode if public else row.get('mode')) or 'unknown'}`.",
            f"- Исходный вердикт прогона: **{row.get('status') or 'unknown'}**"
            + (f", причина: `{row.get('reason')}`" if row.get("reason") else ".")
            + f" (статус ответа: `{row.get('answer_status') or 'нет'}`).",
            "",
            "## Что попросили",
            "",
        ]
    )
    if public is not None:
        lines.append(public.instruction)
        lines.append("")
    else:
        lines.append("Публичный вход отсутствует в сохранённых данных.")
        lines.append("")
    lines.extend(["## Что уже произошло", ""])
    if public is not None:
        if public.mode == "replan" and public.progress is not None:
            progress = public.progress
            lines.append(f"- Исходная цель: `{progress.original_goal}`.")
            lines.append(
                f"- Подтверждённое удержание: `{progress.holding}`; остановка подтверждена: "
                f"`{progress.stop_confirmed}`."
            )
            if progress.completed:
                lines.append(
                    "- Сохранённые подтверждённые эффекты: "
                    + ", ".join(f"`{fact}`" for fact in progress.completed)
                    + "."
                )
            if progress.changes:
                lines.append(
                    "- Подтверждённые изменения: "
                    + "; ".join(
                        f"`{change.type}`: `{change.from_}` → `{change.to}` "
                        f"(источник: {change.source})"
                        for change in progress.changes
                    )
                    + "."
                )
            if progress.attempts:
                lines.append(
                    "- Прошлые попытки: "
                    + "; ".join(
                        f"`{attempt.action}` → `{attempt.target}`: {attempt.outcome}"
                        + (f" ({attempt.reason})" if attempt.reason else "")
                        for attempt in progress.attempts[-6:]
                    )
                    + "."
                )
            if progress.exhausted:
                lines.append(
                    "- Исчерпанные способы: "
                    + ", ".join(
                        f"`{item.action}`/`{item.target}` ({item.method or item.planner or '?'})"
                        for item in progress.exhausted
                    )
                    + "."
                )
        else:
            lines.append(
                "- Начальная сцена: "
                + ", ".join(
                    f"`{obj.id}` ({obj.type}, зона `{obj.zone}`)"
                    for obj in public.scene.objects
                )
                + "."
            )
            lines.append(
                "- Зоны: "
                + ", ".join(
                    f"`{zone.id}` (занята: {zone.occupied})" for zone in public.scene.zones
                )
                + "."
            )
            lines.append(
                f"- Робот: состояние `{public.robot.state}`, удержание "
                f"`{public.robot.holding}`, активный инструмент "
                f"`{public.robot.active_tool}`, движение разрешено: "
                f"`{public.robot.motion_permitted}`."
            )
        lines.append(
            "- Инструменты: "
            + (
                ", ".join(
                    f"`{tool.id}` (доступен: {tool.available}, установлен: "
                    f"{tool.installed}, возможности: {', '.join(tool.capabilities)})"
                    for tool in public.tools
                )
                or "нет"
            )
            + "."
        )
        lines.append("")
    else:
        lines.append("Публичный вход недоступен.")
        lines.append("")
    lines.extend(["## Что осталось", ""])
    if public is not None and public.progress is not None:
        progress = public.progress
        lines.append(
            "- Остаток цели: "
            + (", ".join(f"`{fact}`" for fact in progress.remaining) or "не указан")
            + f"; перепланирований осталось: {progress.remaining_replans}."
        )
    elif public is not None:
        from qwen_sg.v1_assurance import expected_goal_facts

        facts = expected_goal_facts(public)
        lines.append(
            "- Ожидаемая цель по публичному входу и каталогу: "
            + (", ".join(f"`{fact}`" for fact in facts) or "не выведена явно")
            + "."
        )
    else:
        lines.append("- Нет данных для определения остатка цели.")
    if answer is not None and isinstance(answer, V1Ready):
        success_results = [
            node.result for node in answer.nodes if node.type == "success"
        ]
        if success_results:
            lines.append(
                "- Заявленный автором графа результат success: "
                + ", ".join(f"`{fact}`" for fact in success_results)
                + "."
            )
    lines.append("")
    lines.extend(["## Почему выбраны эти действия", ""])
    route = case["route_text"]
    if route:
        lines.append(f"- Фактический маршрут симуляции: `{route}`.")
    else:
        lines.append("- Трасса симуляции отсутствует; маршрут не определён.")
    if case["alternative_routes"]:
        lines.append(
            "- Альтернативные ветви в графе: " + "; ".join(case["alternative_routes"]) + "."
        )
        lines.append(
            "- Выбранный маршрут и запасная ветвь показаны раздельно: выбранные рёбра "
            "отмечены в `graph.svg` жирной линией и подписью «МАРШРУТ», остальные "
            "ветви — тонкими линиями."
        )
    else:
        lines.append("- Альтернативные маршруты в графе не выделяются.")
    if answer is not None and isinstance(answer, V1Ready):
        if not any(node.type == "motion" for node in answer.nodes):
            lines.append(
                "- В графе нет узлов движения: маршрут и планировщик не выбираются; "
                "действия определяются операциями и наблюдениями."
            )
        if public is not None and public.catalog.mark_points:
            lines.append(
                "- Точка отметки задана символической ссылкой профиля "
                + ", ".join(
                    f"`{point.id}` (деталь `{point.detail}`, точка `{point.point}`, "
                    f"система `{point.frame}`)"
                    for point in public.catalog.mark_points
                )
                + "; координаты и физическая траектория не проверяются."
            )
        elif public is not None and (
            "mark_point" in public.catalog.actions
        ):
            lines.append(
                "- Профиль задаёт абстрактную операцию отметки без координат; "
                "физическая траектория не проверяется."
            )
    if case["rationale"] is not None:
        lines.append(
            "- Обоснование — отдельный текст, созданный отдельным запросом после "
            "проверки графа (не часть графа и не скрытая трасса):"
        )
        lines.append("")
        lines.append("> " + case["rationale"].replace("\n", "\n> "))
        if validation["revalidation"]["rationale_issues"]:
            lines.append("")
            lines.append(
                "- Замечания к утверждениям обоснования (локальная проверка): "
                + "; ".join(
                    f"`{item.get('code')}`: {item.get('evidence')}"
                    for item in validation["revalidation"]["rationale_issues"]
                )
                + "."
            )
    else:
        lines.append("- Сохранённое обоснование отсутствует.")
    lines.append("")
    lines.extend(["## Что проверили", ""])
    lines.append(
        f"- Исходные проверки прогона: {case['original_checks_summary']}."
    )
    lines.append(
        f"- Покрытие исходной трассы: {validation['coverage']['original']['visited_edges']} "
        f"из {validation['coverage']['original']['total_edges']} уникальных записей `edges`."
    )
    if validation.get("stages"):
        lines.append(
            "- Диагностика этапов/проверок: "
            + "; ".join(
                f"`{item.get('stage')}` попытка {item.get('attempt')}: "
                f"`{item.get('code')}` {item.get('path')}: {item.get('message')}"
                for item in validation["stages"]
            )
            + "."
        )
    if validation["original_run"]["traces"]:
        lines.append(
            "- Сохранённые трассы: "
            + ", ".join(
                f"`{item['trace_id']}` ({item['event']}): {item['terminal']}, "
                f"{'пройдено' if item['passed'] else 'не пройдено'}"
                + (
                    f" — {item['divergence']}"
                    if item.get("divergence")
                    else ""
                )
                for item in validation["original_run"]["traces"]
            )
            + "."
        )
    else:
        lines.append("- Сохранённые трассы отсутствуют (этап отклонения до трасс).")
    historical = case.get("historical_versions") or {}
    rules = case.get("revalidation_rules") or {}
    lines.append(
        "- Исторические метаданные случая: "
        f"prompt_version=`{historical.get('prompt_version', 'unknown')}`, "
        f"prompt_set_hash=`{historical.get('prompt_set_hash', 'unknown')}`, "
        f"профиль=`{historical.get('profile_version', 'unknown')}`, "
        f"словарь=`{historical.get('vocabulary', 'unknown')}`"
        + (
            "; неизвестные поля: "
            + ", ".join(
                f"`{item}`" for item in historical.get("unknown_fields", [])
            )
            if historical.get("unknown_fields")
            else ""
        )
        + "."
    )
    lines.append(
        "- Правила локальной повторной проверки: "
        f"prompt_version=`{rules.get('prompt_version')}`, "
        f"prompt_set_hash=`{rules.get('prompt_set_hash')}`, "
        f"assurance=`{rules.get('assurance_version')}` (отличаются от исторических)."
    )
    lines.append(
        "- Ограничения: проверка символическая, без ROS и реального оборудования; "
        "`physical_feasibility=not_evaluated`."
    )
    lines.append("")
    missing = validation.get("missing_data") or []
    if missing:
        lines.append(
            "- Отсутствующие данные в сохранённом случае: "
            + ", ".join(f"`{item}`" for item in missing)
            + "."
        )
        lines.append("")
    reval = validation["revalidation"]
    lines.extend(["## Локальная повторная проверка (не часть исходного прогона)", ""])
    if not reval.get("performed"):
        lines.append(
            "- Не выполнялась: отсутствуют структурированный ответ или публичный вход "
            "(" + ", ".join(f"`{item}`" for item in reval.get("missing_data") or ["данные"]) + ")."
        )
    else:
        lines.append(
            "- Статическая проверка графа: "
            + ("пройдена" if reval.get("static_valid") else "не пройдена")
            + "."
        )
        if reval.get("static_issues"):
            lines.append(
                "- Нарушения: "
                + "; ".join(
                    f"`{item['code']}` ({item['path']}): {item['message']}"
                    for item in reval["static_issues"]
                )
                + "."
            )
        traces = reval.get("traces") or []
        if traces:
            lines.append(
                "- Испытания новых правил: "
                + "; ".join(
                    f"`{item['event']}` → {item['terminal']} (ожидался "
                    f"{item['outcome'].get('expected')}): "
                    f"{'ок' if item['passed'] else 'расхождение: ' + str(item['outcome'].get('divergence'))}"
                    for item in traces
                )
                + "."
            )
        if reval.get("trace_failures"):
            lines.append(
                "- Неуспешные/непроверенные ветви: "
                + ", ".join(f"`{item}`" for item in reval["trace_failures"])
                + "."
            )
        if reval.get("rationale_issues"):
            lines.append(
                "- Замечания к обоснованию перечислены выше."
            )
        if reval.get("missing_data"):
            lines.append(
                "- Недостающие доказательства для приёмки: "
                + ", ".join(f"`{item}`" for item in reval["missing_data"])
                + "."
            )
        status = reval.get("acceptance_status")
        if status == "accepted":
            verdict = "принят бы"
        elif status == "rejected":
            verdict = "отклонён бы"
        else:
            verdict = "приёмка не подтверждена: недостаточно доказательств"
        lines.append(
            f"- Итог новой локальной проверки: {verdict}. "
            "Исходный вердикт прогона и SQLite не изменяются."
        )
    lines.append("")
    lines.extend(["## Что может пойти не так / непроверенные ветви", ""])
    untested = validation["coverage"]["original"]["untested_edges"]
    if untested:
        lines.append(
            f"- Не пройдено по сохранённым трассам рёбер: {len(untested)}. "
            "Полный список: "
            + "; ".join(
                f"`{edge['from']} --{edge['on']}--> {edge['to']}`"
                + (f" при {', '.join(edge['when'])}" if edge.get("when") else "")
                for edge in untested
            )
            + "."
        )
    else:
        lines.append("- Все записи `edges` покрыты сохранёнными трассами.")
    branch = reval.get("branch_coverage") or {}
    if branch:
        reasons = branch.get("inapplicability_reasons") or {}
        lines.append(
            f"- Обязательные аварийные ветви (новая проверка): проверено "
            f"{branch.get('passed_required', 0)} из {branch.get('required', 0)}; "
            f"непроверенные: {', '.join(branch.get('untested') or []) or 'нет'}."
        )
        if reasons:
            lines.append(
                "- Неприменимые ветви и основания: "
                + "; ".join(
                    f"`{name}`: {reason}" for name, reason in sorted(reasons.items())
                )
                + "."
            )
        else:
            lines.append("- Неприменимых ветвей нет.")
    else:
        lines.append(
            "- Доказанно неприменимые аварийные ветви не вычислены: нет полной "
            "закрытой трассы/графа для повторной проверки."
        )
    lines.append(
        "- Успех не означает физическую выполнимость; при отсутствии данных "
        "граф/трассы не создаются."
    )
    lines.append("")
    lines.extend(["## Файлы случая", ""])
    for name, present in case["files_present"].items():
        lines.append(
            f"- `{name}`: {'сохранён' if present else 'отсутствует (данных нет)'}."
        )
    lines.append(
        f"- `traces/`: {len(validation['original_run']['traces'])} сохранённых файлов трасс."
    )
    return "\n".join(lines) + "\n"


def _run_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Обзор прогона `{report['run_id']}`", ""]
    lines.extend(
        [
            f"- Статус прогона: **{report['status']}**"
            + (
                f", ошибка: `{report['error_class']}`: {report['error_message']}"
                if report.get("error_class")
                else "."
            ),
            f"- Источник данных: {report['source']['label']}.",
            f"- Исторические метаданные прогона: контракт "
            f"`{report.get('contract_version') or 'unknown'}`, профиль "
            f"`{report.get('profile_version') or 'unknown'}`, профиль-хеш "
            f"`{((report.get('historical_metadata') or {}).get('profile_hash')) or 'unknown'}`, "
            f"промпты `{report.get('prompt_version') or 'unknown'}`, хеш промптов "
            f"`{report.get('prompt_set_hash') or 'unknown'}`"
            + (
                " (не сохранено в исходных данных: "
                + ", ".join(
                    f"`{item}`"
                    for item in (report.get("historical_metadata") or {}).get("unknown_fields", [])
                )
                + ")"
                if (report.get("historical_metadata") or {}).get("unknown_fields")
                else ""
            )
            + ".",
            f"- Локальная повторная проверка выполняется текущими правилами "
            f"`{(report.get('revalidation_rules') or {}).get('prompt_version')}` "
            f"(хеш `{(report.get('revalidation_rules') or {}).get('prompt_set_hash')}`); "
            "это не исторические метаданные прогона.",
            f"- Обработано случаев: {report['processed_cases']}; принято: "
            f"{report['accepted']}; отклонено: {report['rejected']}; "
            f"незавершённых: {len(report['unfinished_cases'])}.",
            f"- Стоимость по учёту генератора: `{report['cost_usd']}` USD, токенов: "
            f"{report['tokens']} (стоимость оценена: {report['cost_estimated']}); "
            f"неопределённых запросов: {report['uncertain_requests']}; "
            f"разрешённых неопределённых: "
            f"{report.get('uncertain_resolved_requests', 0)}.",
            f"- Уникальных задач: `{report.get('unique_tasks', 0)}`; "
            f"стоимость на принятый случай: "
            f"`{report.get('cost_per_accepted_case')}`; стоимость на уникальную "
            f"задачу: `{report.get('cost_per_unique_task')}`.",
            f"- Исполненное покрытие: "
            f"`{(report.get('executed_coverage') or {}).get('executed_pair_count', 0)}` "
            f"пар; разделение результатов: "
            f"`{(report.get('results_separation') or {}).get('fixture_results', 'unknown')}/"
            f"{(report.get('results_separation') or {}).get('external_generation', 'unknown')}/"
            f"{(report.get('results_separation') or {}).get('qwen_evaluation', 'unknown')}`.",
            "- Отчёт создан локально без вызовов API и без изменения SQLite, "
            "`preview/` и обучающего экспорта.",
            "",
            "## Приёмка по семействам",
            "",
            "| Семейство | Всего | Принято | Отклонено | Причины отказов |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for family, info in sorted(report["families"].items()):
        reasons = ", ".join(f"`{reason}`" for reason in info["reasons"]) or "—"
        lines.append(
            f"| `{family}` | {info['total']} | {info['accepted']} | "
            f"{info['rejected']} | {reasons} |"
        )
    lines.extend(
        [
            "",
            "## Воспроизведённые пары и подготовленные продолжения",
            "",
            f"- Полных принятых пар (родитель принят и переход воспроизведён): "
            f"{report['complete_pairs']}.",
            f"- Отдельных подготовленных продолжений (принятых без принятого родителя): "
            f"{report['prepared_continuations']}.",
        ]
    )
    if report["pair_details"]:
        lines.append("- Детали: " + "; ".join(report["pair_details"]) + ".")
    lines.extend(["", "## Обработанные случаи", ""])
    for item in report["cases"]:
        lines.append(
            f"- [`{item['case_id']}`]({item['link']}) — {item['family']}, "
            f"{item['mode']}: **{item['status']}**"
            + (f" (`{item['reason']}`)" if item.get("reason") else "")
            + f"; источник: {report['source']['label']}."
        )
    if report["unfinished_cases"]:
        lines.extend(["", "## Незавершённые случаи", ""])
        for case_id in report["unfinished_cases"]:
            lines.append(f"- `{case_id}` — нет итоговой записи в БД.")
    lines.extend(["", "## Причины отказов", ""])
    if report["rejection_reasons"]:
        for reason, count in sorted(report["rejection_reasons"].items()):
            lines.append(f"- `{reason}`: {count}.")
    else:
        lines.append("- Отклонённых случаев нет.")
    lines.extend(
        [
            "",
            "## Локальная повторная проверка старых ответов",
            "",
            "Локальная повторная проверка. Исходный вердикт прогона сохранён. Ниже — отдельная локальная проверка "
            "сохранённых ответов по новым правилам; она не приписывает новые испытания "
            "исходному прогону и не меняет БД.",
            "",
            f"- Проверено ответов: {report['revalidation']['checked']}.",
            f"- Приняты исходно: {report['revalidation']['originally_accepted']}; "
            f"из них проходят новые правила: "
            f"{report['revalidation']['accepted_still_ok']}.",
            f"- Приняты исходно, но не подтверждены новыми правилами: "
            f"{len(report['revalidation']['accepted_now_flagged'])}.",
            *[
                f"  - `{case_id}`: {reason}"
                for case_id, reason in report["revalidation"]["accepted_now_flagged"]
            ],
            "",
            "## Ограничения",
            "",
            "- Все проверки символические; физическая выполнимость не оценивалась "
            "(`physical_feasibility=not_evaluated`).",
            "- Закрытые трассы и служебные поля не отправляются модели и не входят "
            "в обучающие сообщения; отчёт хранится отдельно от экспорта.",
            "- Идентификаторы случаев и пути ограничены каталогом прогона; "
            "секреты в тексте отчёта редактируются.",
        ]
    )
    return "\n".join(lines) + "\n"


def build_review_report(
    run_id: str,
    database_path: Path | str,
    *,
    runs_root: Path | str | None = None,
) -> dict[str, Any]:
    db = Path(database_path)
    data = _read_db(db, run_id)
    run_row = data["run"]
    root = Path(runs_root) if runs_root is not None else db.resolve().parent
    source = _data_source(run_row)
    config = _parse_json(run_row.get("config_json")) or {}
    seed = int(run_row.get("seed") or config.get("seed") or 42)
    pilot = {item.id: item for item in build_v1_pilot_scenarios(seed)}
    traces_by_case: dict[str, list[dict[str, Any]]] = {}
    for row in data["traces"]:
        traces_by_case.setdefault(str(row["case_id"]), []).append(row)
    checks_by_case: dict[str, list[dict[str, Any]]] = {}
    for row in data["checks"]:
        checks_by_case.setdefault(str(row["case_id"]), []).append(row)
    diag_by_case: dict[str, list[dict[str, Any]]] = {}
    for row in data["diagnostics"]:
        diag_by_case.setdefault(str(row["case_id"]), []).append(row)
    versions_by_case: dict[str, list[dict[str, Any]]] = {}
    for row in data["versions"]:
        versions_by_case.setdefault(str(row["case_id"]), []).append(row)

    metrics = v1_run_metrics(
        cases=data["cases"],
        attempts=data["attempts"],
        reservations=data["reservations"],
        diagnostics=data["diagnostics"],
        versions=data["versions"],
        run_row=run_row,
        traces=data["traces"],
    )
    max_attempts: dict[tuple[str, str], int] = {}
    for attempt in data["attempts"]:
        key = (str(attempt.get("case_id")), str(attempt.get("stage")))
        max_attempts[key] = max(max_attempts.get(key, 0), int(attempt.get("attempt") or 0))
    for version in data["versions"]:
        key = (str(version.get("case_id")), "program")
        max_attempts[key] = max(max_attempts.get(key, 0), int(version.get("attempt") or 0))

    if root.exists() and root.is_symlink():
        raise ReviewError("unsafe_symlink", f"runs root is a symlink: {root}")
    root.mkdir(parents=True, exist_ok=True)
    safe_run_id = safe_component(_redact_obj(str(run_id)))
    run_dir = _ensure_dir(root, safe_run_id)
    cases_root = _ensure_dir(run_dir, "cases")
    review_path = _safe_path(run_dir, "review.md")
    run_owned = _read_owned_files(run_dir)
    run_owned_set = run_owned or set()
    if review_path.exists() or review_path.is_symlink():
        if run_owned is None or "review.md" not in run_owned_set:
            raise ReviewError(
                "unowned_report_file",
                f"refusing to overwrite unowned run report {review_path}",
            )
    case_results: list[dict[str, Any]] = []
    prepared = 0
    complete = 0
    accepted_by_id = {
        str(row["case_id"]): row for row in data["cases"] if row.get("status") == "accepted"
    }
    all_by_id = {str(row["case_id"]): row for row in data["cases"]}
    for child in data["cases"]:
        if child.get("parent_case_id"):
            if str(child["case_id"]) not in accepted_by_id:
                continue
            if child["parent_case_id"] in accepted_by_id:
                meta = _parse_json(child.get("meta_json")) or {}
                if meta.get("pair_status") == "prepared_continuation":
                    prepared += 1
                else:
                    complete += 1
            else:
                prepared += 1

    for row in data["cases"]:
        case_id = str(row["case_id"])
        public_raw = _parse_json(row.get("public_json"))
        public: V1PublicCase | None = None
        if isinstance(public_raw, dict):
            try:
                public = parse_v1_public(public_raw)
            except Exception:  # noqa: BLE001
                public = None
        answer_raw_text = row.get("answer_json")
        answer_value = _parse_json(answer_raw_text)
        answer: V1Answer | None = None
        if isinstance(answer_value, dict):
            try:
                answer = parse_v1_answer(answer_raw_text)
            except Exception:  # noqa: BLE001
                answer = None
        rationale = row.get("rationale") if isinstance(row.get("rationale"), str) else None
        stored_traces: list[dict[str, Any]] = []
        parsed_traces: list[V1Trace] = []
        for trace_row in traces_by_case.get(case_id, []):
            payload = _parse_json(trace_row.get("payload_json")) or {}
            trace_obj = _trace_from_payload(payload)
            if trace_obj is not None:
                parsed_traces.append(trace_obj)
            assurance_payload = payload.get("assurance") or {}
            outcome_payload = assurance_payload.get("outcome") or {}
            stored_traces.append(
                {
                    "trace_id": trace_row.get("trace_id"),
                    "event": payload.get("closed_event") or trace_row.get("trace_id"),
                    "expected_terminal": payload.get("expected_terminal"),
                    "terminal": trace_row.get("terminal"),
                    "passed": bool(trace_row.get("passed")),
                    "divergence": outcome_payload.get("divergence") or payload.get("error"),
                    "fired": assurance_payload.get("fired"),
                    "selected_edges": assurance_payload.get("selected_edges") or [],
                    "payload": payload,
                }
            )
        scenario = _scenario_for_case(row, public, pilot)
        case_meta = _parse_json(row.get("meta_json")) or {}
        historical_versions = _historical_metadata(row, run_row)
        revalidation_rules = _revalidation_rules_metadata()
        revalidation = _revalidate_case(row, public, answer, rationale, scenario)
        validation: dict[str, Any] = {
            "version": VALIDATION_VERSION,
            "run_id": run_id,
            "case_id": case_id,
            "family": row.get("family"),
            "mode": public.mode if public is not None else row.get("mode"),
            "status_original": row.get("status"),
            "reason_original": row.get("reason"),
            "answer_status_original": row.get("answer_status"),
            "data_source": source,
            "versions": {
                "historical": historical_versions,
                "revalidation_rules": revalidation_rules,
            },
            "stages": [
                {
                    "stage": str(item.get("stage")),
                    "attempt": int(item.get("attempt") or 1),
                    "code": str(item.get("code")),
                    "path": _parse_json(item.get("path_json")) or [],
                    "message": sanitize_diagnostic_text(item.get("message")),
                }
                for item in diag_by_case.get(case_id, [])
            ],
            "original_run": {
                "checks": [
                    {
                        "check_id": item.get("check_id"),
                        "passed": bool(item.get("passed")),
                        "payload": _redact_obj(_parse_json(item.get("payload_json")) or {}),
                    }
                    for item in checks_by_case.get(case_id, [])
                ],
                "program_versions": [
                    {
                        "attempt": item.get("attempt"),
                        "variant": item.get("variant"),
                        "status": item.get("status"),
                        "verification": _redact_obj(item.get("verification") or {}),
                        "answer_json_present": bool(item.get("answer_json")),
                        "cost_usd": item.get("cost_usd"),
                        "tokens": item.get("tokens"),
                        "estimate": bool(item.get("estimate")),
                    }
                    for item in versions_by_case.get(case_id, [])
                ],
                "traces": [
                    {
                        "trace_id": item["trace_id"],
                        "event": item["event"],
                        "expected_terminal": item["expected_terminal"],
                        "terminal": item["terminal"],
                        "passed": item["passed"],
                        "divergence": item.get("divergence"),
                        "fired": item.get("fired"),
                        "selected_edges": item.get("selected_edges") or [],
                    }
                    for item in stored_traces
                ],
                "diagnostics": [
                    {
                        "stage": item.get("stage"),
                        "attempt": item.get("attempt"),
                        "code": item.get("code"),
                        "path": _parse_json(item.get("path_json")) or [],
                        "message": sanitize_diagnostic_text(item.get("message")),
                    }
                    for item in diag_by_case.get(case_id, [])
                ],
            },
            "revalidation": revalidation,
            "limitations": [
                "physical_feasibility=not_evaluated",
                "symbolic traces only; no ROS or real robot execution",
                "rationale is a separate post-graph text",
                "old-run revalidation is local and does not alter original verdict or SQLite",
            ],
            "checks_used": [
                "strict_json_schema",
                "static_graph_validation",
                "closed_event_traces_and_branch_coverage",
                "local_rationale_validation",
            ],
            "coverage": {
                "original": _edge_coverage(answer, parsed_traces)
                if isinstance(answer, V1Ready)
                else {
                    "visited_edges": 0,
                    "total_edges": 0,
                    "visited_edge_indices": [],
                    "untested_edges": [],
                }
            },
            "missing_data": sorted(
                {
                    *(
                        ["public_input"]
                        if public is None
                        else []
                    ),
                    *(["answer"] if answer is None else []),
                    *(["rationale"] if rationale is None else []),
                    *(["scenario"] if scenario is None else []),
                    *(["graph"] if not isinstance(answer, V1Ready) else []),
                    *(["saved_traces"] if not stored_traces else []),
                }
            ),
        }
        trace_for_svg: V1Trace | None = None
        for trace_obj in parsed_traces:
            if trace_obj.terminal == "success":
                trace_for_svg = trace_obj
                break
        if trace_for_svg is None and parsed_traces:
            trace_for_svg = parsed_traces[0]
        route_path = (
            list(trace_for_svg.path)
            if trace_for_svg is not None
            else None
        )
        route_text = " → ".join(route_path or [])
        alternative_routes: list[str] = []
        if isinstance(answer, V1Ready):
            motion_nodes = [node for node in answer.nodes if node.type == "motion"]
            transfer_nodes = [
                node for node in motion_nodes
                if getattr(node, "action", None) == "transfer"
            ]
            if len(transfer_nodes) >= 2:
                used_ids = set(route_path or [])
                for node in transfer_nodes:
                    pair = f"{node.pipeline}/{node.planner}"
                    role = "использован" if node.id in used_ids else "не использован в этой трассе"
                    alternative_routes.append(
                        f"`{node.id}` ({pair}, цель `{getattr(node, 'target', '')}`): {role}"
                    )
        safe_case_id = safe_component(_redact_obj(case_id))
        case_dir = _ensure_dir(cases_root, safe_case_id)
        files_present = {
            "review.md": True,
            "input.json": public_raw is not None,
            "answer.json": answer_value is not None,
            "rationale.txt": rationale is not None,
            "validation.json": True,
            "graph.svg": isinstance(answer, V1Ready),
        }
        artifacts: dict[str, str] = {}
        if public_raw is not None:
            artifacts["input.json"] = _pretty_json(_redact_obj(public_raw))
        if answer_value is not None:
            artifacts["answer.json"] = _pretty_json(_redact_obj(answer_value))
        if rationale is not None:
            artifacts["rationale.txt"] = str(_redact_obj(rationale))
        if isinstance(answer, V1Ready):
            svg = render_graph_svg(
                answer,
                trace_for_svg,
                case_id=case_id,
                route_path=route_path,
            )
            artifacts["graph.svg"] = svg
        trace_rel_paths: dict[str, str] = {}
        for item in stored_traces:
            trace_id = safe_component(_redact_obj(item.get("trace_id") or "trace"))
            rel = f"traces/{trace_id}.json"
            if rel in trace_rel_paths:
                raise ReviewError(
                    "duplicate_trace_report_id",
                    f"trace ids collide after sanitization: {trace_rel_paths[rel]!r} and {item.get('trace_id')!r}",
                )
            trace_rel_paths[rel] = str(item.get("trace_id"))
            payload = _redact_obj(item["payload"])
            artifacts[rel] = _pretty_json(
                _redact_obj(
                    {
                        "trace_id": item["trace_id"],
                        "event": item["event"],
                        "expected_terminal": item["expected_terminal"],
                        "terminal": item["terminal"],
                        "passed": item["passed"],
                        "closed_event": payload.get("closed_event") if isinstance(payload, dict) else None,
                        "trace": payload.get("trace") if isinstance(payload, dict) else None,
                        "assurance": payload.get("assurance") if isinstance(payload, dict) else None,
                        "error": payload.get("error") if isinstance(payload, dict) else None,
                    }
                )
            )
        original_checks = validation["original_run"]["checks"]
        if original_checks:
            original_checks_summary = ", ".join(
                f"`{item['check_id']}`={'ok' if item['passed'] else 'fail'}"
                for item in original_checks
            )
        else:
            original_checks_summary = "нет сохранённых проверок"
        artifacts["validation.json"] = _pretty_json(_redact_obj(validation))
        case_context = {
            "row": row,
            "public": public,
            "answer": answer,
            "rationale": rationale,
            "validation": validation,
            "historical_versions": historical_versions,
            "revalidation_rules": revalidation_rules,
            "route_text": route_text,
            "alternative_routes": alternative_routes,
            "original_checks_summary": original_checks_summary,
            "files_present": files_present,
        }
        artifacts["review.md"] = str(
            _redact_obj(_case_markdown(case_context))
        )
        # Explicit ownership: fail before writing if a target is foreign or a
        # symlink; only delete stale files previously owned by this generator.
        owned = _read_owned_files(case_dir)
        owned_set = owned or set()
        for rel in sorted(artifacts):
            target = _safe_path(case_dir, *Path(rel).parts)
            if target.exists() or target.is_symlink():
                if owned is None or rel not in owned_set:
                    raise ReviewError(
                        "unowned_report_file",
                        f"refusing to overwrite unowned file {target}",
                    )
        stale = sorted(owned_set - set(artifacts))
        for rel in stale:
            target = _safe_path(case_dir, *Path(rel).parts)
            if target.is_symlink():
                raise ReviewError("unsafe_symlink", f"stale owned path is symlink: {target}")
            if target.is_file():
                target.unlink()
            elif target.exists():
                raise ReviewError(
                    "unowned_report_file",
                    f"stale owned path is no longer a regular file: {target}",
                )
        _ensure_dir(case_dir, "traces")
        for rel in sorted(artifacts):
            if Path(rel).parent != Path("."):
                _ensure_dir(case_dir, *Path(rel).parent.parts)
            _write_owned_text(case_dir, rel, artifacts[rel])
        manifest_payload = {
            "version": REVIEW_VERSION,
            "generator": GENERATOR_ID,
            "files": sorted(artifacts),
        }
        _write_owned_text(
            case_dir,
            MANIFEST_NAME,
            _pretty_json(_redact_obj(manifest_payload)),
        )
        case_results.append(
            {
                "case_id": case_id,
                "family": row.get("family") or "unknown",
                "mode": public.mode if public is not None else row.get("mode") or "unknown",
                "status": row.get("status") or "unknown",
                "answer_status": row.get("answer_status"),
                "reason": row.get("reason"),
                "link": f"cases/{safe_component(case_id)}/review.md",
                "dir": str(case_dir),
                "files_present": files_present,
                "revalidation_accepted": revalidation.get("accepted_under_new_rules"),
                "revalidation_status": revalidation.get("acceptance_status"),
                "revalidation_failures": {
                    "missing_data": list(revalidation.get("missing_data") or []),
                    "static_issues": list(revalidation.get("static_issues") or []),
                    "trace_failures": list(revalidation.get("trace_failures") or []),
                    "rationale_issues": list(revalidation.get("rationale_issues") or []),
                },
                "revalidation_reason": (
                    "; ".join(
                        [f"missing_data:{item}" for item in revalidation.get("missing_data", [])]
                        + [
                            f"static:{item['code']}:{item.get('message')}"
                            for item in revalidation.get("static_issues", [])
                        ]
                        + [f"trace:{item}" for item in revalidation.get("trace_failures", [])]
                        + [
                            f"rationale:{item['code']}:{item.get('evidence')}"
                            for item in revalidation.get("rationale_issues", [])
                        ]
                    )
                    or None
                ),
            }
        )

    families: dict[str, dict[str, Any]] = {}
    rejection_reasons: Counter[str] = Counter()
    for item in case_results:
        info = families.setdefault(
            item["family"], {"total": 0, "accepted": 0, "rejected": 0, "reasons": set()}
        )
        info["total"] += 1
        if item["status"] == "accepted":
            info["accepted"] += 1
        else:
            info["rejected"] += 1
            if item.get("reason"):
                info["reasons"].add(str(item["reason"]))
                rejection_reasons[str(item["reason"])] += 1
    for info in families.values():
        info["reasons"] = sorted(info["reasons"])
    processed_ids = {item["case_id"] for item in case_results}
    expected_ids: list[str] = []
    run_mode = str(config.get("run_mode") or "pilot")
    if str(run_row.get("contract_version") or config.get("contract_version")) == "v1":
        if run_mode == "smoke":
            expected_ids = list(V1_SMOKE_CASE_IDS)
        elif processed_ids & set(pilot):
            expected_ids = sorted(pilot)
    unfinished = sorted(set(expected_ids) - processed_ids)
    accepted_case_items = [item for item in case_results if item["status"] == "accepted"]
    originally_accepted = len(accepted_case_items)
    accepted_still_ok = sum(
        1
        for item in accepted_case_items
        if item.get("revalidation_accepted") is True
    )
    flagged = [
        (item["case_id"], item.get("revalidation_reason") or "новая проверка")
        for item in accepted_case_items
        if item.get("revalidation_accepted") is not True
    ]
    pair_details: list[str] = []
    for child in data["cases"]:
        if child.get("parent_case_id"):
            parent = all_by_id.get(str(child["parent_case_id"]))
            pair_details.append(
                f"`{child['case_id']}` ← `{child['parent_case_id']}` "
                f"(родитель: {parent.get('status') if parent else 'нет'}, "
                f"продолжение: {child.get('status')})"
            )
    run_historical = _historical_metadata(None, run_row)
    run_revalidation_rules = _revalidation_rules_metadata()
    report = {
        "version": REVIEW_VERSION,
        "run_id": run_id,
        "status": run_row.get("status"),
        "error_class": run_row.get("error_class"),
        "error_message": sanitize_diagnostic_text(run_row.get("error_message") or "") or None,
        "contract_version": run_historical.get("contract_version"),
        "profile_version": run_historical.get("profile_version"),
        "prompt_version": run_historical.get("prompt_version"),
        "prompt_set_hash": run_historical.get("prompt_set_hash"),
        "historical_metadata": run_historical,
        "revalidation_rules": run_revalidation_rules,
        "source": source,
        "processed_cases": len(case_results),
        "accepted": sum(1 for item in case_results if item["status"] == "accepted"),
        "rejected": sum(1 for item in case_results if item["status"] == "rejected"),
        "unfinished_cases": unfinished,
        "families": families,
        "complete_pairs": int(metrics.get("complete_pairs", complete)),
        "prepared_continuations": int(
            metrics.get("prepared_continuations", prepared)
        ),
        "pair_details": pair_details,
        "rejection_reasons": dict(sorted(rejection_reasons.items())),
        "unique_tasks": int(metrics.get("unique_tasks") or 0),
        "unique_cases": int(metrics.get("unique_cases") or 0),
        "cost_usd": metrics.get("cost_usd"),
        "cost_per_accepted_case": metrics.get("cost_per_accepted_case"),
        "cost_per_unique_task": metrics.get("cost_per_unique_task"),
        "tokens": metrics.get("tokens"),
        "cost_estimated": bool(metrics.get("cost_estimated")),
        "uncertain_requests": int(metrics.get("uncertain_requests") or 0),
        "uncertain_resolved_requests": int(
            metrics.get("uncertain_resolved_requests") or 0
        ),
        "results_separation": dict(
            metrics.get("results_separation") or {}
        ),
        "executed_coverage": dict(
            metrics.get("executed_coverage") or {}
        ),
        "cases": case_results,
        "revalidation": {
            "checked": sum(
                1 for item in case_results if item["files_present"].get("answer.json")
            ),
            "originally_accepted": originally_accepted,
            "accepted_still_ok": accepted_still_ok,
            "accepted_now_flagged": flagged,
        },
        "run_dir": str(run_dir),
    }
    for stale_rel in sorted(run_owned_set - {"review.md"}):
        stale_target = _safe_path(run_dir, *Path(stale_rel).parts)
        if stale_target.is_symlink():
            raise ReviewError("unsafe_symlink", f"stale run path is symlink: {stale_target}")
        if stale_target.is_file():
            stale_target.unlink()
    _write_owned_text(
        run_dir,
        "review.md",
        str(_redact_obj(_run_markdown(report))),
    )
    _write_owned_text(
        run_dir,
        MANIFEST_NAME,
        _pretty_json(
            _redact_obj(
                {
                    "version": REVIEW_VERSION,
                    "generator": GENERATOR_ID,
                    "files": ["review.md"],
                }
            )
        ),
    )
    report["review_path"] = str(review_path)
    report["ok"] = True
    return _redact_obj(report)


def generate_run_review(
    run_id: str,
    database_path: Path | str,
    *,
    runs_root: Path | str | None = None,
) -> dict[str, Any]:
    return build_review_report(run_id, database_path, runs_root=runs_root)


__all__ = [
    "REVIEW_VERSION",
    "VALIDATION_VERSION",
    "ReviewError",
    "build_review_report",
    "generate_run_review",
    "render_graph_svg",
    "safe_component",
]
