"""Typer command line interface for qwen-sg.

Commands print deterministic JSON reports to stdout.  User-facing failures
return a non-zero exit code with a JSON error report on stderr; secrets are
never included in messages.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from pydantic import ValidationError

from qwen_sg.config import Config, load_config
from qwen_sg.dispatch import DispatchHooks
from qwen_sg.evaluate import EvaluationError
from qwen_sg.evaluate import compare as compare_runs
from qwen_sg.evaluate import evaluate as evaluate_run
from qwen_sg.export import ExportError, _assembly_catalog, export_run
from qwen_sg.llm.base import V1_STAGES, STAGES, redact_secrets
from qwen_sg.pipeline import RunConfigMismatch, RunLockedError
from qwen_sg.pipeline import generate as generate_run
from qwen_sg.pipeline import resume as resume_run
from qwen_sg.pipeline import run_status as read_run_status
from qwen_sg.providers import (
    check_profile,
    probe_profile,
)
from qwen_sg.quotas import preflight as run_preflight
from qwen_sg.split import (
    SplitError,
    assign_groups,
    load_cases,
    validate_corpus,
)
from qwen_sg.store import RunBudgetError, Store, default_database_path
from qwen_sg.training_check import TrainingProfileError
from qwen_sg.training_check import check_training as run_training_check

app = typer.Typer(
    name="qwen-sg",
    help="Генератор, экспорт и проверка ситуационных программ выполнения заданий робота (sg-1).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
providers_app = typer.Typer(
    help="Проверка активных профилей учителей без запросов и отдельный минимальный probe.",
    no_args_is_help=True,
)
app.add_typer(providers_app, name="providers")


class _UserError(Exception):
    def __init__(
        self,
        message: str,
        *,
        error: str = "error",
        errors: list[str] | None = None,
        deficits: dict[str, int] | None = None,
        acceptance_errors: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = redact_secrets(str(message))
        self.error = error
        self.errors = list(errors or [])
        self.deficits = dict(deficits or {})
        self.acceptance_errors = dict(acceptance_errors or {})


def _emit(payload: Any) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


_STAGE_LABELS = {
    "task": "формулировка задания",
    "task_check": "проверка задания",
    "program": "граф",
    "program_check": "проверка графа",
    "rationale": "обоснование",
    "rationale_check": "проверка обоснования",
}


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class _ProgressReporter:
    """Live progress to stderr; stdout remains the final deterministic JSON."""

    def __init__(
        self,
        *,
        run_id: str,
        database_path: str | Path,
        target_cases: int,
        stream: Any | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.run_id = run_id
        self.database_path = Path(database_path)
        self.target_cases = max(0, int(target_cases or 0))
        self.stream = stream if stream is not None else sys.stderr
        if enabled is None:
            force = os.environ.get("QWEN_SG_PROGRESS", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            disabled = os.environ.get("QWEN_SG_NO_PROGRESS", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            try:
                is_tty = bool(self.stream.isatty())
            except Exception:  # noqa: BLE001 - redirected/non-standard stream
                is_tty = False
            enabled = (force or is_tty) and not disabled
        self.enabled = bool(enabled)
        self.started = time.monotonic()
        self.accepted = 0
        self.rejected = 0
        self.total = 0
        self.stage: str | None = None
        self.case_id: str | None = None
        self._line_open = False

    def _refresh_counts(self) -> None:
        if not self.database_path.exists():
            return
        try:
            con = sqlite3.connect(str(self.database_path), timeout=1.0)
            try:
                rows = con.execute(
                    "SELECT status, COUNT(*) FROM cases WHERE run_id=? GROUP BY status",
                    (self.run_id,),
                ).fetchall()
            finally:
                con.close()
        except sqlite3.Error:
            return
        counts = {str(status): int(count) for status, count in rows}
        self.accepted = counts.get("accepted", 0)
        self.rejected = counts.get("rejected", 0)
        self.total = self.accepted + self.rejected

    def _eta_seconds(self) -> float | None:
        if self.target_cases <= 0:
            return None
        if self.total >= self.target_cases:
            return 0.0
        if self.total <= 0:
            return None
        elapsed = time.monotonic() - self.started
        return elapsed / self.total * (self.target_cases - self.total)

    def _render(self, prefix: str) -> None:
        if not self.enabled:
            return
        elapsed = time.monotonic() - self.started
        parts = [
            f"[progress {self.run_id}]",
            prefix,
            f"готово {self.total}/{self.target_cases or '?'}",
            f"принято {self.accepted}",
            f"отклонено {self.rejected}",
            f"прошло {_format_duration(elapsed)}",
        ]
        if self.stage:
            label = _STAGE_LABELS.get(self.stage)
            parts.append(f"этап {self.stage}" + (f" ({label})" if label else ""))
        if self.case_id:
            parts.append(f"кейс {self.case_id}")
        eta = self._eta_seconds()
        if eta is None:
            parts.append("осталось: оценка после первого готового кейса")
        else:
            parts.append(f"осталось ~{_format_duration(eta)}")
        self.stream.write("\r\x1b[2K" + " · ".join(parts))
        self.stream.flush()
        self._line_open = True

    def start(self) -> None:
        if not self.enabled:
            return
        self._refresh_counts()
        self._render("старт")

    def before_send(self, case_id: str, stage: str, attempt: int = 1) -> None:
        if not self.enabled:
            return
        self._refresh_counts()
        self.case_id = case_id
        self.stage = stage
        self._render("вызов")

    def after_stage(self, stage: str, case_id: str) -> None:
        if not self.enabled:
            return
        self._refresh_counts()
        self.stage = stage
        self.case_id = case_id
        self._render("этап завершён")

    def finish(self, status: str) -> None:
        if not self.enabled:
            return
        self._refresh_counts()
        elapsed = time.monotonic() - self.started
        line = (
            f"[progress {self.run_id}] Итог: {status} · "
            f"готово {self.total}/{self.target_cases or '?'} "
            f"(принято {self.accepted}, отклонено {self.rejected}) · "
            f"прошло {_format_duration(elapsed)}"
        )
        prefix = "\r\x1b[2K" if self._line_open else ""
        self.stream.write(prefix + line + "\n")
        self.stream.flush()
        self._line_open = False


def _run_target_cases(database_path: str | Path, run_id: str) -> int:
    db = Path(database_path)
    if not db.exists():
        return 0
    try:
        con = sqlite3.connect(str(db), timeout=1.0)
        try:
            row = con.execute(
                "SELECT config_json FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
        finally:
            con.close()
        if not row:
            return 0
        payload = json.loads(row[0])
        return int(payload.get("target_cases") or 0)
    except (sqlite3.Error, json.JSONDecodeError, TypeError, ValueError):
        return 0


def _v1_summary_deficits(cfg: Config, summary: Any) -> dict[str, int]:
    from qwen_sg.v1_corpus import v1_pilot_quotas

    quotas = v1_pilot_quotas(cfg.target_cases, config=cfg)
    deficits: dict[str, int] = {}
    if summary.accepted < cfg.target_cases:
        deficits["cases"] = cfg.target_cases - summary.accepted
    totals = {
        "ready": sum(int(quotas.status.get(sp, {}).get("ready", 0)) for sp in quotas.status),
        "blocked": sum(int(quotas.status.get(sp, {}).get("blocked", 0)) for sp in quotas.status),
        "clarification_required": sum(
            int(quotas.status.get(sp, {}).get("clarification_required", 0))
            for sp in quotas.status
        ),
    }
    have = {
        "ready": summary.ready,
        "blocked": summary.blocked,
        "clarification_required": summary.clarification_required,
    }
    for key, need in totals.items():
        if have[key] < need:
            deficits[f"status.{key}"] = need - have[key]
    return deficits


def _fail(
    message: str,
    *,
    code: int = 1,
    error: str = "error",
    errors: list[str] | None = None,
    deficits: dict[str, int] | None = None,
    acceptance_errors: dict[str, int] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "error": error,
        "message": redact_secrets(str(message)),
    }
    if errors is not None:
        payload["errors"] = [redact_secrets(item) for item in errors]
    if deficits:
        payload["deficits"] = deficits
    if acceptance_errors:
        payload["acceptance_errors"] = acceptance_errors
    if extra:
        payload.update(extra)
    typer.echo(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        err=True,
    )
    raise typer.Exit(code=code)


def _fail_user(exc: _UserError) -> None:
    _fail(
        exc.message,
        error=exc.error,
        errors=exc.errors,
        deficits=exc.deficits,
        acceptance_errors=exc.acceptance_errors,
    )


def _load_config_cli(path: Path) -> Config:
    try:
        return load_config(path)
    except FileNotFoundError:
        raise _UserError(
            f"config file not found: {path}", error="config_not_found"
        ) from None
    except (OSError, yaml.YAMLError) as exc:
        raise _UserError(
            f"cannot read config {path}: {type(exc).__name__}",
            error="config_unreadable",
        ) from None
    except (ValidationError, TypeError, ValueError) as exc:
        detail = str(exc)
        if len(detail) > 800:
            detail = detail[:800]
        raise _UserError(
            f"invalid config {path}: {redact_secrets(detail)}",
            error="invalid_config",
        ) from None


def _force_offline(config: Config) -> Config:
    active = {
        name
        for names in config.routes.values()
        for name in names
    }
    if active and all(config.providers[name].driver == "offline" for name in active):
        return config
    data = config.model_dump(mode="python")
    data["providers"] = {
        "offline": {
            "name": "offline",
            "driver": "offline",
            "auth": "none",
            "billing": "local",
            "model": "offline-fixture",
        }
    }
    stages = V1_STAGES if config.contract_version == "v1" else STAGES
    data["routes"] = {stage: ["offline"] for stage in stages}
    data["allow_metered_fallback"] = False
    return Config.model_validate(data)


def _resolve_database(
    database: Path | None, config: Path | None
) -> Path:
    if database is not None:
        return Path(database)
    if config is not None:
        return Path(_load_config_cli(config).database_path)
    return default_database_path()


@app.command()
def generate(
    config: Annotated[Path, typer.Option("--config", help="YAML конфигурации прогона")],
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Принудительно использовать детерминированные offline-фикстуры без сети и CLI",
        ),
    ] = False,
    smoke: Annotated[
        bool,
        typer.Option(
            "--smoke",
            help="Фиксированная малая выборка из 8 входов (4 пары initial/replan) для проверки API",
        ),
    ] = False,
) -> None:
    """Сгенерировать и сохранить случаи прогона в SQLite."""
    reporter: _ProgressReporter | None = None
    try:
        cfg = _load_config_cli(config)
        if smoke and cfg.contract_version != "v1":
            _fail("--smoke requires contract_version: v1", error="invalid_arguments")
        if offline:
            cfg = _force_offline(cfg)
        if smoke:
            cfg = cfg.model_copy(update={"run_mode": "smoke"})
        reporter = _ProgressReporter(
            run_id=run_id,
            database_path=cfg.database_path,
            target_cases=8 if smoke else cfg.target_cases,
        )
        reporter.start()
        try:
            summary = generate_run(
                cfg,
                run_id,
                after_stage=reporter.after_stage,
                hooks=DispatchHooks(before_send=reporter.before_send),
                smoke=smoke,
            )
        except BaseException:
            reporter.finish("ошибка")
            raise
        reporter.finish(summary.status)
    except _UserError as exc:
        _fail_user(exc)
    except RunConfigMismatch as exc:
        _fail(str(exc), error="run_config_mismatch")
    except RunLockedError as exc:
        _fail(str(exc), error="run_locked")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"generation failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="generation_failed",
        )
    payload = summary.model_dump(mode="json")
    if cfg.contract_version == "v1":
        payload.update(
            {
                "ok": summary.ok,
                "contract_version": "v1",
                "profile_version": cfg.profile_version or "iiwa_arm_31-1.0",
                "errors": [] if summary.ok else [summary.error_message or "generation_failed"],
                "deficits": (
                    {}
                    if cfg.run_mode == "smoke"
                    else _v1_summary_deficits(cfg, summary)
                ),
            }
        )
    _emit(payload)
    if not summary.ok:
        raise typer.Exit(code=1)


@app.command()
def status(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite (по умолчанию runs/qwen_sg.sqlite3)"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Показать прогресс, дефицит, попытки, расходы/резервы и причины остановки."""
    try:
        db = _resolve_database(database, config)
        report = read_run_status(run_id, database_path=db)
    except _UserError as exc:
        _fail_user(exc)
    except FileNotFoundError as exc:
        _fail(str(exc), error="database_not_found")
    except KeyError as exc:
        _fail(str(exc).strip("'"), error="run_not_found")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"status failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="status_failed",
        )
    _emit(report.model_dump(mode="json"))


@app.command()
def resume(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для проверки database_path/конфигурации"),
    ] = None,
    abandon_uncertain: Annotated[
        bool,
        typer.Option(
            "--abandon-uncertain",
            help="Явное решение оператора: списать неопределённые резервы как estimate и разрешить продолжение",
        ),
    ] = False,
    raise_budget_usd: Annotated[
        float | None,
        typer.Option("--raise-budget-usd", help="Явное повышение бюджета (только с причиной)"),
    ] = None,
    raise_budget_tokens: Annotated[
        int | None,
        typer.Option("--raise-budget-tokens", help="Явное повышение лимита токенов (только с причиной)"),
    ] = None,
    budget_reason: Annotated[
        str | None,
        typer.Option("--budget-reason", help="Зарегистрированная причина повышения бюджета"),
    ] = None,
) -> None:
    """Продолжить прерванный/приостановленный прогон по сохранённой конфигурации."""
    decision: dict[str, Any] | None = None
    if raise_budget_usd is not None or raise_budget_tokens is not None:
        if not (budget_reason or "").strip():
            _fail(
                "budget increase requires --budget-reason",
                error="budget_change_requires_reason",
            )
        decision = {"reason": budget_reason}
        if raise_budget_usd is not None:
            decision["raise_max_usd"] = raise_budget_usd
        if raise_budget_tokens is not None:
            decision["raise_max_total_tokens"] = raise_budget_tokens
    reporter: _ProgressReporter | None = None
    try:
        db = _resolve_database(database, config)
        requested = _load_config_cli(config) if config is not None else None
        target_cases = (
            requested.target_cases
            if requested is not None
            else _run_target_cases(db, run_id)
        )
        reporter = _ProgressReporter(
            run_id=run_id,
            database_path=db,
            target_cases=target_cases,
        )
        reporter.start()
        try:
            summary = resume_run(
                requested,
                run_id,
                database_path=db,
                budget_decision=decision,
                abandon_uncertain=abandon_uncertain,
                after_stage=reporter.after_stage,
                hooks=DispatchHooks(before_send=reporter.before_send),
            )
        except BaseException:
            reporter.finish("ошибка")
            raise
        reporter.finish(summary.status)
    except _UserError as exc:
        _fail_user(exc)
    except FileNotFoundError as exc:
        _fail(str(exc), error="database_not_found")
    except KeyError as exc:
        _fail(str(exc).strip("'"), error="run_not_found")
    except RunConfigMismatch as exc:
        _fail(str(exc), error="run_config_mismatch")
    except RunBudgetError as exc:
        _fail(str(exc), error=exc.error_class)
    except RunLockedError as exc:
        _fail(str(exc), error="run_locked")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"resume failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="resume_failed",
        )
    payload = summary.model_dump(mode="json")
    try:
        _db = _resolve_database(database, config)
        if _db.exists():
            _store = Store(_db)
            try:
                _row = _store.get_run(run_id)
                if _row is not None:
                    _cfg = Config.model_validate_json(_row["config_json"])
                    if _cfg.contract_version == "v1":
                        payload.update(
                            {
                                "ok": summary.ok,
                                "contract_version": "v1",
                                "profile_version": _cfg.profile_version or "iiwa_arm_31-1.0",
                                "errors": [] if summary.ok else [summary.error_message or "resume_failed"],
                                "deficits": _v1_summary_deficits(_cfg, summary),
                            }
                        )
            finally:
                _store.close()
    except Exception:  # noqa: BLE001 - best-effort contract metadata
        pass
    _emit(payload)
    if not summary.ok:
        raise typer.Exit(code=1)


@app.command()
def review(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite (только чтение)"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
    runs_dir: Annotated[
        Path | None,
        typer.Option(
            "--runs-dir",
            help="Корневой каталог отчётов (по умолчанию каталог БД)",
        ),
    ] = None,
) -> None:
    """Локально собрать review.md, карточки случаев и graph.svg без API и записи в SQLite."""
    from qwen_sg.v1_review import ReviewError, build_review_report

    try:
        db = _resolve_database(database, config)
        root = runs_dir if runs_dir is not None else None
        report = build_review_report(run_id, db, runs_root=root)
    except ReviewError as exc:
        _fail(exc.message, error=exc.code)
    except FileNotFoundError as exc:
        _fail(str(exc), error="database_not_found")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"review failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="review_failed",
        )
    _emit(report)


@app.command("cleanup-runs")
def cleanup_runs(
    run_ids: Annotated[
        list[str],
        typer.Option("--run-id", help="Удаляемый run_id (можно указать несколько раз)"),
    ],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
    runs_dir: Annotated[
        Path,
        typer.Option("--runs-dir", help="Каталог с подкаталогами результатов run_id"),
    ] = Path("runs"),
) -> None:
    """Однократно удалить явно перечисленные старые запуски и их каталоги."""
    from qwen_sg.cleanup import CleanupError, cleanup_old_runs

    try:
        db = _resolve_database(database, config)
        report = cleanup_old_runs(db, run_ids, runs_root=runs_dir)
    except CleanupError as exc:
        _fail(
            exc.message,
            error=exc.code,
            errors=[f"run_id:{exc.run_id}"] if exc.run_id else None,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"cleanup failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="cleanup_failed",
        )
    payload = report.model_dump(mode="json")
    payload["ok"] = True
    payload["database_path"] = str(db)
    _emit(payload)


@app.command()
def preflight(
    config: Annotated[Path, typer.Option("--config", help="YAML конфигурации прогона")],
) -> None:
    """Проверить масштабную конфигурацию и ёмкость без запросов и CLI."""
    try:
        cfg = _load_config_cli(config)
        if cfg.contract_version == "v1":
            from qwen_sg.v1_corpus import preflight_v1

            report = preflight_v1(cfg)
        else:
            report = run_preflight(cfg)
    except _UserError as exc:
        _fail_user(exc)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"preflight failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="preflight_failed",
        )
    payload = report.model_dump(mode="json")
    payload["note"] = (
        "Offline preflight only: no network requests, CLI processes, SDK clients "
        "or generation were started; necessary capacity checks do not guarantee "
        "subsequent acceptance."
    )
    _emit(payload)
    if not report.ok:
        raise typer.Exit(code=1)


@app.command()
def export(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Каталог экспорта (по умолчанию runs/<run-id>/export)",
        ),
    ] = None,
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite (по умолчанию из конфигурации окружения/каталога runs)"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Проверить корпус и атомарно опубликовать детерминированный JSONL."""
    manifest: Any = None
    try:
        db = _resolve_database(database, config)
        out_dir = Path(out) if out is not None else Path("runs") / run_id / "export"
        manifest = export_run(run_id, out_dir, database_path=db)
    except _UserError as exc:
        _fail_user(exc)
    except ExportError as exc:
        report = exc.report
        extra: dict[str, Any] = {}
        if report is not None and hasattr(report, "acceptance_gate"):
            gate = getattr(report, "acceptance_gate", None)
            extra = {
                "acceptance_fraction": str(
                    getattr(report, "acceptance_fraction", "0/0")
                ),
                "acceptance_threshold_met": bool(
                    getattr(report, "acceptance_threshold_met", False)
                ),
                "acceptance_reasons": list(
                    getattr(report, "acceptance_reasons", []) or []
                ),
                "acceptance_warnings": list(
                    getattr(report, "acceptance_warnings", []) or []
                ),
                "acceptance_gate": (
                    gate.model_dump(mode="json")
                    if hasattr(gate, "model_dump")
                    else gate
                ),
            }
        _fail(
            str(exc),
            error="export_failed",
            errors=exc.errors,
            deficits=exc.deficits,
            acceptance_errors=(
                dict(getattr(report, "acceptance_errors", {}) or {})
                if report is not None
                else {}
            ),
            extra=extra or None,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"export failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="export_failed",
        )
    payload = {
        "run_id": manifest.run_id,
        "out": str(out_dir),
        "unique_cases": manifest.unique_cases,
        "unique_groups": manifest.unique_groups,
        "splits": manifest.splits,
        "files": {
            relative: {
                "sha256": info.sha256,
                "bytes": info.bytes,
                "lines": info.lines,
            }
            for relative, info in manifest.files.items()
        },
        "config_hash": manifest.config_hash,
        "records_sha256": manifest.records_sha256,
        "report_sha256": manifest.report_sha256,
        "physical_feasibility": manifest.physical_feasibility,
    }
    if hasattr(manifest, "contract_version"):
        payload.update(
            {
                "contract_version": manifest.contract_version,
                "profile_version": manifest.profile_version,
                "profile_hash": manifest.profile_hash,
                "coverage": manifest.coverage,
                "gaps_count": manifest.gaps_count,
                "full_release_allowed": manifest.full_release_allowed,
                "full_release_reasons": manifest.full_release_reasons,
                "acceptance_fraction": getattr(manifest, "acceptance_fraction", None),
                "acceptance_threshold_met": getattr(
                    manifest, "acceptance_threshold_met", None
                ),
                "acceptance_reasons": list(
                    getattr(manifest, "acceptance_reasons", []) or []
                ),
                "acceptance_warnings": list(
                    getattr(manifest, "acceptance_warnings", []) or []
                ),
                "acceptance_gate": getattr(manifest, "acceptance_gate", None),
            }
        )
    if getattr(manifest, "contract_version", None) == "v1":
        payload.update(
            {
                "ok": True,
                "errors": [],
                "deficits": dict(getattr(manifest, "full_release_deficits", {}) or {}),
            }
        )
    _emit(payload)


def _validation_payload(
    run_id: str, db: Path
) -> dict[str, Any]:
    from qwen_sg.sg2_corpus import Sg2ProfileError, load_sg2_cases
    from qwen_sg.v1_corpus import (
        V1ProfileError,
        assign_v1_groups,
        load_v1_cases,
        load_v1_vocabulary,
        v1_pilot_quotas,
        validate_v1_corpus,
    )
    from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
    from qwen_sg.split import SplitAssignment

    if not db.exists():
        raise _UserError(
            f"database not found: {db}", error="database_not_found"
        )
    store = Store(db)
    is_sg2 = False
    is_v1 = False
    cases_v1 = []
    smoke_report_v1: dict[str, Any] | None = None
    uncertain_v1 = 0
    try:
        run_row = store.get_run(run_id)
        if run_row is None:
            raise _UserError(f"run not found: {run_id}", error="run_not_found")
        config = Config.model_validate_json(run_row["config_json"])
        run_status = str(run_row["status"])
        is_sg2 = (
            config.contract_version == "sg-2"
            or run_row.get("contract_version", "sg-1") == "sg-2"
        )
        is_v1 = (
            config.contract_version == "v1"
            or run_row.get("contract_version", "sg-1") == "v1"
        )
        if is_v1:
            if (
                config.contract_version != "v1"
                or run_row.get("contract_version", "sg-1") != "v1"
            ):
                raise _UserError(
                    "mixed contract versions in run/config",
                    error="contract_version_isolation",
                )
            seed = int(run_row["seed"])
            cases_v1 = load_v1_cases(store, run_id)
            smoke_report_v1 = store.load_v1_smoke_report(run_id)
            uncertain_v1 = len(store.uncertain_attempts(run_id))
        elif is_sg2:
            if (
                config.contract_version != "sg-2"
                or run_row.get("contract_version", "sg-1") != "sg-2"
            ):
                raise _UserError(
                    "mixed contract versions in run/config",
                    error="contract_version_isolation",
                )
            seed = int(run_row["seed"])
            cases_sg2 = load_sg2_cases(store, run_id)
        else:
            seed = int(run_row["seed"])
            cases = load_cases(store, run_id)
    finally:
        store.close()
    if is_v1 and config.run_mode == "smoke":
        passed = bool(
            smoke_report_v1
            and smoke_report_v1.get("passed")
            and run_status == "completed"
        )
        errors: list[str] = []
        if smoke_report_v1 is None:
            errors.append("smoke_report_missing")
        else:
            errors.extend(str(item) for item in smoke_report_v1.get("reasons") or [])
        if run_status != "completed":
            errors.append(f"run_not_completed:{run_status}")
        payload = {
            "ok": passed,
            "passed": passed,
            "contract_version": "v1",
            "run_mode": "smoke",
            "run_id": run_id,
            "run_status": run_status,
            "profile_version": run_row.get("profile_version")
            or config.profile_version
            or "iiwa_arm_31-1.0",
            "errors": errors,
            "deficits": {},
            "smoke_report": smoke_report_v1,
            "not_full_pilot": True,
            "training_export_allowed": False,
        }
        return payload
    if is_v1:
        group_splits: dict[str, str] = {}
        case_groups: dict[str, str] = {}
        for case in cases_v1:
            case_groups[case.case_id] = case.group_id
            split = case.split or case.meta.get("split")
            if split in {"train", "validation", "test"}:
                group_splits.setdefault(case.group_id, split)
        try:
            if len(group_splits) == len({case.group_id for case in cases_v1}) and cases_v1:
                assignment = SplitAssignment(group_splits, case_groups)
            else:
                scenarios = build_v1_pilot_scenarios(seed)
                assignment = assign_v1_groups(
                    scenarios, seed=seed,
                    quotas=v1_pilot_quotas(config.target_cases, config=config),
                )
            vocabulary, _ = load_v1_vocabulary(config)
            report = validate_v1_corpus(
                cases_v1,
                assignment,
                config=config,
                vocabulary=vocabulary,
                run_id=run_id,
                run_status=run_status,
                uncertain_requests=uncertain_v1,
            )
        except V1ProfileError as exc:
            raise _UserError(
                f"{exc.code}: {exc.message}", error="validate_failed"
            ) from None
        except SplitError as exc:
            raise _UserError(
                str(exc),
                error="validate_failed",
                errors=list(exc.errors),
                deficits=dict(exc.deficits),
            ) from None
        if run_status != "completed":
            report = report.model_copy(
                update={
                    "passed": False,
                    "errors": [
                        *report.errors,
                        f"run_not_completed:{run_status}",
                    ],
                    "acceptance_errors": {
                        **dict(report.acceptance_errors),
                        f"run_not_completed:{run_status}": 1,
                    },
                }
            )
        payload = report.model_dump(mode="json")
        payload.update(
            {
                "ok": report.passed,
                "contract_version": "v1",
                "profile_version": run_row.get("profile_version")
                or config.profile_version
                or "iiwa_arm_31-1.0",
                "run_status": run_status,
            }
        )
        return payload
    if is_sg2:
        from qwen_sg.sg2_corpus import (
            assign_sg2_groups,
            load_sg2_catalog,
            load_sg2_snapshot,
            sg2_pilot_quotas,
            validate_sg2_corpus,
        )
        from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios

        try:
            snapshot, _ = load_sg2_snapshot(config)
            catalog_obj, _ = load_sg2_catalog(config)
            assignment = assign_sg2_groups(
                build_sg2_pilot_scenarios(),
                seed=seed,
                quotas=sg2_pilot_quotas(config.target_cases, config=config),
            )
            report = validate_sg2_corpus(
                cases_sg2,
                assignment,
                config=config,
                registry=snapshot,
                catalog=catalog_obj,
                run_id=run_id,
            )
        except Sg2ProfileError as exc:
            raise _UserError(
                f"{exc.code}: {exc.message}",
                error="validate_failed",
            ) from None
        except SplitError as exc:
            raise _UserError(
                str(exc),
                error="validate_failed",
                errors=list(exc.errors),
                deficits=dict(exc.deficits),
            ) from None
        if run_status != "completed":
            report = report.model_copy(
                update={
                    "passed": False,
                    "errors": [
                        *report.errors,
                        f"run_not_completed:{run_status}",
                    ],
                }
            )
        return report.model_dump(mode="json")
    assembly = _assembly_catalog(config)
    accepted = [case for case in cases if case.decision == "accepted"]
    split_errors: list[str] = []
    split_deficits: dict[str, int] = {}
    try:
        assignment = assign_groups(accepted, seed=seed, catalog=assembly)
        report = validate_corpus(
            cases,
            assignment,
            catalog=assembly,
            target_cases=config.target_cases,
            enforce_quotas=True,
            run_id=run_id,
        )
    except SplitError as exc:
        split_errors = list(exc.errors)
        split_deficits = dict(exc.deficits)
        fallback = assign_groups(
            accepted, seed=seed, catalog=assembly, enforce_quotas=False
        )
        report = validate_corpus(
            cases,
            fallback,
            catalog=assembly,
            target_cases=config.target_cases,
            enforce_quotas=True,
            run_id=run_id,
        )
    extra: list[str] = []
    if run_status != "completed":
        extra.append(f"run_not_completed:{run_status}")
    if split_errors or extra:
        errors = list(report.errors)
        for item in [*split_errors, *extra]:
            if item not in errors:
                errors.append(item)
        deficits = dict(report.deficits)
        for key, value in split_deficits.items():
            if key not in deficits:
                deficits[key] = value
        report = report.model_copy(
            update={
                "passed": False,
                "errors": errors,
                "deficits": deficits,
            }
        )
    return report.model_dump(mode="json")


@app.command()
def validate(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Проверить квоты, группы, статусы, трассы и дубли прогона."""
    try:
        db = _resolve_database(database, config)
        payload = _validation_payload(run_id, db)
    except _UserError as exc:
        _fail_user(exc)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"validate failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="validate_failed",
        )
    _emit(payload)
    if not payload.get("passed"):
        raise typer.Exit(code=1)


@app.command()
def coverage(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Показать фактическое покрытие v1 или sg-2."""
    from qwen_sg.sg2_corpus import (
        Sg2ProfileError,
        assign_sg2_groups,
        compute_sg2_coverage,
        load_sg2_cases,
        load_sg2_catalog,
        load_sg2_snapshot,
        sg2_pilot_quotas,
    )
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios
    from qwen_sg.v1_corpus import (
        V1ProfileError,
        assign_v1_groups,
        compute_v1_coverage,
        load_v1_cases,
        load_v1_vocabulary,
        v1_pilot_quotas,
    )
    from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
    from qwen_sg.split import SplitAssignment

    try:
        db = _resolve_database(database, config)
        if not db.exists():
            raise _UserError(f"database not found: {db}", error="database_not_found")
        store = Store(db)
        try:
            run_row = store.get_run(run_id)
            if run_row is None:
                raise _UserError(f"run not found: {run_id}", error="run_not_found")
            stored = Config.model_validate_json(run_row["config_json"])
            run_contract = run_row.get("contract_version", "sg-1")
            run_status = str(run_row.get("status"))
            seed = int(run_row.get("seed") or stored.seed)
            if stored.contract_version == "v1" or run_contract == "v1":
                if stored.contract_version != "v1" or run_contract != "v1":
                    raise _UserError(
                        "mixed contract versions in run/config",
                        error="contract_version_isolation",
                    )
                cases_v1 = load_v1_cases(store, run_id)
                store.close()
                vocabulary, _ = load_v1_vocabulary(stored)
                group_splits: dict[str, str] = {}
                case_groups: dict[str, str] = {}
                for case in cases_v1:
                    case_groups[case.case_id] = case.group_id
                    split = case.split or case.meta.get("split")
                    if split in {"train", "validation", "test"}:
                        group_splits.setdefault(case.group_id, split)
                if len(group_splits) == len({c.group_id for c in cases_v1}) and cases_v1:
                    assignment = SplitAssignment(group_splits, case_groups)
                else:
                    try:
                        assignment = assign_v1_groups(
                            build_v1_pilot_scenarios(seed),
                            seed=seed,
                            quotas=v1_pilot_quotas(stored.target_cases, config=stored),
                        )
                    except SplitError:
                        assignment = None
                report = compute_v1_coverage(
                    cases_v1, assignment=assignment, config=stored
                )
                payload = report.model_dump(mode="json")
                payload.update(
                    {
                        "run_id": run_id,
                        "run_status": run_status,
                        "ok": True,
                        "contract_version": "v1",
                        "profile_version": run_row.get("profile_version")
                        or stored.profile_version
                        or "iiwa_arm_31-1.0",
                        "errors": list(report.errors),
                        "deficits": dict(report.full_release_deficits),
                        "coverage_note": (
                            "Factual selected nodes on verified traces are reported "
                            "separately from full-release readiness; deficits do not "
                            "make coverage command fail for a valid pilot."
                        ),
                    }
                )
                _emit(payload)
                return
            if stored.contract_version != "sg-2" or run_contract != "sg-2":
                raise _UserError(
                    "coverage report is available only for sg-2 or v1 runs",
                    error="contract_version_isolation",
                )
            cases = load_sg2_cases(store, run_id)
        finally:
            store.close()
        snapshot, _ = load_sg2_snapshot(stored)
        catalog_obj, _ = load_sg2_catalog(stored)
        try:
            assignment = assign_sg2_groups(
                build_sg2_pilot_scenarios(),
                seed=seed,
                quotas=sg2_pilot_quotas(stored.target_cases, config=stored),
            )
        except SplitError:
            assignment = None
        report = compute_sg2_coverage(
            cases,
            registry=snapshot,
            catalog=catalog_obj,
            assignment=assignment,
        )
    except _UserError as exc:
        _fail_user(exc)
    except (Sg2ProfileError, V1ProfileError) as exc:
        _fail(f"{exc.code}: {exc.message}", error="coverage_failed")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"coverage failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="coverage_failed",
        )
    payload = report.model_dump(mode="json")
    payload.update(
        {
            "run_id": run_id,
            "run_status": run_status,
            "coverage_note": (
                "Factual selected branches/traces are reported separately from "
                "registry completeness/gaps; partial snapshot forbids full release."
            ),
        }
    )
    _emit(payload)


@app.command()
def evaluate(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    predictions: Annotated[
        Path,
        typer.Option("--predictions", help="JSONL с {case_id, content}"),
    ],
    variant: Annotated[
        str,
        typer.Option("--variant", help="direct или reasoning (для sg-2)"),
    ] = "direct",
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Оценить предсказания на закрытом test-сплите независимым эталоном."""
    try:
        db = _resolve_database(database, config)
        predictions_path = Path(predictions)
        if not predictions_path.exists():
            raise _UserError(
                f"predictions file not found: {predictions_path}",
                error="predictions_not_found",
            )
        report = evaluate_run(
            run_id, predictions_path, database_path=db, variant=variant
        )
    except _UserError as exc:
        _fail_user(exc)
    except EvaluationError as exc:
        _fail(str(exc), error="evaluation_failed")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"evaluate failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="evaluation_failed",
        )
    payload = report.model_dump(mode="json")
    payload["incorrect_cases"] = [
        {
            "case_id": case.case_id,
            "family": case.family,
            "expected_status": case.expected_status,
            "correct": case.correct,
            "errors": list(case.errors),
        }
        for case in report.cases
        if not case.correct
    ]
    if getattr(report, "contract_version", None) == "v1":
        payload.update(
            {
                "ok": True,
                "contract_version": "v1",
                "errors": [],
                "deficits": {},
            }
        )
    payload["interpretation"] = (
        "predictions are scored as provided; fixture results measure the "
        "pipeline/evaluator, not Qwen model quality"
    )
    _emit(payload)


@app.command()
def compare(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    predictions_a: Annotated[
        Path,
        typer.Option("--predictions-a", help="JSONL предсказаний варианта A"),
    ],
    predictions_b: Annotated[
        Path,
        typer.Option("--predictions-b", help="JSONL предсказаний варианта B"),
    ],
    variant_a: Annotated[
        str, typer.Option("--variant-a", help="direct или reasoning для A")
    ] = "direct",
    variant_b: Annotated[
        str, typer.Option("--variant-b", help="direct или reasoning для B")
    ] = "reasoning",
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Сопоставить два набора предсказаний на одинаковых id закрытого test."""
    try:
        db = _resolve_database(database, config)
        path_a = Path(predictions_a)
        path_b = Path(predictions_b)
        for path in (path_a, path_b):
            if not path.exists():
                raise _UserError(
                    f"predictions file not found: {path}",
                    error="predictions_not_found",
                )
        report = compare_runs(
            run_id,
            path_a,
            path_b,
            database_path=db,
            variant_a=variant_a,
            variant_b=variant_b,
        )
    except _UserError as exc:
        _fail_user(exc)
    except EvaluationError as exc:
        _fail(str(exc), error="compare_failed")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"compare failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="compare_failed",
        )
    payload = report.model_dump(mode="json")
    payload["interpretation"] = (
        "strict extraction is applied per variant before scoring; format and "
        "prefix errors are reported separately; physical_feasibility is not "
        "evaluated and fixture results are not Qwen model quality"
    )
    _emit(payload)


@app.command("check-training")
def check_training(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона")],
    profile: Annotated[
        Path,
        typer.Option("--profile", help="YAML профиля обучения/шаблона"),
    ],
    export_dir: Annotated[
        Path | None,
        typer.Option("--export-dir", help="Каталог экспорта (по умолчанию runs/<run-id>/export)"),
    ] = None,
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Необязательный путь к SQLite (для справки)"),
    ] = None,
) -> None:
    """Проверить совместимость экспортированных пар с шаблоном обучения."""
    del database
    try:
        if not profile.exists():
            raise _UserError(
                f"training profile not found: {profile}",
                error="profile_not_found",
            )
        target = (
            Path(export_dir)
            if export_dir is not None
            else Path("runs") / run_id / "export"
        )
        if not (target / "manifest.json").is_file():
            raise _UserError(
                f"export manifest not found: {target / 'manifest.json'}",
                error="export_not_found",
            )
        report = run_training_check(
            run_id,
            profile,
            export_dir=target,
        )
    except _UserError as exc:
        _fail_user(exc)
    except FileNotFoundError as exc:
        _fail(str(exc), error="export_not_found")
    except TrainingProfileError as exc:
        _fail(
            f"invalid training profile: {redact_secrets(str(exc))[:500]}",
            error="invalid_training_profile",
        )
    except ValueError as exc:
        _fail(
            f"invalid training input: {redact_secrets(str(exc))[:500]}",
            error="training_check_failed",
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"check-training failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="training_check_failed",
        )
    payload = report.model_dump(mode="json")
    payload["interpretation"] = (
        "fixture backend verifies mechanics only; real_stack_verified is false; "
        "unverified lists missing local resources and never downloads weights; "
        "failed excludes pairs from publication"
    )
    _emit(payload)
    if report.status not in {"verified", "fixture_ok"}:
        raise typer.Exit(code=1)


@app.command("token-limits")
def token_limits(
    run_id: Annotated[str, typer.Option("--run-id", help="Идентификатор прогона sg-2")],
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite"),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Необязательный YAML для определения database_path"),
    ] = None,
) -> None:
    """Измерить размеры входов/ответов sg-2 и проверить лимиты токенов."""
    from qwen_sg.sg2_limits import ESTIMATOR_METHOD, measure_sg2_run_limits
    from qwen_sg.v1_limits import measure_v1_run_limits

    try:
        db = _resolve_database(database, config)
        run_contract = "sg-1"
        if db.exists():
            _store = Store(db)
            try:
                _row = _store.get_run(run_id)
                if _row is not None:
                    run_contract = _row.get("contract_version", "sg-1")
            finally:
                _store.close()
        if run_contract == "v1":
            report = measure_v1_run_limits(run_id, database_path=db)
        else:
            report = measure_sg2_run_limits(run_id, database_path=db)
    except _UserError as exc:
        _fail_user(exc)
    except FileNotFoundError as exc:
        _fail(str(exc), error="database_not_found")
    except KeyError as exc:
        _fail(str(exc).strip("'"), error="run_not_found")
    except ValueError as exc:
        _fail(redact_secrets(str(exc))[:500], error="token_limits_failed")
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"token-limits failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="token_limits_failed",
        )
    payload = report.model_dump(mode="json")
    payload["interpretation"] = (
        "No real Qwen tokenizer was used: per-call checks use the conservative "
        "deterministic estimator and fixture regex; max_seq_length remains "
        "unverified without a real local tokenizer. No catalog/answer truncation "
        "was observed in generation/export."
    )
    payload["estimator_method"] = ESTIMATOR_METHOD
    if getattr(report, "contract_version", None) == "v1":
        payload.update(
            {
                "ok": report.ok,
                "contract_version": "v1",
                "profile_version": getattr(report, "profile_version", None),
                "errors": [] if report.ok else list(report.warnings),
                "deficits": {},
            }
        )
    _emit(payload)
    if not report.ok:
        raise typer.Exit(code=1)


@app.command("import-snapshot")
def import_snapshot(
    docs_dir: Annotated[
        Path,
        typer.Option(
            "--docs-dir",
            help="Каталог с локально сохранёнными JSON /api/v1 (planners.json, ...)",
        ),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Путь нового версионированного YAML-снимка"),
    ],
    profile_version: Annotated[
        str, typer.Option("--profile-version", help="Версия профиля снимка")
    ],
    code_version: Annotated[
        str, typer.Option("--code-version", help="Версия кода/ревизия установки")
    ],
    source: Annotated[
        str | None,
        typer.Option(
            "--source",
            help="Локальная метка источника без секретов (по умолчанию local-api-docs:<dir>)",
        ),
    ] = None,
) -> None:
    """Импортировать локальные документы Cobot /api/v1 в неизменяемый снимок (без сети)."""
    from qwen_sg.cobot_snapshot import (
        SnapshotImportError,
        import_cobot_snapshot_from_dir,
        write_snapshot,
    )

    try:
        result = import_cobot_snapshot_from_dir(
            docs_dir,
            profile_version=profile_version,
            code_version=code_version,
            source=source,
        )
        written = write_snapshot(result.snapshot, out)
    except SnapshotImportError as exc:
        _fail(str(exc), error=exc.code)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"import-snapshot failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="snapshot_import_failed",
        )
    snap = result.snapshot
    payload = {
        "version": result.version,
        "out": str(out),
        "written": written,
        "snapshot_hash": snap.hash,
        "profile_version": snap.profile_version,
        "code_version": snap.code_version,
        "source": snap.source,
        "source_documents": dict(result.source_documents),
        "coverage": snap.coverage,
        "gaps": list(snap.gaps),
        "gaps_count": len(snap.gaps),
        "pairs": sorted(snap.pairs),
        "supported_goals": list(snap.supported_goals),
        "capabilities": list(snap.capabilities),
        "tools": list(snap.tools),
        "frames": sorted(snap.frames),
        "named_targets": sorted(snap.named_targets),
        "sensitive_fields_ignored": result.sensitive_fields_ignored,
        "warnings": list(result.warnings),
        "physical_feasibility": "not_evaluated",
        "network_requests": 0,
        "note": (
            "Imported only already-local documents; no network/API request was "
            "made. Raw secret-like fields were not copied."
        ),
    }
    _emit(payload)


@app.command("release-check")
def release_check(
    config: Annotated[
        Path,
        typer.Option("--config", help="YAML профиля sg-2 (каталог/снимок)"),
    ],
    snapshot: Annotated[
        Path | None,
        typer.Option(
            "--snapshot",
            help="Необязательный отдельный версионированный снимок для приёмки",
        ),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Необязательный прогон sg-2 для фактического покрытия"),
    ] = None,
    coverage_json: Annotated[
        Path | None,
        typer.Option(
            "--coverage-json",
            help="Необязательный закрытый JSON со сводкой покрытия (selected_pairs_by_split/selected_goal_types_by_pair)",
        ),
    ] = None,
    database: Annotated[
        Path | None,
        typer.Option("--database", help="Путь к SQLite для --run-id"),
    ] = None,
) -> None:
    """Отчёт приёмки полного выпуска по снимку и фактическому покрытию."""
    from types import SimpleNamespace

    from qwen_sg.registry import load_registry, verify_snapshot_hash
    from qwen_sg.sg2_corpus import (
        Sg2ProfileError,
        assign_sg2_groups,
        compute_sg2_coverage,
        load_sg2_cases,
        load_sg2_catalog,
        load_sg2_snapshot,
        sg2_pilot_quotas,
    )
    from qwen_sg.sg2_release import full_release_check
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios

    try:
        cfg = _load_config_cli(config)
        if cfg.contract_version == "v1":
            from qwen_sg.v1_corpus import (
                V1CoverageReport,
                assign_v1_groups,
                compute_v1_coverage,
                load_v1_cases,
                load_v1_vocabulary,
                v1_pilot_quotas,
            )
            from qwen_sg.v1_release import full_release_check as v1_release_check
            from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
            from qwen_sg.split import SplitAssignment

            if cfg.run_mode == "smoke":
                raise _UserError(
                    "smoke runs are excluded from full release acceptance",
                    error="smoke_release_forbidden",
                )
            if snapshot is not None:
                raise _UserError(
                    "--snapshot is not used for v1 release-check",
                    error="invalid_arguments",
                )
            vocabulary, _ = load_v1_vocabulary(cfg)
            coverage_obj: Any | None = None
            coverage_source = "none"
            if coverage_json is not None and run_id is not None:
                raise _UserError(
                    "--coverage-json and --run-id are mutually exclusive",
                    error="invalid_arguments",
                )
            coverage_acceptance: Any | None = None
            acceptance_run_config: Config | None = None
            if coverage_json is not None:
                raw = json.loads(Path(coverage_json).read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("coverage JSON must be an object")
                inner = raw.get("coverage") if isinstance(raw.get("coverage"), dict) else raw
                coverage_obj = V1CoverageReport.model_validate(inner)
                coverage_source = f"coverage_json:{coverage_json}"
                # Coverage-only JSON may carry explicit acceptance evidence
                # (for example an exported report), but it is validated by
                # full_release_check and never trusted by a bare allowed flag.
                if isinstance(raw.get("acceptance_gate"), dict):
                    coverage_acceptance = raw["acceptance_gate"]
                elif isinstance(raw.get("acceptance"), dict):
                    coverage_acceptance = raw["acceptance"]
                elif isinstance(inner, dict) and isinstance(
                    inner.get("acceptance_gate"), dict
                ):
                    coverage_acceptance = inner["acceptance_gate"]
            elif run_id is not None:
                db = _resolve_database(database, config)
                if not db.exists():
                    raise _UserError(f"database not found: {db}", error="database_not_found")
                store = Store(db)
                try:
                    row = store.get_run(run_id)
                    if row is None:
                        raise _UserError(f"run not found: {run_id}", error="run_not_found")
                    if row.get("contract_version", "sg-1") != "v1":
                        raise _UserError(
                            "release-check coverage requires an v1 run",
                            error="contract_version_isolation",
                        )
                    run_cfg = Config.model_validate_json(row["config_json"])
                    if run_cfg.run_mode == "smoke":
                        raise _UserError(
                            "smoke runs are excluded from full release acceptance",
                            error="smoke_release_forbidden",
                        )
                    acceptance_run_config = run_cfg
                    cases = load_v1_cases(store, run_id)
                    seed = int(row["seed"])
                    acceptance_run_status = str(row.get("status") or "")
                    acceptance_uncertain = len(store.uncertain_attempts(run_id))
                finally:
                    store.close()
                from qwen_sg.v1_corpus import (
                    evaluate_v1_acceptance,
                    is_v1_accumulation_config,
                )
                run_accumulation = is_v1_accumulation_config(run_cfg)
                acceptance_gate = evaluate_v1_acceptance(
                    cases,
                    run_status=acceptance_run_status,
                    uncertain_requests=acceptance_uncertain,
                    require_completed=True,
                    accumulation=run_accumulation,
                    target_cases=(
                        run_cfg.target_cases if run_accumulation else None
                    ),
                )
                group_splits: dict[str, str] = {}
                case_groups: dict[str, str] = {}
                for case in cases:
                    case_groups[case.case_id] = case.group_id
                    split = case.split or case.meta.get("split")
                    if split in {"train", "validation", "test"}:
                        group_splits.setdefault(case.group_id, split)
                if len(group_splits) == len({c.group_id for c in cases}) and cases:
                    assignment = SplitAssignment(group_splits, case_groups)
                else:
                    assignment = assign_v1_groups(
                        build_v1_pilot_scenarios(seed),
                        seed=seed,
                        quotas=v1_pilot_quotas(run_cfg.target_cases, config=run_cfg),
                    )
                coverage_obj = compute_v1_coverage(
                    cases, assignment=assignment, config=run_cfg
                )
                coverage_source = f"run:{run_id}"
            report = v1_release_check(
                cfg,
                coverage=coverage_obj,
                vocabulary=vocabulary,
                require_coverage=True,
                acceptance=(
                    acceptance_gate
                    if run_id is not None
                    else coverage_acceptance
                ),
                run_status=acceptance_run_status if run_id is not None else None,
                uncertain_requests=acceptance_uncertain if run_id is not None else 0,
                acceptance_config=acceptance_run_config,
            )
            payload = report.model_dump(mode="json")
            payload.update(
                {
                    "run_id": run_id,
                    "coverage_source": coverage_source,
                    "ok": report.allowed,
                    "contract_version": "v1",
                    "profile_version": cfg.profile_version or "iiwa_arm_31-1.0",
                    "errors": list(report.reasons),
                    "deficits": dict(report.deficits),
                    "physical_feasibility": "not_evaluated",
                    "network_requests": 0,
                    "note": (
                        "Offline v1 acceptance: exact 31-pair profile, goal matrix, "
                        "negative validator and operation-matrix checks, coverage in "
                        "train/test, absence of fixtures; physical feasibility is not "
                        "evaluated."
                    ),
                }
            )
            _emit(payload)
            if not report.allowed:
                raise typer.Exit(code=1)
            return
        if cfg.contract_version != "sg-2":
            raise _UserError(
                "release-check requires contract_version: sg-2 or v1",
                error="invalid_config",
            )
        effective = cfg
        if snapshot is not None:
            snapshot_path = Path(snapshot)
            if not snapshot_path.is_file():
                raise _UserError(
                    f"snapshot not found: {snapshot_path}", error="snapshot_not_found"
                )
            snap_obj = load_registry(snapshot_path, hash_if_missing=False)
            if not snap_obj.hash or not verify_snapshot_hash(snap_obj):
                raise _UserError(
                    "snapshot must contain a matching embedded sha256 hash",
                    error="invalid_snapshot",
                )
            data = cfg.model_dump(mode="python")
            data.update(
                {
                    "registry_snapshot": str(snapshot_path.resolve()),
                    "registry_hash": snap_obj.hash,
                    "profile_version": snap_obj.profile_version,
                    "coverage": snap_obj.coverage,
                    "binding_status": "binding_unverified",
                }
            )
            effective = Config.model_validate(data)
            loaded = snap_obj
        else:
            loaded, _ = load_sg2_snapshot(effective)
        catalog_obj, _ = load_sg2_catalog(effective)
        coverage: Any | None = None
        coverage_source = "none"
        if coverage_json is not None and run_id is not None:
            raise _UserError(
                "--coverage-json and --run-id are mutually exclusive",
                error="invalid_arguments",
            )
        if coverage_json is not None:
            raw = json.loads(Path(coverage_json).read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("coverage JSON must be an object")
            inner = raw.get("coverage") if isinstance(raw.get("coverage"), dict) else raw
            coverage = SimpleNamespace(
                selected_pairs_by_split=dict(
                    inner.get("selected_pairs_by_split") or {}
                ),
                selected_goal_types_by_pair=dict(
                    inner.get("selected_goal_types_by_pair") or {}
                ),
            )
            coverage_source = f"coverage_json:{coverage_json}"
        elif run_id is not None:
            db = _resolve_database(database, config)
            if not db.exists():
                raise _UserError(f"database not found: {db}", error="database_not_found")
            store = Store(db)
            try:
                row = store.get_run(run_id)
                if row is None:
                    raise _UserError(f"run not found: {run_id}", error="run_not_found")
                if row.get("contract_version", "sg-1") != "sg-2":
                    raise _UserError(
                        "release-check coverage requires an sg-2 run",
                        error="contract_version_isolation",
                    )
                run_cfg = Config.model_validate_json(row["config_json"])
                cases = load_sg2_cases(store, run_id)
                seed = int(row["seed"])
            finally:
                store.close()
            scenarios = build_sg2_pilot_scenarios()
            assignment = assign_sg2_groups(
                scenarios,
                seed=seed,
                quotas=sg2_pilot_quotas(run_cfg.target_cases, config=run_cfg),
            )
            coverage = compute_sg2_coverage(
                cases,
                registry=loaded,
                catalog=catalog_obj,
                assignment=assignment,
            )
            coverage_source = f"run:{run_id}"
        report = full_release_check(
            loaded,
            catalog_obj,
            coverage=coverage,
            require_coverage=True,
        )
    except _UserError as exc:
        _fail_user(exc)
    except Sg2ProfileError as exc:
        _fail(f"{exc.code}: {exc.message}", error="release_check_failed")
    except typer.Exit:
        raise
    except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
        _fail(
            f"release-check failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="release_check_failed",
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _fail(
            f"release-check failed: {type(exc).__name__}: {redact_secrets(str(exc))[:500]}",
            error="release_check_failed",
        )
    payload = report.model_dump(mode="json")
    payload.update(
        {
            "run_id": run_id,
            "coverage_source": coverage_source,
            "physical_feasibility": "not_evaluated",
            "network_requests": 0,
            "note": (
                "Offline acceptance only: checks snapshot completeness against "
                "the MoveIt 2.12.4 benchmark, allowed/forbidden pair x goal "
                "matrix, negative validator tests, and algorithm selection in "
                "train/test when coverage is supplied; physical feasibility is "
                "not evaluated."
            ),
        }
    )
    _emit(payload)
    if not report.allowed:
        raise typer.Exit(code=1)


def _active_profile_names(config: Config) -> list[str]:
    active: list[str] = []
    stages = V1_STAGES if config.contract_version == "v1" else STAGES
    for stage in stages:
        for name in config.routes.get(stage, []):
            if name not in active:
                active.append(name)
    return active


@providers_app.command("check")
def providers_check(
    config: Annotated[Path, typer.Option("--config", help="YAML конфигурации прогона")],
) -> None:
    """Показать статусы активных профилей без запросов и без запуска CLI."""
    try:
        cfg = _load_config_cli(config)
    except _UserError as exc:
        _fail_user(exc)
    active = _active_profile_names(cfg)
    items: list[dict[str, Any]] = []
    for name in active:
        profile = cfg.providers[name]
        check = check_profile(profile, env=os.environ)
        item = check.model_dump(mode="json")
        item.update(
            {
                "model": profile.model,
                "auth": profile.auth,
                "billing": profile.billing,
                "overage_disabled_confirmed": bool(
                    profile.overage_disabled_confirmed
                ),
            }
        )
        items.append(item)
    ok = all(item["status"] == "configured" for item in items)
    payload = {
        "version": "providers-check-1",
        "config": str(config),
        "active_profiles": active,
        "profiles": items,
        "ok": ok,
        "network_requests": 0,
        "generation_started": False,
        "note": (
            "Static check only: no provider is called. Subscription CLI and "
            "Go subscription profiles remain unverified until providers probe."
        ),
    }
    _emit(payload)
    if not ok:
        raise typer.Exit(code=1)


@providers_app.command("probe")
def providers_probe(
    profile: Annotated[str, typer.Option("--profile", help="Имя профиля из providers")],
    config: Annotated[Path, typer.Option("--config", help="YAML конфигурации прогона")],
) -> None:
    """Отправить ровно один минимальный тест через общий контракт провайдера."""
    try:
        cfg = _load_config_cli(config)
    except _UserError as exc:
        _fail_user(exc)
    if profile not in cfg.providers:
        _fail(
            f"unknown profile {profile!r}; configured profiles: "
            f"{', '.join(sorted(cfg.providers))}",
            error="unknown_profile",
        )
    report = probe_profile(cfg.providers[profile], env=os.environ)
    payload = report.model_dump(mode="json")
    payload["note"] = (
        "One minimal connection test through the same provider contract; "
        "no dataset content is sent, no retries or fallback profiles are used."
    )
    _emit(payload)
    if report.status != "ok":
        raise typer.Exit(code=1)


__all__ = ["app"]
