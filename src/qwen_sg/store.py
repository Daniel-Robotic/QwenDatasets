"""SQLite persistence for runs, cases, attempts, traces and assembly checks.

Attempts and final case decisions are written transactionally.  Saved
successful responses are keyed by (run_id, case_id, stage, request_hash) so a
restarted process can replay them without calling a provider again.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

_DEFAULT_DATABASE_PATH: Path | None = None


def set_default_database_path(path: Path | str) -> None:
    global _DEFAULT_DATABASE_PATH
    _DEFAULT_DATABASE_PATH = Path(path)


def default_database_path() -> Path:
    env = os.environ.get("QWEN_SG_DATABASE")
    if env:
        return Path(env)
    if _DEFAULT_DATABASE_PATH is not None:
        return _DEFAULT_DATABASE_PATH
    return Path("runs/qwen_sg.sqlite3")


class RunConfigMismatch(RuntimeError):
    def __init__(self, run_id: str) -> None:
        super().__init__(
            f"run {run_id!r} already exists with a different configuration; use a new run_id"
        )
        self.run_id = run_id


class RunLockedError(RuntimeError):
    def __init__(self, run_id: str, owner: str | None = None) -> None:
        super().__init__(
            f"run {run_id!r} is already owned by another active coordinator"
        )
        self.run_id = run_id
        self.owner = owner


class RunBudgetError(RuntimeError):
    def __init__(self, message: str, *, error_class: str = "budget_change_requires_decision") -> None:
        super().__init__(message)
        self.error_class = error_class


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    config_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    catalog_hash TEXT NOT NULL,
    template_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    error_class TEXT,
    error_message TEXT,
    started_at REAL,
    updated_at REAL,
    contract_version TEXT NOT NULL DEFAULT 'sg-1',
    profile_version TEXT,
    profile_hash TEXT,
    consecutive_rejections INTEGER NOT NULL DEFAULT 0,
    pause_reason TEXT
);
CREATE TABLE IF NOT EXISTS cases (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    family TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT,
    answer_status TEXT,
    public_json TEXT NOT NULL,
    answer_json TEXT,
    program_json TEXT,
    rationale TEXT,
    patterns_json TEXT NOT NULL DEFAULT '[]',
    test_only INTEGER NOT NULL DEFAULT 0,
    operation TEXT,
    secondary_family TEXT,
    meta_json TEXT,
    contract_version TEXT NOT NULL DEFAULT 'sg-1',
    profile_version TEXT,
    profile_hash TEXT,
    binding_status TEXT,
    PRIMARY KEY (run_id, case_id)
);
CREATE TABLE IF NOT EXISTS attempts (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    request_hash TEXT NOT NULL,
    request_json TEXT,
    status TEXT NOT NULL,
    error_class TEXT,
    text TEXT,
    result_json TEXT,
    profile TEXT,
    provider TEXT,
    model TEXT,
    reservation_id TEXT,
    cost_usd TEXT,
    tokens INTEGER,
    estimate INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (run_id, case_id, stage, attempt)
);
CREATE TABLE IF NOT EXISTS reservations (
    run_id TEXT NOT NULL,
    reservation_id TEXT NOT NULL,
    case_id TEXT,
    stage TEXT,
    attempt INTEGER,
    profile TEXT,
    billing TEXT,
    reserved_usd TEXT,
    reserved_tokens INTEGER NOT NULL DEFAULT 0,
    input_tokens_est INTEGER NOT NULL DEFAULT 0,
    output_tokens_est INTEGER NOT NULL DEFAULT 0,
    tariff_json TEXT,
    status TEXT NOT NULL,
    actual_usd TEXT,
    actual_tokens INTEGER,
    estimate INTEGER NOT NULL DEFAULT 0,
    request_hash TEXT,
    provider_request_id TEXT,
    reason TEXT,
    PRIMARY KEY (run_id, reservation_id)
);
CREATE TABLE IF NOT EXISTS traces (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    passed INTEGER NOT NULL,
    terminal TEXT,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id, trace_id)
);
CREATE TABLE IF NOT EXISTS assembly_checks (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    check_id TEXT NOT NULL,
    passed INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id, check_id)
);
CREATE TABLE IF NOT EXISTS run_locks (
    run_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    pid INTEGER NOT NULL,
    acquired_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS budget_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    field TEXT,
    old_value TEXT,
    new_value TEXT,
    reason TEXT NOT NULL,
    config_hash_before TEXT,
    config_hash_after TEXT,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS dedup_vectors (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    structure_hash TEXT NOT NULL,
    vector_json TEXT NOT NULL,
    vector_source TEXT NOT NULL,
    model_hash TEXT,
    threshold REAL,
    group_id TEXT,
    semantic_key TEXT,
    PRIMARY KEY (run_id, case_id)
);
CREATE TABLE IF NOT EXISTS candidates (
    run_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    scenario_id TEXT NOT NULL,
    group_id TEXT,
    status TEXT NOT NULL,
    reason TEXT,
    meta_json TEXT,
    PRIMARY KEY (run_id, ordinal)
);
CREATE TABLE IF NOT EXISTS sg2_reports (
    run_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS v1_reports (
    run_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS v1_prompt_snapshots (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    role TEXT NOT NULL,
    variant TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id, role, variant)
);
CREATE TABLE IF NOT EXISTS v1_diagnostics (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    family TEXT NOT NULL,
    stage TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    diagnostic_index INTEGER NOT NULL,
    artifact TEXT NOT NULL,
    code TEXT NOT NULL,
    path_json TEXT NOT NULL,
    message TEXT NOT NULL,
    node_id TEXT,
    edge_index INTEGER,
    PRIMARY KEY (run_id, case_id, stage, attempt, diagnostic_index)
);
CREATE TABLE IF NOT EXISTS v1_program_versions (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    request_hash TEXT NOT NULL,
    variant TEXT NOT NULL,
    status TEXT NOT NULL,
    answer_json TEXT,
    raw_text TEXT,
    verification_json TEXT,
    cost_usd TEXT,
    tokens INTEGER,
    estimate INTEGER NOT NULL DEFAULT 0,
    prompt_snapshot_sha256 TEXT,
    PRIMARY KEY (run_id, case_id, attempt)
);
CREATE TABLE IF NOT EXISTS v1_run_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    reason TEXT NOT NULL,
    counter INTEGER NOT NULL DEFAULT 0,
    threshold INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT
);
CREATE TABLE IF NOT EXISTS v1_smoke_reports (
    run_id TEXT PRIMARY KEY,
    report_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cases_run_status ON cases(run_id, status);
CREATE INDEX IF NOT EXISTS idx_attempts_run_status ON attempts(run_id, status);
CREATE INDEX IF NOT EXISTS idx_reservations_run_status ON reservations(run_id, status);
CREATE INDEX IF NOT EXISTS idx_dedup_vectors_run_hash
    ON dedup_vectors(run_id, request_hash);
"""


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


class Store:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if self.path.parent and str(self.path.parent) not in {"", "."}:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.commit()
        self._closed = False
        self._batch_depth = 0
        self._savepoint_counter = 0

    def _migrate(self) -> None:
        case_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(cases)").fetchall()
        }
        case_additions = {
            "patterns_json": "TEXT NOT NULL DEFAULT '[]'",
            "test_only": "INTEGER NOT NULL DEFAULT 0",
            "operation": "TEXT",
            "secondary_family": "TEXT",
            "meta_json": "TEXT",
            "contract_version": "TEXT NOT NULL DEFAULT 'sg-1'",
            "profile_version": "TEXT",
            "profile_hash": "TEXT",
            "binding_status": "TEXT",
            "episode_id": "TEXT",
            "parent_case_id": "TEXT",
            "source_trace_id": "TEXT",
            "split": "TEXT",
            "mode": "TEXT",
            "vocabulary": "TEXT",
            "rules_version": "TEXT",
            "preference_json": "TEXT",
            "hidden_checks_json": "TEXT",
        }
        for name, ddl in case_additions.items():
            if name not in case_columns:
                self._conn.execute(f"ALTER TABLE cases ADD COLUMN {name} {ddl}")
        run_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(runs)").fetchall()
        }
        run_additions = {
            "started_at": "REAL",
            "updated_at": "REAL",
            "contract_version": "TEXT NOT NULL DEFAULT 'sg-1'",
            "profile_version": "TEXT",
            "profile_hash": "TEXT",
            "consecutive_rejections": "INTEGER NOT NULL DEFAULT 0",
            "pause_reason": "TEXT",
        }
        for name, ddl in run_additions.items():
            if name not in run_columns:
                self._conn.execute(f"ALTER TABLE runs ADD COLUMN {name} {ddl}")
        attempt_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(attempts)").fetchall()
        }
        attempt_additions = {
            "reservation_id": "TEXT",
            "cost_usd": "TEXT",
            "tokens": "INTEGER",
            "estimate": "INTEGER NOT NULL DEFAULT 0",
        }
        for name, ddl in attempt_additions.items():
            if name not in attempt_columns:
                self._conn.execute(f"ALTER TABLE attempts ADD COLUMN {name} {ddl}")
        dedup_columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(dedup_vectors)").fetchall()
        }
        if "semantic_key" not in dedup_columns:
            self._conn.execute(
                "ALTER TABLE dedup_vectors ADD COLUMN semantic_key TEXT"
            )

    @contextmanager
    def _write(self) -> Iterator[None]:
        """Commit per operation, or use a savepoint inside ``batch()``."""
        if self._batch_depth > 0:
            self._savepoint_counter += 1
            name = f"sp_{self._savepoint_counter}"
            self._conn.execute(f"SAVEPOINT {name}")
            try:
                yield
            except BaseException:
                self._conn.execute(f"ROLLBACK TO {name}")
                self._conn.execute(f"RELEASE {name}")
                raise
            else:
                self._conn.execute(f"RELEASE {name}")
        else:
            with self._conn:
                yield

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Group many multi-statement writes into one SQLite transaction.

        Used by the scale benchmark (and safe for any caller): individual
        methods still behave atomically via savepoints, while the outer
        transaction commits once at the batch end or rolls the whole batch
        back on interruption.
        """
        if self._batch_depth > 0:
            with self._write():
                yield
            return
        self._conn.execute("BEGIN")
        self._batch_depth = 1
        try:
            yield
        except BaseException:
            self._batch_depth = 0
            self._conn.rollback()
            raise
        else:
            self._batch_depth = 0
            self._conn.commit()

    def close(self) -> None:
        if not self._closed:
            self._conn.close()
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------ runs
    def create_or_verify_run(
        self,
        run_id: str,
        *,
        fingerprint: str,
        config_json: str,
        seed: int,
        catalog_hash: str,
        template_hash: str,
        contract_version: str = "sg-1",
        profile_version: str | None = None,
        profile_hash: str | None = None,
    ) -> bool:
        row = self.get_run(run_id)
        now = time.time()
        if row is not None:
            if row["fingerprint"] != fingerprint:
                raise RunConfigMismatch(run_id)
            if row.get("contract_version", "sg-1") != contract_version:
                raise RunConfigMismatch(run_id)
            if (
                row.get("profile_hash") is not None
                and profile_hash is not None
                and row.get("profile_hash") != profile_hash
            ):
                raise RunConfigMismatch(run_id)
            with self._write():
                self._conn.execute(
                    "UPDATE runs SET status='running', error_class=NULL, error_message=NULL, "
                    "pause_reason=NULL, started_at=COALESCE(started_at, ?), updated_at=? WHERE run_id=?",
                    (now, now, run_id),
                )
            return False
        with self._write():
            self._conn.execute(
                "INSERT INTO runs(run_id, fingerprint, config_json, seed, catalog_hash, template_hash, "
                "status, started_at, updated_at, contract_version, profile_version, profile_hash) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    fingerprint,
                    config_json,
                    seed,
                    catalog_hash,
                    template_hash,
                    "running",
                    now,
                    now,
                    contract_version,
                    profile_version,
                    profile_hash,
                ),
            )
        return True

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return _row(
            self._conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        )

    def update_run_status(
        self,
        run_id: str,
        status: str,
        *,
        error_class: str | None = None,
        error_message: str | None = None,
        pause_reason: str | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE runs SET status=?, error_class=?, error_message=?, pause_reason=?, updated_at=? WHERE run_id=?",
                (status, error_class, error_message, pause_reason, time.time(), run_id),
            )

    def update_run_fingerprint(
        self, run_id: str, *, fingerprint: str, config_json: str
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE runs SET fingerprint=?, config_json=?, updated_at=? WHERE run_id=?",
                (fingerprint, config_json, time.time(), run_id),
            )

    # ------------------------------------------------------------------ locks
    def acquire_run_lock(self, run_id: str) -> str:
        """Acquire the single-coordinator lock for a run.

        Returns an owner token that must be passed to ``release_run_lock``.
        A stale lock whose process is no longer alive is reclaimed; a live
        coordinator (including another task/connection in this process) is
        protected against concurrent ownership.
        """
        owner = uuid.uuid4().hex
        pid = os.getpid()
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT * FROM run_locks WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is not None:
                row_pid = int(row["pid"])
                alive = False
                if row_pid == pid:
                    alive = True
                else:
                    try:
                        os.kill(row_pid, 0)
                        alive = True
                    except ProcessLookupError:
                        alive = False
                    except PermissionError:
                        alive = True
                if alive:
                    self._conn.execute("ROLLBACK")
                    raise RunLockedError(run_id, owner=row["owner_id"])
                self._conn.execute("DELETE FROM run_locks WHERE run_id=?", (run_id,))
            self._conn.execute(
                "INSERT INTO run_locks(run_id, owner_id, pid, acquired_at) VALUES (?,?,?,?)",
                (run_id, owner, pid, now),
            )
            self._conn.commit()
            return owner
        except RunLockedError:
            raise
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def release_run_lock(self, run_id: str, owner_id: str) -> None:
        with self._write():
            self._conn.execute(
                "DELETE FROM run_locks WHERE run_id=? AND owner_id=?",
                (run_id, owner_id),
            )

    def get_run_lock(self, run_id: str) -> dict[str, Any] | None:
        return _row(
            self._conn.execute(
                "SELECT * FROM run_locks WHERE run_id=?", (run_id,)
            ).fetchone()
        )

    # -------------------------------------------------------------- attempts
    def next_attempt_number(self, run_id: str, case_id: str, stage: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(attempt), 0) AS m FROM attempts WHERE run_id=? AND case_id=? AND stage=?",
            (run_id, case_id, stage),
        ).fetchone()
        return int(row["m"]) + 1

    def record_attempt(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        attempt: int,
        request_hash: str,
        status: str,
        *,
        request_json: str | None = None,
        result_json: str | None = None,
        text: str | None = None,
        error_class: str | None = None,
        profile: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        reservation_id: str | None = None,
        cost_usd: str | None = None,
        tokens: int | None = None,
        estimate: bool = False,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO attempts(run_id, case_id, stage, attempt, request_hash, "
                "request_json, status, error_class, text, result_json, profile, provider, model, "
                "reservation_id, cost_usd, tokens, estimate) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    case_id,
                    stage,
                    attempt,
                    request_hash,
                    request_json,
                    status,
                    error_class,
                    text,
                    result_json,
                    profile,
                    provider,
                    model,
                    reservation_id,
                    cost_usd,
                    tokens,
                    1 if estimate else 0,
                ),
            )

    # ------------------------------------------------- reservations / attempts
    def begin_attempt_with_reservation(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        attempt: int,
        request_hash: str,
        request_json: str | None,
        reservation: dict[str, Any],
    ) -> str:
        """Atomically persist a reservation and its reserved attempt row."""
        rid = str(reservation["reservation_id"])
        with self._write():
            self._conn.execute(
                "INSERT INTO reservations(run_id, reservation_id, case_id, stage, attempt, "
                "profile, billing, reserved_usd, reserved_tokens, input_tokens_est, "
                "output_tokens_est, tariff_json, status, actual_usd, actual_tokens, "
                "estimate, request_hash, provider_request_id, reason) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    rid,
                    case_id,
                    stage,
                    attempt,
                    reservation.get("profile"),
                    reservation.get("billing"),
                    reservation.get("reserved_usd"),
                    int(reservation.get("reserved_tokens", 0)),
                    int(reservation.get("input_tokens_est", 0)),
                    int(reservation.get("output_tokens_est", 0)),
                    reservation.get("tariff_json"),
                    str(reservation.get("status", "reserved")),
                    reservation.get("actual_usd"),
                    reservation.get("actual_tokens"),
                    1 if reservation.get("estimate") else 0,
                    reservation.get("request_hash"),
                    reservation.get("provider_request_id"),
                    reservation.get("reason"),
                ),
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO attempts(run_id, case_id, stage, attempt, request_hash, "
                "request_json, status, error_class, text, result_json, profile, provider, model, "
                "reservation_id, cost_usd, tokens, estimate) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    case_id,
                    stage,
                    attempt,
                    request_hash,
                    request_json,
                    "reserved",
                    None,
                    None,
                    None,
                    reservation.get("profile"),
                    None,
                    None,
                    rid,
                    None,
                    None,
                    0,
                ),
            )
        return rid

    def mark_attempt_sent(
        self, run_id: str, case_id: str, stage: str, attempt: int, reservation_id: str
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE attempts SET status='sent' WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                (run_id, case_id, stage, attempt),
            )
            self._conn.execute(
                "UPDATE reservations SET status='sent' WHERE run_id=? AND reservation_id=?",
                (run_id, reservation_id),
            )

    def abort_attempt_before_send(
        self, run_id: str, case_id: str, stage: str, attempt: int, reservation_id: str
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE attempts SET status='aborted' WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                (run_id, case_id, stage, attempt),
            )
            self._conn.execute(
                "UPDATE reservations SET status='released', reason='interrupted_before_send' "
                "WHERE run_id=? AND reservation_id=?",
                (run_id, reservation_id),
            )

    def finish_attempt_ok(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        attempt: int,
        reservation_id: str,
        *,
        text: str | None,
        result_json: str | None,
        profile: str | None,
        provider: str | None,
        model: str | None,
        actual_usd: str | None,
        actual_tokens: int,
        estimate: bool,
        provider_request_id: str | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE attempts SET status='ok', text=?, result_json=?, profile=?, provider=?, "
                "model=?, cost_usd=?, tokens=?, estimate=? "
                "WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                (
                    text,
                    result_json,
                    profile,
                    provider,
                    model,
                    actual_usd,
                    actual_tokens,
                    1 if estimate else 0,
                    run_id,
                    case_id,
                    stage,
                    attempt,
                ),
            )
            self._conn.execute(
                "UPDATE reservations SET status='reconciled', actual_usd=?, actual_tokens=?, "
                "estimate=?, provider_request_id=? WHERE run_id=? AND reservation_id=?",
                (
                    actual_usd,
                    actual_tokens,
                    1 if estimate else 0,
                    provider_request_id,
                    run_id,
                    reservation_id,
                ),
            )

    def finish_attempt_error(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        attempt: int,
        reservation_id: str,
        *,
        status: str,
        error_class: str | None,
        reservation_status: str,
        actual_usd: str | None = None,
        actual_tokens: int | None = None,
        estimate: bool = False,
        reason: str | None = None,
        profile: str | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE attempts SET status=?, error_class=?, profile=COALESCE(?, profile), "
                "provider=COALESCE(?, provider), model=COALESCE(?, model), cost_usd=?, tokens=?, "
                "estimate=? WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                (
                    status,
                    error_class,
                    profile,
                    provider,
                    model,
                    actual_usd,
                    actual_tokens,
                    1 if estimate else 0,
                    run_id,
                    case_id,
                    stage,
                    attempt,
                ),
            )
            self._conn.execute(
                "UPDATE reservations SET status=?, actual_usd=COALESCE(?, actual_usd), "
                "actual_tokens=COALESCE(?, actual_tokens), estimate=?, reason=? "
                "WHERE run_id=? AND reservation_id=?",
                (
                    reservation_status,
                    actual_usd,
                    actual_tokens,
                    1 if estimate else 0,
                    reason,
                    run_id,
                    reservation_id,
                ),
            )

    def reservations_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM reservations WHERE run_id=? ORDER BY rowid", (run_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def reservations_for_case(self, run_id: str, case_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM reservations WHERE run_id=? AND case_id=? ORDER BY rowid",
            (run_id, case_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def has_uncertain(self, run_id: str, case_id: str, stage: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM attempts WHERE run_id=? AND case_id=? AND stage=? "
            "AND status='uncertain' LIMIT 1",
            (run_id, case_id, stage),
        ).fetchone()
        return row is not None

    def uncertain_attempts(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM attempts WHERE run_id=? AND status='uncertain' "
            "ORDER BY case_id, stage, attempt",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def recover_stale_attempts(self, run_id: str) -> dict[str, int]:
        """Mark crashed sent attempts uncertain and release pre-send reserves."""
        aborted = 0
        uncertain = 0
        with self._write():
            sent = self._conn.execute(
                "SELECT * FROM attempts WHERE run_id=? AND status='sent'", (run_id,)
            ).fetchall()
            for row in sent:
                self._conn.execute(
                    "UPDATE attempts SET status='uncertain', error_class='uncertain' "
                    "WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                    (run_id, row["case_id"], row["stage"], row["attempt"]),
                )
                if row["reservation_id"]:
                    self._conn.execute(
                        "UPDATE reservations SET status='uncertain', reason='recovered_after_crash' "
                        "WHERE run_id=? AND reservation_id=?",
                        (run_id, row["reservation_id"]),
                    )
                uncertain += 1
            reserved = self._conn.execute(
                "SELECT * FROM attempts WHERE run_id=? AND status='reserved'", (run_id,)
            ).fetchall()
            for row in reserved:
                self._conn.execute(
                    "UPDATE attempts SET status='aborted', error_class='interrupted_before_send' "
                    "WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                    (run_id, row["case_id"], row["stage"], row["attempt"]),
                )
                if row["reservation_id"]:
                    self._conn.execute(
                        "UPDATE reservations SET status='released', reason='recovered_before_send' "
                        "WHERE run_id=? AND reservation_id=?",
                        (run_id, row["reservation_id"]),
                    )
                aborted += 1
        return {"aborted": aborted, "uncertain": uncertain}

    def resolve_uncertain_attempts(
        self, run_id: str, *, outcome: str = "abandon"
    ) -> int:
        rows = self.uncertain_attempts(run_id)
        if not rows:
            return 0
        with self._write():
            for row in rows:
                self._conn.execute(
                    "UPDATE attempts SET status='uncertain_resolved', error_class=COALESCE(error_class,'uncertain') "
                    "WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                    (run_id, row["case_id"], row["stage"], row["attempt"]),
                )
                if row["reservation_id"]:
                    if outcome == "abandon":
                        self._conn.execute(
                            "UPDATE reservations SET status='reconciled', "
                            "actual_usd=COALESCE(actual_usd, reserved_usd), "
                            "actual_tokens=COALESCE(actual_tokens, reserved_tokens), "
                            "estimate=1, reason='abandon_uncertain' "
                            "WHERE run_id=? AND reservation_id=?",
                            (run_id, row["reservation_id"]),
                        )
                    else:
                        self._conn.execute(
                            "UPDATE reservations SET status='released', reason='resolved_uncertain_released' "
                            "WHERE run_id=? AND reservation_id=?",
                            (run_id, row["reservation_id"]),
                        )
        return len(rows)

    # ---------------------------------------------------------- budget decisions
    def record_budget_decision(
        self,
        run_id: str,
        *,
        kind: str,
        reason: str,
        field: str | None = None,
        old_value: str | None = None,
        new_value: str | None = None,
        config_hash_before: str | None = None,
        config_hash_after: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT INTO budget_decisions(run_id, kind, field, old_value, new_value, "
                "reason, config_hash_before, config_hash_after, payload_json) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    kind,
                    field,
                    old_value,
                    new_value,
                    reason,
                    config_hash_before,
                    config_hash_after,
                    json.dumps(payload or {}, ensure_ascii=False, sort_keys=True),
                ),
            )

    def budget_decisions(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM budget_decisions WHERE run_id=? ORDER BY decision_id",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------ dedup index
    def save_dedup_vector(
        self,
        run_id: str,
        *,
        case_id: str,
        request_hash: str,
        structure_hash: str,
        vector: list[float],
        vector_source: str,
        model_hash: str | None,
        threshold: float | None,
        group_id: str | None,
        semantic_key: str | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO dedup_vectors(run_id, case_id, request_hash, "
                "structure_hash, vector_json, vector_source, model_hash, threshold, "
                "group_id, semantic_key) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    case_id,
                    request_hash,
                    structure_hash,
                    json.dumps([round(float(v), 8) for v in vector]),
                    vector_source,
                    model_hash,
                    threshold,
                    group_id,
                    semantic_key,
                ),
            )

    def dedup_vectors_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM dedup_vectors WHERE run_id=? ORDER BY rowid", (run_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    # -------------------------------------------------------------- candidates
    def record_candidate(
        self,
        run_id: str,
        ordinal: int,
        scenario_id: str,
        status: str,
        *,
        group_id: str | None = None,
        reason: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO candidates(run_id, ordinal, scenario_id, group_id, "
                "status, reason, meta_json) VALUES (?,?,?,?,?,?,?)",
                (
                    run_id,
                    ordinal,
                    scenario_id,
                    group_id,
                    status,
                    reason,
                    json.dumps(meta, ensure_ascii=False, sort_keys=True)
                    if meta is not None
                    else None,
                ),
            )

    def candidates_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM candidates WHERE run_id=? ORDER BY ordinal", (run_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def count_candidates(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM candidates WHERE run_id=?", (run_id,)
        ).fetchone()
        return int(row["c"]) if row is not None else 0

    def saved_response(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        return _row(
            self._conn.execute(
                "SELECT * FROM attempts WHERE run_id=? AND case_id=? AND stage=? "
                "AND request_hash=? AND status='ok' ORDER BY attempt DESC LIMIT 1",
                (run_id, case_id, stage, request_hash),
            ).fetchone()
        )

    def mark_attempt_rejected(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        attempt: int,
        error_code: str,
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE attempts SET status='rejected', error_class=? "
                "WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                (error_code, run_id, case_id, stage, attempt),
            )

    def attempts_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM attempts WHERE run_id=? ORDER BY case_id, stage, attempt",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def current_stage(self, run_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT stage FROM attempts WHERE run_id=? ORDER BY rowid DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        return str(row["stage"]) if row is not None else None

    def attempts_for_case(self, run_id: str, case_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM attempts WHERE run_id=? AND case_id=? ORDER BY stage, attempt",
            (run_id, case_id),
        ).fetchall()
        return [dict(row) for row in rows]

    # ----------------------------------------------------------------- cases
    def get_case(self, run_id: str, case_id: str) -> dict[str, Any] | None:
        return _row(
            self._conn.execute(
                "SELECT * FROM cases WHERE run_id=? AND case_id=?",
                (run_id, case_id),
            ).fetchone()
        )

    def list_cases(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM cases WHERE run_id=? ORDER BY case_id", (run_id,)
        ).fetchall()
        return [dict(row) for row in rows]

    def finalize_case(
        self,
        run_id: str,
        case_id: str,
        *,
        group_id: str,
        family: str,
        status: str,
        reason: str | None,
        public_json: str,
        answer_status: str | None = None,
        answer_json: str | None = None,
        program_json: str | None = None,
        rationale: str | None = None,
        traces: list[dict[str, Any]] | None = None,
        assembly_checks: list[dict[str, Any]] | None = None,
        patterns: list[str] | None = None,
        test_only: bool = False,
        operation: str | None = None,
        secondary_family: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        import json

        patterns_json = json.dumps(
            list(patterns or []), ensure_ascii=False, separators=(",", ":")
        )
        meta_json = (
            json.dumps(meta, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if meta is not None
            else None
        )
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO cases(run_id, case_id, group_id, family, status, reason, "
                "answer_status, public_json, answer_json, program_json, rationale, "
                "patterns_json, test_only, operation, secondary_family, meta_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    case_id,
                    group_id,
                    family,
                    status,
                    reason,
                    answer_status,
                    public_json,
                    answer_json,
                    program_json,
                    rationale,
                    patterns_json,
                    1 if test_only else 0,
                    operation,
                    secondary_family,
                    meta_json,
                ),
            )
            for trace in traces or []:
                self._conn.execute(
                    "INSERT OR REPLACE INTO traces(run_id, case_id, trace_id, passed, terminal, payload_json) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        run_id,
                        case_id,
                        trace["trace_id"],
                        1 if trace.get("passed") else 0,
                        trace.get("terminal"),
                        trace["payload_json"],
                    ),
                )
            for check in assembly_checks or []:
                self._conn.execute(
                    "INSERT OR REPLACE INTO assembly_checks(run_id, case_id, check_id, passed, payload_json) "
                    "VALUES (?,?,?,?,?)",
                    (
                        run_id,
                        case_id,
                        check.get("check_id", "main"),
                        1 if check.get("passed") else 0,
                        check["payload_json"],
                    ),
                )

    def finalize_sg2_case(
        self,
        run_id: str,
        case_id: str,
        *,
        group_id: str,
        family: str,
        status: str,
        reason: str | None,
        public_json: str,
        answer_status: str | None = None,
        answer_json: str | None = None,
        program_json: str | None = None,
        rationale: str | None = None,
        traces: list[dict[str, Any]] | None = None,
        checks: list[dict[str, Any]] | None = None,
        patterns: list[str] | None = None,
        test_only: bool = False,
        operation: str | None = None,
        secondary_family: str | None = None,
        meta: dict[str, Any] | None = None,
        profile_version: str | None = None,
        profile_hash: str | None = None,
        binding_status: str | None = None,
    ) -> None:
        self.finalize_case(
            run_id,
            case_id,
            group_id=group_id,
            family=family,
            status=status,
            reason=reason,
            public_json=public_json,
            answer_status=answer_status,
            answer_json=answer_json,
            program_json=program_json,
            rationale=rationale,
            traces=traces,
            assembly_checks=checks,
            patterns=patterns,
            test_only=test_only,
            operation=operation,
            secondary_family=secondary_family,
            meta=meta,
        )
        with self._write():
            self._conn.execute(
                "UPDATE cases SET contract_version='sg-2', profile_version=?, "
                "profile_hash=?, binding_status=? WHERE run_id=? AND case_id=?",
                (profile_version, profile_hash, binding_status, run_id, case_id),
            )

    def finalize_v1_case(
        self,
        run_id: str,
        case_id: str,
        *,
        group_id: str,
        episode_id: str | None,
        family: str,
        status: str,
        reason: str | None,
        public_json: str,
        answer_status: str | None = None,
        answer_json: str | None = None,
        program_json: str | None = None,
        rationale: str | None = None,
        traces: list[dict[str, Any]] | None = None,
        checks: list[dict[str, Any]] | None = None,
        patterns: list[str] | None = None,
        test_only: bool = False,
        operation: str | None = None,
        secondary_family: str | None = None,
        meta: dict[str, Any] | None = None,
        profile_version: str | None = None,
        profile_hash: str | None = None,
        parent_case_id: str | None = None,
        source_trace_id: str | None = None,
        split: str | None = None,
        mode: str | None = None,
        vocabulary: str | None = None,
        rules_version: str | None = None,
        preference: dict[str, Any] | None = None,
        hidden_checks: dict[str, Any] | None = None,
    ) -> None:
        self.finalize_case(
            run_id,
            case_id,
            group_id=group_id,
            family=family,
            status=status,
            reason=reason,
            public_json=public_json,
            answer_status=answer_status,
            answer_json=answer_json,
            program_json=program_json,
            rationale=rationale,
            traces=traces,
            assembly_checks=checks,
            patterns=patterns,
            test_only=test_only,
            operation=operation,
            secondary_family=secondary_family,
            meta=meta,
        )
        preference_json = (
            json.dumps(preference, ensure_ascii=False, sort_keys=True)
            if preference is not None
            else None
        )
        hidden_json = (
            json.dumps(hidden_checks, ensure_ascii=False, sort_keys=True)
            if hidden_checks is not None
            else None
        )
        with self._write():
            self._conn.execute(
                "UPDATE cases SET contract_version='v1', profile_version=?, profile_hash=?, "
                "binding_status='binding_unverified', episode_id=?, parent_case_id=?, "
                "source_trace_id=?, split=?, mode=?, vocabulary=?, rules_version=?, "
                "preference_json=?, hidden_checks_json=? WHERE run_id=? AND case_id=?",
                (
                    profile_version,
                    profile_hash,
                    episode_id,
                    parent_case_id,
                    source_trace_id,
                    split,
                    mode,
                    vocabulary,
                    rules_version,
                    preference_json,
                    hidden_json,
                    run_id,
                    case_id,
                ),
            )

    def list_v1_cases(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM cases WHERE run_id=? AND contract_version='v1' "
            "ORDER BY case_id",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def save_v1_report(self, run_id: str, report_json: str) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO v1_reports(run_id, report_json) VALUES (?,?)",
                (run_id, report_json),
            )

    def load_v1_report(self, run_id: str) -> Any:
        row = self._conn.execute(
            "SELECT report_json FROM v1_reports WHERE run_id=?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        from qwen_sg.v1_corpus import V1CorpusReport

        return V1CorpusReport.model_validate_json(row["report_json"])

    def save_v1_prompt_snapshot(
        self,
        run_id: str,
        case_id: str,
        role: str,
        variant: str,
        sha256: str,
        payload_json: str,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO v1_prompt_snapshots"
                "(run_id, case_id, role, variant, sha256, payload_json) "
                "VALUES (?,?,?,?,?,?)",
                (run_id, case_id, role, variant, sha256, payload_json),
            )

    def v1_prompt_snapshots_for_case(
        self, run_id: str, case_id: str | None = None
    ) -> list[dict[str, Any]]:
        if case_id is None:
            rows = self._conn.execute(
                "SELECT * FROM v1_prompt_snapshots WHERE run_id=? "
                "ORDER BY case_id, role, variant",
                (run_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM v1_prompt_snapshots WHERE run_id=? AND case_id=? "
                "ORDER BY role, variant",
                (run_id, case_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_v1_diagnostics(
        self,
        run_id: str,
        case_id: str,
        stage: str,
        attempt: int,
        records: list[dict[str, Any]],
    ) -> None:
        with self._write():
            self._conn.execute(
                "DELETE FROM v1_diagnostics WHERE run_id=? AND case_id=? AND stage=? AND attempt=?",
                (run_id, case_id, stage, attempt),
            )
            for index, record in enumerate(records):
                self._conn.execute(
                    "INSERT INTO v1_diagnostics(run_id, case_id, family, stage, attempt, "
                    "diagnostic_index, artifact, code, path_json, message, node_id, edge_index) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        case_id,
                        str(record.get("family") or "unknown"),
                        stage,
                        int(attempt),
                        index,
                        str(record.get("artifact") or "validator"),
                        str(record["code"]),
                        json.dumps(list(record.get("path") or []), ensure_ascii=False),
                        str(record.get("message") or ""),
                        record.get("node_id"),
                        record.get("edge_index"),
                    ),
                )

    def v1_diagnostics_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM v1_diagnostics WHERE run_id=? "
            "ORDER BY case_id, stage, attempt, diagnostic_index",
            (run_id,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["path"] = json.loads(item.pop("path_json") or "[]")
            except Exception:  # noqa: BLE001
                item["path"] = []
            result.append(item)
        return result

    def v1_diagnostics_for_case(
        self, run_id: str, case_id: str
    ) -> list[dict[str, Any]]:
        return [
            item
            for item in self.v1_diagnostics_for_run(run_id)
            if item["case_id"] == case_id
        ]

    def save_v1_program_version(
        self,
        run_id: str,
        case_id: str,
        attempt: int,
        *,
        request_hash: str,
        variant: str,
        status: str,
        answer_json: str | None = None,
        raw_text: str | None = None,
        verification: dict[str, Any] | None = None,
        cost_usd: str | None = None,
        tokens: int | None = None,
        estimate: bool = False,
        prompt_snapshot_sha256: str | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO v1_program_versions(run_id, case_id, attempt, "
                "request_hash, variant, status, answer_json, raw_text, verification_json, "
                "cost_usd, tokens, estimate, prompt_snapshot_sha256) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    case_id,
                    int(attempt),
                    request_hash,
                    variant,
                    status,
                    answer_json,
                    raw_text,
                    json.dumps(verification or {}, ensure_ascii=False, sort_keys=True),
                    cost_usd,
                    tokens,
                    1 if estimate else 0,
                    prompt_snapshot_sha256,
                ),
            )

    def v1_program_versions_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM v1_program_versions WHERE run_id=? ORDER BY case_id, attempt",
            (run_id,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["verification"] = json.loads(item.pop("verification_json") or "{}")
            except Exception:  # noqa: BLE001
                item["verification"] = {}
            result.append(item)
        return result

    def v1_program_versions_for_case(
        self, run_id: str, case_id: str
    ) -> list[dict[str, Any]]:
        return [
            item
            for item in self.v1_program_versions_for_run(run_id)
            if item["case_id"] == case_id
        ]

    def record_v1_event(
        self,
        run_id: str,
        *,
        kind: str,
        reason: str,
        counter: int = 0,
        threshold: int = 0,
        payload: dict[str, Any] | None = None,
    ) -> None:
        with self._write():
            self._conn.execute(
                "INSERT INTO v1_run_events(run_id, kind, reason, counter, threshold, payload_json) "
                "VALUES (?,?,?,?,?,?)",
                (
                    run_id,
                    kind,
                    reason,
                    int(counter),
                    int(threshold),
                    json.dumps(payload or {}, ensure_ascii=False, sort_keys=True),
                ),
            )

    def v1_events_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM v1_run_events WHERE run_id=? ORDER BY event_id",
            (run_id,),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["payload"] = json.loads(item.pop("payload_json") or "{}")
            except Exception:  # noqa: BLE001
                item["payload"] = {}
            result.append(item)
        return result

    def get_consecutive_rejections(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT consecutive_rejections FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
        return int(row["consecutive_rejections"] or 0) if row is not None else 0

    def increment_consecutive_rejections(self, run_id: str) -> int:
        with self._write():
            self._conn.execute(
                "UPDATE runs SET consecutive_rejections=consecutive_rejections+1, updated_at=? "
                "WHERE run_id=?",
                (time.time(), run_id),
            )
        return self.get_consecutive_rejections(run_id)

    def reset_consecutive_rejections(self, run_id: str) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE runs SET consecutive_rejections=0, updated_at=? WHERE run_id=?",
                (time.time(), run_id),
            )

    def save_v1_smoke_report(self, run_id: str, report_json: str) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO v1_smoke_reports(run_id, report_json) VALUES (?,?)",
                (run_id, report_json),
            )

    def load_v1_smoke_report(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT report_json FROM v1_smoke_reports WHERE run_id=?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row["report_json"])
        except Exception:  # noqa: BLE001
            return None

    def list_sg2_cases(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM cases WHERE run_id=? AND contract_version='sg-2' "
            "ORDER BY case_id",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def save_sg2_report(self, run_id: str, report_json: str) -> None:
        with self._write():
            self._conn.execute(
                "INSERT OR REPLACE INTO sg2_reports(run_id, report_json) VALUES (?,?)",
                (run_id, report_json),
            )

    def load_sg2_report(self, run_id: str) -> Any:
        row = self._conn.execute(
            "SELECT report_json FROM sg2_reports WHERE run_id=?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        from qwen_sg.sg2_corpus import Sg2CorpusReport

        return Sg2CorpusReport.model_validate_json(row["report_json"])

    def update_case_status(
        self, run_id: str, case_id: str, *, status: str, reason: str | None
    ) -> None:
        with self._write():
            self._conn.execute(
                "UPDATE cases SET status=?, reason=? WHERE run_id=? AND case_id=?",
                (status, reason, run_id, case_id),
            )

    def traces_for_run(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM traces WHERE run_id=? ORDER BY case_id, trace_id",
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def traces_for_case(self, run_id: str, case_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM traces WHERE run_id=? AND case_id=? ORDER BY trace_id",
            (run_id, case_id),
        ).fetchall()
        return [dict(row) for row in rows]

    def assembly_checks_for_case(
        self, run_id: str, case_id: str
    ) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM assembly_checks WHERE run_id=? AND case_id=? ORDER BY check_id",
            (run_id, case_id),
        ).fetchall()
        return [dict(row) for row in rows]
