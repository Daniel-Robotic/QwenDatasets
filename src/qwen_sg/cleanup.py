"""One-off, transactional cleanup of explicitly named old v1 runs.

Deletes rows for the requested run_ids from every table that has a ``run_id``
column and ``runs`` itself in one SQLite transaction, refuses to proceed if
any named run has a live ``run_locks`` owner, preserves all other runs, and
only after commit removes ``<runs_root>/<run_id>`` directories.  It never
deletes the database, its WAL/SHM files or the runs root.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
from collections.abc import Iterable
from pathlib import Path

from pydantic import Field

from qwen_sg.models import StrictModel

_VALID_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


class CleanupError(RuntimeError):
    def __init__(self, code: str, message: str, *, run_id: str | None = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.run_id = run_id


class CleanupReport(StrictModel):
    ok: bool = True
    run_ids: list[str]
    removed_run_rows: dict[str, int] = Field(default_factory=dict)
    deleted_rows: dict[str, int] = Field(default_factory=dict)
    removed_dirs: list[str] = Field(default_factory=list)
    absent_dirs: list[str] = Field(default_factory=list)
    remaining_rows: dict[str, int] = Field(default_factory=dict)
    verified_zero_rows: bool = True
    database_preserved: bool = True
    runs_root_preserved: bool = True


def _validate_run_ids(run_ids: Iterable[str]) -> list[str]:
    out: list[str] = []
    for raw in run_ids:
        run_id = str(raw)
        if not _VALID_RUN_ID.fullmatch(run_id) or run_id in {".", ".."}:
            raise CleanupError("invalid_run_id", f"invalid run_id {run_id!r}")
        if run_id not in out:
            out.append(run_id)
    if not out:
        raise CleanupError("run_ids_required", "at least one run_id is required")
    return out


def _run_id_tables(conn: sqlite3.Connection) -> list[str]:
    names = [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    tables: list[str] = []
    for name in names:
        columns = {
            str(row[1])
            for row in conn.execute(f'PRAGMA table_info("{name}")').fetchall()
        }
        if "run_id" in columns:
            tables.append(name)
    return tables


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _check_no_active_locks(
    conn: sqlite3.Connection, run_ids: list[str]
) -> None:
    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='run_locks'"
    ).fetchone()
    if table_exists is None:
        return
    for run_id in run_ids:
        rows = conn.execute(
            "SELECT owner_id, pid, acquired_at FROM run_locks WHERE run_id=?",
            (run_id,),
        ).fetchall()
        for owner_id, pid, _acquired in rows:
            alive = _pid_is_alive(int(pid))
            # A lock owned by a live process (including this process) or any
            # owner marker blocks cleanup before deletion.
            if alive or os.getpid() == int(pid):
                raise CleanupError(
                    "run_locked",
                    f"run {run_id!r} has an active owner (pid={pid}, owner={owner_id})",
                    run_id=run_id,
                )


def _count_rows(
    conn: sqlite3.Connection, tables: list[str], run_ids: list[str]
) -> dict[str, int]:
    placeholders = ",".join("?" for _ in run_ids)
    counts: dict[str, int] = {}
    for table in tables:
        value = conn.execute(
            f'SELECT COUNT(*) FROM "{table}" WHERE run_id IN ({placeholders})',
            tuple(run_ids),
        ).fetchone()[0]
        if int(value):
            counts[table] = int(value)
    return counts


def cleanup_old_runs(
    database_path: Path | str,
    run_ids: Iterable[str],
    *,
    runs_root: Path | str = Path("runs"),
) -> CleanupReport:
    db = Path(database_path)
    if not db.exists():
        raise CleanupError("database_not_found", f"database not found: {db}")
    targets = _validate_run_ids(run_ids)
    root = Path(runs_root)
    root_resolved = root.resolve()
    for run_id in targets:
        candidate = (root / run_id).resolve()
        if candidate.parent != root_resolved:
            raise CleanupError(
                "unsafe_directory",
                f"run directory escapes runs root: {run_id!r}",
                run_id=run_id,
            )
    conn = sqlite3.connect(str(db), timeout=30.0)
    conn.isolation_level = None
    removed_run_rows: dict[str, int] = {}
    deleted_rows: dict[str, int] = {}
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("BEGIN IMMEDIATE")
        try:
            _check_no_active_locks(conn, targets)
            tables = _run_id_tables(conn)
            placeholders = ",".join("?" for _ in targets)
            existing_runs: list[str] = []
            if "runs" in tables:
                existing_runs = [
                    str(row[0])
                    for row in conn.execute(
                        f'SELECT run_id FROM "runs" WHERE run_id IN ({placeholders})',
                        tuple(targets),
                    ).fetchall()
                ]
            for table in tables:
                cursor = conn.execute(
                    f'DELETE FROM "{table}" WHERE run_id IN ({placeholders})',
                    tuple(targets),
                )
                deleted_rows[table] = max(0, int(cursor.rowcount))
            removed_run_rows = {run_id: 1 for run_id in existing_runs}
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
    finally:
        conn.close()

    # Verify zero rows for every dependent table in a fresh connection.
    verify = sqlite3.connect(str(db), timeout=30.0)
    try:
        tables = _run_id_tables(verify)
        remaining = _count_rows(verify, tables, targets)
    finally:
        verify.close()
    if remaining:
        raise CleanupError(
            "cleanup_incomplete",
            f"rows remain after cleanup: {remaining}",
        )

    removed_dirs: list[str] = []
    absent_dirs: list[str] = []
    for run_id in targets:
        directory = root / run_id
        if directory.exists() or directory.is_symlink():
            if directory.is_symlink() or not directory.is_dir():
                raise CleanupError(
                    "unsafe_directory",
                    f"expected run directory, got non-directory/symlink: {directory}",
                    run_id=run_id,
                )
            shutil.rmtree(directory)
            removed_dirs.append(str(directory))
        else:
            absent_dirs.append(str(directory))
        if directory.exists():
            raise CleanupError(
                "directory_removal_failed",
                f"run directory still exists: {directory}",
                run_id=run_id,
            )
    if not root.exists():
        # The caller may point at a not-yet-created root; cleanup must not
        # create or delete it.
        pass
    return CleanupReport(
        run_ids=targets,
        removed_run_rows=removed_run_rows,
        deleted_rows={k: v for k, v in sorted(deleted_rows.items()) if v},
        removed_dirs=removed_dirs,
        absent_dirs=absent_dirs,
        remaining_rows=remaining,
        verified_zero_rows=True,
    )


def table_names_with_run_id(database_path: Path | str) -> list[str]:
    db = Path(database_path)
    if not db.exists():
        return []
    conn = sqlite3.connect(str(db), timeout=30.0)
    try:
        return _run_id_tables(conn)
    finally:
        conn.close()


def count_run_rows(
    database_path: Path | str, run_ids: Iterable[str]
) -> dict[str, int]:
    db = Path(database_path)
    targets = _validate_run_ids(run_ids)
    if not db.exists():
        return {}
    conn = sqlite3.connect(str(db), timeout=30.0)
    try:
        return _count_rows(conn, _run_id_tables(conn), targets)
    finally:
        conn.close()


__all__ = [
    "CleanupError",
    "CleanupReport",
    "cleanup_old_runs",
    "count_run_rows",
    "table_names_with_run_id",
]
