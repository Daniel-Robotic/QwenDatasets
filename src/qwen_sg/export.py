"""Deterministic, hash-verified export of a completed run.

Both paired variants (``direct`` and ``reasoning``) are published together
with a common manifest.  Publication is atomic: everything is written into a
temporary directory, pair consistency and all hashes are verified, and only
then is the directory renamed into place.  On any error no partial export is
published and an existing export remains unchanged.

Layout:
- pilot profile (all splits fit into ``shard_cases``):
  ``{variant}/{split}.jsonl``;
- large profile (a split exceeds ``shard_cases``):
  ``{variant}/{split}/part-{index:05d}.jsonl`` with identical shard
  boundaries for both variants.
- ``test_inputs.jsonl``: closed test prompts only (``case_id`` plus the raw
  system/user messages, no assistant/reference data);
- ``test_answers.jsonl``: closed test answers separately
  (``case_id``, canonical ``content``, ``rationale``);
- ``records.jsonl`` and ``report.json``: closed metadata/report.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.assembly import AssemblyCatalog, load_default_assembly_catalog
from qwen_sg.config import Config
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import AnswerParseError, Case, StrictModel, parse_answer
from qwen_sg.providers import catalog_path_for_name
from qwen_sg.rationale import validate_rationale_local
from qwen_sg.split import (
    SPLITS,
    CorpusReport,
    SplitError,
    answer_hash,
    assign_groups,
    context_hash,
    detect_deferred_route,
    load_cases,
    program_hash,
    request_messages,
    validate_corpus,
)
from qwen_sg.store import Store, default_database_path
from qwen_sg.variants import (
    THINK_CLOSE,
    THINK_OPEN,
    VariantError,
    extract_program,
    extract_rationale,
    serialize_pair,
)

VARIANTS: tuple[str, ...] = ("direct", "reasoning")
_DIRECT = "direct"
_REASONING = "reasoning"


class ExportError(RuntimeError):
    def __init__(self, message: str, report: CorpusReport | None = None) -> None:
        super().__init__(message)
        self.report = report
        self.errors = list(report.errors) if report is not None else []
        self.deficits = dict(report.deficits) if report is not None else {}


class Position(StrictModel):
    file: str
    line: int


class FileInfo(StrictModel):
    path: str
    sha256: str
    bytes: int
    lines: int = 0


class ManifestCase(StrictModel):
    case_id: str
    group_id: str
    split: str
    family: str
    status: str
    test_only: bool
    patterns: list[str] = Field(default_factory=list)
    context_sha256: str
    program_sha256: str
    answer_sha256: str
    rationale_sha256: str | None = None
    # Legacy direct position, kept for backward compatibility; both variant
    # positions live in ``positions``.
    file: str
    line: int
    positions: dict[str, Position] = Field(default_factory=dict)
    checks: dict[str, Any] = Field(default_factory=dict)
    trace_ids: list[str] = Field(default_factory=list)
    traces_passed: bool = True
    assembly_checks_passed: bool = True


class Manifest(StrictModel):
    version: Literal["manifest-2"] = "manifest-2"
    run_id: str
    seed: int
    config_hash: str
    variants: list[str] = Field(default_factory=lambda: list(VARIANTS))
    layout: Literal["flat", "sharded"] = "flat"
    shard_cases: int | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    unique_cases: int
    unique_groups: int
    splits: dict[str, int] = Field(default_factory=dict)
    files: dict[str, FileInfo] = Field(default_factory=dict)
    cases: list[ManifestCase] = Field(default_factory=list)
    records_sha256: str | None = None
    report_sha256: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


class Sg2ManifestCase(StrictModel):
    case_id: str
    group_id: str
    split: str
    family: str
    status: str
    test_only: bool
    patterns: list[str] = Field(default_factory=list)
    contract_version: Literal["sg-2"] = "sg-2"
    profile_version: str
    profile_hash: str
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    operation: str | None = None
    secondary_family: str | None = None
    context_sha256: str
    program_sha256: str
    answer_sha256: str
    rationale_sha256: str
    file: str
    line: int
    positions: dict[str, Position] = Field(default_factory=dict)
    checks: dict[str, Any] = Field(default_factory=dict)
    trace_ids: list[str] = Field(default_factory=list)
    required_trace_ids: list[str] = Field(default_factory=list)
    inapplicable_traces: dict[str, str] = Field(default_factory=dict)
    traces_passed: bool = True
    mandatory_traces_passed: bool = True
    assembly_checks_passed: bool = True


class Sg2Manifest(StrictModel):
    version: Literal["manifest-2"] = "manifest-2"
    contract_version: Literal["sg-2"] = "sg-2"
    run_id: str
    seed: int
    config_hash: str
    variants: list[str] = Field(default_factory=lambda: list(VARIANTS))
    layout: Literal["flat", "sharded"] = "flat"
    shard_cases: int | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    profile_version: str
    profile_hash: str
    snapshot_hash: str
    coverage: Literal["partial", "full"]
    gaps: list[str] = Field(default_factory=list)
    gaps_count: int = 0
    binding_status: Literal["binding_verified", "binding_unverified"] = "binding_unverified"
    full_release_allowed: bool = False
    full_release_reasons: list[str] = Field(default_factory=list)
    full_release_deficits: dict[str, int] = Field(default_factory=dict)
    coverage_summary: dict[str, Any] = Field(default_factory=dict)
    unique_cases: int
    unique_groups: int
    splits: dict[str, int] = Field(default_factory=dict)
    files: dict[str, FileInfo] = Field(default_factory=dict)
    cases: list[Sg2ManifestCase] = Field(default_factory=list)
    records_sha256: str | None = None
    report_sha256: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


def _assembly_catalog(config: Config) -> AssemblyCatalog:
    configured = Path(config.assembly_catalog)
    if configured.exists():
        from qwen_sg.assembly import load_assembly_catalog

        return load_assembly_catalog(configured)
    try:
        path = catalog_path_for_name(config.assembly_catalog)
    except Exception:  # noqa: BLE001
        path = None
    if path is not None and Path(path).exists():
        from qwen_sg.assembly import load_assembly_catalog

        return load_assembly_catalog(path)
    return load_default_assembly_catalog()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl_bytes(lines: list[str]) -> bytes:
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _pair_for_case(
    case: Case, assembly: AssemblyCatalog, *, rationale_max_tokens: int
) -> tuple[Any, str, str, str]:
    """Return (canonical_system_user_messages, canonical_answer, rationale, pair)."""
    messages = request_messages(case, assembly)
    if len(messages) != 2 or [m.role for m in messages] != ["system", "user"]:
        raise ExportError(f"case {case.case_id}: unexpected prompt messages")
    if not case.answer_json:
        raise ExportError(f"case {case.case_id}: missing answer")
    try:
        parsed = parse_answer(case.answer_json)
    except AnswerParseError as exc:
        raise ExportError(
            f"case {case.case_id}: invalid answer JSON: {exc.code}"
        ) from exc
    canonical = canonical_json(parsed.model_dump(mode="json"))
    if canonical != case.answer_json:
        raise ExportError(f"case {case.case_id}: answer is not canonical")
    if case.program_json is not None and case.program_json != canonical:
        raise ExportError(f"case {case.case_id}: program is not canonical")
    rationale = case.rationale
    if not rationale or not str(rationale).strip():
        raise ExportError(f"case {case.case_id}: missing rationale; pair incomplete")
    local_errors = validate_rationale_local(
        rationale,
        parsed,
        case.public,
        max_tokens=rationale_max_tokens,
    )
    if local_errors:
        raise ExportError(
            f"case {case.case_id}: invalid rationale: {','.join(local_errors)}"
        )
    try:
        pair = serialize_pair(parsed, rationale)
    except VariantError as exc:
        raise ExportError(
            f"case {case.case_id}: pair serialization failed: {exc.code}"
        ) from exc
    try:
        d = extract_program(pair.direct, "direct")
        r = extract_program(pair.reasoning, "reasoning")
    except VariantError as exc:
        raise ExportError(
            f"case {case.case_id}: pair verification failed: {exc.code}"
        ) from exc
    if canonical_json(d.model_dump(mode="json")) != canonical_json(
        r.model_dump(mode="json")
    ):
        raise ExportError(f"case {case.case_id}: pair program mismatch")
    return messages, canonical, rationale, pair


def _message_line(messages: list[Any], assistant: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": messages[0].content},
            {"role": "user", "content": messages[1].content},
            {"role": "assistant", "content": assistant},
        ]
    }


def _verify_jsonl_file(path: Path, expected_ids: list[str] | None = None) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    seen: list[str] = []
    for index, line in enumerate(lines):
        data = json.loads(line)
        if set(data) != {"messages"}:
            raise ExportError(f"{path.name}:{index + 1}: unexpected line keys")
        messages = data["messages"]
        if not isinstance(messages, list) or len(messages) != 3:
            raise ExportError(f"{path.name}:{index + 1}: expected three messages")
        if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ExportError(f"{path.name}:{index + 1}: wrong message roles")
        if any(
            set(m) != {"role", "content"}
            or not isinstance(m.get("content"), str)
            or not m["content"]
            for m in messages
        ):
            raise ExportError(f"{path.name}:{index + 1}: malformed message")
        parse_answer(messages[2]["content"])
        seen.append(messages[1]["content"])
    if expected_ids is not None and len(seen) != len(expected_ids):
        raise ExportError(
            f"{path.name}: expected {len(expected_ids)} rows, got {len(seen)}"
        )
    return len(lines)


def _after_stage_write(stage_dir: Path, manifest: Manifest) -> None:
    """Test hook invoked after writing staged files, before verification."""
    del stage_dir, manifest


def _publish_stage(stage_dir: Path, out: Path) -> None:
    """Atomically replace ``out`` with the fully verified ``stage_dir``."""
    parent = out.parent
    backup: Path | None = None
    if out.exists():
        backup = Path(tempfile.mkdtemp(prefix=f".{out.name}.old-", dir=parent))
        backup.rmdir()
        os.replace(out, backup)
    try:
        os.replace(stage_dir, out)
    except Exception:
        if backup is not None and backup.exists() and not out.exists():
            os.replace(backup, out)
        raise
    if backup is not None and backup.exists():
        shutil.rmtree(backup)


class _StreamWriter:
    """Write one file while accumulating sha256/bytes/lines without buffering."""

    def __init__(self, path: Path, relative: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.relative = relative
        self._fh = path.open("wb")
        self._digest = hashlib.sha256()
        self.bytes = 0
        self.lines = 0

    def line(self, text: str) -> None:
        data = (text + "\n").encode("utf-8")
        self._fh.write(data)
        self._digest.update(data)
        self.bytes += len(data)
        self.lines += 1

    def close(self) -> FileInfo:
        self._fh.close()
        return FileInfo(
            path=self.relative,
            sha256=self._digest.hexdigest(),
            bytes=self.bytes,
            lines=self.lines,
        )


def _hash_file_lines(path: Path) -> tuple[str, int, int]:
    digest = hashlib.sha256()
    size = 0
    lines = 0
    last = b""
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if size and last != b"\n":
        lines += 1
    return digest.hexdigest(), size, lines


def _strip_eol(raw_line: bytes) -> str:
    if raw_line.endswith(b"\n"):
        raw_line = raw_line[:-1]
    return raw_line.decode("utf-8")


def _verify_staged_export(stage_dir: Path, manifest: Manifest) -> None:
    """Stream-verify checksums and direct/reasoning pairs without loading JSONL."""
    for relative in manifest.files:
        if not (stage_dir / relative).is_file():
            raise ExportError(f"missing exported file {relative}")

    # Build expected line -> manifest case mapping for both variants.
    pair_cases: dict[str, list[tuple[int, ManifestCase]]] = {}
    for case in manifest.cases:
        if "direct" not in case.positions or "reasoning" not in case.positions:
            raise ExportError(f"paired positions missing for {case.case_id}")
        dpos = case.positions["direct"]
        rpos = case.positions["reasoning"]
        if dpos.file.split("/")[0] != "direct" or rpos.file.split("/")[0] != "reasoning":
            raise ExportError(f"invalid variant path for {case.case_id}")
        d_suffix = dpos.file.split("/", 1)[1]
        r_suffix = rpos.file.split("/", 1)[1]
        if d_suffix != r_suffix:
            raise ExportError(f"pair boundary mismatch for {case.case_id}")
        if dpos.line != rpos.line:
            raise ExportError(f"pair line mismatch for {case.case_id}")
        pair_cases.setdefault(d_suffix, []).append((dpos.line, case))

    suffixes = set(pair_cases)
    for relative in manifest.files:
        if relative.startswith(("direct/", "reasoning/")):
            variant, suffix = relative.split("/", 1)
            if variant not in VARIANTS:
                raise ExportError(f"unknown variant file {relative}")
            suffixes.add(suffix)
    for suffix in sorted(suffixes):
        for variant in VARIANTS:
            relative = f"{variant}/{suffix}"
            if relative not in manifest.files:
                raise ExportError(f"missing exported file {relative}")

    test_inputs_path = stage_dir / "test_inputs.jsonl"
    test_answers_path = stage_dir / "test_answers.jsonl"
    ti_fh = test_inputs_path.open("rb")
    ta_fh = test_answers_path.open("rb")
    ti_digest = hashlib.sha256()
    ta_digest = hashlib.sha256()
    ti_bytes = ta_bytes = 0
    ti_lines = ta_lines = 0

    def _read_test_row(
        fh: Any, digest: Any, which: str
    ) -> tuple[dict[str, Any] | None, int, int]:
        nonlocal ti_bytes, ta_bytes, ti_lines, ta_lines
        raw = fh.readline()
        if not raw:
            return None, 0, 0
        digest.update(raw)
        if which == "test_inputs":
            ti_bytes += len(raw)
            ti_lines += 1
        else:
            ta_bytes += len(raw)
            ta_lines += 1
        try:
            row = json.loads(_strip_eol(raw))
        except json.JSONDecodeError as exc:
            raise ExportError(f"{which}:{len(raw)}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ExportError(f"{which}: expected object")
        return row, len(raw), 1

    test_cases_expected = sum(
        1 for case in manifest.cases if case.split == "test"
    )
    test_cases_seen = 0
    try:
        for suffix in sorted(suffixes):
            d_rel = f"direct/{suffix}"
            r_rel = f"reasoning/{suffix}"
            items = sorted(pair_cases.get(suffix, []), key=lambda item: item[0])
            expected_lines = [line for line, _ in items]
            if expected_lines != list(range(1, len(items) + 1)):
                raise ExportError(f"{d_rel}: non-contiguous case positions")
            d_info = manifest.files[d_rel]
            r_info = manifest.files[r_rel]
            if d_info.lines != len(items) or r_info.lines != len(items):
                raise ExportError(f"{d_rel}: manifest line count mismatch")
            d_digest = hashlib.sha256()
            r_digest = hashlib.sha256()
            d_size = r_size = 0
            d_lines = r_lines = 0
            with (stage_dir / d_rel).open("rb") as d_fh, (
                stage_dir / r_rel
            ).open("rb") as r_fh:
                for _line_no, (_pos_line, case_meta) in enumerate(items, start=1):
                    d_raw = d_fh.readline()
                    r_raw = r_fh.readline()
                    if not d_raw or not r_raw:
                        raise ExportError(
                            f"{d_rel}: expected {len(items)} lines, got "
                            f"{d_lines}/{r_lines}"
                        )
                    d_digest.update(d_raw)
                    r_digest.update(r_raw)
                    d_size += len(d_raw)
                    r_size += len(r_raw)
                    d_lines += 1 if d_raw else 0
                    r_lines += 1 if r_raw else 0
                    try:
                        d_obj = json.loads(_strip_eol(d_raw))
                        r_obj = json.loads(_strip_eol(r_raw))
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise ExportError(
                            f"{d_rel}:{_line_no}: invalid JSON"
                        ) from exc
                    for variant, obj, relative in (
                        ("direct", d_obj, d_rel),
                        ("reasoning", r_obj, r_rel),
                    ):
                        if not isinstance(obj, dict) or set(obj) != {"messages"}:
                            raise ExportError(f"{relative}:{_line_no}: unexpected keys")
                        messages = obj["messages"]
                        if (
                            not isinstance(messages, list)
                            or len(messages) != 3
                            or [m.get("role") for m in messages]
                            != ["system", "user", "assistant"]
                            or any(
                                set(m) != {"role", "content"}
                                or not isinstance(m.get("content"), str)
                                or not m["content"]
                                for m in messages
                            )
                        ):
                            raise ExportError(
                                f"{relative}:{_line_no}: malformed messages"
                            )
                        assistant = messages[2]["content"]
                        try:
                            answer = extract_program(assistant, variant)
                        except VariantError as exc:
                            raise ExportError(
                                f"{relative}:{_line_no}: damaged pair ({exc.code})"
                            ) from exc
                        canonical = canonical_json(answer.model_dump(mode="json"))
                        if variant == "direct":
                            if assistant != canonical:
                                raise ExportError(
                                    f"{relative}:{_line_no}: direct bytes are not canonical"
                                )
                        else:
                            rationale = extract_rationale(assistant)
                            if _sha(rationale.encode("utf-8")) != case_meta.rationale_sha256:
                                raise ExportError(
                                    f"{relative}:{_line_no}: rationale hash mismatch"
                                )
                            if assistant != (
                                THINK_OPEN
                                + "\n"
                                + rationale
                                + "\n"
                                + THINK_CLOSE
                                + "\n\n"
                                + canonical
                            ):
                                raise ExportError(
                                    f"{relative}:{_line_no}: reasoning prefix/bytes mismatch"
                                )
                    d_obj_messages = d_obj["messages"]
                    r_obj_messages = r_obj["messages"]
                    if d_obj_messages[:2] != r_obj_messages[:2]:
                        raise ExportError(
                            f"context mismatch between variants for {case_meta.case_id}"
                        )
                    d_canon = canonical_json(
                        extract_program(d_obj_messages[2]["content"], "direct").model_dump(
                            mode="json"
                        )
                    )
                    r_canon = canonical_json(
                        extract_program(
                            r_obj_messages[2]["content"], "reasoning"
                        ).model_dump(mode="json")
                    )
                    if d_canon != r_canon:
                        raise ExportError(
                            f"program mismatch between variants for {case_meta.case_id}"
                        )
                    if case_meta.split == "test":
                        test_cases_seen += 1
                        ti_row, _, _ = _read_test_row(
                            ti_fh, ti_digest, "test_inputs"
                        )
                        ta_row, _, _ = _read_test_row(
                            ta_fh, ta_digest, "test_answers"
                        )
                        if ti_row is None or ta_row is None:
                            raise ExportError("test_inputs/test_answers line count mismatch")
                        if set(ti_row) != {"case_id", "messages"}:
                            raise ExportError("test_inputs: unexpected keys")
                        if ti_row["case_id"] != case_meta.case_id:
                            raise ExportError("test_inputs: case order mismatch")
                        messages = ti_row["messages"]
                        if (
                            not isinstance(messages, list)
                            or len(messages) != 2
                            or [m.get("role") for m in messages]
                            != ["system", "user"]
                            or any(
                                set(m) != {"role", "content"}
                                or not isinstance(m.get("content"), str)
                                or not m["content"]
                                for m in messages
                            )
                        ):
                            raise ExportError("test_inputs: expected two input messages")
                        if messages != d_obj_messages[:2]:
                            raise ExportError(
                                "test_inputs: input differs from exported context"
                            )
                        if set(ta_row) != {"case_id", "content", "rationale"}:
                            raise ExportError("test_answers: unexpected keys")
                        if ta_row["case_id"] != case_meta.case_id:
                            raise ExportError("test_answers: case order mismatch")
                        if ta_row["content"] != d_obj_messages[2]["content"]:
                            raise ExportError("test_answers: answer mismatch")
                        if (
                            _sha(ta_row["rationale"].encode("utf-8"))
                            != case_meta.rationale_sha256
                        ):
                            raise ExportError("test_answers: rationale hash mismatch")
                if d_fh.readline() or r_fh.readline():
                    raise ExportError(
                        f"{d_rel}: expected {len(items)} lines, got extra data"
                    )
            for relative, info, digest, size, lines in (
                (d_rel, d_info, d_digest, d_size, d_lines),
                (r_rel, r_info, r_digest, r_size, r_lines),
            ):
                if (
                    digest.hexdigest() != info.sha256
                    or size != info.bytes
                    or lines != info.lines
                ):
                    raise ExportError(f"hash verification failed for {relative}")

        # All remaining lines in test_inputs/test_answers are unexpected.
        extra_ti = ti_fh.readline()
        extra_ta = ta_fh.readline()
        if extra_ti or extra_ta:
            raise ExportError("test_inputs/test_answers line count mismatch")
        if test_cases_seen != test_cases_expected:
            raise ExportError("test_inputs/test_answers line count mismatch")
        for relative, digest, size, lines in (
            ("test_inputs.jsonl", ti_digest, ti_bytes, ti_lines),
            ("test_answers.jsonl", ta_digest, ta_bytes, ta_lines),
        ):
            info = manifest.files.get(relative)
            if info is None:
                raise ExportError(f"missing manifest entry for {relative}")
            if (
                digest.hexdigest() != info.sha256
                or size != info.bytes
                or lines != info.lines
            ):
                raise ExportError(f"hash verification failed for {relative}")
    finally:
        ti_fh.close()
        ta_fh.close()

    # Verify all non-paired files (records/report) with streaming hashes.
    verified = {
        f"direct/{suffix}" for suffix in suffixes
    } | {f"reasoning/{suffix}" for suffix in suffixes} | {
        "test_inputs.jsonl",
        "test_answers.jsonl",
    }
    for relative, info in manifest.files.items():
        if relative in verified:
            continue
        digest, size, lines = _hash_file_lines(stage_dir / relative)
        if (
            digest != info.sha256
            or size != info.bytes
            or lines != info.lines
        ):
            raise ExportError(f"hash verification failed for {relative}")


def _shard_chunks(
    cases: list[Case], *, sharded: bool, shard_cases: int | None
) -> list[list[Case]]:
    ordered = sorted(cases, key=lambda c: c.case_id)
    if not sharded:
        return [ordered] if ordered else []
    size = shard_cases or len(ordered) or 1
    return [ordered[index : index + size] for index in range(0, len(ordered), size)]


def export_run(
    run_id: str,
    out: Path,
    *,
    database_path: Path | str | None = None,
    extra_versions: dict[str, str] | None = None,
) -> Manifest:
    """Export a completed run into ``out`` atomically after all checks pass.

    JSONL parts are streamed directly into the staging directory; the full
    corpus is never kept as one in-memory byte string.  Verification then
    streams the staged files again for both variants.
    """
    out = Path(out)
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        report = CorpusReport(
            passed=False,
            errors=[f"database_not_found:{db}"],
            run_id=run_id,
        )
        raise ExportError(str(report.errors[0]), report)
    store = Store(db)
    try:
        run_row = store.get_run(run_id)
        if run_row is None:
            report = CorpusReport(
                passed=False,
                errors=[f"run_not_found:{run_id}"],
                run_id=run_id,
            )
            raise ExportError(str(report.errors[0]), report)
        config = Config.model_validate_json(run_row["config_json"])
        if config.contract_version == "v1" and config.run_mode == "smoke":
            store.close()
            raise ExportError(
                "smoke_export_forbidden: the fixed smoke run forbids training export"
            )
        if (
            config.contract_version == "sg-2"
            or run_row.get("contract_version", "sg-1") == "sg-2"
            or bool(store.list_sg2_cases(run_id))
        ):
            store.close()
            return export_sg2_run(  # type: ignore[return-value]
                run_id,
                out,
                database_path=db,
                extra_versions=extra_versions,
            )
        if (
            config.contract_version == "v1"
            or run_row.get("contract_version", "sg-1") == "v1"
            or bool(store.list_v1_cases(run_id))
        ):
            store.close()
            from qwen_sg.v1_export import export_v1_run

            return export_v1_run(  # type: ignore[return-value]
                run_id,
                out,
                database_path=db,
                extra_versions=extra_versions,
            )
        if config.contract_version != "sg-1" or run_row.get("contract_version", "sg-1") != "sg-1":
            raise ExportError("contract_version_isolation:unsupported contract")
        seed = int(run_row["seed"])
        rows = store.list_cases(run_id)
        cases = load_cases(store, run_id)
    finally:
        store.close()

    assembly = _assembly_catalog(config)
    extra_errors: list[str] = []
    extra_acceptance: dict[str, int] = {}
    loaded_ids = {case.case_id for case in cases}
    for row in rows:
        if row["status"] != "accepted" and row["case_id"] not in loaded_ids:
            reason = row.get("reason") or "unknown"
            key = f"rejected:{reason}"
            extra_acceptance[key] = extra_acceptance.get(key, 0) + 1
            extra_errors.append(f"rejected_case:{row['case_id']}:{reason}")
    if run_row["status"] != "completed":
        extra_errors.append(f"run_not_completed:{run_row['status']}")

    accepted = [case for case in cases if case.decision == "accepted"]
    try:
        assignment = assign_groups(accepted, seed=seed, catalog=assembly)
    except SplitError as exc:
        fallback = assign_groups(
            accepted, seed=seed, catalog=assembly, enforce_quotas=False
        )
        report = validate_corpus(
            cases,
            fallback,
            catalog=assembly,
            target_cases=config.target_cases,
            run_id=run_id,
        )
        errors = list(report.errors)
        for item in exc.errors:
            if item not in errors:
                errors.append(item)
        acceptance = dict(report.acceptance_errors)
        for key, value in extra_acceptance.items():
            acceptance[key] = acceptance.get(key, 0) + value
        for item in extra_errors:
            if item not in errors:
                errors.append(item)
        report = report.model_copy(
            update={
                "passed": False,
                "errors": errors,
                "acceptance_errors": acceptance,
            }
        )
        raise ExportError(
            "split quotas cannot be satisfied: " + "; ".join(errors[:3]),
            report,
        ) from None

    report = validate_corpus(
        cases,
        assignment,
        catalog=assembly,
        target_cases=config.target_cases,
        run_id=run_id,
    )
    if extra_errors or extra_acceptance:
        acceptance = dict(report.acceptance_errors)
        for key, value in extra_acceptance.items():
            acceptance[key] = acceptance.get(key, 0) + value
        errors = list(report.errors)
        for item in extra_errors:
            if item not in errors:
                errors.append(item)
        report = report.model_copy(
            update={
                "passed": False,
                "errors": errors,
                "acceptance_errors": acceptance,
            }
        )
    if not report.passed:
        raise ExportError(
            "export preflight failed: " + "; ".join(report.errors[:3]), report
        )

    split_cases: dict[str, list[Case]] = {split: [] for split in SPLITS}
    for case in sorted(accepted, key=lambda c: c.case_id):
        split_cases[assignment[case.case_id]].append(case)

    shard_cases = config.export.shard_cases
    sharded = bool(
        shard_cases is not None
        and any(len(items) > shard_cases for items in split_cases.values())
    )
    layout: Literal["flat", "sharded"] = "sharded" if sharded else "flat"

    report_content = (canonical_json(report.model_dump(mode="json")) + "\n").encode(
        "utf-8"
    )
    manifest_cases: list[ManifestCase] = []
    files_meta: dict[str, FileInfo] = {}

    parent = out.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=parent)
    )
    try:
        records_writer = _StreamWriter(stage_dir / "records.jsonl", "records.jsonl")
        test_inputs_writer = _StreamWriter(
            stage_dir / "test_inputs.jsonl", "test_inputs.jsonl"
        )
        test_answers_writer = _StreamWriter(
            stage_dir / "test_answers.jsonl", "test_answers.jsonl"
        )
        try:
            for split in SPLITS:
                chunks = _shard_chunks(
                    split_cases[split], sharded=sharded, shard_cases=shard_cases
                )
                if not chunks and split_cases[split]:
                    raise ExportError(f"{split}: empty shard plan for non-empty split")
                for part_index, chunk in enumerate(chunks):
                    relative_suffix = (
                        f"{split}/part-{part_index:05d}.jsonl"
                        if sharded
                        else f"{split}.jsonl"
                    )
                    direct_relative = f"{_DIRECT}/{relative_suffix}"
                    reasoning_relative = f"{_REASONING}/{relative_suffix}"
                    direct_writer = _StreamWriter(
                        stage_dir / direct_relative, direct_relative
                    )
                    reasoning_writer = _StreamWriter(
                        stage_dir / reasoning_relative, reasoning_relative
                    )
                    try:
                        for line_no, case in enumerate(chunk, start=1):
                            messages, _canonical, rationale, pair = _pair_for_case(
                                case,
                                assembly,
                                rationale_max_tokens=config.export.rationale_max_tokens,
                            )
                            direct_line = canonical_json(
                                _message_line(messages, pair.direct)
                            )
                            reasoning_line = canonical_json(
                                _message_line(messages, pair.reasoning)
                            )
                            direct_writer.line(direct_line)
                            reasoning_writer.line(reasoning_line)
                            trace_ids = [
                                str(t.get("trace_id")) for t in case.traces
                            ]
                            traces_passed = all(
                                t.get("passed") is not False
                                for t in case.traces
                            )
                            checks_passed = all(
                                check.get("passed") is not False
                                for check in case.assembly_checks
                            )
                            test_only = bool(
                                case.test_only
                                or detect_deferred_route(case, assembly) is not None
                            )
                            context_sha = context_hash(case, assembly)
                            program_sha = program_hash(case)
                            answer_sha = answer_hash(case)
                            rationale_sha = _sha(rationale.encode("utf-8"))
                            positions = {
                                "direct": Position(
                                    file=direct_relative, line=line_no
                                ),
                                "reasoning": Position(
                                    file=reasoning_relative, line=line_no
                                ),
                            }
                            checks = {
                                "canonical_json": True,
                                "rationale_local": "ok",
                                "rationale_checked": True,
                                "pair_verified": True,
                                "traces_passed": traces_passed,
                                "assembly_checks_passed": checks_passed,
                            }
                            manifest_cases.append(
                                ManifestCase(
                                    case_id=case.case_id,
                                    group_id=case.group_id,
                                    split=split,
                                    family=case.family,
                                    status=case.status,
                                    test_only=test_only,
                                    patterns=sorted(case.patterns),
                                    context_sha256=context_sha,
                                    program_sha256=program_sha,
                                    answer_sha256=answer_sha,
                                    rationale_sha256=rationale_sha,
                                    file=direct_relative,
                                    line=line_no,
                                    positions=positions,
                                    checks=checks,
                                    trace_ids=trace_ids,
                                    traces_passed=traces_passed,
                                    assembly_checks_passed=checks_passed,
                                )
                            )
                            records_writer.line(
                                canonical_json(
                                    {
                                        "case_id": case.case_id,
                                        "group_id": case.group_id,
                                        "split": split,
                                        "family": case.family,
                                        "status": case.status,
                                        "patterns": sorted(case.patterns),
                                        "test_only": test_only,
                                        "operation": case.operation,
                                        "secondary_family": case.secondary_family,
                                        "context_sha256": context_sha,
                                        "program_sha256": program_sha,
                                        "answer_sha256": answer_sha,
                                        "rationale_sha256": rationale_sha,
                                        "file": direct_relative,
                                        "line": line_no,
                                        "positions": {
                                            variant: pos.model_dump(mode="json")
                                            for variant, pos in positions.items()
                                        },
                                        "checks": checks,
                                        "trace_ids": trace_ids,
                                        "traces_passed": traces_passed,
                                        "assembly_checks_passed": checks_passed,
                                        "rationale_present": True,
                                    }
                                )
                            )
                            if split == "test":
                                test_inputs_writer.line(
                                    canonical_json(
                                        {
                                            "case_id": case.case_id,
                                            "messages": [
                                                {
                                                    "role": "system",
                                                    "content": messages[0].content,
                                                },
                                                {
                                                    "role": "user",
                                                    "content": messages[1].content,
                                                },
                                            ],
                                        }
                                    )
                                )
                                test_answers_writer.line(
                                    canonical_json(
                                        {
                                            "case_id": case.case_id,
                                            "content": pair.direct,
                                            "rationale": rationale,
                                        }
                                    )
                                )
                    finally:
                        files_meta[direct_relative] = direct_writer.close()
                        files_meta[reasoning_relative] = reasoning_writer.close()
        finally:
            files_meta["records.jsonl"] = records_writer.close()
            files_meta["test_inputs.jsonl"] = test_inputs_writer.close()
            files_meta["test_answers.jsonl"] = test_answers_writer.close()

        report_path = stage_dir / "report.json"
        report_path.write_bytes(report_content)
        files_meta["report.json"] = FileInfo(
            path="report.json",
            sha256=_sha(report_content),
            bytes=len(report_content),
            lines=len(report_content.decode("utf-8").splitlines()),
        )
        manifest_cases.sort(key=lambda c: (SPLITS.index(c.split), c.case_id))
        versions = {
            "manifest": "manifest-2",
            "export": "export-2",
            "dataset": "sg-1",
            "physical_feasibility": "not_evaluated",
        }
        if extra_versions:
            versions.update({str(k): str(v) for k, v in extra_versions.items()})
        manifest = Manifest(
            run_id=run_id,
            seed=seed,
            config_hash=str(run_row["fingerprint"]),
            variants=list(VARIANTS),
            layout=layout,
            shard_cases=shard_cases,
            versions=versions,
            unique_cases=len(accepted),
            unique_groups=len({case.group_id for case in accepted}),
            splits={split: len(split_cases[split]) for split in SPLITS},
            files={key: files_meta[key] for key in sorted(files_meta)},
            cases=manifest_cases,
            records_sha256=files_meta["records.jsonl"].sha256,
            report_sha256=files_meta["report.json"].sha256,
            physical_feasibility="not_evaluated",
        )
        manifest_bytes = (
            canonical_json(manifest.model_dump(mode="json")) + "\n"
        ).encode("utf-8")
        (stage_dir / "manifest.json").write_bytes(manifest_bytes)
        _after_stage_write(stage_dir, manifest)
        _verify_staged_export(stage_dir, manifest)
        _publish_stage(stage_dir, out)
    except Exception as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if isinstance(exc, ExportError):
            raise
        raise ExportError(
            f"export failed: {type(exc).__name__}: {exc}", report
        ) from exc
    return manifest


def _hash_sg2_public(case: Any, catalog: Any) -> tuple[str, str, str]:
    from qwen_sg.prompt import render

    messages = render(case.public, catalog)
    context_sha = _sha(
        canonical_json([m.model_dump(mode="json") for m in messages]).encode("utf-8")
    )
    answer_sha = _sha((case.answer_json or "").encode("utf-8"))
    program_sha = _sha((case.program_json or case.answer_json or "").encode("utf-8"))
    return context_sha, program_sha, answer_sha


def _sg2_pair_for_case(
    case: Any,
    catalog: Any,
    *,
    rationale_max_tokens: int,
) -> tuple[list[Any], str, str, Any]:
    from qwen_sg.prompt import render
    from qwen_sg.sg2_models import (
        Sg2Blocked,
        Sg2ClarificationRequired,
        Sg2Ready,
    )

    messages = render(case.public, catalog)
    if len(messages) != 2 or [m.role for m in messages] != ["system", "user"]:
        raise ExportError(f"case {case.case_id}: unexpected prompt messages")
    if not case.answer_json:
        raise ExportError(f"case {case.case_id}: missing answer")
    try:
        parsed = parse_answer(case.answer_json)
    except AnswerParseError as exc:
        raise ExportError(
            f"case {case.case_id}: invalid answer JSON: {exc.code}"
        ) from exc
    if not isinstance(parsed, (Sg2Ready, Sg2Blocked, Sg2ClarificationRequired)):
        raise ExportError(f"case {case.case_id}: answer is not sg-2")
    canonical = canonical_json(parsed.model_dump(mode="json"))
    if canonical != case.answer_json:
        raise ExportError(f"case {case.case_id}: answer is not canonical")
    rationale = case.rationale
    if not rationale or not str(rationale).strip():
        raise ExportError(f"case {case.case_id}: missing rationale; pair incomplete")
    local_errors = validate_rationale_local(
        rationale,
        parsed,
        case.public,
        max_tokens=rationale_max_tokens,
    )
    if local_errors:
        raise ExportError(
            f"case {case.case_id}: invalid rationale: {','.join(local_errors)}"
        )
    try:
        pair = serialize_pair(parsed, rationale)
        d = extract_program(pair.direct, "direct")
        r = extract_program(pair.reasoning, "reasoning")
    except VariantError as exc:
        raise ExportError(
            f"case {case.case_id}: pair serialization failed: {exc.code}"
        ) from exc
    if canonical_json(d.model_dump(mode="json")) != canonical_json(
        r.model_dump(mode="json")
    ):
        raise ExportError(f"case {case.case_id}: pair program mismatch")
    if pair.direct != canonical:
        raise ExportError(f"case {case.case_id}: direct bytes are not canonical")
    return messages, canonical, rationale, pair


def export_sg2_run(
    run_id: str,
    out: Path,
    *,
    database_path: Path | str | None = None,
    extra_versions: dict[str, str] | None = None,
) -> Sg2Manifest:
    """Export one completed sg-2 run atomically in the paired layout."""
    from qwen_sg.sg2_corpus import (
        Sg2ProfileError,
        assign_sg2_groups,
        load_sg2_cases,
        load_sg2_catalog,
        load_sg2_snapshot,
        sg2_pilot_quotas,
        validate_sg2_corpus,
    )
    from qwen_sg.sg2_scenarios import build_sg2_pilot_scenarios

    out = Path(out)
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise ExportError(f"database_not_found:{db}")
    store = Store(db)
    try:
        run_row = store.get_run(run_id)
        if run_row is None:
            raise ExportError(f"run_not_found:{run_id}")
        config = Config.model_validate_json(run_row["config_json"])
        if (
            config.contract_version != "sg-2"
            or run_row.get("contract_version", "sg-1") != "sg-2"
        ):
            raise ExportError(
                "contract_version_isolation:mixed run/config contract versions"
            )
        all_rows = store.list_cases(run_id)
        if any(
            row.get("contract_version", "sg-1") != "sg-2"
            for row in all_rows
        ):
            raise ExportError(
                "contract_version_isolation:mixed case contract_version in run"
            )
        seed = int(run_row["seed"])
        try:
            snapshot, _snapshot_path = load_sg2_snapshot(config)
            catalog, _catalog_path = load_sg2_catalog(config)
        except Sg2ProfileError as exc:
            raise ExportError(f"profile_mismatch:{exc.code}:{exc.message}") from None
        if (
            run_row.get("profile_version") != snapshot.profile_version
            or run_row.get("profile_hash") != snapshot.hash
        ):
            raise ExportError(
                "profile_mismatch:run profile version/hash does not match snapshot"
            )
        cases = load_sg2_cases(store, run_id)
        if len(cases) != len(all_rows):
            raise ExportError("profile_mismatch:unloadable or mixed sg-2 cases")
    finally:
        store.close()

    for case in cases:
        if case.contract_version != "sg-2":
            raise ExportError(
                f"contract_version_isolation:case {case.case_id}"
            )
        if (
            case.profile_version not in {None, snapshot.profile_version}
            or case.profile_hash not in {None, snapshot.hash}
        ):
            raise ExportError(
                f"profile_mismatch:case {case.case_id} profile version/hash"
            )
        if case.binding_status != config.binding_status:
            raise ExportError(
                f"profile_mismatch:case {case.case_id} binding_status"
            )

    scenarios = build_sg2_pilot_scenarios()
    try:
        assignment = assign_sg2_groups(
            scenarios,
            seed=seed,
            quotas=sg2_pilot_quotas(config.target_cases, config=config),
        )
    except Exception as exc:
        raise ExportError(f"sg2_assignment_failed:{type(exc).__name__}:{exc}") from exc
    report = validate_sg2_corpus(
        cases,
        assignment,
        config=config,
        registry=snapshot,
        catalog=catalog,
        run_id=run_id,
    )
    if run_row.get("status") != "completed":
        errors = list(report.errors)
        errors.append(f"run_not_completed:{run_row.get('status')}")
        report = report.model_copy(
            update={
                "passed": False,
                "errors": errors,
                "acceptance_errors": {
                    **dict(report.acceptance_errors),
                    f"run_not_completed:{run_row.get('status')}": 1,
                },
            }
        )
    if config.coverage == "full" or config.target_cases > 60:
        full = report.coverage.full_release
        if full is None or not full.allowed:
            reasons = list(full.reasons) if full is not None else ["full_release_check_missing"]
            errors = list(report.errors)
            deficits = dict(report.deficits)
            for reason in reasons:
                item = f"full_release_forbidden:{reason}"
                if item not in errors:
                    errors.append(item)
            if full is not None:
                for key, value in full.deficits.items():
                    deficits[f"full_release.{key}"] = value
            report = report.model_copy(
                update={
                    "passed": False,
                    "errors": errors,
                    "deficits": deficits,
                    "acceptance_errors": {
                        **dict(report.acceptance_errors),
                        "full_release_forbidden": 1,
                    },
                }
            )
    if not report.passed:
        raise ExportError(
            "export preflight failed: " + "; ".join(report.errors[:3]), report
        )

    accepted = [case for case in cases if case.decision == "accepted"]
    split_cases: dict[str, list[Any]] = {split: [] for split in SPLITS}
    for case in sorted(accepted, key=lambda item: item.case_id):
        split_cases[assignment[case.case_id]].append(case)
    shard_cases = config.export.shard_cases
    sharded = bool(
        shard_cases is not None
        and any(len(items) > shard_cases for items in split_cases.values())
    )
    layout: Literal["flat", "sharded"] = "sharded" if sharded else "flat"
    report_content = (canonical_json(report.model_dump(mode="json")) + "\n").encode(
        "utf-8"
    )
    manifest_cases: list[Sg2ManifestCase] = []
    files_meta: dict[str, FileInfo] = {}
    parent = out.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=parent))
    try:
        records_writer = _StreamWriter(stage_dir / "records.jsonl", "records.jsonl")
        test_inputs_writer = _StreamWriter(
            stage_dir / "test_inputs.jsonl", "test_inputs.jsonl"
        )
        test_answers_writer = _StreamWriter(
            stage_dir / "test_answers.jsonl", "test_answers.jsonl"
        )
        try:
            for split in SPLITS:
                chunks = _shard_chunks(
                    split_cases[split], sharded=sharded, shard_cases=shard_cases
                )
                if not chunks and split_cases[split]:
                    raise ExportError(f"{split}: empty shard plan for non-empty split")
                for part_index, chunk in enumerate(chunks):
                    relative_suffix = (
                        f"{split}/part-{part_index:05d}.jsonl"
                        if sharded
                        else f"{split}.jsonl"
                    )
                    direct_relative = f"{_DIRECT}/{relative_suffix}"
                    reasoning_relative = f"{_REASONING}/{relative_suffix}"
                    direct_writer = _StreamWriter(
                        stage_dir / direct_relative, direct_relative
                    )
                    reasoning_writer = _StreamWriter(
                        stage_dir / reasoning_relative, reasoning_relative
                    )
                    try:
                        for line_no, case in enumerate(chunk, start=1):
                            messages, canonical, rationale, pair = _sg2_pair_for_case(
                                case,
                                catalog,
                                rationale_max_tokens=config.export.rationale_max_tokens,
                            )
                            direct_writer.line(
                                canonical_json(_message_line(messages, pair.direct))
                            )
                            reasoning_writer.line(
                                canonical_json(_message_line(messages, pair.reasoning))
                            )
                            context_sha, program_sha, answer_sha = _hash_sg2_public(
                                case, catalog
                            )
                            rationale_sha = _sha(rationale.encode("utf-8"))
                            positions = {
                                "direct": Position(file=direct_relative, line=line_no),
                                "reasoning": Position(
                                    file=reasoning_relative, line=line_no
                                ),
                            }
                            trace_ids = [
                                str(trace.get("trace_id")) for trace in case.traces
                            ]
                            traces_passed = all(
                                trace.get("passed") is not False
                                for trace in case.traces
                            )
                            mandatory_meta = (case.meta or {}).get(
                                "mandatory_traces", []
                            )
                            required_trace_ids = [
                                str(entry.get("id"))
                                for entry in mandatory_meta
                                if entry.get("applicable", True)
                            ]
                            inapplicable = {
                                str(entry.get("id")): str(
                                    entry.get("reason") or "not_applicable"
                                )
                                for entry in mandatory_meta
                                if not entry.get("applicable", True)
                            }
                            mandatory_passed = bool(traces_passed)
                            checks = {
                                "canonical_json": True,
                                "rationale_local": "ok",
                                "rationale_checked": True,
                                "pair_verified": True,
                                "traces_passed": traces_passed,
                                "mandatory_traces_passed": mandatory_passed,
                                "assembly_checks_passed": True,
                            }
                            manifest_cases.append(
                                Sg2ManifestCase(
                                    case_id=case.case_id,
                                    group_id=case.group_id,
                                    split=split,
                                    family=case.family,
                                    status=case.status,
                                    test_only=bool(case.test_only),
                                    patterns=sorted(case.patterns),
                                    contract_version="sg-2",
                                    profile_version=snapshot.profile_version,
                                    profile_hash=snapshot.hash,
                                    binding_status=config.binding_status,
                                    operation=case.operation,
                                    secondary_family=case.secondary_family,
                                    context_sha256=context_sha,
                                    program_sha256=program_sha,
                                    answer_sha256=answer_sha,
                                    rationale_sha256=rationale_sha,
                                    file=direct_relative,
                                    line=line_no,
                                    positions=positions,
                                    checks=checks,
                                    trace_ids=trace_ids,
                                    required_trace_ids=required_trace_ids,
                                    inapplicable_traces=inapplicable,
                                    traces_passed=traces_passed,
                                    mandatory_traces_passed=mandatory_passed,
                                )
                            )
                            records_writer.line(
                                canonical_json(
                                    {
                                        "case_id": case.case_id,
                                        "group_id": case.group_id,
                                        "split": split,
                                        "family": case.family,
                                        "status": case.status,
                                        "patterns": sorted(case.patterns),
                                        "test_only": bool(case.test_only),
                                        "operation": case.operation,
                                        "secondary_family": case.secondary_family,
                                        "contract_version": "sg-2",
                                        "profile_version": snapshot.profile_version,
                                        "profile_hash": snapshot.hash,
                                        "binding_status": config.binding_status,
                                        "context_sha256": context_sha,
                                        "program_sha256": program_sha,
                                        "answer_sha256": answer_sha,
                                        "rationale_sha256": rationale_sha,
                                        "file": direct_relative,
                                        "line": line_no,
                                        "positions": {
                                            variant: pos.model_dump(mode="json")
                                            for variant, pos in positions.items()
                                        },
                                        "checks": checks,
                                        "trace_ids": trace_ids,
                                        "required_trace_ids": required_trace_ids,
                                        "inapplicable_traces": inapplicable,
                                        "traces_passed": traces_passed,
                                        "mandatory_traces_passed": mandatory_passed,
                                        "rationale_present": True,
                                    }
                                )
                            )
                            if split == "test":
                                test_inputs_writer.line(
                                    canonical_json(
                                        {
                                            "case_id": case.case_id,
                                            "messages": [
                                                {
                                                    "role": "system",
                                                    "content": messages[0].content,
                                                },
                                                {
                                                    "role": "user",
                                                    "content": messages[1].content,
                                                },
                                            ],
                                        }
                                    )
                                )
                                test_answers_writer.line(
                                    canonical_json(
                                        {
                                            "case_id": case.case_id,
                                            "content": canonical,
                                            "rationale": rationale,
                                        }
                                    )
                                )
                    finally:
                        files_meta[direct_relative] = direct_writer.close()
                        files_meta[reasoning_relative] = reasoning_writer.close()
        finally:
            files_meta["records.jsonl"] = records_writer.close()
            files_meta["test_inputs.jsonl"] = test_inputs_writer.close()
            files_meta["test_answers.jsonl"] = test_answers_writer.close()
        report_path = stage_dir / "report.json"
        report_path.write_bytes(report_content)
        files_meta["report.json"] = FileInfo(
            path="report.json",
            sha256=_sha(report_content),
            bytes=len(report_content),
            lines=len(report_content.decode("utf-8").splitlines()),
        )
        manifest_cases.sort(key=lambda item: (SPLITS.index(item.split), item.case_id))
        coverage = report.coverage
        coverage_summary = {
            "coverage": config.coverage,
            "gaps_count": len(snapshot.gaps),
            "full_release_allowed": coverage.full_release_allowed,
            "variants": dict(coverage.variants),
            "selected_pairs": dict(coverage.selected_pairs),
            "selected_pairs_by_split": dict(coverage.selected_pairs_by_split),
            "selected_goal_types_by_pair": dict(coverage.selected_goal_types_by_pair),
            "goal_types": dict(coverage.goal_types),
            "planners": dict(coverage.planners),
            "planners_by_split": dict(coverage.planners_by_split),
            "special_modes": dict(coverage.special_modes),
            "mandatory_traces": dict(coverage.mandatory_traces),
            "status_by_split": dict(coverage.status_by_split),
            "families_by_split": dict(coverage.families_by_split),
            "tags": dict(coverage.tags),
            "operations": dict(coverage.operations),
            "test_only_by_split": dict(coverage.test_only_by_split),
        }
        versions = {
            "manifest": "manifest-2",
            "export": "export-2",
            "dataset": "sg-2",
            "contract": "sg-2",
            "physical_feasibility": "not_evaluated",
        }
        if extra_versions:
            versions.update({str(k): str(v) for k, v in extra_versions.items()})
        manifest = Sg2Manifest(
            run_id=run_id,
            seed=seed,
            config_hash=str(run_row["fingerprint"]),
            variants=list(VARIANTS),
            layout=layout,
            shard_cases=shard_cases,
            versions=versions,
            profile_version=snapshot.profile_version,
            profile_hash=snapshot.hash,
            snapshot_hash=snapshot.hash,
            coverage=config.coverage,  # type: ignore[arg-type]
            gaps=list(snapshot.gaps),
            gaps_count=len(snapshot.gaps),
            binding_status=config.binding_status,
            full_release_allowed=coverage.full_release_allowed,
            full_release_reasons=list(coverage.full_release_reasons),
            full_release_deficits=dict(coverage.full_release_deficits),
            coverage_summary=coverage_summary,
            unique_cases=len(accepted),
            unique_groups=len({case.group_id for case in accepted}),
            splits={split: len(split_cases[split]) for split in SPLITS},
            files={key: files_meta[key] for key in sorted(files_meta)},
            cases=manifest_cases,
            records_sha256=files_meta["records.jsonl"].sha256,
            report_sha256=files_meta["report.json"].sha256,
            physical_feasibility="not_evaluated",
        )
        manifest_bytes = (
            canonical_json(manifest.model_dump(mode="json")) + "\n"
        ).encode("utf-8")
        (stage_dir / "manifest.json").write_bytes(manifest_bytes)
        _after_stage_write(stage_dir, manifest)  # type: ignore[arg-type]
        _verify_staged_export(stage_dir, manifest)  # type: ignore[arg-type]
        _publish_stage(stage_dir, out)
    except Exception as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if isinstance(exc, ExportError):
            raise
        raise ExportError(
            f"export failed: {type(exc).__name__}: {exc}", report
        ) from exc
    return manifest


def export_v1_run(*args: Any, **kwargs: Any) -> Any:
    from qwen_sg.v1_export import export_v1_run as _export_v1_run

    return _export_v1_run(*args, **kwargs)


__all__ = [
    "VARIANTS",
    "ExportError",
    "FileInfo",
    "Manifest",
    "ManifestCase",
    "Position",
    "Sg2Manifest",
    "Sg2ManifestCase",
    "export_run",
    "export_sg2_run",
    "export_v1_run",
]
