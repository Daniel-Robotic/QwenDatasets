"""Atomic paired export for completed v1 runs.

Layout/sharding and the closed files ``records.jsonl``, ``test_inputs.jsonl``,
``test_answers.jsonl``, ``report.json``, ``manifest.json`` follow the existing
paired export.  ``direct`` uses the canonical program prompt/answer; the
``reasoning`` variant uses the reasoning wrapper prompt (explicit
``rationale`` + ``answer`` fields, no sg-2 think tags) and the same public
user data and canonical answer.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from qwen_sg.config import Config
from qwen_sg.export import (
    ExportError,
    FileInfo,
    Position,
    _DIRECT,
    _REASONING,
    _StreamWriter,
    _message_line,
    _publish_stage,
    _sha,
    _shard_chunks,
)
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import StrictModel
from qwen_sg.v1_catalog import get_vocabulary
from qwen_sg.v1_corpus import (
    V1Case,
    load_v1_cases,
    load_v1_vocabulary,
    v1_pilot_quotas,
    v1_profile_hash,
    validate_v1_corpus,
)
from qwen_sg.v1_models import parse_v1_answer, parse_v1_public
from qwen_sg.v1_planner import validate_rationale_v1_local
from qwen_sg.v1_planner_guide import GUIDE_VERSION, v1_planner_guide_hash
from qwen_sg.v1_prompts import (
    PROMPT_VERSION,
    extract_v1_program,
    prompt_set_hash,
    render_program,
    serialize_v1_pair,
)
from qwen_sg.v1_registry import (
    PREFERENCE_RULES_VERSION,
    V1_PAIR_IDS,
    V1_REGISTRY_VERSION,
)
from qwen_sg.v1_scenarios import build_v1_pilot_scenarios
from qwen_sg.v1_corpus import assign_v1_groups
from qwen_sg.split import SPLITS, SplitAssignment
from qwen_sg.store import Store, default_database_path

VARIANTS: tuple[str, ...] = ("direct", "reasoning")


class V1ManifestCase(StrictModel):
    case_id: str
    group_id: str
    episode_id: str | None = None
    parent_case_id: str | None = None
    source_trace_id: str | None = None
    split: str
    family: str
    status: str
    mode: str = "initial"
    test_only: bool
    patterns: list[str] = Field(default_factory=list)
    contract_version: Literal["v1"] = "v1"
    profile_version: str
    profile_hash: str
    vocabulary: str | None = None
    rules_version: str | None = None
    operation: str | None = None
    context_sha256: str
    reasoning_context_sha256: str | None = None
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
    prompt_snapshots: dict[str, str] = Field(default_factory=dict)


class V1Manifest(StrictModel):
    version: Literal["manifest-2"] = "manifest-2"
    contract_version: Literal["v1"] = "v1"
    run_id: str
    seed: int
    config_hash: str
    variants: list[str] = Field(default_factory=lambda: list(VARIANTS))
    layout: Literal["flat", "sharded"] = "flat"
    shard_cases: int | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    profile_version: str = "iiwa_arm_31-1.0"
    profile_hash: str = ""
    vocabulary: str | None = None
    registry_version: str = V1_REGISTRY_VERSION
    preference_rules_version: str = PREFERENCE_RULES_VERSION
    prompt_version: str = PROMPT_VERSION
    prompt_set_hash: str = ""
    guide_version: str = GUIDE_VERSION
    guide_hash: str = v1_planner_guide_hash()
    coverage: Literal["pilot", "partial", "full"] = "pilot"
    snapshot_hash: str | None = None
    gaps: list[str] = Field(default_factory=list)
    gaps_count: int = 0
    full_release_allowed: bool = False
    full_release_reasons: list[str] = Field(default_factory=list)
    full_release_deficits: dict[str, int] = Field(default_factory=dict)
    acceptance_gate: dict[str, Any] = Field(default_factory=dict)
    acceptance_fraction: str = "0/0"
    acceptance_threshold_met: bool = False
    acceptance_reasons: list[str] = Field(default_factory=list)
    acceptance_warnings: list[str] = Field(default_factory=list)
    coverage_summary: dict[str, Any] = Field(default_factory=dict)
    unique_cases: int
    unique_tasks: int = 0
    unique_groups: int
    complete_pairs: int = 0
    prepared_continuations: int = 0
    duplicate_tasks: int = 0
    splits: dict[str, int] = Field(default_factory=dict)
    files: dict[str, FileInfo] = Field(default_factory=dict)
    cases: list[V1ManifestCase] = Field(default_factory=list)
    records_sha256: str | None = None
    report_sha256: str | None = None
    physical_feasibility: Literal["not_evaluated"] = "not_evaluated"


def _hash_context(messages: list[Any]) -> str:
    return _sha(
        canonical_json([m.model_dump(mode="json") for m in messages]).encode("utf-8")
    )


def _v1_pair_for_case(
    case: V1Case,
    vocabulary: Any,
    *,
    rationale_max_tokens: int,
) -> tuple[list[Any], list[Any], str, str, Any]:
    direct_messages = render_program(case.public, vocabulary=vocabulary, variant="direct")
    reasoning_messages = render_program(
        case.public, vocabulary=vocabulary, variant="reasoning"
    )
    if len(direct_messages) != 2 or [m.role for m in direct_messages] != ["system", "user"]:
        raise ExportError(f"case {case.case_id}: unexpected prompt messages")
    if len(reasoning_messages) != 2 or [m.role for m in reasoning_messages] != ["system", "user"]:
        raise ExportError(f"case {case.case_id}: unexpected reasoning prompt messages")
    if direct_messages[1].content != reasoning_messages[1].content:
        raise ExportError(f"case {case.case_id}: public user bytes differ between variants")
    for label, messages in (
        ("direct", direct_messages),
        ("reasoning", reasoning_messages),
    ):
        if GUIDE_VERSION not in messages[0].content:
            raise ExportError(f"case {case.case_id}: {label} system prompt lacks guide version")
    if not case.answer_json:
        raise ExportError(f"case {case.case_id}: missing answer")
    try:
        parsed = parse_v1_answer(case.answer_json)
    except Exception as exc:  # noqa: BLE001
        raise ExportError(f"case {case.case_id}: invalid answer JSON: {exc}") from exc
    canonical = canonical_json(parsed.model_dump(mode="json"))
    if canonical != case.answer_json:
        raise ExportError(f"case {case.case_id}: answer is not canonical")
    rationale = case.rationale
    if not rationale or not str(rationale).strip():
        raise ExportError(f"case {case.case_id}: missing rationale; pair incomplete")
    local_errors = validate_rationale_v1_local(
        rationale, parsed, case.public, max_tokens=rationale_max_tokens
    )
    if local_errors:
        raise ExportError(
            f"case {case.case_id}: invalid rationale: "
            + ",".join(item["code"] for item in local_errors)
        )
    try:
        pair = serialize_v1_pair(parsed, rationale)
    except Exception as exc:  # noqa: BLE001
        raise ExportError(f"case {case.case_id}: pair serialization failed: {exc}") from exc
    if pair.direct != canonical:
        raise ExportError(f"case {case.case_id}: direct bytes are not canonical")
    try:
        d = extract_v1_program(pair.direct, "direct")
        r = extract_v1_program(pair.reasoning, "reasoning")
    except Exception as exc:  # noqa: BLE001
        raise ExportError(f"case {case.case_id}: pair extraction failed: {exc}") from exc
    if canonical_json(d.model_dump(mode="json")) != canonical_json(
        r.model_dump(mode="json")
    ):
        raise ExportError(f"case {case.case_id}: pair answer mismatch")
    return direct_messages, reasoning_messages, canonical, pair.reasoning, pair


def _verify_v1_staged_export(stage_dir: Path, manifest: V1Manifest) -> None:
    """Stream-verify hashes, paired positions and v1 wrapper format."""
    for relative in manifest.files:
        if not (stage_dir / relative).is_file():
            raise ExportError(f"missing exported file {relative}")
    pair_cases: dict[str, list[tuple[int, V1ManifestCase]]] = {}
    for case in manifest.cases:
        dpos = case.positions.get("direct")
        rpos = case.positions.get("reasoning")
        if dpos is None or rpos is None:
            raise ExportError(f"paired positions missing for {case.case_id}")
        if dpos.file.split("/")[0] != "direct" or rpos.file.split("/")[0] != "reasoning":
            raise ExportError(f"invalid variant path for {case.case_id}")
        if dpos.file.split("/", 1)[1] != rpos.file.split("/", 1)[1]:
            raise ExportError(f"pair boundary mismatch for {case.case_id}")
        if dpos.line != rpos.line:
            raise ExportError(f"pair line mismatch for {case.case_id}")
        pair_cases.setdefault(dpos.file.split("/", 1)[1], []).append((dpos.line, case))
    suffixes = set(pair_cases)
    for relative in manifest.files:
        if relative.startswith(("direct/", "reasoning/")):
            suffixes.add(relative.split("/", 1)[1])
    for suffix in sorted(suffixes):
        for variant in VARIANTS:
            relative = f"{variant}/{suffix}"
            if relative not in manifest.files:
                raise ExportError(f"missing exported file {relative}")
            if relative not in manifest.files:
                raise ExportError(f"missing exported file {relative}")
    if manifest.unique_tasks and manifest.unique_tasks != manifest.unique_cases:
        raise ExportError(
            f"unique task count mismatch: {manifest.unique_tasks} != {manifest.unique_cases}"
        )
    if len(manifest.cases) != manifest.unique_cases:
        raise ExportError("manifest case list does not match unique task count")
    if sum(manifest.splits.values()) != manifest.unique_cases:
        raise ExportError("manifest split counts do not sum to unique tasks")
    if manifest.files.get("records.jsonl") is None:
        raise ExportError("records.jsonl is missing from manifest")
    if manifest.files["records.jsonl"].lines != manifest.unique_cases:
        raise ExportError("records.jsonl line count does not match unique tasks")
    test_inputs_path = stage_dir / "test_inputs.jsonl"
    test_answers_path = stage_dir / "test_answers.jsonl"
    ti_fh = test_inputs_path.open("rb")
    ta_fh = test_answers_path.open("rb")
    ti_digest = hashlib.sha256()
    ta_digest = hashlib.sha256()
    ti_bytes = ta_bytes = 0
    ti_lines = ta_lines = 0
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
            with (stage_dir / d_rel).open("rb") as d_fh, (stage_dir / r_rel).open("rb") as r_fh:
                for line_no, (_line, case_meta) in enumerate(items, start=1):
                    d_raw = d_fh.readline()
                    r_raw = r_fh.readline()
                    if not d_raw or not r_raw:
                        raise ExportError(f"{d_rel}: truncated pair file")
                    d_digest.update(d_raw)
                    r_digest.update(r_raw)
                    d_size += len(d_raw)
                    r_size += len(r_raw)
                    try:
                        d_obj = json.loads(d_raw.decode("utf-8"))
                        r_obj = json.loads(r_raw.decode("utf-8"))
                    except Exception as exc:  # noqa: BLE001
                        raise ExportError(f"{d_rel}:{line_no}: invalid JSON") from exc
                    if set(d_obj) != {"messages"} or set(r_obj) != {"messages"}:
                        raise ExportError(f"{d_rel}:{line_no}: unexpected keys")
                    dm, rm = d_obj["messages"], r_obj["messages"]
                    if (
                        [m.get("role") for m in dm] != ["system", "user", "assistant"]
                        or [m.get("role") for m in rm] != ["system", "user", "assistant"]
                    ):
                        raise ExportError(f"{d_rel}:{line_no}: malformed roles")
                    if dm[:2][1] != rm[:2][1]:
                        raise ExportError(f"{d_rel}:{line_no}: user context mismatch")
                    if _sha(canonical_json(dm[:2]).encode("utf-8")) != case_meta.context_sha256:
                        raise ExportError(f"{d_rel}:{line_no}: context hash mismatch")
                    try:
                        d_answer = extract_v1_program(dm[2]["content"], "direct")
                        r_answer = extract_v1_program(rm[2]["content"], "reasoning")
                    except Exception as exc:  # noqa: BLE001
                        raise ExportError(f"{d_rel}:{line_no}: damaged pair ({exc})") from exc
                    d_canon = canonical_json(d_answer.model_dump(mode="json"))
                    r_canon = canonical_json(r_answer.model_dump(mode="json"))
                    if d_canon != r_canon:
                        raise ExportError(f"{d_rel}:{line_no}: answer mismatch between variants")
                    if dm[2]["content"] != d_canon:
                        raise ExportError(f"{d_rel}:{line_no}: direct answer not canonical")
                    if _sha(d_canon.encode("utf-8")) != case_meta.answer_sha256:
                        raise ExportError(f"{d_rel}:{line_no}: answer hash mismatch")
                    wrapper = json.loads(rm[2]["content"])
                    if set(wrapper) != {"rationale", "answer"}:
                        raise ExportError(f"{r_rel}:{line_no}: reasoning wrapper keys mismatch")
                    if _sha(str(wrapper["rationale"]).encode("utf-8")) != case_meta.rationale_sha256:
                        raise ExportError(f"{r_rel}:{line_no}: rationale hash mismatch")
                    if case_meta.split == "test":
                        ti_raw = ti_fh.readline()
                        ta_raw = ta_fh.readline()
                        if not ti_raw or not ta_raw:
                            raise ExportError("test_inputs/test_answers truncated")
                        ti_digest.update(ti_raw)
                        ta_digest.update(ta_raw)
                        ti_bytes += len(ti_raw)
                        ta_bytes += len(ta_raw)
                        ti_lines += 1
                        ta_lines += 1
                        ti_row = json.loads(ti_raw.decode("utf-8"))
                        ta_row = json.loads(ta_raw.decode("utf-8"))
                        if set(ti_row) != {"case_id", "messages"} or ti_row["case_id"] != case_meta.case_id:
                            raise ExportError("test_inputs: case order/keys mismatch")
                        if ti_row["messages"] != dm[:2]:
                            raise ExportError("test_inputs: input differs from direct context")
                        if set(ta_row) != {"case_id", "content", "rationale"} or ta_row["case_id"] != case_meta.case_id:
                            raise ExportError("test_answers: case order/keys mismatch")
                        if ta_row["content"] != dm[2]["content"]:
                            raise ExportError("test_answers: answer mismatch")
                        if ta_row["rationale"] != wrapper["rationale"]:
                            raise ExportError("test_answers: rationale mismatch")
                if d_fh.readline() or r_fh.readline():
                    raise ExportError(f"{d_rel}: extra data")
            for relative, info, digest, size in (
                (d_rel, d_info, d_digest, d_size),
                (r_rel, r_info, r_digest, r_size),
            ):
                if digest.hexdigest() != info.sha256 or size != info.bytes:
                    raise ExportError(f"hash verification failed for {relative}")
        if ti_fh.readline() or ta_fh.readline():
            raise ExportError("test_inputs/test_answers extra lines")
        expected_test = sum(1 for c in manifest.cases if c.split == "test")
        if ti_lines != expected_test or ta_lines != expected_test:
            raise ExportError("test_inputs/test_answers line count mismatch")
        for relative, digest, size, lines in (
            ("test_inputs.jsonl", ti_digest, ti_bytes, ti_lines),
            ("test_answers.jsonl", ta_digest, ta_bytes, ta_lines),
        ):
            info = manifest.files.get(relative)
            if info is None or digest.hexdigest() != info.sha256 or size != info.bytes or lines != info.lines:
                raise ExportError(f"hash verification failed for {relative}")
    finally:
        ti_fh.close()
        ta_fh.close()
    # Verify remaining files (records/report) hashes.
    from qwen_sg.export import _hash_file_lines

    verified = {f"direct/{suffix}" for suffix in suffixes} | {
        f"reasoning/{suffix}" for suffix in suffixes
    } | {"test_inputs.jsonl", "test_answers.jsonl"}
    for relative, info in manifest.files.items():
        if relative in verified:
            continue
        digest, size, lines = _hash_file_lines(stage_dir / relative)
        if digest != info.sha256 or size != info.bytes or lines != info.lines:
            raise ExportError(f"hash verification failed for {relative}")


def export_v1_run(
    run_id: str,
    out: Path,
    *,
    database_path: Path | str | None = None,
    extra_versions: dict[str, str] | None = None,
) -> V1Manifest:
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
        if config.run_mode == "smoke":
            raise ExportError(
                "smoke_export_forbidden: the fixed smoke run forbids training export"
            )
        if (
            config.contract_version != "v1"
            or run_row.get("contract_version", "sg-1") != "v1"
        ):
            raise ExportError(
                "contract_version_isolation:mixed run/config contract versions"
            )
        all_rows = store.list_cases(run_id)
        if any(row.get("contract_version", "sg-1") != "v1" for row in all_rows):
            raise ExportError(
                "contract_version_isolation:mixed case contract_version in run"
            )
        seed = int(run_row["seed"])
        vocabulary, vocabulary_name = load_v1_vocabulary(config)
        profile_version = run_row.get("profile_version") or config.profile_version or "iiwa_arm_31-1.0"
        profile_hash = run_row.get("profile_hash") or v1_profile_hash()
        cases = load_v1_cases(store, run_id)
        if len(cases) != len(all_rows):
            raise ExportError("profile_mismatch:unloadable or mixed v1 cases")
        prompt_snapshots_count = len(store.v1_prompt_snapshots_for_case(run_id))
        uncertain_requests = len(store.uncertain_attempts(run_id))
        export_run_status = str(run_row.get("status") or "")
    finally:
        store.close()
    for case in cases:
        if case.contract_version != "v1":
            raise ExportError(f"contract_version_isolation:case {case.case_id}")
        if case.profile_version not in {None, profile_version} or case.profile_hash not in {
            None,
            profile_hash,
        }:
            raise ExportError(f"profile_mismatch:case {case.case_id} profile version/hash")
    # Reconstruct assignment from stored split metadata (group whole check done
    # by corpus validation); fallback to deterministic scenario assignment.
    group_splits: dict[str, str] = {}
    case_groups: dict[str, str] = {}
    for case in cases:
        case_groups[case.case_id] = case.group_id
        split = case.split or case.meta.get("split")
        if split in SPLITS:
            group_splits.setdefault(case.group_id, split)
            if group_splits[case.group_id] != split:
                raise ExportError(f"split_group_intersection:{case.group_id}")
    if len(group_splits) != len({case.group_id for case in cases}):
        try:
            scenarios = build_v1_pilot_scenarios(seed)
            assignment = assign_v1_groups(
                scenarios, seed=seed, quotas=v1_pilot_quotas(config.target_cases, config=config)
            )
        except Exception as exc:  # noqa: BLE001
            raise ExportError(f"v1_assignment_failed:{type(exc).__name__}:{exc}") from exc
    else:
        assignment = SplitAssignment(group_splits, case_groups)
    corpus_report = validate_v1_corpus(
        cases,
        assignment,
        config=config,
        vocabulary=vocabulary,
        run_id=run_id,
        run_status=export_run_status,
        uncertain_requests=uncertain_requests,
    )
    if run_row.get("status") != "completed":
        errors = list(corpus_report.errors)
        errors.append(f"run_not_completed:{run_row.get('status')}")
        corpus_report = corpus_report.model_copy(
            update={
                "passed": False,
                "errors": errors,
                "acceptance_errors": {
                    **dict(corpus_report.acceptance_errors),
                    f"run_not_completed:{run_row.get('status')}": 1,
                },
            }
        )
    if config.coverage == "full" or config.target_cases > 60:
        if not corpus_report.full_release_allowed:
            reasons = list(corpus_report.full_release_reasons) or ["full_release_check_failed"]
            errors = list(corpus_report.errors)
            deficits = dict(corpus_report.deficits)
            for reason in reasons:
                item = f"full_release_forbidden:{reason}"
                if item not in errors:
                    errors.append(item)
            for key, value in corpus_report.full_release_deficits.items():
                deficits[f"full_release.{key}"] = value
            corpus_report = corpus_report.model_copy(
                update={
                    "passed": False,
                    "errors": errors,
                    "deficits": deficits,
                    "acceptance_errors": {
                        **dict(corpus_report.acceptance_errors),
                        "full_release_forbidden": 1,
                    },
                }
            )
    if not corpus_report.passed:
        message = "export preflight failed: " + "; ".join(
            corpus_report.errors[:3]
        )
        if (
            not corpus_report.acceptance_threshold_met
            or corpus_report.acceptance_reasons
        ):
            message += (
                f" [acceptance={corpus_report.acceptance_fraction}; "
                + "; ".join(corpus_report.acceptance_reasons)
                + "]"
            )
        raise ExportError(
            message,
            corpus_report,  # type: ignore[arg-type]
        )
    # Cross-format uniqueness: each verified public task is exported once in
    # both variants; repair versions are never separate training records.
    from qwen_sg.v1_corpus import deduplicate_v1_cases

    accepted_cases_all = [case for case in cases if case.decision == "accepted"]
    unique_task_cases, duplicate_tasks = deduplicate_v1_cases(accepted_cases_all)
    if duplicate_tasks:
        raise ExportError(
            "export blocked: duplicate accepted tasks: "
            + ",".join(
                f"{item.duplicate_of}:{item.reason}" for item in duplicate_tasks[:5]
            ),
            corpus_report,
        )
    accepted = unique_task_cases
    split_cases: dict[str, list[V1Case]] = {split: [] for split in SPLITS}
    for case in sorted(accepted, key=lambda item: item.case_id):
        split_cases[assignment[case.case_id]].append(case)
    shard_cases = config.export.shard_cases
    sharded = bool(
        shard_cases is not None
        and any(len(items) > shard_cases for items in split_cases.values())
    )
    layout: Literal["flat", "sharded"] = "sharded" if sharded else "flat"
    report_content = (canonical_json(corpus_report.model_dump(mode="json")) + "\n").encode("utf-8")
    manifest_cases: list[V1ManifestCase] = []
    files_meta: dict[str, FileInfo] = {}
    parent = out.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=parent))
    try:
        records_writer = _StreamWriter(stage_dir / "records.jsonl", "records.jsonl")
        test_inputs_writer = _StreamWriter(stage_dir / "test_inputs.jsonl", "test_inputs.jsonl")
        test_answers_writer = _StreamWriter(stage_dir / "test_answers.jsonl", "test_answers.jsonl")
        try:
            for split in SPLITS:
                chunks = _shard_chunks(
                    split_cases[split], sharded=sharded, shard_cases=shard_cases
                )
                if not chunks and split_cases[split]:
                    raise ExportError(f"{split}: empty shard plan for non-empty split")
                for part_index, chunk in enumerate(chunks):
                    suffix = (
                        f"{split}/part-{part_index:05d}.jsonl"
                        if sharded
                        else f"{split}.jsonl"
                    )
                    direct_relative = f"{_DIRECT}/{suffix}"
                    reasoning_relative = f"{_REASONING}/{suffix}"
                    direct_writer = _StreamWriter(stage_dir / direct_relative, direct_relative)
                    reasoning_writer = _StreamWriter(stage_dir / reasoning_relative, reasoning_relative)
                    try:
                        for line_no, case in enumerate(chunk, start=1):
                            direct_messages, reasoning_messages, canonical, reasoning_answer, pair = _v1_pair_for_case(
                                case,
                                vocabulary,
                                rationale_max_tokens=config.export.rationale_max_tokens,
                            )
                            direct_writer.line(
                                canonical_json(_message_line(direct_messages, pair.direct))
                            )
                            reasoning_writer.line(
                                canonical_json(_message_line(reasoning_messages, pair.reasoning))
                            )
                            context_sha = _hash_context(direct_messages)
                            reasoning_context_sha = _hash_context(reasoning_messages)
                            answer_sha = _sha(canonical.encode("utf-8"))
                            rationale_sha = _sha(str(case.rationale).encode("utf-8"))
                            positions = {
                                "direct": Position(file=direct_relative, line=line_no),
                                "reasoning": Position(file=reasoning_relative, line=line_no),
                            }
                            trace_ids = [str(t.get("trace_id")) for t in case.traces]
                            traces_passed = all(t.get("passed") is not False for t in case.traces)
                            checks = {
                                "canonical_json": True,
                                "rationale_local": "ok",
                                "rationale_checked": True,
                                "pair_verified": True,
                                "traces_passed": traces_passed,
                                "mandatory_traces_passed": traces_passed,
                                "graph_static_valid": True,
                            }
                            manifest_cases.append(
                                V1ManifestCase(
                                    case_id=case.case_id,
                                    group_id=case.group_id,
                                    episode_id=case.episode_id,
                                    parent_case_id=case.parent_case_id,
                                    source_trace_id=case.source_trace_id,
                                    split=split,
                                    family=case.family,
                                    status=case.status,
                                    mode=case.public.mode,
                                    test_only=bool(case.test_only),
                                    patterns=sorted(case.patterns),
                                    contract_version="v1",
                                    profile_version=profile_version,
                                    profile_hash=profile_hash,
                                    vocabulary=case.vocabulary,
                                    rules_version=case.rules_version or PREFERENCE_RULES_VERSION,
                                    operation=case.operation,
                                    context_sha256=context_sha,
                                    reasoning_context_sha256=reasoning_context_sha,
                                    program_sha256=answer_sha,
                                    answer_sha256=answer_sha,
                                    rationale_sha256=rationale_sha,
                                    file=direct_relative,
                                    line=line_no,
                                    positions=positions,
                                    checks=checks,
                                    trace_ids=trace_ids,
                                    required_trace_ids=[
                                        tid for tid in trace_ids if tid
                                    ],
                                    inapplicable_traces={},
                                    traces_passed=traces_passed,
                                    mandatory_traces_passed=traces_passed,
                                    prompt_snapshots={
                                        k: str(v)
                                        for k, v in sorted(
                                            (case.meta.get("prompt_snapshots") or {}).items()
                                        )
                                    },
                                )
                            )
                            records_writer.line(
                                canonical_json(
                                    {
                                        "case_id": case.case_id,
                                        "group_id": case.group_id,
                                        "episode_id": case.episode_id,
                                        "parent_case_id": case.parent_case_id,
                                        "source_trace_id": case.source_trace_id,
                                        "split": split,
                                        "family": case.family,
                                        "status": case.status,
                                        "mode": case.public.mode,
                                        "patterns": sorted(case.patterns),
                                        "test_only": bool(case.test_only),
                                        "operation": case.operation,
                                        "contract_version": "v1",
                                        "profile_version": profile_version,
                                        "profile_hash": profile_hash,
                                        "vocabulary": case.vocabulary,
                                        "rules_version": case.rules_version or PREFERENCE_RULES_VERSION,
                                        "context_sha256": context_sha,
                                        "reasoning_context_sha256": reasoning_context_sha,
                                        "program_sha256": answer_sha,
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
                                        "rationale_present": True,
                                        "prompt_snapshots": {
                                            k: str(v)
                                            for k, v in sorted(
                                                (case.meta.get("prompt_snapshots") or {}).items()
                                            )
                                        },
                                    }
                                )
                            )
                            if split == "test":
                                test_inputs_writer.line(
                                    canonical_json(
                                        {
                                            "case_id": case.case_id,
                                            "messages": [
                                                {"role": "system", "content": direct_messages[0].content},
                                                {"role": "user", "content": direct_messages[1].content},
                                            ],
                                        }
                                    )
                                )
                                test_answers_writer.line(
                                    canonical_json(
                                        {
                                            "case_id": case.case_id,
                                            "content": canonical,
                                            "rationale": str(case.rationale),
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
        coverage = corpus_report.coverage
        coverage_summary = {
            "contract_version": "v1",
            "coverage": corpus_report.coverage_mode,
            "profile_version": profile_version,
            "profile_hash": profile_hash,
            "vocabulary": vocabulary_name,
            "registry_version": V1_REGISTRY_VERSION,
            "preference_rules_version": PREFERENCE_RULES_VERSION,
            "prompt_version": PROMPT_VERSION,
            "prompt_set_hash": prompt_set_hash(),
            "guide_version": GUIDE_VERSION,
            "guide_hash": v1_planner_guide_hash(),
            "by_pair_goal": {
                pair: {
                    goal: metric.model_dump(mode="json")
                    for goal, metric in goals.items()
                }
                for pair, goals in coverage.by_pair_goal.items()
            },
            "pair_stages": {
                pair: metric.model_dump(mode="json")
                for pair, metric in coverage.pair_stages.items()
            },
            "knowledge_summary": {
                "guide_version": coverage.knowledge.get("guide_version"),
                "guide_hash": coverage.knowledge.get("guide_hash"),
                "guide_valid": coverage.knowledge.get("guide_valid"),
                "teaching_valid": coverage.knowledge.get("teaching_valid"),
                "control_scenes_total": coverage.knowledge.get("control_scenes_total"),
                "control_scenes_passed": coverage.knowledge.get("control_scenes_passed"),
                "control_scenes_failed": coverage.knowledge.get("control_scenes_failed"),
                "changed_conditions_passed": coverage.knowledge.get("changed_conditions_passed"),
                "control_scene_validation_valid": coverage.knowledge.get(
                    "control_scene_validation_valid"
                ),
            },
            "coverage_deficits": dict(coverage.coverage_deficits),
            "selected_pairs": dict(coverage.selected_pairs),
            "selected_pairs_by_split": dict(coverage.selected_pairs_by_split),
            "executed_pairs": dict(coverage.executed_pairs),
            "executed_pairs_by_split": dict(coverage.executed_pairs_by_split),
            "executed_goal_types_by_pair": dict(coverage.executed_goal_types_by_pair),
            "catalog_available_pairs": list(coverage.catalog_available_pairs),
            "unique_tasks": corpus_report.unique_tasks,
            "unique_cases": corpus_report.unique_cases,
            "duplicate_tasks": corpus_report.duplicate_tasks,
            "complete_pairs": corpus_report.complete_pairs,
            "prepared_continuations": corpus_report.prepared_continuations,
            "splits": dict(corpus_report.splits),
            "acceptance_errors": dict(corpus_report.acceptance_errors),
            "deficits": dict(corpus_report.deficits),
            "selected_goal_types_by_pair": dict(coverage.goal_types_by_pair),
            "goal_types_by_split": dict(coverage.goal_types_by_split),
            "planners_by_split": dict(coverage.planners_by_split),
            "special_modes": dict(coverage.special_modes),
            "special_modes_by_split": dict(coverage.special_modes_by_split),
            "mandatory_traces": dict(coverage.mandatory_traces),
            "branch_coverage": dict(coverage.branch_coverage),
            "valid_graph": coverage.valid_graph.model_dump(mode="json"),
            "planner_valid": coverage.planner_valid.model_dump(mode="json"),
            "planner_preferred": coverage.planner_preferred.model_dump(mode="json"),
            "preference_undetermined_cases": coverage.preference_undetermined_cases,
            "status_accuracy": coverage.status_accuracy.model_dump(mode="json"),
            "episode_success": coverage.episode_success.model_dump(mode="json"),
            "unnecessary_replans": coverage.unnecessary_replans,
            "state_violations": dict(coverage.state_violations),
            "full_release_allowed": corpus_report.full_release_allowed,
            "full_release_reasons": list(corpus_report.full_release_reasons),
            "full_release_deficits": dict(corpus_report.full_release_deficits),
            "acceptance_gate": corpus_report.acceptance_gate.model_dump(mode="json"),
            "acceptance_fraction": corpus_report.acceptance_fraction,
            "acceptance_threshold_met": corpus_report.acceptance_threshold_met,
            "acceptance_reasons": list(corpus_report.acceptance_reasons),
            "acceptance_warnings": list(corpus_report.acceptance_warnings),
            "prompt_snapshots_count": prompt_snapshots_count,
        }
        versions = {
            "manifest": "manifest-2",
            "export": "export-2",
            "dataset": "v1",
            "contract": "v1",
            "vocabulary": vocabulary_name,
            "registry": V1_REGISTRY_VERSION,
            "preference_rules": PREFERENCE_RULES_VERSION,
            "prompt": PROMPT_VERSION,
            "guide": GUIDE_VERSION,
            "guide_hash": v1_planner_guide_hash(),
            "physical_feasibility": "not_evaluated",
        }
        if extra_versions:
            versions.update({str(k): str(v) for k, v in extra_versions.items()})
        manifest = V1Manifest(
            run_id=run_id,
            seed=seed,
            config_hash=str(run_row["fingerprint"]),
            variants=list(VARIANTS),
            layout=layout,
            shard_cases=shard_cases,
            versions=versions,
            profile_version=profile_version,
            profile_hash=profile_hash,
            vocabulary=vocabulary_name,
            registry_version=V1_REGISTRY_VERSION,
            preference_rules_version=PREFERENCE_RULES_VERSION,
            prompt_version=PROMPT_VERSION,
            prompt_set_hash=prompt_set_hash(),
            guide_version=GUIDE_VERSION,
            guide_hash=v1_planner_guide_hash(),
            coverage=corpus_report.coverage_mode,
            full_release_allowed=corpus_report.full_release_allowed,
            full_release_reasons=list(corpus_report.full_release_reasons),
            full_release_deficits=dict(corpus_report.full_release_deficits),
            acceptance_gate=corpus_report.acceptance_gate.model_dump(mode="json"),
            acceptance_fraction=corpus_report.acceptance_fraction,
            acceptance_threshold_met=corpus_report.acceptance_threshold_met,
            acceptance_reasons=list(corpus_report.acceptance_reasons),
            acceptance_warnings=list(corpus_report.acceptance_warnings),
            coverage_summary=coverage_summary,
            unique_cases=len(accepted),
            unique_tasks=len(accepted),
            unique_groups=len({case.group_id for case in accepted}),
            complete_pairs=corpus_report.complete_pairs,
            prepared_continuations=corpus_report.prepared_continuations,
            duplicate_tasks=corpus_report.duplicate_tasks,
            splits={split: len(split_cases[split]) for split in SPLITS},
            files={key: files_meta[key] for key in sorted(files_meta)},
            cases=manifest_cases,
            records_sha256=files_meta["records.jsonl"].sha256,
            report_sha256=files_meta["report.json"].sha256,
            physical_feasibility="not_evaluated",
        )
        manifest_bytes = (canonical_json(manifest.model_dump(mode="json")) + "\n").encode("utf-8")
        (stage_dir / "manifest.json").write_bytes(manifest_bytes)
        _verify_v1_staged_export(stage_dir, manifest)
        _publish_stage(stage_dir, out)
    except Exception as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        if isinstance(exc, ExportError):
            raise
        raise ExportError(f"export failed: {type(exc).__name__}: {exc}", corpus_report) from exc  # type: ignore[arg-type]
    return manifest


__all__ = [
    "V1Manifest",
    "V1ManifestCase",
    "export_v1_run",
]
