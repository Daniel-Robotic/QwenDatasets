#!/usr/bin/env python3
"""Offline load-test benchmark through dispatch, storage, dedup and paired export.

This tool intentionally uses only deterministic synthetic ``benchmark_fixture``
records.  It never sends network/CLI/API requests, never uses real provider
credentials, and writes artifacts into a separate ``bench_runs/<run-id>``
directory (``export_fixture``) with an explicit ``BENCHMARK_FIXTURE.json``
marker and manifest corpus marker.  These records are NOT Qwen training data.

Run:
    uv run python tools/bench_scale.py --cases 50000 --workers 8 --offline
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import resource
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qwen_sg.assembly import ALL_FAMILIES, ALL_PATTERNS, load_default_assembly_catalog
from qwen_sg.budget import BudgetManager
from qwen_sg.config import Config
from qwen_sg.dedup import DedupIndex
from qwen_sg.dispatch import DispatchCoordinator, DispatchHooks
from qwen_sg.export import Manifest, export_run
from qwen_sg.llm.base import (
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    TokenUsage,
    canonical_json,
)
from qwen_sg.models import (
    Case,
    Dependency,
    ExecutionState,
    Message,
    PublicCase,
    RobotState,
    SceneObject,
    Technology,
    parse_answer,
)
from qwen_sg.providers import Profile
from qwen_sg.rationale import generate_rationale
from qwen_sg.split import SPLITS, STATUSES, pilot_quotas
from qwen_sg.store import Store

STAGES = ("task", "task_check", "program", "rationale", "rationale_check")

_STATUS_ANSWERS: dict[str, dict[str, Any]] = {
    "ready": {
        "version": "sg-1",
        "status": "ready",
        "goals": ["delivered(part_bench)"],
        "procedures": {
            "deliver_part": {
                "parameters": [],
                "steps": [{"action": "retreat"}],
            }
        },
        "tasks": [
            {
                "id": "deliver",
                "priority": 1,
                "result": "delivered(part_bench)",
                "call": "deliver_part",
            }
        ],
        "on_idle": {"wait_ticks": 1, "then": "operator"},
    },
    "blocked": {
        "version": "sg-1",
        "status": "blocked",
        "reason": "benchmark fixture blocked",
        "evidence": ["bench_missing(part_bench)"],
    },
    "clarification_required": {
        "version": "sg-1",
        "status": "clarification_required",
        "question": "Какой benchmark fixture вариант нужен?",
        "missing": ["bench_goal"],
    },
}

_SAFE_PATTERNS = {
    "handover": (
        "sequence",
        "independent",
        "wait_for_operator",
        "conditional",
        "recovery",
    ),
    "tool_use": tuple(ALL_PATTERNS),
    "simple_placement": (
        "sequence",
        "independent",
        "repeated_items",
        "wait_for_operator",
        "conditional",
        "recovery",
    ),
}


class BenchInterrupt(Exception):
    """Deterministic injected interruption after a recorded dispatch."""


@dataclass(frozen=True)
class BenchSpec:
    index: int
    case_id: str
    group_id: str
    status: str
    family: str
    code: str
    patterns: tuple[str, ...]


class _BenchProvider(ProviderRunnable):
    """Deterministic local offline fixture provider (no network/SDK/CLI)."""

    def __init__(self, profile: Profile) -> None:
        self.profile = profile

    async def ainvoke(
        self, input: StageRequest, config: Any = None, **kwargs: Any
    ) -> ProviderResult:
        payload = json.loads(input.messages[-1].content)
        status = str(payload["status"])
        text = _ANSWER_TEXT[status]
        input_tokens = max(
            1,
            sum(
                max(
                    (len(m.content) + 2) // 3,
                    (len(m.content.encode("utf-8")) + 3) // 4,
                    1,
                )
                + len(m.role)
                + 8
                for m in input.messages
            ),
        )
        output_tokens = max(1, (len(text.encode("utf-8")) + 3) // 4)
        request_key = input.request_key()
        return ProviderResult(
            text=text,
            provider="benchmark_fixture",
            model=self.profile.model,
            profile=self.profile.name or "",
            request_id=f"bench-{request_key[:16]}",
            usage=TokenUsage(
                input_tokens=input_tokens, output_tokens=output_tokens
            ),
            latency_ms=0.0,
            auth_source="benchmark_fixture",
            cost_usd=Decimal(0),
            error_class=None,
        )


_ANSWER_TEXT: dict[str, str] = {}
_RATIONALE_TEXT: dict[str, str] = {}


def _prepare_answers() -> None:
    if _ANSWER_TEXT:
        return
    for status, payload in _STATUS_ANSWERS.items():
        draft = parse_answer(json.dumps(payload, ensure_ascii=False))
        raw = canonical_json(draft.model_dump(mode="json"))
        answer = parse_answer(raw)
        rationale = generate_rationale(answer)
        _ANSWER_TEXT[status] = raw
        _RATIONALE_TEXT[status] = rationale


def _code_for(index: int, width: int = 4) -> str:
    base = 26
    chars: list[str] = []
    value = index
    for _ in range(width):
        chars.append(chr(ord("a") + (value % base)))
        value //= base
    if value != 0:
        raise ValueError(
            "cases exceed the 4-letter unique fixture code space; use fewer cases"
        )
    return "".join(reversed(chars))


def _plan_specs(cases: int, seed: int) -> list[BenchSpec]:
    catalog = load_default_assembly_catalog()
    quotas = pilot_quotas(cases, catalog)
    status_totals = {
        status: sum(
            int(quotas.status[split].get(status, 0)) for split in SPLITS
        )
        for status in STATUSES
    }
    if cases == 60 and quotas.families_ready:
        family_counts = {
            family: sum(
                int(quotas.families_ready[split].get(family, 0))
                for split in SPLITS
            )
            for family in ALL_FAMILIES
        }
        ready_items: list[tuple[str, str]] = []
        for family in ALL_FAMILIES:
            ready_items.extend(
                [("ready", family)] * family_counts.get(family, 0)
            )
        # Keep the global ready count identical to the status quota total.
        if len(ready_items) != status_totals["ready"]:
            ready_items = [
                ("ready", ALL_FAMILIES[i % len(ALL_FAMILIES)])
                for i in range(status_totals["ready"])
            ]
    else:
        ready_items = [
            ("ready", ALL_FAMILIES[i % len(ALL_FAMILIES)])
            for i in range(status_totals["ready"])
        ]
    plan: list[tuple[str, str]] = list(ready_items)
    for status, family in (
        ("blocked", "handover"),
        ("clarification_required", "tool_use"),
    ):
        plan.extend([(status, family)] * status_totals[status])
    if len(plan) != cases:
        raise RuntimeError(
            f"quota plan mismatch: {len(plan)} != {cases} (seed={seed})"
        )
    width = max(
        4,
        len(_code_for(max(cases - 1, 0), width=4))
        if cases <= 26**4
        else 5,
    )
    specs: list[BenchSpec] = []
    for index, (status, family) in enumerate(plan):
        code = _code_for(index, width=width)
        case_id = f"bench_{index:06d}_{code}"
        patterns = (
            _SAFE_PATTERNS[family] if status == "ready" else ()
        )
        specs.append(
            BenchSpec(
                index=index,
                case_id=case_id,
                group_id=f"bench_group_{code}",
                status=status,
                family=family,
                code=code,
                patterns=patterns,
            )
        )
    return specs


def _build_public(spec: BenchSpec) -> PublicCase:
    task = f"Выполни benchmark задание {spec.code}."
    if spec.status == "ready":
        technology = Technology(
            dependencies=[
                Dependency(
                    before="available(part_bench)",
                    after="delivered(part_bench)",
                )
            ]
        )
        state = ExecutionState(
            revision=1,
            remaining=["delivered(part_bench)"],
            facts={"available(part_bench)": True},
        )
    else:
        technology = Technology()
        state = None
    return PublicCase(
        task=task,
        catalog="assembly_v1",
        objects=[SceneObject(id="part_bench", type="part")],
        robot=RobotState(),
        technology=technology,
        execution_state=state,
    )


def _build_case(spec: BenchSpec, answer_json: str, rationale: str) -> Case:
    public = _build_public(spec)
    return Case(
        case_id=spec.case_id,
        group_id=spec.group_id,
        family=spec.family,
        status=spec.status,  # type: ignore[arg-type]
        public=public,
        answer_json=answer_json,
        program_json=answer_json,
        rationale=rationale,
        patterns=list(spec.patterns),
        test_only=False,
        operation=None,
        secondary_family=None,
        traces=[],
        assembly_checks=[],
        meta={
            "benchmark_fixture": True,
            "fixture_kind": "bench_scale_synthetic",
        },
    )


def _trace_payload() -> str:
    return canonical_json(
        {
            "verdict": {"passed": True},
            "trace": {
                "terminal": "completed",
                "pauses": 1,
                "first_planner": "rrt_connect",
                "records": [
                    {"decision": "pause", "algorithm": "rrt_connect"}
                ],
                "commands": [
                    {
                        "planner": "rrt_connect",
                        "action": "controlled_stop",
                    }
                ],
            },
        }
    )


def _store_case(
    store: Store,
    run_id: str,
    spec: BenchSpec,
    case: Case,
    rationale: str,
) -> None:
    traces = []
    if spec.status == "ready":
        traces.append(
            {
                "trace_id": "bench_main",
                "passed": True,
                "terminal": "completed",
                "payload_json": _TRACE_PAYLOAD,
            }
        )
    store.finalize_case(
        run_id,
        case.case_id,
        group_id=case.group_id,
        family=case.family,
        status="accepted",
        reason=None,
        public_json=case.public.model_dump_json(),
        answer_status=spec.status,
        answer_json=case.answer_json,
        program_json=case.program_json,
        rationale=rationale,
        traces=traces,
        assembly_checks=[],
        patterns=list(spec.patterns),
        test_only=False,
        operation=None,
        secondary_family=None,
        meta=dict(case.meta),
    )


_TRACE_PAYLOAD = _trace_payload()


def _build_config(
    *,
    cases: int,
    workers: int,
    shard_cases: int,
    db_path: Path,
    seed: int,
) -> Config:
    raw = {
        "seed": seed,
        "target_cases": cases,
        "max_candidates": cases,
        "database_path": str(db_path),
        "assembly_catalog": "assembly.yaml",
        "providers": {
            "bench_local": {
                "driver": "openai_compatible",
                "auth": "none",
                "billing": "local",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "benchmark-offline-fixture",
                "usd_per_million": {"input": 0, "output": 0},
                "concurrency": workers,
            }
        },
        "routes": {stage: ["bench_local"] for stage in STAGES},
        "allow_metered_fallback": False,
        "budget": {
            "max_usd": 100,
            "max_total_tokens": max(10_000_000, cases * 5000),
            "max_input_per_call": 8192,
            "max_output_per_call": 512,
            "max_attempts_per_stage": 3,
            "request_timeout_seconds": 60,
            "retry_backoff_seconds": 0,
        },
        "export": {
            "variants": ["direct", "reasoning"],
            "rationale_max_tokens": 256,
            "shard_cases": shard_cases,
            "max_seq_length": 8192,
        },
        "workers": workers,
        "max_cases_per_group": 10,
        "dedup": {
            "model": "fixture-hash-v1",
            "model_path": None,
            "cosine_threshold": 0.96,
            "neighbors": 32,
            "batch_size": 128,
        },
    }
    return Config.model_validate(raw)


def _bench_hashes() -> tuple[str, str]:
    catalog_hash = hashlib.sha256(
        b"benchmark_fixture_assembly_catalog_v1"
    ).hexdigest()
    template_hash = hashlib.sha256(
        b"benchmark_fixture_template_v1"
    ).hexdigest()
    return catalog_hash, template_hash


class _InterruptHook:
    def __init__(self, threshold: int, enabled: bool) -> None:
        self.threshold = threshold
        self.enabled = enabled
        self.calls = 0
        self.triggered = False

    def __call__(self, case_id: str, stage: str, attempt: int) -> None:
        del case_id, stage, attempt
        self.calls += 1
        if self.enabled and self.calls >= self.threshold:
            self.triggered = True
            raise BenchInterrupt(
                f"simulated interruption at dispatch #{self.calls}"
            )


def _request_for(spec: BenchSpec) -> StageRequest:
    return StageRequest(
        stage="program",
        messages=[
            Message(
                role="system",
                content="benchmark_fixture offline load test (not Qwen data)",
            ),
            Message(
                role="user",
                content=canonical_json(
                    {
                        "case_id": spec.case_id,
                        "status": spec.status,
                        "fixture": "benchmark_fixture",
                    }
                ),
            ),
        ],
    )


async def _dispatch_batch(
    coordinator: DispatchCoordinator,
    specs: list[BenchSpec],
    workers: int,
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(max(1, workers))

    async def one(spec: BenchSpec) -> Any:
        async with semaphore:
            return await coordinator.invoke_stage_outcome(
                spec.case_id, _request_for(spec)
            )

    results = await asyncio.gather(
        *(one(spec) for spec in specs), return_exceptions=True
    )
    for result in results:
        if isinstance(result, BenchInterrupt):
            raise result
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return {
        spec.case_id: result
        for spec, result in zip(specs, results, strict=True)
    }


async def _fill_run(
    *,
    config: Config,
    db_path: Path,
    run_id: str,
    specs: list[BenchSpec],
    workers: int,
    batch_size: int,
    interrupt_threshold: int | None,
    phase: str,
) -> dict[str, Any]:
    catalog_hash, template_hash = _bench_hashes()
    fingerprint = config.fingerprint(
        catalog_hash=catalog_hash, template_hash=template_hash
    )
    store = Store(db_path)
    owner: str | None = None
    started = time.perf_counter()
    interrupted = False
    accepted_before = 0
    restored_vectors = 0
    restored_reservations = 0
    interrupted_calls = 0
    try:
        owner = store.acquire_run_lock(run_id)
        store.create_or_verify_run(
            run_id,
            fingerprint=fingerprint,
            config_json=config.config_json(),
            seed=config.seed,
            catalog_hash=catalog_hash,
            template_hash=template_hash,
        )
        recovered = store.recover_stale_attempts(run_id)
        existing_ids = _accepted_ids(store, run_id)
        accepted_before = len(existing_ids)
        pending = [spec for spec in specs if spec.case_id not in existing_ids]
        budget_manager = BudgetManager(config)
        budget_manager.restore_from_store(store, run_id)
        restored_reservations = len(budget_manager.reservations)
        dedup = DedupIndex(
            dedup_config=config.dedup,
            store=store,
            run_id=run_id,
        )
        restored_vectors = dedup.restore_from_store()
        for spec in specs:
            if spec.case_id not in existing_ids:
                continue
            case = _build_case(
                spec,
                _ANSWER_TEXT[spec.status],
                _RATIONALE_TEXT[spec.status],
            )
            if case.case_id not in dedup.entries:
                decision = dedup.add_case(case)
                if decision.status not in {"new", "distinct"}:
                    raise RuntimeError(
                        f"restored benchmark case collision: {decision}"
                    )
        hook = _InterruptHook(
            interrupt_threshold if interrupt_threshold is not None else 0,
            enabled=interrupt_threshold is not None,
        )
        hooks = DispatchHooks(after_record=hook)

        def factory(profile: Profile) -> ProviderRunnable:
            return _BenchProvider(profile)

        coordinator = DispatchCoordinator(
            config,
            provider_factory=factory,
            store=store,
            run_id=run_id,
            budget_manager=budget_manager,
            hooks=hooks,
        )
        committed_accepted = accepted_before
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            if not batch:
                continue
            try:
                with store.batch():
                    results = await _dispatch_batch(
                        coordinator, batch, workers
                    )
                    for spec in batch:
                        outcome = results[spec.case_id]
                        answer_json = outcome.result.text
                        rationale = _RATIONALE_TEXT[spec.status]
                        case = _build_case(spec, answer_json, rationale)
                        _store_case(store, run_id, spec, case, rationale)
                        decision = dedup.add_case(case)
                        if decision.status not in {"new", "distinct"}:
                            raise RuntimeError(
                                "unexpected benchmark duplicate: "
                                f"{spec.case_id}:{decision.status}:{decision.reason}"
                            )
                committed_accepted += len(batch)
            except BenchInterrupt:
                interrupted = True
                interrupted_calls = hook.calls
                break
        if interrupted:
            store.update_run_status(
                run_id,
                "interrupted",
                error_class="benchmark_simulated_interrupt",
                error_message=(
                    f"simulated interruption during {phase}; "
                    f"call #{interrupted_calls}; progress preserved"
                ),
            )
            final_status = "interrupted"
        else:
            store.update_run_status(run_id, "completed")
            final_status = "completed"
        return {
            "phase": phase,
            "status": final_status,
            "interrupted": interrupted,
            "accepted_before": accepted_before,
            "accepted_after": committed_accepted if interrupted else accepted_before + len(pending),
            "pending_cases": len(pending),
            "restored_vectors": restored_vectors,
            "restored_reservations": restored_reservations,
            "recovered_stale": recovered,
            "interrupt_threshold": interrupt_threshold,
            "interrupt_triggered": hook.triggered,
            "interrupt_hook_calls": hook.calls,
            "duration_s": round(time.perf_counter() - started, 3),
        }
    finally:
        if owner is not None:
            store.release_run_lock(run_id, owner)
        store.close()


def _accepted_ids(store: Store, run_id: str) -> set[str]:
    rows = store._conn.execute(
        "SELECT case_id FROM cases WHERE run_id=? AND status='accepted'",
        (run_id,),
    ).fetchall()
    return {str(row[0]) for row in rows}


def _db_size(db_path: Path) -> int:
    total = 0
    for path in db_path.parent.glob(db_path.name + "*"):
        if path.is_file():
            total += path.stat().st_size
    return total


def _dir_size(path: Path) -> tuple[int, int]:
    total = 0
    count = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
            count += 1
    return total, count


def _hash_file(path: Path) -> tuple[str, int, int]:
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


def _verify_db(db_path: Path, run_id: str, cases: int) -> dict[str, Any]:
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    try:
        run = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if run is None:
            raise RuntimeError("benchmark run row missing")
        case_rows = con.execute(
            "SELECT status, answer_status, COUNT(*) AS n FROM cases "
            "WHERE run_id=? GROUP BY status, answer_status",
            (run_id,),
        ).fetchall()
        accepted = sum(
            int(row["n"])
            for row in case_rows
            if row["status"] == "accepted"
        )
        rejected = sum(
            int(row["n"])
            for row in case_rows
            if row["status"] == "rejected"
        )
        by_answer = {
            str(row["answer_status"]): int(row["n"])
            for row in case_rows
            if row["status"] == "accepted"
        }
        case_ids = int(
            con.execute(
                "SELECT COUNT(DISTINCT case_id) FROM cases WHERE run_id=?",
                (run_id,),
            ).fetchone()[0]
        )
        groups = int(
            con.execute(
                "SELECT COUNT(DISTINCT group_id) FROM cases WHERE run_id=? "
                "AND status='accepted'",
                (run_id,),
            ).fetchone()[0]
        )
        marked_cases = int(
            con.execute(
                "SELECT COUNT(*) FROM cases WHERE run_id=? AND status='accepted' "
                "AND meta_json LIKE '%\"benchmark_fixture\":true%'",
                (run_id,),
            ).fetchone()[0]
        )
        attempt_rows = con.execute(
            "SELECT status, stage, COUNT(*) AS n FROM attempts WHERE run_id=? "
            "GROUP BY status, stage",
            (run_id,),
        ).fetchall()
        attempts_total = sum(int(row["n"]) for row in attempt_rows)
        attempts_ok = sum(
            int(row["n"]) for row in attempt_rows if row["status"] == "ok"
        )
        attempt_stages = sorted({str(row["stage"]) for row in attempt_rows})
        res_rows = con.execute(
            "SELECT status, COUNT(*) AS n, "
            "SUM(COALESCE(estimate,0)) AS estimates, "
            "SUM(COALESCE(actual_tokens,0)) AS actual_tokens, "
            "SUM(COALESCE(reserved_tokens,0)) AS reserved_tokens "
            "FROM reservations WHERE run_id=? GROUP BY status",
            (run_id,),
        ).fetchall()
        res_total = sum(int(row["n"]) for row in res_rows)
        res_reconciled = sum(
            int(row["n"]) for row in res_rows if row["status"] == "reconciled"
        )
        res_open = sum(
            int(row["n"])
            for row in res_rows
            if row["status"] in {"reserved", "sent", "uncertain"}
        )
        estimates = sum(int(row["estimates"] or 0) for row in res_rows)
        actual_tokens = sum(int(row["actual_tokens"] or 0) for row in res_rows)
        reserved_tokens = sum(int(row["reserved_tokens"] or 0) for row in res_rows)
        actual_usd_values = [
            str(row[0])
            for row in con.execute(
                "SELECT DISTINCT actual_usd FROM reservations WHERE run_id=?",
                (run_id,),
            ).fetchall()
        ]
        reserved_usd_values = [
            str(row[0])
            for row in con.execute(
                "SELECT DISTINCT reserved_usd FROM reservations WHERE run_id=?",
                (run_id,),
            ).fetchall()
        ]
        cost_usd = sum(
            (Decimal(value) for value in actual_usd_values if value != "None"),
            Decimal(0),
        )
        all_actual_usd_zero = all(
            value != "None" and Decimal(value) == 0
            for value in actual_usd_values
        )
        all_reserved_usd_zero = all(
            value != "None" and Decimal(value) == 0
            for value in reserved_usd_values
        )
        open_reserved_usd = Decimal(0)
        for row in con.execute(
            "SELECT reserved_usd FROM reservations WHERE run_id=? "
            "AND status IN ('reserved','sent','uncertain')",
            (run_id,),
        ).fetchall():
            if row[0] is not None:
                open_reserved_usd += Decimal(str(row[0]))
        dedup_total = int(
            con.execute(
                "SELECT COUNT(*) FROM dedup_vectors WHERE run_id=?", (run_id,)
            ).fetchone()[0]
        )
        dedup_distinct_cases = int(
            con.execute(
                "SELECT COUNT(DISTINCT case_id) FROM dedup_vectors WHERE run_id=?",
                (run_id,),
            ).fetchone()[0]
        )
        dedup_distinct_requests = int(
            con.execute(
                "SELECT COUNT(DISTINCT request_hash) FROM dedup_vectors WHERE run_id=?",
                (run_id,),
            ).fetchone()[0]
        )
        dedup_sources = [
            str(row[0])
            for row in con.execute(
                "SELECT DISTINCT vector_source FROM dedup_vectors WHERE run_id=?",
                (run_id,),
            ).fetchall()
        ]
        dedup_semantic = int(
            con.execute(
                "SELECT COUNT(*) FROM dedup_vectors WHERE run_id=? "
                "AND semantic_key IS NOT NULL",
                (run_id,),
            ).fetchone()[0]
        )
        config = json.loads(str(run["config_json"]))
        profile = config["providers"]["bench_local"]
        tariff = profile.get("usd_per_million")
        explicit_zero_tariff = bool(
            profile.get("billing") == "local"
            and tariff is not None
            and Decimal(str(tariff.get("input"))) == 0
            and Decimal(str(tariff.get("output"))) == 0
        )
    finally:
        con.close()
    return {
        "run_status": str(run["status"]),
        "cases_accepted": accepted,
        "cases_rejected": rejected,
        "case_ids_unique": case_ids,
        "groups_unique": groups,
        "by_answer_status": by_answer,
        "benchmark_fixture_meta_cases": marked_cases,
        "attempts_total": attempts_total,
        "attempts_ok": attempts_ok,
        "attempt_stages": attempt_stages,
        "reservations_total": res_total,
        "reservations_reconciled": res_reconciled,
        "reservations_open": res_open,
        "reservation_estimates": estimates,
        "actual_tokens_total": actual_tokens,
        "reserved_tokens_total": reserved_tokens,
        "actual_usd_values": sorted(actual_usd_values),
        "reserved_usd_values": sorted(reserved_usd_values),
        "all_actual_usd_zero": all_actual_usd_zero,
        "all_reserved_usd_zero": all_reserved_usd_zero,
        "cost_usd": str(cost_usd),
        "reserved_usd_open": str(open_reserved_usd),
        "dedup_vectors": dedup_total,
        "dedup_distinct_cases": dedup_distinct_cases,
        "dedup_distinct_requests": dedup_distinct_requests,
        "dedup_vector_sources": dedup_sources,
        "dedup_semantic_keys": dedup_semantic,
        "explicit_zero_local_tariff": explicit_zero_tariff,
        "profile_billing": profile.get("billing"),
        "profile_driver": profile.get("driver"),
    }


def _verify_export(
    manifest: Manifest,
    export_dir: Path,
    cases: int,
    shard_cases: int,
    catalog: Any,
) -> dict[str, Any]:
    quotas = pilot_quotas(cases, catalog)
    expected_splits = {
        split: int(quotas.split_sizes.get(split, 0)) for split in SPLITS
    }
    sharded = any(size > shard_cases for size in expected_splits.values())
    expected_layout = "sharded" if sharded else "flat"

    files_checksums: dict[str, dict[str, Any]] = {}
    checksums_ok = True
    direct_lines = reasoning_lines = 0
    direct_parts = reasoning_parts = 0
    test_inputs_lines = test_answers_lines = records_lines = 0
    for relative, info in manifest.files.items():
        path = export_dir / relative
        digest, size, lines = _hash_file(path)
        ok = (
            digest == info.sha256
            and size == info.bytes
            and lines == info.lines
        )
        if not ok:
            checksums_ok = False
        files_checksums[relative] = {
            "sha256": digest,
            "bytes": size,
            "lines": lines,
        }
        if relative.startswith("direct/"):
            direct_parts += 1
            direct_lines += lines
        elif relative.startswith("reasoning/"):
            reasoning_parts += 1
            reasoning_lines += lines
        elif relative == "test_inputs.jsonl":
            test_inputs_lines = lines
        elif relative == "test_answers.jsonl":
            test_answers_lines = lines
        elif relative == "records.jsonl":
            records_lines = lines

    direct_suffixes = sorted(
        key.split("/", 1)[1]
        for key in manifest.files
        if key.startswith("direct/")
    )
    reasoning_suffixes = sorted(
        key.split("/", 1)[1]
        for key in manifest.files
        if key.startswith("reasoning/")
    )
    identical_boundaries = direct_suffixes == reasoning_suffixes
    for case in manifest.cases:
        dpos = case.positions.get("direct")
        rpos = case.positions.get("reasoning")
        if dpos is None or rpos is None:
            identical_boundaries = False
            break
        if (
            dpos.file.split("/", 1)[1] != rpos.file.split("/", 1)[1]
            or dpos.line != rpos.line
        ):
            identical_boundaries = False
            break
    context_hashes = {case.context_sha256 for case in manifest.cases}
    case_ids = [case.case_id for case in manifest.cases]
    expected_part_count_per_split = {
        split: (
            (size + shard_cases - 1) // shard_cases
            if sharded and size > 0
            else (1 if size > 0 else 0)
        )
        for split, size in expected_splits.items()
    }
    part_counts: dict[str, int] = {}
    for suffix in direct_suffixes:
        split = suffix.split("/", 1)[0].split(".", 1)[0]
        part_counts[split] = part_counts.get(split, 0) + 1

    marker_root = json.loads(
        (export_dir.parent / "BENCHMARK_FIXTURE.json").read_text("utf-8")
    )
    marker_export = json.loads(
        (export_dir / "BENCHMARK_FIXTURE.json").read_text("utf-8")
    )
    return {
        "manifest_unique_cases": manifest.unique_cases,
        "manifest_unique_groups": manifest.unique_groups,
        "manifest_variants": list(manifest.variants),
        "manifest_splits": dict(manifest.splits),
        "manifest_layout": manifest.layout,
        "manifest_shard_cases": manifest.shard_cases,
        "manifest_versions": dict(manifest.versions),
        "expected_splits": expected_splits,
        "expected_layout": expected_layout,
        "direct_lines": direct_lines,
        "reasoning_lines": reasoning_lines,
        "test_inputs_lines": test_inputs_lines,
        "test_answers_lines": test_answers_lines,
        "records_lines": records_lines,
        "direct_parts": direct_parts,
        "reasoning_parts": reasoning_parts,
        "part_counts": part_counts,
        "expected_part_counts": expected_part_count_per_split,
        "identical_part_boundaries": identical_boundaries,
        "manifest_case_ids_unique": len(set(case_ids)) == len(case_ids) == cases,
        "manifest_context_hashes_unique": len(context_hashes) == cases,
        "checksums_verified": checksums_ok,
        "manifest_sha256": _hash_file(export_dir / "manifest.json")[0],
        "manifest_size_bytes": (export_dir / "manifest.json").stat().st_size,
        "files": files_checksums,
        "benchmark_markers": {
            "root": marker_root,
            "export": marker_export,
            "manifest_corpus": manifest.versions.get("corpus"),
        },
    }


def _write_marker(path: Path, run_id: str, cases: int) -> None:
    payload = {
        "benchmark_fixture": True,
        "not_training_corpus": True,
        "corpus_kind": "benchmark_fixture",
        "run_id": run_id,
        "cases": cases,
        "note": (
            "Synthetic deterministic load-test fixtures produced by "
            "tools/bench_scale.py; not Qwen training data and not for training."
        ),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _duplicate_probe(
    store: Store,
    run_id: str,
    config: Config,
    specs: list[BenchSpec],
) -> dict[str, Any]:
    dedup = DedupIndex(
        dedup_config=config.dedup,
        store=store,
        run_id=run_id,
    )
    restored = dedup.restore_from_store()
    base_spec = specs[0]
    exact_spec = BenchSpec(
        index=base_spec.index,
        case_id="bench_dup_probe_exact",
        group_id="bench_dup_probe_exact",
        status=base_spec.status,
        family=base_spec.family,
        code=base_spec.code,
        patterns=base_spec.patterns,
    )
    exact = _build_case(
        exact_spec,
        _ANSWER_TEXT[base_spec.status],
        _RATIONALE_TEXT[base_spec.status],
    )
    paraphrase_spec = BenchSpec(
        index=base_spec.index,
        case_id="bench_dup_probe_paraphrase",
        group_id="bench_dup_probe_paraphrase",
        status=base_spec.status,
        family=base_spec.family,
        code=base_spec.code,
        patterns=base_spec.patterns,
    )
    paraphrase = _build_case(
        paraphrase_spec,
        _ANSWER_TEXT[base_spec.status],
        _RATIONALE_TEXT[base_spec.status],
    )
    paraphrase_public = paraphrase.public.model_copy(
        update={
            "task": f"Выполни benchmark задачу {base_spec.code}."
        }
    )
    paraphrase = paraphrase.model_copy(update={"public": paraphrase_public})
    decisions = dedup.add_cases([exact, paraphrase])
    return {
        "restored_vectors": restored,
        "exact": decisions[0].status,
        "exact_reason": decisions[0].reason,
        "paraphrase": decisions[1].status,
        "paraphrase_reason": decisions[1].reason,
        "entries_after_probe": len(dedup),
    }


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline 50k-scale benchmark through dispatcher, SQLite storage, "
            "dedup index and paired export (benchmark fixtures only)."
        )
    )
    parser.add_argument("--cases", type=int, default=50000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--shard-cases", type=int, default=5000)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove an existing non-empty bench out-dir before running",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(list(sys.argv[1:] if argv is None else argv))
    if not args.offline:
        print(
            json.dumps(
                {
                    "error": "offline_required",
                    "message": (
                        "bench_scale.py runs only with --offline; no network, "
                        "paid API or CLI calls are allowed"
                    ),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    if args.cases < 2:
        print(
            json.dumps(
                {
                    "error": "invalid_cases",
                    "message": "--cases must be at least 2 for interruption/resume",
                }
            ),
            file=sys.stderr,
        )
        return 2
    if args.workers < 1:
        print(json.dumps({"error": "invalid_workers"}), file=sys.stderr)
        return 2
    if args.shard_cases < 1:
        print(json.dumps({"error": "invalid_shard_cases"}), file=sys.stderr)
        return 2
    run_id = f"bench-{args.cases}-w{args.workers}-s{args.seed}"
    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir is not None
        else (ROOT / "bench_runs" / run_id).resolve()
    )
    runs_dir = (ROOT / "runs").resolve()
    if out_dir == runs_dir or out_dir.is_relative_to(runs_dir):
        print(
            json.dumps(
                {
                    "error": "training_path_forbidden",
                    "message": (
                        "benchmark fixtures must not be written under runs/; "
                        "choose a separate bench directory"
                    ),
                }
            ),
            file=sys.stderr,
        )
        return 2
    if out_dir.exists() and any(out_dir.iterdir()):
        if args.overwrite:
            shutil.rmtree(out_dir)
        else:
            print(
                json.dumps(
                    {
                        "error": "out_dir_exists",
                        "message": (
                            f"{out_dir} already exists; reuse a new --out-dir "
                            "or pass --overwrite"
                        ),
                    }
                ),
                file=sys.stderr,
            )
            return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "bench.sqlite3"
    export_dir = out_dir / "export_fixture"
    batch_size = max(1, min(args.batch_size, args.cases // 4 or 1))
    shard_cases = min(args.shard_cases, max(1, args.cases))
    interrupt_threshold = args.cases // 2 + 1

    total_started = time.perf_counter()
    _prepare_answers()
    specs = _plan_specs(args.cases, args.seed)
    config = _build_config(
        cases=args.cases,
        workers=args.workers,
        shard_cases=shard_cases,
        db_path=db_path,
        seed=args.seed,
    )
    # Validate the explicit local zero tariff and benchmark eligibility offline.
    if config.providers["bench_local"].usd_per_million is None:
        raise RuntimeError("local benchmark profile lost explicit zero tariff")

    initial = asyncio.run(
        _fill_run(
            config=config,
            db_path=db_path,
            run_id=run_id,
            specs=specs,
            workers=args.workers,
            batch_size=batch_size,
            interrupt_threshold=interrupt_threshold,
            phase="initial",
        )
    )
    if not initial["interrupted"]:
        raise RuntimeError(
            "injected interruption did not trigger; refusing benchmark without "
            "interrupt/resume evidence"
        )
    resume = asyncio.run(
        _fill_run(
            config=config,
            db_path=db_path,
            run_id=run_id,
            specs=specs,
            workers=args.workers,
            batch_size=batch_size,
            interrupt_threshold=None,
            phase="resume",
        )
    )
    if resume["status"] != "completed":
        raise RuntimeError(f"resume did not complete: {resume}")

    # Checkpoint WAL so DB size measurement is meaningful.
    con = sqlite3.connect(str(db_path))
    try:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()
    db_summary = _verify_db(db_path, run_id, args.cases)
    store = Store(db_path)
    try:
        duplicate_probe = _duplicate_probe(store, run_id, config, specs)
    finally:
        store.close()

    export_started = time.perf_counter()
    manifest = export_run(
        run_id,
        export_dir,
        database_path=db_path,
        extra_versions={"corpus": "benchmark_fixture_not_for_training"},
    )
    export_duration = round(time.perf_counter() - export_started, 3)
    _write_marker(out_dir / "BENCHMARK_FIXTURE.json", run_id, args.cases)
    _write_marker(export_dir / "BENCHMARK_FIXTURE.json", run_id, args.cases)

    verify_started = time.perf_counter()
    catalog = load_default_assembly_catalog()
    export_summary = _verify_export(
        manifest, export_dir, args.cases, shard_cases, catalog
    )
    verify_duration = round(time.perf_counter() - verify_started, 3)
    total_duration = round(time.perf_counter() - total_started, 3)
    peak_memory_mib = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3
    )
    db_size = _db_size(db_path)
    export_size, export_file_count = _dir_size(export_dir)

    counters = {
        **db_summary,
        **export_summary,
        "duplicate_probe": duplicate_probe,
        "dedup_fixture": db_summary["dedup_vector_sources"] == ["fixture"],
        "dedup_restored_on_resume": resume["restored_vectors"],
        "expected_cases": args.cases,
        "expected_cases_match": (
            db_summary["cases_accepted"] == args.cases
            and export_summary["manifest_unique_cases"] == args.cases
        ),
    }
    checks = {
        "cases_count_exact": counters["expected_cases_match"],
        "no_rejected_cases": counters["cases_rejected"] == 0,
        "unique_case_ids_and_context_hashes": (
            counters["case_ids_unique"] == args.cases
            and counters["manifest_case_ids_unique"]
            and counters["manifest_context_hashes_unique"]
        ),
        "no_duplicates": (
            counters["dedup_distinct_requests"] == args.cases
            and counters["dedup_distinct_cases"] == args.cases
            and duplicate_probe["exact"] == "duplicate"
            and duplicate_probe["paraphrase"] == "duplicate"
        ),
        "costs_and_reserves": (
            counters["explicit_zero_local_tariff"]
            and counters["all_actual_usd_zero"]
            and counters["all_reserved_usd_zero"]
            and counters["cost_usd"] == "0"
            and counters["reserved_usd_open"] == "0"
            and counters["reservations_total"] == args.cases
            and counters["reservations_reconciled"] == args.cases
            and counters["reservations_open"] == 0
            and counters["reservation_estimates"] == 0
            and counters["attempts_total"] == args.cases
            and counters["attempts_ok"] == args.cases
        ),
        "dedup_index_vectors": (
            counters["dedup_vectors"] == args.cases
            and counters["dedup_semantic_keys"] == args.cases
            and counters["dedup_vector_sources"] == ["fixture"]
        ),
        "paired_direct_reasoning": (
            counters["manifest_variants"] == ["direct", "reasoning"]
            and counters["direct_lines"] == args.cases
            and counters["reasoning_lines"] == args.cases
            and counters["direct_parts"] == counters["reasoning_parts"]
            and counters["test_inputs_lines"] == counters["manifest_splits"]["test"]
            and counters["test_answers_lines"] == counters["manifest_splits"]["test"]
        ),
        "shard_boundaries_identical": (
            counters["manifest_layout"] == counters["expected_layout"]
            and counters["manifest_shard_cases"] == shard_cases
            and counters["identical_part_boundaries"]
            and counters["part_counts"] == counters["expected_part_counts"]
        ),
        "checksums_and_manifest": (
            counters["checksums_verified"]
            and counters["records_lines"] == args.cases
            and counters["manifest_unique_groups"] == args.cases
            and counters["manifest_splits"] == counters["expected_splits"]
        ),
        "interruption_and_resume": (
            initial["interrupted"]
            and 0 < initial["accepted_after"] < args.cases
            and resume["accepted_before"] == initial["accepted_after"]
            and resume["status"] == "completed"
            and resume["restored_vectors"] == initial["accepted_after"]
            and resume["restored_reservations"] == initial["accepted_after"]
        ),
        "benchmark_fixture_not_training": (
            out_dir != runs_dir
            and not out_dir.is_relative_to(runs_dir)
            and (out_dir / "BENCHMARK_FIXTURE.json").is_file()
            and (export_dir / "BENCHMARK_FIXTURE.json").is_file()
            and counters["benchmark_markers"]["root"].get("benchmark_fixture")
            is True
            and counters["benchmark_markers"]["export"].get(
                "not_training_corpus"
            )
            is True
            and counters["manifest_versions"].get("corpus")
            == "benchmark_fixture_not_for_training"
            and counters["benchmark_fixture_meta_cases"] == args.cases
        ),
    }
    report = {
        "version": "bench-scale-1",
        "benchmark_fixture": True,
        "not_training_corpus": True,
        "offline": True,
        "network_requests": 0,
        "paid_calls": 0,
        "cases_requested": args.cases,
        "seed": args.seed,
        "workers": args.workers,
        "batch_size": batch_size,
        "shard_cases": shard_cases,
        "run_id": run_id,
        "out_dir": str(out_dir),
        "database_path": str(db_path),
        "export_dir": str(export_dir),
        "phases": {
            "initial": initial,
            "resume": resume,
            "export": {
                "duration_s": export_duration,
                "writes_training_corpus": False,
            },
            "verify": {"duration_s": verify_duration},
        },
        "total_duration_s": total_duration,
        "peak_memory_mib": peak_memory_mib,
        "db_size_bytes": db_size,
        "db_size_mib": round(db_size / (1024 * 1024), 3),
        "export_size_bytes": export_size,
        "export_size_mib": round(export_size / (1024 * 1024), 3),
        "export_file_count": export_file_count,
        "manifest_size_bytes": export_summary["manifest_size_bytes"],
        "counters": counters,
        "checks": checks,
        "ok": all(checks.values()),
        "limitations": [
            "Offline deterministic fixture provider only; no network, paid API, CLI login, hardware or training was run.",
            "Fixture embedder vectors exercise the dedup index plumbing, not real embedding model quality.",
            "Synthetic benchmark_fixture records are valid sg-1 shapes but are not Qwen training data; export is under export_fixture with benchmark markers.",
            "physical_feasibility remains not_evaluated.",
        ],
    }
    report_path = out_dir / "bench_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    gc.collect()
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
