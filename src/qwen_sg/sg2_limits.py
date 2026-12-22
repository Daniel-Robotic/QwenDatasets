"""Deterministic size/token-limit report for the sg-2 pilot.

There is no local Qwen tokenizer or weights in the repository.  This module
therefore reports:

* exact UTF-8 bytes and character counts of public system/user messages and
  generated answers/rationales;
* the existing conservative estimator from :mod:`qwen_sg.budget`
  (``max(chars/3, utf8_bytes/4)`` plus message overhead), explicitly marked
  as an estimate, not a real Qwen tokenizer;
* the fixture word-regex token count used by the offline training-check
  fixture (also not a real Qwen tokenizer);
* strict checks that catalog and answers are complete (no silent truncation)
  and that per-call input/output/rationale limits are respected.

``max_seq_length`` is compared against both estimates, but without a real
Qwen tokenizer the sequence-length result is explicitly ``unverified``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import Field

from qwen_sg.catalog import Catalog
from qwen_sg.config import Config
from qwen_sg.llm.base import canonical_json
from qwen_sg.models import StrictModel, parse_answer
from qwen_sg.prompt import render
from qwen_sg.rationale import validate_rationale_local
from qwen_sg.sg2_corpus import Sg2Case, load_sg2_cases, load_sg2_catalog
from qwen_sg.store import Store, default_database_path
from qwen_sg.training_check import _TAG_RE as _FIXTURE_TOKEN_RE
from qwen_sg.variants import extract_program, extract_rationale, serialize_pair

_RATIONALE_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

ESTIMATOR_METHOD = (
    "deterministic_upper_bound: max(ceil(chars/3), ceil(utf8_bytes/4)) "
    "per message plus 32/role overhead from qwen_sg.budget; "
    "no real Qwen tokenizer available"
)
FIXTURE_METHOD = (
    "offline fixture word regex from training_check; not a real Qwen tokenizer"
)


class TokenLimitsReport(StrictModel):
    version: str = "sg2-limits-1"
    run_id: str
    contract_version: str = "sg-2"
    estimator_method: str = ESTIMATOR_METHOD
    fixture_method: str = FIXTURE_METHOD
    real_qwen_tokenizer_available: bool = False
    limits: dict[str, int | None] = Field(default_factory=dict)
    observed: dict[str, int | float] = Field(default_factory=dict)
    checks: dict[str, bool] = Field(default_factory=dict)
    sequence_checks: dict[str, bool] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    ok: bool = False
    status: str = "per_call_ok_sequence_unverified"
    physical_feasibility: str = "not_evaluated"


def _text_tokens(text: str) -> int:
    chars = len(text)
    byte_len = len(text.encode("utf-8"))
    return max((chars + 2) // 3, (byte_len + 3) // 4, 1)


def _message_estimate(role: str, content: str) -> int:
    return _text_tokens(content) + len(role) + 8


def _request_estimate(messages: list[Any]) -> int:
    return 32 + sum(_message_estimate(item.role, item.content) for item in messages)


def _fixture_tokens(text: str) -> int:
    return len(_FIXTURE_TOKEN_RE.findall(text))


def measure_sg2_limits(
    cases: list[Sg2Case],
    config: Config,
    *,
    run_id: str = "sg2-pilot",
    catalog: Catalog | None = None,
) -> TokenLimitsReport:
    cat = catalog
    if cat is None:
        cat, _ = load_sg2_catalog(config)
    accepted = [case for case in cases if case.decision == "accepted"]
    max_sys = max_user = 0
    max_sys_bytes = max_user_bytes = 0
    max_sys_est = max_user_est = 0
    max_answer_chars = max_answer_bytes = max_answer_est = 0
    max_reason_chars = max_reason_bytes = max_reason_est = 0
    max_rationale_chars = max_rationale_bytes = 0
    max_rationale_tokens = 0
    max_public_input_est = 0
    max_reasoning_total_est = 0
    max_fixture_full = 0
    catalog_complete = True
    answers_canonical = True
    reasoning_roundtrip = True
    rationale_local_valid = True
    catalog_payload = json.loads(cat.public_payload_json())
    for case in accepted:
        try:
            messages = render(case.public, cat)
        except Exception:  # noqa: BLE001
            catalog_complete = False
            continue
        system = messages[0].content
        user = messages[1].content
        sys_bytes = len(system.encode("utf-8"))
        user_bytes = len(user.encode("utf-8"))
        max_sys = max(max_sys, len(system))
        max_user = max(max_user, len(user))
        max_sys_bytes = max(max_sys_bytes, sys_bytes)
        max_user_bytes = max(max_user_bytes, user_bytes)
        sys_est = _message_estimate("system", system)
        user_est = _message_estimate("user", user)
        max_sys_est = max(max_sys_est, sys_est)
        max_user_est = max(max_user_est, user_est)
        public_est = _request_estimate(messages)
        max_public_input_est = max(max_public_input_est, public_est)
        # Verify that the rendered system message carries the whole catalog
        # and public context (no silent truncation).
        try:
            parsed_system = json.loads(system)
            if (
                not isinstance(parsed_system, dict)
                or set(parsed_system) != {"catalog", "context"}
                or parsed_system["catalog"] != catalog_payload
                or parsed_system["context"] != case.public.public_dict()
            ):
                catalog_complete = False
        except (json.JSONDecodeError, TypeError):
            catalog_complete = False

        answer_json = case.answer_json or ""
        max_answer_chars = max(max_answer_chars, len(answer_json))
        max_answer_bytes = max(max_answer_bytes, len(answer_json.encode("utf-8")))
        answer_est = _message_estimate("assistant", answer_json)
        max_answer_est = max(max_answer_est, answer_est)
        rationale = case.rationale or ""
        max_rationale_chars = max(max_rationale_chars, len(rationale))
        max_rationale_bytes = max(
            max_rationale_bytes, len(rationale.encode("utf-8"))
        )
        rationale_tokens = len(_RATIONALE_TOKEN_RE.findall(rationale))
        max_rationale_tokens = max(max_rationale_tokens, rationale_tokens)
        if not answer_json:
            answers_canonical = False
            reasoning_roundtrip = False
            continue
        try:
            parsed = parse_answer(answer_json)
            canonical = canonical_json(parsed.model_dump(mode="json"))
            if canonical != answer_json:
                answers_canonical = False
            if not rationale:
                reasoning_roundtrip = False
                rationale_local_valid = False
            else:
                pair = serialize_pair(parsed, rationale)
                if pair.direct != answer_json:
                    answers_canonical = False
                if (
                    canonical_json(
                        extract_program(pair.reasoning, "reasoning").model_dump(
                            mode="json"
                        )
                    )
                    != answer_json
                ) or extract_rationale(pair.reasoning) != rationale:
                    reasoning_roundtrip = False
                if validate_rationale_local(
                    rationale,
                    parsed,
                    case.public,
                    max_tokens=config.export.rationale_max_tokens,
                ):
                    rationale_local_valid = False
                reasoning = pair.reasoning
                max_reason_chars = max(max_reason_chars, len(reasoning))
                max_reason_bytes = max(
                    max_reason_bytes, len(reasoning.encode("utf-8"))
                )
                reason_est = _message_estimate("assistant", reasoning)
                max_reason_est = max(max_reason_est, reason_est)
                total_est = 32 + sys_est + user_est + reason_est
                max_reasoning_total_est = max(
                    max_reasoning_total_est, total_est
                )
                fixture_full = _fixture_tokens(system) + _fixture_tokens(
                    user
                ) + _fixture_tokens(reasoning)
                max_fixture_full = max(max_fixture_full, fixture_full)
        except Exception:  # noqa: BLE001
            answers_canonical = False
            reasoning_roundtrip = False

    budget = config.budget
    max_input = budget.max_input_per_call
    max_output = budget.max_output_per_call
    rationale_limit = config.export.rationale_max_tokens
    max_seq = config.export.max_seq_length
    checks = {
        "input_within_max_input_per_call": bool(
            max_input is not None and max_public_input_est <= max_input
        ),
        "output_within_max_output_per_call": bool(
            max_output is not None
            and max_answer_est <= max_output
            and max_reason_est <= max_output
        ),
        "rationale_within_rationale_max_tokens": bool(
            max_rationale_tokens <= rationale_limit
        ),
        "catalog_complete_no_truncation": bool(catalog_complete),
        "answers_canonical_no_truncation": bool(answers_canonical),
        "reasoning_pairs_roundtrip": bool(reasoning_roundtrip),
        "rationale_local_valid": bool(rationale_local_valid),
        "generation_completed_within_budget": bool(accepted),
    }
    sequence_checks = {
        "conservative_estimate_within_max_seq_length": bool(
            max_seq is not None and max_reasoning_total_est <= max_seq
        ),
        "fixture_word_estimate_within_max_seq_length": bool(
            max_seq is not None and max_fixture_full <= max_seq
        ),
        "real_qwen_tokenizer_verified": False,
    }
    warnings: list[str] = [
        "real_qwen_tokenizer_not_available: sizes use deterministic conservative estimates and the offline fixture regex, not real Qwen tokens"
    ]
    if not sequence_checks["conservative_estimate_within_max_seq_length"]:
        warnings.append(
            "max_seq_length_conservative_estimate_exceeded: "
            f"{max_reasoning_total_est}>{max_seq}; fixture word estimate "
            f"{max_fixture_full}; real Qwen tokenizer check remains required"
        )
    if not sequence_checks["fixture_word_estimate_within_max_seq_length"]:
        warnings.append(
            "max_seq_length_fixture_estimate_exceeded: "
            f"{max_fixture_full}>{max_seq}"
        )
    ok = all(checks.values())
    status = (
        "per_call_ok_sequence_unverified"
        if ok and not sequence_checks["real_qwen_tokenizer_verified"]
        else ("per_call_ok" if ok else "limits_failed")
    )
    return TokenLimitsReport(
        run_id=run_id,
        limits={
            "max_input_per_call": max_input,
            "max_output_per_call": max_output,
            "rationale_max_tokens": rationale_limit,
            "max_seq_length": max_seq,
        },
        observed={
            "cases": len(accepted),
            "max_system_chars": max_sys,
            "max_system_bytes": max_sys_bytes,
            "max_system_estimate_tokens": max_sys_est,
            "max_user_chars": max_user,
            "max_user_bytes": max_user_bytes,
            "max_user_estimate_tokens": max_user_est,
            "max_public_input_estimate_tokens": max_public_input_est,
            "max_answer_chars": max_answer_chars,
            "max_answer_bytes": max_answer_bytes,
            "max_answer_estimate_tokens": max_answer_est,
            "max_reasoning_output_chars": max_reason_chars,
            "max_reasoning_output_bytes": max_reason_bytes,
            "max_reasoning_output_estimate_tokens": max_reason_est,
            "max_reasoning_total_estimate_tokens": max_reasoning_total_est,
            "max_rationale_chars": max_rationale_chars,
            "max_rationale_bytes": max_rationale_bytes,
            "max_rationale_word_tokens": max_rationale_tokens,
            "max_fixture_word_estimate_full_sequence": max_fixture_full,
        },
        checks=checks,
        sequence_checks=sequence_checks,
        warnings=warnings,
        ok=ok,
        status=status,
    )


def measure_sg2_run_limits(
    run_id: str,
    *,
    database_path: Path | str | None = None,
) -> TokenLimitsReport:
    db = (
        Path(database_path)
        if database_path is not None
        else default_database_path()
    )
    if not db.exists():
        raise FileNotFoundError(f"database not found: {db}")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        if row is None:
            raise KeyError(f"run not found: {run_id}")
        config = Config.model_validate_json(row["config_json"])
        if (
            config.contract_version != "sg-2"
            or row.get("contract_version", "sg-1") != "sg-2"
        ):
            raise ValueError("token-limits report is available only for sg-2 runs")
        cases = load_sg2_cases(store, run_id)
    finally:
        store.close()
    return measure_sg2_limits(cases, config, run_id=run_id)


__all__ = [
    "ESTIMATOR_METHOD",
    "FIXTURE_METHOD",
    "TokenLimitsReport",
    "measure_sg2_limits",
    "measure_sg2_run_limits",
]
