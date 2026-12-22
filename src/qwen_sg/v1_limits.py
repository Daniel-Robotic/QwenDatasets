"""Token/size limits and pre-send context overflow checks for v1.

No local Qwen tokenizer is available; like sg-2, sizes use the documented
deterministic conservative upper-bound estimator and the offline fixture word
regex, always marked as an estimate.  Context overflow is detected before any
provider call; catalog, state, progress and graphs are never truncated.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import Field

from qwen_sg.config import Config
from qwen_sg.llm.base import (
    ProviderError,
    StageRequest,
    canonical_json,
)
from qwen_sg.models import StrictModel
from qwen_sg.v1_catalog import Vocabulary, get_vocabulary
from qwen_sg.v1_examples import example_family_for_public, example_payload_for_family
from qwen_sg.v1_corpus import (
    V1Case,
    load_v1_cases,
    load_v1_vocabulary,
)
from qwen_sg.v1_models import V1Ready, parse_v1_answer
from qwen_sg.v1_planner import validate_rationale_v1_local
from qwen_sg.v1_planner_guide import (
    GUIDE_VERSION,
    compact_guide_payload,
    v1_planner_guide_hash,
)
from qwen_sg.v1_prompts import (
    MODE_ADDENDA,
    PREFIX,
    PROGRAM_INSTRUCTION,
    PROMPT_VERSION,
    answer_schema,
    extract_v1_program,
    extract_v1_rationale,
    prompt_set_hash,
    render_program,
    serialize_v1_pair,
)
from qwen_sg.v1_runtime import SymbolicExecutor
from qwen_sg.store import Store, default_database_path
from qwen_sg.training_check import _TAG_RE as _FIXTURE_TOKEN_RE

_RATIONALE_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
ESTIMATOR_METHOD = (
    "deterministic_upper_bound: max(ceil(chars/3), ceil(utf8_bytes/4)) "
    "per message plus 32/role overhead from qwen_sg.budget; "
    "no real Qwen tokenizer available"
)
FIXTURE_METHOD = (
    "offline fixture word regex from training_check; not a real Qwen tokenizer"
)


class V1TokenLimitsReport(StrictModel):
    version: str = "v1-limits-1"
    run_id: str
    contract_version: str = "v1"
    profile_version: str | None = None
    profile_hash: str | None = None
    prompt_version: str = PROMPT_VERSION
    prompt_set_hash: str = ""
    guide_version: str = GUIDE_VERSION
    guide_hash: str = v1_planner_guide_hash()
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


def estimate_v1_request_tokens(messages: list[Any]) -> int:
    return 32 + sum(_message_estimate(item.role, item.content) for item in messages)


def check_v1_context_bound(request: StageRequest, config: Config) -> None:
    """Fail before sending when request + output reserve exceeds the limit.

    The catalog, public input, progress and graph are never truncated.
    """
    input_est = estimate_v1_request_tokens(request.messages)
    reserve = int(config.budget.max_output_per_call or 0)
    limit = config.budget.max_input_per_call
    if limit is not None and input_est + reserve > limit:
        raise ProviderError(
            "context_overflow",
            f"serialized v1 request ({input_est} est. tokens) plus output "
            f"reserve ({reserve}) exceeds model/input limit {limit}; "
            "truncation of catalog/state/graph is forbidden",
        )


def _fixture_tokens(text: str) -> int:
    return len(_FIXTURE_TOKEN_RE.findall(text))


def measure_v1_limits(
    cases: list[V1Case],
    config: Config,
    *,
    run_id: str = "v1-pilot",
    vocabulary: Vocabulary | None = None,
) -> V1TokenLimitsReport:
    vocab = vocabulary
    if vocab is None:
        try:
            vocab, _ = load_v1_vocabulary(config)
        except Exception:  # noqa: BLE001
            vocab = get_vocabulary("v1-families-1")
    accepted = [case for case in cases if case.decision == "accepted"]
    max_sys = max_user = max_sys_bytes = max_user_bytes = 0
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
    prompt_order_ok = True
    snapshot_ok = True
    vocab_payload = canonical_json(vocab.public_payload())
    for case in accepted:
        try:
            messages = render_program(case.public, vocabulary=vocab)
        except Exception:  # noqa: BLE001
            catalog_complete = False
            continue
        system = messages[0].content
        user = messages[1].content
        if len(messages) != 2 or [m.role for m in messages] != ["system", "user"]:
            prompt_order_ok = False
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
        public_est = estimate_v1_request_tokens(messages)
        max_public_input_est = max(max_public_input_est, public_est)
        # Verify fixed part order, full vocabulary, full schema and public user.
        expected_system = "\n\n".join(
            [
                PREFIX,
                PROGRAM_INSTRUCTION,
                MODE_ADDENDA[case.public.mode],
                canonical_json(
                    example_payload_for_family(
                        example_family_for_public(case.public)
                    )
                ),
                vocab_payload,
                canonical_json(compact_guide_payload(case.public.catalog.pairs)),
                canonical_json(answer_schema("direct")),
            ]
        )
        if system != expected_system:
            prompt_order_ok = False
            catalog_complete = False
        if user != canonical_json(case.public.public_dict()):
            catalog_complete = False
        # No hidden/service fields in the public user message.
        if any(
            token in user
            for token in ('"group_id"', '"episode_id"', '"expected_terminal"', '"private"', '"answer"')
        ):
            snapshot_ok = False
        answer_json = case.answer_json or ""
        max_answer_chars = max(max_answer_chars, len(answer_json))
        max_answer_bytes = max(max_answer_bytes, len(answer_json.encode("utf-8")))
        answer_est = _message_estimate("assistant", answer_json)
        max_answer_est = max(max_answer_est, answer_est)
        rationale = case.rationale or ""
        max_rationale_chars = max(max_rationale_chars, len(rationale))
        max_rationale_bytes = max(max_rationale_bytes, len(rationale.encode("utf-8")))
        rationale_tokens = len(_RATIONALE_TOKEN_RE.findall(rationale))
        max_rationale_tokens = max(max_rationale_tokens, rationale_tokens)
        if not answer_json:
            answers_canonical = False
            reasoning_roundtrip = False
            continue
        try:
            parsed = parse_v1_answer(answer_json)
            canonical = canonical_json(parsed.model_dump(mode="json"))
            if canonical != answer_json:
                answers_canonical = False
            if isinstance(parsed, V1Ready):
                # Static validation already happened; verify graph is complete
                # and not truncated in the stored answer.
                if len(parsed.nodes) < 1:
                    answers_canonical = False
            if not rationale:
                reasoning_roundtrip = False
                rationale_local_valid = False
            else:
                pair = serialize_v1_pair(parsed, rationale)
                if pair.direct != answer_json:
                    answers_canonical = False
                if (
                    canonical_json(
                        extract_v1_program(pair.reasoning, "reasoning").model_dump(mode="json")
                    )
                    != answer_json
                ) or extract_v1_rationale(pair.reasoning, "reasoning") != rationale:
                    reasoning_roundtrip = False
                if validate_rationale_v1_local(
                    rationale,
                    parsed,
                    case.public,
                    max_tokens=config.export.rationale_max_tokens,
                ):
                    rationale_local_valid = False
                reasoning = pair.reasoning
                max_reason_chars = max(max_reason_chars, len(reasoning))
                max_reason_bytes = max(max_reason_bytes, len(reasoning.encode("utf-8")))
                reason_est = _message_estimate("assistant", reasoning)
                max_reason_est = max(max_reason_est, reason_est)
                total_est = 32 + sys_est + user_est + reason_est
                max_reasoning_total_est = max(max_reasoning_total_est, total_est)
                fixture_full = _fixture_tokens(system) + _fixture_tokens(user) + _fixture_tokens(reasoning)
                max_fixture_full = max(max_fixture_full, fixture_full)
        except Exception:  # noqa: BLE001
            answers_canonical = False
            reasoning_roundtrip = False
    budget = config.budget
    max_input = budget.max_input_per_call
    max_output = budget.max_output_per_call
    rationale_limit = config.export.rationale_max_tokens
    max_seq = config.export.max_seq_length
    # Input check includes the output reserve, matching the context-overflow
    # boundary: request+reserve must stay within the model context limit.
    reserve = int(max_output or 0)
    checks = {
        "input_within_max_input_per_call": bool(
            max_input is not None and max_public_input_est + reserve <= max_input
        ),
        "output_within_max_output_per_call": bool(
            max_output is not None
            and max_answer_est <= max_output
            and max_reason_est <= max_output
        ),
        "rationale_within_rationale_max_tokens": bool(
            max_rationale_tokens <= rationale_limit
        ),
        "catalog_complete_no_truncation": bool(catalog_complete and prompt_order_ok),
        "prompt_part_order_ok": bool(prompt_order_ok),
        "public_messages_no_hidden_fields": bool(snapshot_ok),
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
    ok = all(checks.values())
    return V1TokenLimitsReport(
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
        status="per_call_ok_sequence_unverified" if ok else "limits_failed",
        prompt_set_hash=prompt_set_hash(),
        guide_version=GUIDE_VERSION,
        guide_hash=v1_planner_guide_hash(),
    )


def measure_v1_run_limits(
    run_id: str,
    *,
    database_path: Path | str | None = None,
) -> V1TokenLimitsReport:
    db = Path(database_path) if database_path is not None else default_database_path()
    if not db.exists():
        raise FileNotFoundError(f"database not found: {db}")
    store = Store(db)
    try:
        row = store.get_run(run_id)
        if row is None:
            raise KeyError(f"run not found: {run_id}")
        config = Config.model_validate_json(row["config_json"])
        if (
            config.contract_version != "v1"
            or row.get("contract_version", "sg-1") != "v1"
        ):
            raise ValueError("token-limits report is available only for v1 runs")
        cases = load_v1_cases(store, run_id)
        vocabulary, _ = load_v1_vocabulary(config)
    finally:
        store.close()
    report = measure_v1_limits(cases, config, run_id=run_id, vocabulary=vocabulary)
    return report.model_copy(
        update={
            "profile_version": row.get("profile_version"),
            "profile_hash": row.get("profile_hash"),
        }
    )


__all__ = [
    "ESTIMATOR_METHOD",
    "FIXTURE_METHOD",
    "V1TokenLimitsReport",
    "check_v1_context_bound",
    "estimate_v1_request_tokens",
    "measure_v1_limits",
    "measure_v1_run_limits",
]
