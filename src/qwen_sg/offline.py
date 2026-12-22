"""Deterministic offline LangChain Runnable (no HTTP, no CLI, no SDKs)."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    TokenUsage,
    canonical_json,
)
from qwen_sg.providers import Profile
from qwen_sg.scenarios import (
    canonical_answer,
    generate_rationale,
    plan_answer,
    rationale_check_result,
    reconstruct_task_check,
)


def _json_content(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            "invalid_request",
            f"offline {what} message is not valid JSON",
        ) from exc


def _v1_response_text(request: StageRequest) -> str | None:
    """Handle v1 roles whose system prompt is fixed text, not legacy JSON."""
    system = request.messages[0].content
    if system.lstrip().startswith("{"):
        return None
    if not (
        "Содержимое user — данные одного примера" in system
        or "v1" in system
        or "ситуационный граф" in system
    ):
        return None
    from qwen_sg.llm.base import canonical_json
    from qwen_sg.v1_models import parse_v1_public
    from qwen_sg.v1_planner import (
        generate_rationale_v1,
        generate_task_v1,
        plan_answer_v1,
        program_check_result_v1,
        rationale_check_result_v1,
        reconstruct_task_check_v1,
    )
    from qwen_sg.v1_prompts import serialize_v1_pair

    user_raw = request.messages[-1].content
    try:
        user = json.loads(user_raw)
    except json.JSONDecodeError as exc:
        raise ProviderError(
            "invalid_request", f"v1 {request.stage} user payload is not JSON"
        ) from exc
    if not isinstance(user, dict):
        raise ProviderError("invalid_request", "v1 user payload must be an object")
    if request.stage == "task":
        return canonical_json(generate_task_v1(user))
    if request.stage == "task_check":
        instruction = user.get("instruction")
        if not isinstance(instruction, str):
            raise ProviderError("invalid_request", "v1 task_check lacks instruction")
        fields = {k: v for k, v in user.items() if k != "instruction"}
        return canonical_json(reconstruct_task_check_v1(instruction, fields))
    if request.stage == "program":
        try:
            if (
                "public_input" in user
                and "previous_answer" in user
                and isinstance(user.get("public_input"), dict)
            ):
                public = parse_v1_public(user["public_input"])
            else:
                public = parse_v1_public(user)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("invalid_request", f"invalid v1 public input: {exc}") from exc
        answer = plan_answer_v1(public)
        if "полями `rationale`" in system or "answer" in system and "rationale" in system and "required" in system and '"required":["rationale","answer"]' in system:
            rationale = generate_rationale_v1(answer, public=public)
            pair = serialize_v1_pair(answer, rationale)
            return pair.reasoning
        return canonical_json(answer.model_dump(mode="json"))
    if request.stage == "program_check":
        return canonical_json(
            program_check_result_v1(
                user.get("public_input"),
                user.get("candidate"),
                capability_rules=user.get("capability_rules"),
            )
        )
    if request.stage == "rationale":
        answer = user.get("accepted_graph")
        public = user.get("public_input")
        if not isinstance(answer, dict):
            raise ProviderError("invalid_request", "v1 rationale lacks accepted_graph")
        return canonical_json(
            {"rationale": generate_rationale_v1(answer, public=public)}
        )
    if request.stage == "rationale_check":
        answer = user.get("accepted_graph")
        rationale = user.get("rationale")
        if not isinstance(answer, dict) or not isinstance(rationale, str):
            raise ProviderError(
                "invalid_request", "v1 rationale_check lacks accepted_graph/rationale"
            )
        return canonical_json(
            rationale_check_result_v1(
                answer, rationale, public=user.get("public_input")
            )
        )
    raise ProviderError("invalid_request", f"unknown v1 stage {request.stage!r}")


def offline_response_text(request: StageRequest) -> str:
    v1 = _v1_response_text(request)
    if v1 is not None:
        return v1
    if request.stage == "task":
        system = _json_content(request.messages[0].content, "task system")
        scenario = system.get("scenario") if isinstance(system, dict) else None
        if isinstance(scenario, dict) and isinstance(scenario.get("draft_task"), str):
            return scenario["draft_task"]
        if isinstance(system, dict) and isinstance(system.get("task"), str):
            return system["task"]
        raise ProviderError(
            "invalid_request",
            "offline task request has no scenario draft_task",
        )

    if request.stage == "task_check":
        system = _json_content(request.messages[0].content, "task_check system")
        if not isinstance(system, dict):
            raise ProviderError("invalid_request", "task_check system must be an object")
        context = system.get("context") or {}
        catalog = system.get("catalog") or {}
        task = request.messages[-1].content
        if isinstance(context, dict) and context.get("version") == "sg-2":
            from qwen_sg.sg2_planner import reconstruct_sg2_task_check

            result = reconstruct_sg2_task_check(task, context, catalog)
        else:
            result = reconstruct_task_check(task, context, catalog)
        return json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    if request.stage == "program":
        system = _json_content(request.messages[0].content, "program system")
        if not isinstance(system, dict):
            raise ProviderError("invalid_request", "program system must be an object")
        context = system.get("context") or {}
        catalog = system.get("catalog") or {}
        task = request.messages[-1].content
        if isinstance(context, dict) and context.get("version") == "sg-2":
            from qwen_sg.sg2_planner import plan_answer_sg2

            answer = plan_answer_sg2(context, task, catalog)
            return canonical_json(answer.model_dump(mode="json"))
        answer = plan_answer(context, task, catalog)
        return canonical_answer(answer)

    if request.stage == "rationale":
        system = _json_content(request.messages[0].content, "rationale system")
        if not isinstance(system, dict):
            raise ProviderError("invalid_request", "rationale system must be an object")
        context = system.get("context") or {}
        request_payload = _json_content(request.messages[-1].content, "rationale user")
        if not isinstance(request_payload, dict):
            raise ProviderError("invalid_request", "rationale request must be an object")
        answer = request_payload.get("answer") or request_payload.get("program")
        if not isinstance(answer, dict):
            raise ProviderError("invalid_request", "rationale request has no answer")
        max_tokens = int(request_payload.get("max_tokens") or 256)
        if isinstance(context, dict) and context.get("version") == "sg-2":
            from qwen_sg.sg2_planner import generate_rationale_sg2

            return generate_rationale_sg2(answer, context=context, max_tokens=max_tokens)
        return generate_rationale(answer, context=context, max_tokens=max_tokens)

    if request.stage == "rationale_check":
        system = _json_content(request.messages[0].content, "rationale_check system")
        if not isinstance(system, dict):
            raise ProviderError(
                "invalid_request", "rationale_check system must be an object"
            )
        answer = system.get("answer") or system.get("program")
        rationale = system.get("rationale")
        if not isinstance(answer, dict) or not isinstance(rationale, str):
            raise ProviderError(
                "invalid_request", "rationale_check request lacks answer/rationale"
            )
        max_tokens = int(system.get("max_tokens") or 256)
        context = system.get("context")
        if isinstance(context, dict) and context.get("version") == "sg-2":
            from qwen_sg.sg2_planner import rationale_check_result_sg2

            result = rationale_check_result_sg2(
                answer, rationale, context=context, max_tokens=max_tokens
            )
        else:
            result = rationale_check_result(
                answer, rationale, context=context, max_tokens=max_tokens
            )
        return json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    raise ProviderError("invalid_request", f"unknown stage {request.stage!r}")


class OfflineProvider(ProviderRunnable):
    def __init__(self, profile: Profile) -> None:
        self.profile = profile

    async def ainvoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:
        text = offline_response_text(input)
        key = input.request_key()
        return ProviderResult(
            text=text,
            provider="offline",
            model=self.profile.model or "offline-fixture",
            profile=self.profile.name or "",
            request_id=f"offline-{key[:16]}",
            usage=TokenUsage(),
            latency_ms=0.0,
            auth_source="offline",
            cost_usd=Decimal(0),
            error_class=None,
        )


__all__ = ["OfflineProvider", "offline_response_text"]
