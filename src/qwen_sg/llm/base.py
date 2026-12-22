"""Shared LangChain Runnable contract for every LLM stage.

All five stages (`task`, `task_check`, `program`, `rationale`,
`rationale_check`) go through a single `StageRequest -> ProviderResult`
interface.  Secrets never appear in these models; authentication is described
only by the name of an environment variable or by the CLI adapter mode.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from decimal import Decimal
from typing import Any, Literal

from langchain_core.runnables import Runnable
from pydantic import Field, field_validator, model_validator

from qwen_sg.models import Message, StrictModel

StageName = Literal[
    "task", "task_check", "program", "program_check", "rationale", "rationale_check"
]
# Legacy sg-1/sg-2 stages (kept unchanged for old configs and fingerprints).
STAGES: tuple[StageName, ...] = (
    "task",
    "task_check",
    "program",
    "rationale",
    "rationale_check",
)
# v1 has an independent program_check role between program and rationale.
V1_STAGES: tuple[StageName, ...] = (
    "task",
    "task_check",
    "program",
    "program_check",
    "rationale",
    "rationale_check",
)

_SECRET_RE = re.compile(r"(?:sk|rk|pk)-[A-Za-z0-9_\-]{4,}")
_BEARER_RE = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+")


def redact_secrets(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Remove known secret values and common token shapes from a message."""
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    out = _SECRET_RE.sub("[REDACTED]", out)
    out = _BEARER_RE.sub("Bearer [REDACTED]", out)
    return out


class TokenUsage(StrictModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _total(self) -> TokenUsage:
        if self.total_tokens == 0:
            self.total_tokens = self.input_tokens + self.output_tokens
        return self


class StageRequest(StrictModel):
    stage: StageName
    messages: list[Message] = Field(min_length=1)

    @field_validator("messages")
    @classmethod
    def _messages(cls, values: list[Message]) -> list[Message]:
        if not values:
            raise ValueError("at least one message is required")
        if not any(value.role == "user" for value in values):
            raise ValueError("stage request requires at least one user message")
        for value in values:
            if not value.content.strip():
                raise ValueError("message content must not be blank")
        return values

    def request_key(self) -> str:
        return request_key_for(self.stage, self.messages)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def request_key_for(stage: str, messages: list[Message]) -> str:
    payload = {
        "stage": stage,
        "messages": [message.model_dump(mode="json") for message in messages],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class ProviderResult(StrictModel):
    text: str
    provider: str
    model: str
    profile: str = ""
    request_id: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: float = Field(default=0.0, ge=0.0)
    auth_source: str | None = None
    cost_usd: Decimal | None = None
    error_class: str | None = None


class ProviderError(RuntimeError):
    """Normalized provider failure (no secrets in message)."""

    def __init__(
        self,
        error_class: str,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        profile: str | None = None,
        request_id: str | None = None,
        status: int | None = None,
        retry_after: float | None = None,
        latency_ms: float = 0.0,
        auth_source: str | None = None,
        usage: TokenUsage | None = None,
        secrets: tuple[str, ...] = (),
    ) -> None:
        safe = redact_secrets(message, secrets)
        super().__init__(safe)
        self.error_class = error_class
        self.message = safe
        self.provider = provider
        self.model = model
        self.profile = profile
        self.request_id = request_id
        self.status = status
        self.retry_after = retry_after
        self.latency_ms = latency_ms
        self.auth_source = auth_source
        self.usage = usage or TokenUsage()

    @property
    def retryable(self) -> bool:
        return self.error_class in {
            "rate_limit",
            "timeout",
            "connection",
            "server_error",
            "overloaded",
        }

    @property
    def fatal_profile(self) -> bool:
        return self.error_class in {"auth", "auth_required", "forbidden", "unsupported"}


class ProviderRunnable(Runnable[StageRequest, ProviderResult]):
    """Base class for the project's own asynchronous Runnables.

    LangChain's ``Runnable`` in 1.x only requires synchronous ``invoke``;
    ``ainvoke`` is the interface used by the dispatcher, so both are
    implemented here without adding retries or fallback logic.
    """

    def invoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ainvoke(input, config=config, **kwargs))
        raise RuntimeError("use ainvoke inside a running event loop")

    async def ainvoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:  # pragma: no cover - abstract
        raise NotImplementedError


class UnavailableRunnable(ProviderRunnable):
    """Runnable that refuses to call anything when a profile is unusable."""

    def __init__(self, error: ProviderError) -> None:
        self.error = error

    async def ainvoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:
        raise self.error


def serialize_cli_messages(messages: list[Message]) -> str:
    """Deterministic role-tag conversion used for CLI stdin/args.

    The raw CLI logs are never stored; this mapping is explicit and stable so
    system and user roles cannot silently turn into assistant history.
    """
    parts: list[str] = []
    for message in messages:
        if message.role == "system":
            parts.append(f"[SYSTEM]\n{message.content}\n[/SYSTEM]")
        else:
            parts.append(f"[USER]\n{message.content}\n[/USER]")
    return "\n\n".join(parts)


def to_langchain_messages(messages: list[Message]) -> list[Any]:
    from langchain_core.messages import HumanMessage, SystemMessage

    converted: list[Any] = []
    for message in messages:
        if message.role == "system":
            converted.append(SystemMessage(content=message.content))
        else:
            converted.append(HumanMessage(content=message.content))
    return converted


def extract_response_text(response: Any) -> str:
    """Extract only final text; never return hidden reasoning or tool calls."""
    if getattr(response, "tool_calls", None):
        raise ProviderError("tool_use", "provider attempted a tool call")
    additional = getattr(response, "additional_kwargs", None) or {}
    if additional.get("tool_calls") or additional.get("function_call"):
        raise ProviderError("tool_use", "provider attempted a tool call")
    content = getattr(response, "content", None)
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, str):
                chunks.append(block)
                continue
            if not isinstance(block, dict):
                raise ProviderError("invalid_response", "unsupported content block")
            kind = block.get("type")
            if kind == "text":
                value = block.get("text", "")
                if isinstance(value, str):
                    chunks.append(value)
            elif kind in {
                "tool_use",
                "function_call",
                "tool_call",
                "server_tool_use",
                "image",
                "audio",
            }:
                raise ProviderError("tool_use", "provider returned a non-text content block")
            # Reasoning/thinking blocks are deliberately ignored and never logged.
        text = "".join(chunks)
    else:
        raise ProviderError("invalid_response", "provider response has no textual content")
    if not text.strip():
        raise ProviderError("invalid_response", "provider returned an empty answer")
    return text


def extract_usage(response: Any) -> TokenUsage:
    usage_meta = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    token_usage = metadata.get("token_usage") or metadata.get("usage") or {}
    input_tokens = usage_meta.get("input_tokens", token_usage.get("prompt_tokens", 0))
    output_tokens = usage_meta.get("output_tokens", token_usage.get("completion_tokens", 0))
    total_tokens = usage_meta.get(
        "total_tokens",
        token_usage.get("total_tokens", int(input_tokens or 0) + int(output_tokens or 0)),
    )

    def _int(value: Any) -> int:
        return int(value) if isinstance(value, (int, float)) and value >= 0 else 0

    return TokenUsage(
        input_tokens=_int(input_tokens),
        output_tokens=_int(output_tokens),
        total_tokens=_int(total_tokens),
    )


def extract_request_id(response: Any) -> str | None:
    metadata = getattr(response, "response_metadata", None) or {}
    for key in ("id", "request_id", "x-request-id"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return value
    value = getattr(response, "id", None)
    return value if isinstance(value, str) and value else None


def compute_cost(usage: TokenUsage, profile: Any) -> Decimal | None:
    pricing = getattr(profile, "usd_per_million", None)
    if pricing is None:
        return None
    price_in = Decimal(str(pricing.input))
    price_out = Decimal(str(pricing.output))
    return (
        Decimal(usage.input_tokens) * price_in / Decimal(1_000_000)
        + Decimal(usage.output_tokens) * price_out / Decimal(1_000_000)
    )
