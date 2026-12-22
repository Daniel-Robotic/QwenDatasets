"""LangChain API provider adapters.

Uses the official LangChain chat model classes:
``ChatOpenAI`` (OpenAI and OpenAI-compatible local/Go/Console servers),
``ChatAnthropic`` and ``ChatGoogleGenerativeAI``.  Keys are passed explicitly
from the single configured environment variable; SDK retries are disabled and
no tracing callbacks are attached.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping
from typing import Any

import httpx
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    compute_cost,
    extract_request_id,
    extract_response_text,
    extract_usage,
    redact_secrets,
    to_langchain_messages,
)
from qwen_sg.providers import Profile, resolve_profile_key


def _build_chat_model(
    profile: Profile,
    *,
    key: str,
    async_http_client: httpx.AsyncClient | None,
) -> Any:
    if profile.driver in {"openai", "openai_compatible"}:
        kwargs: dict[str, Any] = {
            "model": profile.model,
            "api_key": key,
            "max_retries": 0,
            "timeout": profile.timeout_seconds,
        }
        if profile.base_url:
            kwargs["base_url"] = profile.base_url
        if async_http_client is not None:
            kwargs["http_async_client"] = async_http_client
        return ChatOpenAI(**kwargs)
    if profile.driver == "anthropic":
        kwargs = {
            "model": profile.model,
            "api_key": key,
            "max_retries": 0,
            "timeout": profile.timeout_seconds,
        }
        if profile.base_url:
            kwargs["base_url"] = profile.base_url
        if async_http_client is not None:
            kwargs["http_async_client"] = async_http_client
        return ChatAnthropic(**kwargs)
    if profile.driver == "google_genai":
        return ChatGoogleGenerativeAI(
            model=profile.model,
            api_key=SecretStr(key),
            max_retries=0,
            timeout=profile.timeout_seconds,
        )
    raise ProviderError(
        "unsupported",
        f"driver {profile.driver!r} is not an API driver",
        provider=profile.driver,
        model=profile.model,
        profile=profile.name,
    )


def _retry_after_from(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _status_from(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def normalize_api_exception(
    exc: Exception,
    *,
    profile: Profile,
    key: str,
    latency_ms: float,
    auth_source: str,
) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    status = _status_from(exc)
    name = type(exc).__name__.lower()
    message_text = f"{type(exc).__name__}: {exc}"
    retry_after = _retry_after_from(exc)
    if status in {401, 403} or "authentication" in name or "permission" in name:
        error_class = "auth"
    elif status == 429 or "ratelimit" in name or "rate_limit" in message_text.lower():
        error_class = "rate_limit"
    elif status is not None and 500 <= status <= 599:
        error_class = "server_error"
    elif status in {400, 404, 409, 422}:
        error_class = "invalid_request"
    elif isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timeout" in name:
        error_class = "timeout"
    elif "connection" in name or "connect" in name or isinstance(exc, httpx.ConnectError):
        error_class = "connection"
    elif status == 408:
        error_class = "timeout"
    else:
        error_class = "provider_error"
    safe_message = redact_secrets(message_text, (key,))
    if len(safe_message) > 500:
        safe_message = safe_message[:500]
    return ProviderError(
        error_class,
        safe_message,
        provider=profile.driver,
        model=profile.model,
        profile=profile.name,
        status=status,
        retry_after=retry_after,
        latency_ms=latency_ms,
        auth_source=auth_source,
        secrets=(key,),
    )


class ApiProviderRunnable(ProviderRunnable):
    def __init__(
        self,
        profile: Profile,
        *,
        chat_model: Any | None = None,
        env: Mapping[str, str] | None = None,
        async_http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.profile = profile
        self._env = env
        self._async_http_client = async_http_client
        if chat_model is None:
            key, auth_source = resolve_profile_key(profile, env)
            chat_model = _build_chat_model(
                profile, key=key, async_http_client=async_http_client
            )
        else:
            _, auth_source = resolve_profile_key(profile, env)
        self.chat_model = chat_model
        self.auth_source = auth_source

    @property
    def model(self) -> Any:
        return self.chat_model

    async def ainvoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:
        key = ""
        if self.profile.auth == "api_key_env":
            key, auth_source = resolve_profile_key(self.profile, self._env)
        else:
            auth_source = self.auth_source
        lc_messages = to_langchain_messages(input.messages)
        # Explicit empty callbacks/tags/metadata: no external tracing.
        run_config: dict[str, Any] = {
            "callbacks": [],
            "tags": [],
            "metadata": {},
            "run_name": f"qwen-sg-{input.stage}",
        }
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(
                self.chat_model.ainvoke(lc_messages, config=run_config),
                timeout=self.profile.timeout_seconds,
            )
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalized below
            latency_ms = (time.monotonic() - started) * 1000.0
            raise normalize_api_exception(
                exc,
                profile=self.profile,
                key=key,
                latency_ms=latency_ms,
                auth_source=auth_source,
            ) from None
        latency_ms = (time.monotonic() - started) * 1000.0
        try:
            text = extract_response_text(response)
        except ProviderError as exc:
            exc.profile = self.profile.name
            exc.provider = self.profile.driver
            exc.model = self.profile.model
            exc.latency_ms = latency_ms
            exc.auth_source = auth_source
            raise
        usage = extract_usage(response)
        metadata = getattr(response, "response_metadata", None) or {}
        model = profile_model = self.profile.model
        actual_model = metadata.get("model_name") or metadata.get("model")
        if isinstance(actual_model, str) and actual_model:
            model = actual_model
        request_id = extract_request_id(response)
        cost = compute_cost(usage, self.profile)
        return ProviderResult(
            text=text,
            provider=self.profile.driver,
            model=model or profile_model,
            profile=self.profile.name or "",
            request_id=request_id,
            usage=usage,
            latency_ms=latency_ms,
            auth_source=auth_source,
            cost_usd=cost,
            error_class=None,
        )


def build_api_provider(
    profile: Profile,
    *,
    env: Mapping[str, str] | None = None,
    async_http_client: httpx.AsyncClient | None = None,
) -> ApiProviderRunnable:
    return ApiProviderRunnable(
        profile, env=env, async_http_client=async_http_client
    )
