"""Provider profiles, dispatch factory and availability checks.

No secrets are stored in profiles: only the *name* of an environment variable
is referenced.  SDK-level retries and hidden profile switching are disabled.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator

from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    TokenUsage,
    UnavailableRunnable,
    compute_cost,
    redact_secrets,
)
from qwen_sg.models import Message, StrictModel

ProviderDriver = Literal[
    "openai",
    "openai_compatible",
    "anthropic",
    "google_genai",
    "codex_cli",
    "claude_cli",
    "gemini_cli",
    "offline",
]
AuthMode = Literal["none", "api_key_env", "cli_login"]
BillingMode = Literal["local", "subscription", "metered"]

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_API_DRIVERS = {"openai", "openai_compatible", "anthropic", "google_genai"}
_CLI_DRIVERS = {"codex_cli", "claude_cli", "gemini_cli"}


class Pricing(StrictModel):
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class Profile(StrictModel):
    name: str | None = None
    driver: ProviderDriver
    model: str = Field(min_length=1)
    auth: AuthMode = "none"
    billing: BillingMode = "local"
    api_key_env: str | None = None
    base_url: str | None = None
    concurrency: int = Field(default=1, ge=1)
    rpm: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)
    usd_per_million: Pricing | None = None
    overage_disabled_confirmed: bool = False
    timeout_seconds: float = Field(default=60.0, gt=0)
    executable: str | None = None

    @field_validator("api_key_env")
    @classmethod
    def _api_key_env(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not _ENV_NAME_RE.fullmatch(value):
            raise ValueError("api_key_env must be an environment variable name, not a secret")
        return value

    @field_validator("base_url")
    @classmethod
    def _base_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an http(s) URL")
        return value

    @model_validator(mode="after")
    def _env_name(self) -> Profile:
        if self.auth == "api_key_env" and self.api_key_env is None:
            # Left for profile_status/build_provider so the check reports
            # unsupported/auth_required instead of failing YAML loading.
            return self
        if self.auth != "api_key_env" and self.api_key_env is not None:
            raise ValueError("api_key_env is only valid with auth: api_key_env")
        return self


class ProfileCheck(StrictModel):
    profile: str
    status: Literal[
        "configured",
        "missing_cli",
        "auth_required",
        "unsupported",
        "unverified",
    ]
    reason: str | None = None
    login_hint: str | None = None
    driver: str


def _static_issue(profile: Profile) -> str | None:
    if profile.driver == "offline":
        if profile.billing != "local" or profile.auth != "none":
            return "offline_requires_local_no_auth"
        return None
    if profile.driver in _API_DRIVERS:
        if profile.auth == "cli_login":
            return "API driver requires api_key_env or explicit local auth"
        if profile.auth == "api_key_env" and not profile.api_key_env:
            return "api_key_env_name_missing"
        if profile.auth == "none":
            if profile.billing != "local":
                return "keyless_endpoint_requires_local_billing"
            if not profile.base_url or urlparse(profile.base_url).hostname not in _LOOPBACK_HOSTS:
                return "keyless_endpoint_requires_loopback_base_url"
        if profile.billing == "metered" and profile.usd_per_million is None:
            return "metered_billing_without_tariff"
        if profile.driver == "openai_compatible" and not profile.base_url:
            return "openai_compatible_requires_base_url"
        if (
            profile.driver == "openai_compatible"
            and profile.billing == "subscription"
            and not profile.overage_disabled_confirmed
        ):
            return "overage_not_disabled"
        return None
    if profile.driver in _CLI_DRIVERS:
        if profile.auth != "cli_login" or profile.billing != "subscription":
            return "cli_profile_requires_subscription_cli_login"
        if profile.api_key_env is not None:
            return "cli_profile_must_not_read_api_key"
        return None
    return "unknown_driver"


def _env_mapping(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


_CLI_DEFAULTS = {
    "codex_cli": "codex",
    "claude_cli": "claude",
    "gemini_cli": "gemini",
}

_CLI_LOGIN_HINTS = {
    "codex_cli": "codex login (official Codex CLI interactive login)",
    "claude_cli": "claude /login or claude setup-token (official Claude Code login)",
    "gemini_cli": "gemini (official Gemini CLI Google sign-in)",
}


def login_hint_for(profile: Profile) -> str:
    """Return the documented, non-secret way to authorize this profile."""
    if profile.driver == "offline":
        return "none: offline fixture requires no login"
    if profile.driver in _CLI_LOGIN_HINTS:
        return _CLI_LOGIN_HINTS[profile.driver]
    if profile.driver in _API_DRIVERS:
        if profile.auth == "none":
            return "none: loopback local endpoint requires no API key"
        var = profile.api_key_env or "API_KEY"
        if profile.billing == "subscription":
            if "opencode.ai/inference/go" in (profile.base_url or ""):
                return (
                    f"put the OpenCode Go workspace key in {var}; disable "
                    "Use balance/overage in Go settings for subscription_only "
                    "and set overage_disabled_confirmed: true"
                )
            return (
                f"export {var}=... (subscription key; confirm the plan allows "
                "automation and dataset generation)"
            )
        if profile.driver == "openai_compatible" and "opencode.ai" in (
            profile.base_url or ""
        ):
            return (
                f"export {var}=... (OpenCode Console/Zen balance key; metered "
                "and separate from the Go subscription)"
            )
        return (
            f"export {var}=... (official {profile.driver} API key; or use a "
            "subscription CLI profile)"
        )
    return "none: unknown driver"


def _find_cli_executable(
    profile: Profile, env: Mapping[str, str] | None
) -> str | None:
    env_map = _env_mapping(env)
    path = env_map.get("PATH") or os.defpath
    if profile.executable:
        candidate = profile.executable
        if os.sep in candidate or (os.altsep and os.altsep in candidate):
            path_obj = Path(candidate)
            if path_obj.is_file() and os.access(path_obj, os.X_OK):
                return str(path_obj)
            return None
        return shutil.which(candidate, path=path)
    default = _CLI_DEFAULTS.get(profile.driver)
    if default is None:
        return None
    return shutil.which(default, path=path)


def check_profile(
    profile: Profile, *, env: Mapping[str, str] | None = None
) -> ProfileCheck:
    """Static availability check for ``providers check``.

    It never spawns a CLI process, never constructs an SDK client and never
    performs a network request.  In particular a subscription is not reported
    as connected: CLI binaries present on PATH are ``unverified`` and Go
    subscription keys present in the environment are ``unverified`` until a
    separate ``providers probe`` run.
    """
    name = profile.name or "<unnamed>"
    hint = login_hint_for(profile)
    issue = _static_issue(profile)
    if issue is not None:
        return ProfileCheck(
            profile=name,
            status="unsupported",
            reason=issue,
            login_hint=hint,
            driver=profile.driver,
        )
    if profile.driver == "offline":
        return ProfileCheck(
            profile=name,
            status="configured",
            reason="offline deterministic fixture; no network or CLI",
            login_hint=hint,
            driver=profile.driver,
        )
    if profile.driver in _API_DRIVERS:
        if profile.auth == "none":
            return ProfileCheck(
                profile=name,
                status="configured",
                reason="explicit loopback local endpoint; no key or cloud env used",
                login_hint=hint,
                driver=profile.driver,
            )
        env_map = _env_mapping(env)
        assert profile.api_key_env is not None
        if not env_map.get(profile.api_key_env):
            return ProfileCheck(
                profile=name,
                status="auth_required",
                reason=f"missing environment variable {profile.api_key_env}",
                login_hint=hint,
                driver=profile.driver,
            )
        if profile.billing == "subscription":
            return ProfileCheck(
                profile=name,
                status="unverified",
                reason=(
                    "subscription key variable is present and overage disabled "
                    "is confirmed; plan/quota and key validity are not verified "
                    "without providers probe"
                ),
                login_hint=hint,
                driver=profile.driver,
            )
        return ProfileCheck(
            profile=name,
            status="configured",
            reason=(
                f"environment variable {profile.api_key_env} is present; "
                "configuration valid; key validity not checked locally"
            ),
            login_hint=hint,
            driver=profile.driver,
        )
    if profile.driver in _CLI_DRIVERS:
        executable = _find_cli_executable(profile, env)
        expected = profile.executable or _CLI_DEFAULTS[profile.driver]
        if not executable:
            return ProfileCheck(
                profile=name,
                status="missing_cli",
                reason=f"CLI executable {expected!r} not found or not executable",
                login_hint=hint,
                driver=profile.driver,
            )
        return ProfileCheck(
            profile=name,
            status="unverified",
            reason=(
                "CLI executable found; version/flags, subscription login and "
                "quota are not verified by check; run providers probe"
            ),
            login_hint=hint,
            driver=profile.driver,
        )
    return ProfileCheck(
        profile=name,
        status="unsupported",
        reason="unknown driver",
        login_hint=hint,
        driver=profile.driver,
    )


def resolve_profile_key(
    profile: Profile, env: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """Return (secret, source) for the one configured variable only."""
    env_map = _env_mapping(env)
    if profile.auth == "api_key_env":
        if not profile.api_key_env:
            raise ProviderError(
                "auth_required",
                "profile has no api_key_env name",
                provider=profile.driver,
                model=profile.model,
                profile=profile.name,
            )
        value = env_map.get(profile.api_key_env, "")
        if not value:
            raise ProviderError(
                "auth_required",
                f"environment variable {profile.api_key_env} is missing or empty",
                provider=profile.driver,
                model=profile.model,
                profile=profile.name,
            )
        return value, f"env:{profile.api_key_env}"
    if profile.auth == "none":
        if profile.driver in _API_DRIVERS:
            return "local-no-key", "local"
        if profile.driver == "offline":
            return "", "offline"
    if profile.auth == "cli_login":
        return "", "cli_login"
    raise ProviderError(
        "unsupported",
        "unsupported authentication mode",
        provider=profile.driver,
        model=profile.model,
        profile=profile.name,
    )


def profile_status(
    profile: Profile,
    *,
    env: Mapping[str, str] | None = None,
) -> ProfileCheck:
    name = profile.name or "<unnamed>"
    issue = _static_issue(profile)
    if issue is not None:
        return ProfileCheck(
            profile=name,
            status="unsupported",
            reason=issue,
            driver=profile.driver,
        )
    if profile.driver == "offline":
        return ProfileCheck(profile=name, status="configured", driver=profile.driver)
    if profile.driver in _API_DRIVERS:
        if profile.auth == "api_key_env":
            env_map = _env_mapping(env)
            assert profile.api_key_env is not None
            if not env_map.get(profile.api_key_env):
                return ProfileCheck(
                    profile=name,
                    status="auth_required",
                    reason=f"missing environment variable {profile.api_key_env}",
                    login_hint=(
                        f"export {profile.api_key_env}=... (or authorize via the official provider client)"
                    ),
                    driver=profile.driver,
                )
        return ProfileCheck(profile=name, status="configured", driver=profile.driver)
    if profile.driver in _CLI_DRIVERS:
        from qwen_sg.llm.cli import probe_cli_profile

        return probe_cli_profile(profile, env=env)
    return ProfileCheck(
        profile=name,
        status="unsupported",
        reason="unknown driver",
        driver=profile.driver,
    )


class ProbeReport(StrictModel):
    version: Literal["probe-1"] = "probe-1"
    profile: str
    driver: str
    auth: str
    billing: str
    status: Literal["ok", "error"]
    calls: int = Field(default=0, ge=0, le=1)
    request_kind: str = "minimal_connection_test"
    dataset_sent: bool = False
    provider: str | None = None
    model: str | None = None
    request_id: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_class: str | None = None
    message: str | None = None
    login_hint: str | None = None


def minimal_probe_request() -> StageRequest:
    """One tiny, dataset-free request on the shared StageRequest contract."""
    system = json.dumps(
        {
            "task": "ok",
            "instruction": (
                "Minimal qwen-sg connection probe. Reply with the single word "
                "ok. Do not use tools, files, or stored data."
            ),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return StageRequest(
        stage="task",
        messages=[
            Message(role="system", content=system),
            Message(role="user", content="Ответь одним словом: ok"),
        ],
    )


def _run_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import threading

    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _secret_values(
    profile: Profile, env: Mapping[str, str]
) -> tuple[str, ...]:
    if profile.auth != "api_key_env" or not profile.api_key_env:
        return ()
    value = env.get(profile.api_key_env)
    return (value,) if value else ()


def _cost_text(cost: Decimal | None) -> str | None:
    if cost is None:
        return None
    return str(cost)


def probe_profile(
    profile: Profile,
    *,
    env: Mapping[str, str] | None = None,
    provider_factory: Callable[[Profile], ProviderRunnable] | None = None,
) -> ProbeReport:
    """Run exactly one minimal connection probe and account for usage/cost.

    The probe uses the same ``build_provider`` factory and
    ``StageRequest -> ProviderResult`` contract as generation, but never
    retries, never falls back to another profile and never includes any
    dataset content.  Errors are normalized and redacted.
    """
    name = profile.name or "<unnamed>"
    env_map = _env_mapping(env)
    secrets = _secret_values(profile, env_map)
    request = minimal_probe_request()
    started = time.monotonic()
    try:
        if provider_factory is None:
            provider = build_provider(profile, env=env)
        else:
            provider = provider_factory(profile)
    except Exception as exc:  # noqa: BLE001
        safe = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)[:300]
        return ProbeReport(
            profile=name,
            driver=profile.driver,
            auth=profile.auth,
            billing=profile.billing,
            status="error",
            calls=0,
            latency_ms=(time.monotonic() - started) * 1000.0,
            error_class="provider_error",
            message=safe,
            login_hint=login_hint_for(profile),
        )
    try:
        result = _run_sync(
            asyncio.wait_for(
                provider.ainvoke(request),
                timeout=profile.timeout_seconds,
            )
        )
    except ProviderError as exc:
        latency_ms = exc.latency_ms or (time.monotonic() - started) * 1000.0
        return ProbeReport(
            profile=name,
            driver=profile.driver,
            auth=profile.auth,
            billing=profile.billing,
            status="error",
            calls=1,
            provider=exc.provider,
            model=exc.model,
            request_id=exc.request_id,
            usage=exc.usage,
            cost_usd=(
                _cost_text(compute_cost(exc.usage, profile))
                if exc.usage.total_tokens > 0
                else None
            ),
            latency_ms=latency_ms,
            error_class=exc.error_class,
            message=redact_secrets(exc.message, secrets)[:300],
            login_hint=login_hint_for(profile),
        )
    except TimeoutError:
        latency_ms = (time.monotonic() - started) * 1000.0
        return ProbeReport(
            profile=name,
            driver=profile.driver,
            auth=profile.auth,
            billing=profile.billing,
            status="error",
            calls=1,
            latency_ms=latency_ms,
            error_class="timeout",
            message=f"probe exceeded timeout {profile.timeout_seconds}s",
            login_hint=login_hint_for(profile),
        )
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.monotonic() - started) * 1000.0
        safe = redact_secrets(f"{type(exc).__name__}: {exc}", secrets)[:300]
        return ProbeReport(
            profile=name,
            driver=profile.driver,
            auth=profile.auth,
            billing=profile.billing,
            status="error",
            calls=1,
            latency_ms=latency_ms,
            error_class="provider_error",
            message=safe,
            login_hint=login_hint_for(profile),
        )
    usage = result.usage
    cost = (
        result.cost_usd
        if result.cost_usd is not None
        else compute_cost(usage, profile)
    )
    latency_ms = result.latency_ms or (time.monotonic() - started) * 1000.0
    return ProbeReport(
        profile=name,
        driver=profile.driver,
        auth=profile.auth,
        billing=profile.billing,
        status="ok",
        calls=1,
        provider=result.provider,
        model=result.model,
        request_id=result.request_id,
        usage=usage,
        cost_usd=_cost_text(cost),
        latency_ms=latency_ms,
        error_class=None,
        message=None,
        login_hint=login_hint_for(profile),
    )


class WrappedProviderRunnable(ProviderRunnable):
    """Thin adapter around any LangChain ``Runnable.ainvoke``.

    It performs no retries, no fallback and no SDK work of its own; dispatch
    (budget/limits/attempts) lives in the shared coordinator around this call.
    """

    def __init__(self, profile: Profile, inner: Any) -> None:
        self.profile = profile
        self.inner = inner

    async def ainvoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:
        if not hasattr(self.inner, "ainvoke"):
            raise ProviderError(
                "unsupported",
                "provider does not implement Runnable.ainvoke",
                provider=self.profile.driver,
                model=self.profile.model,
                profile=self.profile.name,
            )
        result = await self.inner.ainvoke(input, config=config, **kwargs)
        if not isinstance(result, ProviderResult):
            raise ProviderError(
                "invalid_response",
                "provider Runnable returned a non-ProviderResult",
                provider=self.profile.driver,
                model=self.profile.model,
                profile=self.profile.name,
            )
        return result


def wrap_provider_runnable(profile: Profile, inner: Any) -> ProviderRunnable:
    if isinstance(inner, WrappedProviderRunnable):
        return inner
    return WrappedProviderRunnable(profile, inner)


def build_provider(
    profile: Profile,
    *,
    env: Mapping[str, str] | None = None,
    async_http_client: Any = None,
) -> ProviderRunnable:
    """Build a LangChain Runnable for the selected profile.

    Invalid, unauthorized or unsupported profiles return a Runnable that
    refuses the call before any SDK/CLI process is created or any key is read.
    """
    issue = _static_issue(profile)
    if issue is not None:
        return UnavailableRunnable(
            ProviderError(
                "unsupported",
                issue,
                provider=profile.driver,
                model=profile.model,
                profile=profile.name,
            )
        )
    if profile.driver == "offline":
        from qwen_sg.offline import OfflineProvider

        return OfflineProvider(profile)
    if profile.driver in _API_DRIVERS:
        try:
            resolve_profile_key(profile, env)
        except ProviderError as exc:
            return UnavailableRunnable(exc)
        from qwen_sg.llm.api import build_api_provider

        return build_api_provider(
            profile, env=env, async_http_client=async_http_client
        )
    if profile.driver in _CLI_DRIVERS:
        from qwen_sg.llm.cli import build_cli_provider

        return build_cli_provider(profile, env=env)
    return UnavailableRunnable(
        ProviderError(
            "unsupported",
            "unknown profile driver",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    )


def profile_executable(profile: Profile, env: Mapping[str, str] | None = None) -> str | None:
    if profile.executable:
        return profile.executable
    env_map = _env_mapping(env)
    default = {
        "codex_cli": "codex",
        "claude_cli": "claude",
        "gemini_cli": "gemini",
    }.get(profile.driver)
    if default is None:
        return None
    import shutil

    return shutil.which(default, path=env_map.get("PATH") or os.defpath)


def catalog_path_for_name(name: str, base_dir: Path | None = None) -> Path:
    if base_dir is not None:
        candidate = base_dir / name
        if candidate.exists():
            return candidate
    package = Path(__file__).resolve().parent / "catalogs"
    candidate = package / name
    if candidate.exists():
        return candidate
    return Path(name)


__all__ = [
    "AuthMode",
    "BillingMode",
    "Pricing",
    "ProbeReport",
    "Profile",
    "ProfileCheck",
    "ProviderDriver",
    "ProviderError",
    "ProviderResult",
    "ProviderRunnable",
    "StageRequest",
    "TokenUsage",
    "UnavailableRunnable",
    "build_provider",
    "catalog_path_for_name",
    "check_profile",
    "login_hint_for",
    "minimal_probe_request",
    "probe_profile",
    "profile_executable",
    "profile_status",
    "resolve_profile_key",
]
