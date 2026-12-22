"""Shared dispatch coordinator around ``Runnable.ainvoke``.

One coordinator owns all routes and shared state: global and per-profile
semaphores, sliding-minute RPM/TPM, Decimal budget reservations, shared
per-stage attempt limit across routes, retry/backoff and explicit fallback
rules.  Ambiguous failure after send (timeout, interruption, crash recovery)
is recorded as ``uncertain`` and never automatically retried.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from qwen_sg.budget import (
    BudgetError,
    BudgetManager,
    RateLimiter,
    estimate_tokens,
    validate_tariff,
)
from qwen_sg.config import Config
from qwen_sg.llm.base import ProviderError, ProviderResult, StageRequest, redact_secrets
from qwen_sg.models import StrictModel
from qwen_sg.providers import Profile, build_provider, wrap_provider_runnable

_UNCOUNTED_ATTEMPT_STATUSES = {"reserved", "aborted"}
_UNCERTAIN_AFTER_SEND = {"timeout", "uncertain"}
_SUBSCRIPTION_EXHAUSTED = {
    "quota_exhausted",
    "subscription_exhausted",
    "insufficient_quota",
}
_NO_FALLBACK = _SUBSCRIPTION_EXHAUSTED | {
    "auth",
    "auth_required",
    "forbidden",
    "unsupported",
    "missing_cli",
    "unknown_cost",
    "local_tariff_not_explicit",
    "local_tariff_not_zero",
    "missing_output_bound",
    "paid_call_without_budget",
    "budget_exhausted",
    "input_bound_exceeded",
    "tariff_changed",
}
_RETRYABLE = {
    "rate_limit",
    "connection",
    "server_error",
    "overloaded",
    "invalid_response",
    "provider_error",
}


@dataclass
class DispatchHooks:
    before_send: Callable[[str, str, int], None] | None = None
    after_send: Callable[[str, str, int], None] | None = None
    after_record: Callable[[str, str, int], None] | None = None


class DispatchOutcome(StrictModel):
    result: ProviderResult
    attempt: int
    reused: bool = False
    profile: str | None = None
    reservation_id: str | None = None


class DispatchCoordinator:
    def __init__(
        self,
        config: Config,
        *,
        env: Mapping[str, str] | None = None,
        async_http_client: Any = None,
        provider_factory: Callable[[Profile], Any] | None = None,
        store: Any = None,
        run_id: str | None = None,
        budget_manager: BudgetManager | None = None,
        rate_limiter: RateLimiter | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[Any]] | None = None,
        hooks: DispatchHooks | None = None,
        expected_tariffs: Mapping[str, tuple[Any, Any] | None] | None = None,
    ) -> None:
        self.config = config
        self.env = env
        self.async_http_client = async_http_client
        self.provider_factory = provider_factory
        self.store = store
        self.run_id = run_id
        self.clock = clock or time.monotonic
        self.sleep = sleep or asyncio.sleep
        self.hooks = hooks or DispatchHooks()
        self.budget_manager = budget_manager or BudgetManager(
            config, expected_tariffs=expected_tariffs
        )
        self.rate_limiter = rate_limiter or RateLimiter(
            config, clock=self.clock, sleep=self.sleep
        )
        self._providers: dict[str, Any] = {}
        self._memory_attempts: list[dict[str, Any]] = []
        self._uncertain_memory: set[tuple[str, str]] = set()
        self._stored_config: Config | None = None
        self._stored_config_loaded = False

    # ------------------------------------------------------------- providers
    def provider_for(self, name: str) -> Any:
        if name not in self._providers:
            profile = self.config.providers[name]
            if self.provider_factory is not None:
                raw = self.provider_factory(profile)
            else:
                raw = build_provider(
                    profile,
                    env=self.env,
                    async_http_client=self.async_http_client,
                )
            self._providers[name] = wrap_provider_runnable(profile, raw)
        return self._providers[name]

    # --------------------------------------------------------------- attempts
    def _case_attempts(self, case_id: str, stage: str) -> list[dict[str, Any]]:
        if self.store is not None and self.run_id is not None:
            return [
                attempt
                for attempt in self.store.attempts_for_case(
                    self.run_id, case_id
                )
                if attempt["stage"] == stage
            ]
        return [
            attempt
            for attempt in self._memory_attempts
            if attempt["case_id"] == case_id and attempt["stage"] == stage
        ]

    def _attempt_count(self, case_id: str, stage: str) -> int:
        return sum(
            1
            for attempt in self._case_attempts(case_id, stage)
            if attempt["status"] not in _UNCOUNTED_ATTEMPT_STATUSES
        )

    def _next_attempt_number(self, case_id: str, stage: str) -> int:
        attempts = self._case_attempts(case_id, stage)
        if attempts:
            return max(int(a["attempt"]) for a in attempts) + 1
        return 1

    def _check_uncertain(self, case_id: str, stage: str) -> None:
        if self.store is not None and self.run_id is not None:
            if hasattr(self.store, "has_uncertain"):
                if not self.store.has_uncertain(self.run_id, case_id, stage):
                    return
                uncertain = [1]
            else:
                uncertain = [
                    a
                    for a in self.store.uncertain_attempts(self.run_id)
                    if a["case_id"] == case_id and a["stage"] == stage
                ]
        else:
            uncertain = [
                1
                for key in self._uncertain_memory
                if key == (case_id, stage)
            ]
        if uncertain:
            raise ProviderError(
                "uncertain",
                "uncertain attempt after send requires reconciliation or an "
                "explicit operator decision; automatic paid repeat is forbidden",
                provider="dispatch",
            )

    def _check_stored_tariff(self, profile_name: str, profile: Profile) -> None:
        if self.store is None or self.run_id is None:
            return
        if not self._stored_config_loaded:
            self._stored_config_loaded = True
            row = self.store.get_run(self.run_id)
            if row is not None and row.get("config_json"):
                self._stored_config = Config.model_validate_json(row["config_json"])
        stored = self._stored_config
        if stored is None:
            return
        stored_profile = stored.providers.get(profile_name)
        if stored_profile is None:
            return
        stored_tariff = (
            None
            if stored_profile.usd_per_million is None
            else (
                str(stored_profile.usd_per_million.input),
                str(stored_profile.usd_per_million.output),
            )
        )
        current_tariff = (
            None
            if profile.usd_per_million is None
            else (
                str(profile.usd_per_million.input),
                str(profile.usd_per_million.output),
            )
        )
        if stored_tariff != current_tariff:
            raise BudgetError(
                "tariff_changed",
                f"profile {profile_name!r} tariff differs from the stored run; "
                "continuing with a changed tariff is forbidden",
                profile=profile_name,
            )

    # --------------------------------------------------------------- fallback
    @staticmethod
    def _transition_forbidden(prev: Profile, nxt: Profile) -> str | None:
        cli_drivers = {"codex_cli", "claude_cli", "gemini_cli"}
        api_drivers = {"openai", "openai_compatible", "anthropic", "google_genai"}
        if prev.driver in cli_drivers and nxt.driver in api_drivers:
            return "cli_to_api"
        if (
            prev.driver == "openai_compatible"
            and nxt.driver == "openai_compatible"
            and "opencode.ai/inference/go" in (prev.base_url or "")
            and "opencode.ai/inference/openai" in (nxt.base_url or "")
        ):
            return "go_to_console"
        return None

    def _fallback_allowed(
        self,
        prev_name: str,
        prev: Profile,
        next_name: str,
        next_profile: Profile,
        error_class: str,
        route: list[str],
    ) -> bool:
        if error_class in _NO_FALLBACK:
            return False
        if next_name not in route:
            return False
        if next_profile.billing == "metered" and not self.config.allow_metered_fallback:
            return False
        if (
            next_profile.billing == "subscription"
            and next_profile.driver not in {"offline"}
            and not self.config.allow_metered_fallback
        ):
            return False
        if next_profile.driver not in {"offline"} and next_profile.billing == "local":
            # local/loopback free fallback is allowed only within explicit route.
            pass
        return not (
            self._transition_forbidden(prev, next_profile) is not None
            and not (
                self.config.allow_metered_fallback
                and next_profile.billing == "metered"
            )
        )

    # --------------------------------------------------------------- dispatch
    async def invoke_stage(
        self,
        case_id: str,
        request: StageRequest,
        *,
        route: list[str] | None = None,
        request_hash: str | None = None,
    ) -> ProviderResult:
        outcome = await self.invoke_stage_outcome(
            case_id,
            request,
            route=route,
            request_hash=request_hash,
        )
        return outcome.result

    async def invoke_stage_outcome(
        self,
        case_id: str,
        request: StageRequest,
        *,
        route: list[str] | None = None,
        request_hash: str | None = None,
    ) -> DispatchOutcome:
        stage = request.stage
        req_hash = request_hash or request.request_key()
        if self.store is not None and self.run_id is not None:
            saved = self.store.saved_response(
                self.run_id, case_id, stage, req_hash
            )
            if saved is not None:
                if saved.get("result_json"):
                    result = ProviderResult.model_validate_json(saved["result_json"])
                else:
                    result = ProviderResult(
                        text=saved.get("text") or "",
                        provider=saved.get("provider") or "",
                        model=saved.get("model") or "",
                        profile=saved.get("profile") or "",
                    )
                return DispatchOutcome(
                    result=result,
                    attempt=int(saved["attempt"]),
                    reused=True,
                    profile=saved.get("profile"),
                    reservation_id=saved.get("reservation_id"),
                )
        self._check_uncertain(case_id, stage)
        route_names = list(route or self.config.routes[stage])
        if not route_names:
            raise BudgetError("route_empty", f"route for {stage} is empty")
        max_attempts = self.config.budget.max_attempts_per_stage
        profile_index = 0
        retries_on_current = 0
        last_error: ProviderError | None = None
        while True:
            if self._attempt_count(case_id, stage) >= max_attempts:
                if last_error is not None:
                    raise ProviderError(
                        last_error.error_class,
                        f"attempts_exhausted for {stage}: {last_error.message}",
                        provider=last_error.provider,
                        model=last_error.model,
                        profile=last_error.profile,
                    )
                raise BudgetError(
                    "attempts_exhausted", f"attempts exhausted for {stage}"
                )
            profile_name = route_names[profile_index]
            if profile_name not in self.config.providers:
                raise BudgetError(
                    "route_unknown_profile",
                    f"route {stage} references unknown profile {profile_name!r}",
                    profile=profile_name,
                )
            profile = self.config.providers[profile_name]
            self._check_stored_tariff(profile_name, profile)
            validate_tariff(profile)
            estimate = estimate_tokens(request, profile, self.config.budget)
            lease = await self.rate_limiter.acquire(
                profile_name, estimate.total_tokens
            )
            attempt_no = self._next_attempt_number(case_id, stage)
            try:
                reservation = await self.budget_manager.reserve(
                    profile_name,
                    profile,
                    stage=stage,
                    case_id=case_id,
                    attempt=attempt_no,
                    estimate=estimate,
                    run_id=self.run_id,
                    request_hash=req_hash,
                    wait=True,
                )
            except BaseException:
                await lease.release()
                raise
            reservation_id = reservation.reservation_id
            if self.store is not None and self.run_id is not None:
                self.store.begin_attempt_with_reservation(
                    self.run_id,
                    case_id,
                    stage,
                    attempt_no,
                    req_hash,
                    request.model_dump_json(),
                    reservation.to_store_dict(),
                )
            else:
                self._memory_attempts.append(
                    {
                        "case_id": case_id,
                        "stage": stage,
                        "attempt": attempt_no,
                        "status": "reserved",
                    }
                )

            async def abort_before_send(
                reservation_id: str = reservation_id,
                attempt_no: int = attempt_no,
                lease: Any = lease,
            ) -> None:
                await self.budget_manager.release(
                    reservation_id, "interrupted_before_send"
                )
                if self.store is not None and self.run_id is not None:
                    self.store.abort_attempt_before_send(
                        self.run_id, case_id, stage, attempt_no, reservation_id
                    )
                else:
                    self._set_memory_status(case_id, stage, attempt_no, "aborted")
                await lease.release()

            try:
                self._hook("before_send", case_id, stage, attempt_no)
            except BaseException:
                await abort_before_send()
                raise

            self.budget_manager.mark_sent(reservation_id)
            if self.store is not None and self.run_id is not None:
                self.store.mark_attempt_sent(
                    self.run_id, case_id, stage, attempt_no, reservation_id
                )
            else:
                self._set_memory_status(case_id, stage, attempt_no, "sent")

            async def mark_uncertain(
                reason: str,
                reservation_id: str = reservation_id,
                attempt_no: int = attempt_no,
                profile_name: str = profile_name,
                profile: Profile = profile,
            ) -> None:
                await self.budget_manager.mark_uncertain(reservation_id, reason)
                if self.store is not None and self.run_id is not None:
                    self.store.finish_attempt_error(
                        self.run_id,
                        case_id,
                        stage,
                        attempt_no,
                        reservation_id,
                        status="uncertain",
                        error_class="uncertain",
                        reservation_status="uncertain",
                        reason=reason,
                        profile=profile_name,
                        provider=profile.driver,
                        model=profile.model,
                    )
                else:
                    self._set_memory_status(case_id, stage, attempt_no, "uncertain")
                    self._uncertain_memory.add((case_id, stage))

            try:
                self._hook("after_send", case_id, stage, attempt_no)
                provider = self.provider_for(profile_name)
                result = await asyncio.wait_for(
                    provider.ainvoke(request),
                    timeout=self.config.budget.request_timeout_seconds,
                )
            except asyncio.CancelledError:
                await mark_uncertain("cancelled_after_send")
                await lease.release()
                raise
            except TimeoutError:
                await mark_uncertain("timeout_after_send")
                await lease.release()
                raise ProviderError(
                    "uncertain",
                    f"{stage} timed out after send; request may be billable and "
                    "is marked uncertain without automatic retry",
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                ) from None
            except ProviderError as exc:
                result = None
                error = exc
            except (KeyboardInterrupt, SystemExit):
                await mark_uncertain("interrupted_after_send")
                await lease.release()
                raise
            except Exception as exc:  # noqa: BLE001
                safe = redact_secrets(f"{type(exc).__name__}: {exc}")[:300]
                result = None
                error = ProviderError(
                    "provider_error",
                    safe,
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                )
            except BaseException:
                await mark_uncertain("base_exception_after_send")
                await lease.release()
                raise

            if result is not None:
                reconciled = await self.budget_manager.reconcile_async(
                    reservation_id, result, profile=profile
                )
                if self.store is not None and self.run_id is not None:
                    self.store.finish_attempt_ok(
                        self.run_id,
                        case_id,
                        stage,
                        attempt_no,
                        reservation_id,
                        text=result.text,
                        result_json=result.model_dump_json(),
                        profile=profile_name,
                        provider=result.provider,
                        model=result.model,
                        actual_usd=(
                            None
                            if reconciled.actual_usd is None
                            else str(reconciled.actual_usd)
                        ),
                        actual_tokens=int(reconciled.actual_tokens or 0),
                        estimate=reconciled.estimate,
                        provider_request_id=result.request_id,
                    )
                else:
                    self._set_memory_status(case_id, stage, attempt_no, "ok")
                await lease.release()
                self._hook("after_record", case_id, stage, attempt_no)
                return DispatchOutcome(
                    result=result,
                    attempt=attempt_no,
                    reused=False,
                    profile=profile_name,
                    reservation_id=reservation_id,
                )

            # --------------------------- definite / retryable provider error
            error_class = error.error_class
            if error_class in _UNCERTAIN_AFTER_SEND or (
                error_class == "provider_error"
                and not getattr(error, "status", None)
            ):
                await mark_uncertain(f"{error_class}_after_send")
                await lease.release()
                raise ProviderError(
                    "uncertain",
                    f"{stage} failed ambiguously after send ({error_class}); "
                    "no automatic retry",
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                    status=getattr(error, "status", None),
                ) from None

            if (
                error_class in _SUBSCRIPTION_EXHAUSTED
                or getattr(error, "status", None) == 402
            ):
                await self.budget_manager.release(
                    reservation_id, error_class
                )
                await lease.release()
                if self.store is not None and self.run_id is not None:
                    self.store.finish_attempt_error(
                        self.run_id,
                        case_id,
                        stage,
                        attempt_no,
                        reservation_id,
                        status="error",
                        error_class=error_class,
                        reservation_status="released",
                        reason=error_class,
                        profile=profile_name,
                        provider=profile.driver,
                        model=profile.model,
                    )
                else:
                    self._set_memory_status(case_id, stage, attempt_no, "error")
                raise ProviderError(
                    error_class,
                    error.message,
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                    status=getattr(error, "status", None),
                ) from None

            if error_class in {
                "auth",
                "auth_required",
                "forbidden",
                "unsupported",
                "missing_cli",
                "input_bound_exceeded",
                "unknown_cost",
                "local_tariff_not_explicit",
                "local_tariff_not_zero",
                "missing_output_bound",
                "paid_call_without_budget",
                "budget_exhausted",
                "tariff_changed",
            }:
                await self.budget_manager.release(reservation_id, error_class)
                await lease.release()
                if self.store is not None and self.run_id is not None:
                    self.store.finish_attempt_error(
                        self.run_id,
                        case_id,
                        stage,
                        attempt_no,
                        reservation_id,
                        status="error",
                        error_class=error_class,
                        reservation_status="released",
                        reason=error_class,
                        profile=profile_name,
                        provider=profile.driver,
                        model=profile.model,
                    )
                else:
                    self._set_memory_status(case_id, stage, attempt_no, "error")
                raise ProviderError(
                    error_class,
                    error.message,
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                    status=getattr(error, "status", None),
                ) from None

            # Definite retryable error: release this reservation, then obey
            # Retry-After/backoff or an explicitly allowed fallback route.
            await self.budget_manager.release(
                reservation_id, error.error_class
            )
            if self.store is not None and self.run_id is not None:
                self.store.finish_attempt_error(
                    self.run_id,
                    case_id,
                    stage,
                    attempt_no,
                    reservation_id,
                    status="error",
                    error_class=error.error_class,
                    reservation_status="released",
                    reason=error.error_class,
                    profile=profile_name,
                    provider=profile.driver,
                    model=profile.model,
                )
            else:
                self._set_memory_status(case_id, stage, attempt_no, "error")
            await lease.release()
            last_error = error

            if error_class not in _RETRYABLE:
                raise ProviderError(
                    error_class,
                    error.message,
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                    status=getattr(error, "status", None),
                ) from None

            next_index = profile_index + 1
            next_name = (
                route_names[next_index] if next_index < len(route_names) else None
            )
            if next_name is not None:
                next_profile = self.config.providers[next_name]
                if self._fallback_allowed(
                    profile_name,
                    profile,
                    next_name,
                    next_profile,
                    error_class,
                    route_names,
                ) and not (
                    error_class == "rate_limit"
                    and error.retry_after is not None
                ):
                    # 429 with Retry-After retries the same profile after the
                    # delay; other retryable failures may use the explicit
                    # fallback route immediately within the shared attempt cap.
                    profile_index = next_index
                    retries_on_current = 0
                    continue

            if error_class == "rate_limit":
                if self._attempt_count(case_id, stage) >= max_attempts:
                    raise ProviderError(
                        "rate_limit",
                        f"attempts_exhausted for {stage}: {error.message}",
                        provider=profile.driver,
                        model=profile.model,
                        profile=profile_name,
                        status=getattr(error, "status", None),
                    ) from None
                if error.retry_after is not None:
                    delay = float(error.retry_after)
                else:
                    base = float(self.config.budget.retry_backoff_seconds)
                    delay = base * (2**retries_on_current)
                retries_on_current += 1
                if delay > 0:
                    await self.sleep(delay)
                continue

            if self._attempt_count(case_id, stage) >= max_attempts:
                raise ProviderError(
                    error_class,
                    f"attempts_exhausted for {stage}: {error.message}",
                    provider=profile.driver,
                    model=profile.model,
                    profile=profile_name,
                    status=getattr(error, "status", None),
                ) from None
            base = float(self.config.budget.retry_backoff_seconds)
            delay = base * (2**retries_on_current)
            retries_on_current += 1
            if delay > 0:
                await self.sleep(delay)
            continue

    def _set_memory_status(
        self, case_id: str, stage: str, attempt_no: int, status: str
    ) -> None:
        for attempt in self._memory_attempts:
            if (
                attempt["case_id"] == case_id
                and attempt["stage"] == stage
                and attempt["attempt"] == attempt_no
            ):
                attempt["status"] = status
                return

    def _hook(self, name: str, case_id: str, stage: str, attempt: int) -> None:
        callback = getattr(self.hooks, name, None)
        if callback is not None:
            callback(case_id, stage, attempt)


def _pricing_tuple(profile: Profile) -> tuple[str, str] | None:
    if profile.usd_per_million is None:
        return None
    return (
        str(profile.usd_per_million.input),
        str(profile.usd_per_million.output),
    )


__all__ = [
    "DispatchCoordinator",
    "DispatchHooks",
    "DispatchOutcome",
]
