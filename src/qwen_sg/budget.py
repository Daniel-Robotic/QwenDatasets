"""Budget reservations, pricing validation and rate limiting.

All monetary arithmetic uses ``Decimal``.  A request is reserved before it is
sent; usage is reconciled afterwards and a missing usage field charges the
reserved upper bound with an explicit ``estimate`` flag.  Local/offline calls
must declare an explicit zero tariff; metered calls without a tariff or a
reliable output bound are refused before any network/process call.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from pydantic import Field

from qwen_sg.config import Budget, Config
from qwen_sg.llm.base import ProviderError, ProviderResult, StageRequest
from qwen_sg.models import StrictModel
from qwen_sg.providers import Profile


class BudgetError(ProviderError):
    """Provider-contract error raised before/around a budgeted call."""

    def __init__(self, error_class: str, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("provider", "budget")
        kwargs.setdefault("model", "budget")
        super().__init__(error_class, message, **kwargs)

    @property
    def retryable(self) -> bool:
        return False

    @property
    def fatal_profile(self) -> bool:
        return True


class TokenEstimate(StrictModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    method: str = "unicode_chars_plus_overhead_upper_bound"


@dataclass
class Reservation:
    reservation_id: str
    profile: str
    billing: str
    reserved_usd: Decimal | None
    reserved_tokens: int
    input_tokens_est: int
    output_tokens_est: int
    tariff: tuple[Decimal, Decimal] | None
    status: str = "reserved"
    actual_usd: Decimal | None = None
    actual_tokens: int | None = None
    estimate: bool = False
    reason: str | None = None
    request_hash: str | None = None
    provider_request_id: str | None = None

    def to_store_dict(self) -> dict[str, Any]:
        return {
            "reservation_id": self.reservation_id,
            "profile": self.profile,
            "billing": self.billing,
            "reserved_usd": (
                None if self.reserved_usd is None else str(self.reserved_usd)
            ),
            "reserved_tokens": self.reserved_tokens,
            "input_tokens_est": self.input_tokens_est,
            "output_tokens_est": self.output_tokens_est,
            "tariff_json": (
                None
                if self.tariff is None
                else _canonical_tariff_json(self.tariff)
            ),
            "status": self.status,
            "actual_usd": None if self.actual_usd is None else str(self.actual_usd),
            "actual_tokens": self.actual_tokens,
            "estimate": self.estimate,
            "request_hash": self.request_hash,
            "provider_request_id": self.provider_request_id,
            "reason": self.reason,
        }


def _canonical_tariff_json(tariff: tuple[Decimal, Decimal] | None) -> str | None:
    if tariff is None:
        return None
    return f"{tariff[0]}:{tariff[1]}"


def _pricing_decimals(profile: Profile) -> tuple[Decimal, Decimal] | None:
    if profile.usd_per_million is None:
        return None
    return (
        Decimal(str(profile.usd_per_million.input)),
        Decimal(str(profile.usd_per_million.output)),
    )


def validate_tariff(profile: Profile) -> tuple[Decimal, Decimal] | None:
    """Return explicit pricing or raise for unknown/paid configuration.

    ``None`` means subscription with unknown cost (never treated as zero).
    """
    pricing = _pricing_decimals(profile)
    if profile.driver == "offline":
        return Decimal(0), Decimal(0)
    if profile.billing == "local":
        if pricing is None:
            raise BudgetError(
                "local_tariff_not_explicit",
                f"local profile {profile.name!r} must declare an explicit zero tariff",
                profile=profile.name,
            )
        if pricing[0] != 0 or pricing[1] != 0:
            raise BudgetError(
                "local_tariff_not_zero",
                f"local profile {profile.name!r} must have zero input/output tariff",
                profile=profile.name,
            )
        return pricing
    if profile.billing == "metered":
        if pricing is None:
            raise BudgetError(
                "unknown_cost",
                f"metered profile {profile.name!r} has no tariff; paid call forbidden",
                profile=profile.name,
            )
        return pricing
    # subscription
    return pricing


def estimate_tokens(request: StageRequest, profile: Profile, budget: Budget) -> TokenEstimate:
    """Conservative upper bound for input and output tokens."""
    # Conservative per-message token estimate (the pilot 8192 bound is
    # expressed in tokens, not UTF-8 bytes): at least chars/3 for dense ASCII
    # and UTF-8 bytes/4 for Cyrillic/multi-byte text, plus formatting overhead.
    input_upper = 32
    for message in request.messages:
        chars = len(message.content)
        byte_len = len(message.content.encode("utf-8"))
        content_est = max((chars + 2) // 3, (byte_len + 3) // 4, 1)
        input_upper += content_est + len(message.role) + 8
    if budget.max_input_per_call is not None and input_upper > budget.max_input_per_call:
        raise BudgetError(
            "input_bound_exceeded",
            f"input upper bound {input_upper} exceeds max_input_per_call "
            f"{budget.max_input_per_call}",
            profile=profile.name,
        )
    if profile.billing == "metered" and budget.max_usd is None:
        raise BudgetError(
            "paid_call_without_budget",
            f"metered profile {profile.name!r} requires budget.max_usd",
            profile=profile.name,
        )
    needs_output_bound = profile.billing in {"metered", "subscription"} or (
        budget.max_total_tokens is not None
    )
    if needs_output_bound and budget.max_output_per_call is None:
        raise BudgetError(
            "missing_output_bound",
            "a reliable max_output_per_call bound is required for this profile",
            profile=profile.name,
        )
    output_upper = int(budget.max_output_per_call or 0)
    total = input_upper + output_upper
    if budget.max_total_tokens is not None and total > budget.max_total_tokens:
        raise BudgetError(
            "budget_exhausted",
            f"single call upper bound {total} exceeds max_total_tokens "
            f"{budget.max_total_tokens}",
            profile=profile.name,
        )
    return TokenEstimate(
        input_tokens=input_upper,
        output_tokens=output_upper,
        total_tokens=total,
    )


# Public alias used in tests and documentation.
def estimate_request(
    request: StageRequest, profile: Profile, budget: Budget
) -> TokenEstimate:
    # Validate tariff before returning any reservation numbers.
    validate_tariff(profile)
    return estimate_tokens(request, profile, budget)


class BudgetManager:
    """Shared monetary/token budget with atomic pre-send reservations."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        budget: Budget | None = None,
        profiles: Mapping[str, Profile] | None = None,
        max_usd: Decimal | None = None,
        max_total_tokens: int | None = None,
        expected_tariffs: Mapping[str, tuple[Decimal, Decimal] | None] | None = None,
    ) -> None:
        if config is not None:
            budget = budget or config.budget
            profiles = profiles or config.providers
        self.budget = budget or Budget()
        self.profiles: dict[str, Profile] = dict(profiles or {})
        self.max_usd = (
            max_usd
            if max_usd is not None
            else (
                Decimal(str(self.budget.max_usd))
                if self.budget.max_usd is not None
                else None
            )
        )
        self.max_total_tokens = (
            max_total_tokens
            if max_total_tokens is not None
            else self.budget.max_total_tokens
        )
        self.spent_usd = Decimal(0)
        self.spent_tokens = 0
        self.reservations: dict[str, Reservation] = {}
        self.expected_tariffs = dict(expected_tariffs or {})
        self._condition = asyncio.Condition()
        self._counter = 0
        # Incremental committed totals avoid scanning every reservation on
        # each dispatch (O(1) reserve/check even at 50k scale).
        self._committed_usd_total = Decimal(0)
        self._committed_tokens_total = 0
        self._active_reservations = 0

    def _track_add(self, reservation: Reservation) -> None:
        if reservation.status in {"reserved", "sent", "uncertain"}:
            if reservation.reserved_usd is not None:
                self._committed_usd_total += reservation.reserved_usd
            self._committed_tokens_total += reservation.reserved_tokens
        if reservation.status in {"reserved", "sent"}:
            self._active_reservations += 1

    def _track_remove(self, reservation: Reservation) -> None:
        if reservation.status in {"reserved", "sent", "uncertain"}:
            if reservation.reserved_usd is not None:
                self._committed_usd_total -= reservation.reserved_usd
            self._committed_tokens_total -= reservation.reserved_tokens
        if reservation.status in {"reserved", "sent"}:
            self._active_reservations -= 1

    def _committed_usd(self) -> Decimal:
        return self._committed_usd_total

    def _committed_tokens(self) -> int:
        return self._committed_tokens_total

    def available_usd(self) -> Decimal | None:
        if self.max_usd is None:
            return None
        return self.max_usd - self.spent_usd - self._committed_usd_total

    def available_tokens(self) -> int | None:
        if self.max_total_tokens is None:
            return None
        return self.max_total_tokens - self.spent_tokens - self._committed_tokens_total

    def _active_count(self) -> int:
        return self._active_reservations

    def restore_from_store(self, store: Any, run_id: str) -> None:
        """Restore spent/committed state from persisted reservations."""
        self._committed_usd_total = Decimal(0)
        self._committed_tokens_total = 0
        self._active_reservations = 0
        for row in store.reservations_for_run(run_id):
            tariff: tuple[Decimal, Decimal] | None = None
            if row.get("tariff_json"):
                parts = str(row["tariff_json"]).split(":")
                if len(parts) == 2:
                    tariff = (Decimal(parts[0]), Decimal(parts[1]))
            reservation = Reservation(
                reservation_id=str(row["reservation_id"]),
                profile=str(row.get("profile") or ""),
                billing=str(row.get("billing") or "local"),
                reserved_usd=(
                    None
                    if row.get("reserved_usd") is None
                    else Decimal(str(row["reserved_usd"]))
                ),
                reserved_tokens=int(row.get("reserved_tokens") or 0),
                input_tokens_est=int(row.get("input_tokens_est") or 0),
                output_tokens_est=int(row.get("output_tokens_est") or 0),
                tariff=tariff,
                status=str(row.get("status") or "released"),
                actual_usd=(
                    None
                    if row.get("actual_usd") is None
                    else Decimal(str(row["actual_usd"]))
                ),
                actual_tokens=(
                    None
                    if row.get("actual_tokens") is None
                    else int(row["actual_tokens"])
                ),
                estimate=bool(row.get("estimate")),
                reason=row.get("reason"),
                request_hash=row.get("request_hash"),
                provider_request_id=row.get("provider_request_id"),
            )
            self.reservations[reservation.reservation_id] = reservation
            if reservation.status == "reconciled":
                if reservation.actual_usd is not None:
                    self.spent_usd += reservation.actual_usd
                if reservation.actual_tokens is not None:
                    self.spent_tokens += reservation.actual_tokens
            else:
                self._track_add(reservation)

    def check_expected_tariff(
        self, profile_name: str, profile: Profile
    ) -> tuple[Decimal, Decimal] | None:
        tariff = validate_tariff(profile)
        canonical = _canonical_tariff_json(tariff)
        if profile_name in self.expected_tariffs:
            expected = _canonical_tariff_json(self.expected_tariffs[profile_name])
            if expected != canonical:
                raise BudgetError(
                    "tariff_changed",
                    f"profile {profile_name!r} tariff changed; resume requires "
                    "the stored tariff without silent switching",
                    profile=profile_name,
                )
        return tariff

    async def reserve(
        self,
        profile_name: str,
        profile: Profile,
        *,
        stage: str,
        case_id: str,
        attempt: int,
        estimate: TokenEstimate,
        run_id: str | None = None,
        request_hash: str | None = None,
        wait: bool = True,
    ) -> Reservation:
        tariff = self.check_expected_tariff(profile_name, profile)
        reserved_usd: Decimal | None
        if tariff is None:
            reserved_usd = None
        else:
            reserved_usd = (
                Decimal(estimate.input_tokens) * tariff[0]
                + Decimal(estimate.output_tokens) * tariff[1]
            ) / Decimal(1_000_000)
        reserved_tokens = estimate.total_tokens
        async with self._condition:
            while True:
                failures: list[str] = []
                if (
                    self.max_usd is not None
                    and reserved_usd is not None
                    and reserved_usd > self.available_usd()
                ):
                    failures.append("usd")
                if (
                    self.max_total_tokens is not None
                    and reserved_tokens > (self.available_tokens() or 0)
                ):
                    failures.append("tokens")
                if not failures:
                    self._counter += 1
                    rid = (
                        f"res_{run_id or 'mem'}_{case_id}_{stage}_{attempt}_"
                        f"{self._counter:06d}"
                    )
                    reservation = Reservation(
                        reservation_id=rid,
                        profile=profile_name,
                        billing=profile.billing,
                        reserved_usd=reserved_usd,
                        reserved_tokens=reserved_tokens,
                        input_tokens_est=estimate.input_tokens,
                        output_tokens_est=estimate.output_tokens,
                        tariff=tariff,
                        request_hash=request_hash,
                    )
                    self.reservations[rid] = reservation
                    self._track_add(reservation)
                    return reservation
                if not wait or self._active_count() == 0:
                    raise BudgetError(
                        "budget_exhausted",
                        "budget reserve denied: "
                        + ",".join(failures)
                        + f" (available_usd={self.available_usd()}, "
                        f"available_tokens={self.available_tokens()})",
                        profile=profile_name,
                    )
                await self._condition.wait()

    def mark_sent(self, reservation_id: str) -> None:
        reservation = self.reservations[reservation_id]
        if reservation.status == "reserved":
            reservation.status = "sent"

    def reconcile(
        self,
        reservation_id: str,
        result: ProviderResult,
        *,
        profile: Profile | None = None,
    ) -> Reservation:
        reservation = self.reservations[reservation_id]
        usage = result.usage
        estimate = False
        if usage.total_tokens > 0:
            actual_tokens = int(usage.total_tokens)
        else:
            actual_tokens = reservation.reserved_tokens
            estimate = True
        actual_usd: Decimal | None
        pricing = reservation.tariff
        if estimate:
            actual_usd = reservation.reserved_usd
        elif result.cost_usd is not None:
            actual_usd = Decimal(result.cost_usd)
        elif pricing is not None:
            actual_usd = (
                Decimal(usage.input_tokens) * pricing[0]
                + Decimal(usage.output_tokens) * pricing[1]
            ) / Decimal(1_000_000)
        elif reservation.billing in {"local", "offline"}:
            actual_usd = Decimal(0)
        else:
            actual_usd = None
        self._track_remove(reservation)
        reservation.status = "reconciled"
        reservation.actual_usd = actual_usd
        reservation.actual_tokens = actual_tokens
        reservation.estimate = estimate
        reservation.provider_request_id = result.request_id
        if actual_usd is not None:
            self.spent_usd += actual_usd
        self.spent_tokens += actual_tokens
        self._notify()
        return reservation

    def _notify(self) -> None:
        # Condition notification must happen without awaiting; schedule it.
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._notify_async())
        except RuntimeError:
            pass

    async def _notify_async(self) -> None:
        async with self._condition:
            self._condition.notify_all()

    async def reconcile_async(
        self,
        reservation_id: str,
        result: ProviderResult,
        *,
        profile: Profile | None = None,
    ) -> Reservation:
        reservation = self.reconcile(
            reservation_id, result, profile=profile
        )
        async with self._condition:
            self._condition.notify_all()
        return reservation

    async def release(self, reservation_id: str, reason: str | None = None) -> None:
        reservation = self.reservations[reservation_id]
        if reservation.status in {"reserved", "sent"}:
            self._track_remove(reservation)
            reservation.status = "released"
            reservation.reason = reason
        async with self._condition:
            self._condition.notify_all()

    async def mark_uncertain(
        self, reservation_id: str, reason: str | None = None
    ) -> None:
        reservation = self.reservations[reservation_id]
        self._track_remove(reservation)
        reservation.status = "uncertain"
        reservation.reason = reason or "uncertain_after_send"
        self._track_add(reservation)
        async with self._condition:
            self._condition.notify_all()

    async def resolve_uncertain(
        self, reservation_id: str, *, outcome: str = "abandon"
    ) -> None:
        reservation = self.reservations[reservation_id]
        if reservation.status != "uncertain":
            return
        self._track_remove(reservation)
        if outcome == "abandon":
            reservation.status = "reconciled"
            reservation.actual_usd = reservation.reserved_usd
            reservation.actual_tokens = reservation.reserved_tokens
            reservation.estimate = True
            reservation.reason = "abandon_uncertain"
            if reservation.actual_usd is not None:
                self.spent_usd += reservation.actual_usd
            self.spent_tokens += reservation.reserved_tokens
        else:
            reservation.status = "released"
            reservation.reason = "resolved_uncertain_released"
        async with self._condition:
            self._condition.notify_all()


class RateLimitLease:
    def __init__(self, limiter: RateLimiter, profile: str, tokens: int) -> None:
        self._limiter = limiter
        self.profile = profile
        self.tokens = tokens
        self._released = False

    async def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._limiter._global_sem.release()
        self._limiter._profile_sems[self.profile].release()


class RateLimiter:
    """Global/per-profile semaphores and sliding-minute RPM/TPM windows."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        profiles: Mapping[str, Profile] | None = None,
        workers: int | None = None,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], Awaitable[Any]] | None = None,
    ) -> None:
        if config is not None:
            profiles = profiles or config.providers
            workers = workers or config.workers
        self.profiles: dict[str, Profile] = dict(profiles or {})
        active_concurrency = sum(
            profile.concurrency for profile in self.profiles.values()
        )
        global_limit = workers or max(1, active_concurrency)
        self._global_sem = asyncio.Semaphore(global_limit)
        self._profile_sems = {
            name: asyncio.Semaphore(profile.concurrency)
            for name, profile in self.profiles.items()
        }
        self._windows: dict[str, deque[tuple[float, int]]] = {}
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep

    def _prune(self, profile: str, now: float) -> deque[tuple[float, int]]:
        window = self._windows.setdefault(profile, deque())
        cutoff = now - 60.0
        while window and window[0][0] <= cutoff:
            window.popleft()
        return window

    async def acquire(
        self,
        profile_name: str,
        tokens: int,
        *,
        rpm: int | None = None,
        tpm: int | None = None,
    ) -> RateLimitLease:
        profile = self.profiles.get(profile_name)
        if rpm is None and profile is not None:
            rpm = profile.rpm
        if tpm is None and profile is not None:
            tpm = profile.tpm
        if tpm is not None and tokens > tpm:
            raise BudgetError(
                "tpm_exceeded",
                f"token upper bound {tokens} exceeds profile tpm {tpm}",
                profile=profile_name,
            )
        await self._global_sem.acquire()
        profile_sem = self._profile_sems.setdefault(
            profile_name, asyncio.Semaphore(1)
        )
        await profile_sem.acquire()
        try:
            while True:
                now = self._clock()
                window = self._prune(profile_name, now)
                wait_for = 0.0
                if rpm is not None and len(window) >= rpm:
                    oldest = window[len(window) - rpm][0]
                    wait_for = max(wait_for, oldest + 60.0 - now)
                if tpm is not None:
                    used = sum(item[1] for item in window)
                    if used + tokens > tpm:
                        # Find the earliest point when enough tokens expire.
                        freeing = 0
                        needed = used + tokens - tpm
                        for timestamp, amount in window:
                            freeing += amount
                            if freeing >= needed:
                                wait_for = max(
                                    wait_for, timestamp + 60.0 - now
                                )
                                break
                if wait_for <= 0:
                    window.append((now, tokens))
                    return RateLimitLease(self, profile_name, tokens)
                await self._sleep(wait_for)
        except BaseException:
            profile_sem.release()
            self._global_sem.release()
            raise


__all__ = [
    "BudgetError",
    "BudgetManager",
    "RateLimitLease",
    "RateLimiter",
    "Reservation",
    "TokenEstimate",
    "estimate_request",
    "estimate_tokens",
    "validate_tariff",
]
