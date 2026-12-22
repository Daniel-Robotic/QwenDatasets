from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path

import pytest

from qwen_sg.budget import BudgetManager, RateLimiter, estimate_request
from qwen_sg.config import Config
from qwen_sg.dispatch import DispatchCoordinator
from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    TokenUsage,
)
from qwen_sg.models import Message
from qwen_sg.providers import Profile
from qwen_sg.store import Store


def _request(stage: str = "program", text: str = "Подай мне деталь.") -> StageRequest:
    return StageRequest(
        stage=stage,
        messages=[
            Message(role="system", content="system context"),
            Message(role="user", content=text),
        ],
    )


def _profile(
    name: str,
    *,
    driver: str = "openai_compatible",
    billing: str = "local",
    pricing: dict | None = None,
    auth: str = "none",
    api_key_env: str | None = None,
    base_url: str = "http://127.0.0.1:8000/v1",
    concurrency: int = 1,
    rpm: int | None = None,
    tpm: int | None = None,
    **updates,
) -> Profile:
    data = {
        "name": name,
        "driver": driver,
        "model": f"{name}-model",
        "auth": auth,
        "billing": billing,
        "base_url": base_url,
        "concurrency": concurrency,
        "rpm": rpm,
        "tpm": tpm,
    }
    if pricing is not None:
        data["usd_per_million"] = pricing
    elif billing == "local":
        data["usd_per_million"] = {"input": 0, "output": 0}
    if api_key_env is not None:
        data["api_key_env"] = api_key_env
    data.update(updates)
    return Profile.model_validate(data)


def _config(
    *,
    providers: dict[str, Profile],
    routes: dict[str, list[str]] | None = None,
    allow_metered_fallback: bool = False,
    budget: dict | None = None,
) -> Config:
    stages = ("task", "task_check", "program", "rationale", "rationale_check")
    raw = {
        "seed": 42,
        "target_cases": 1,
        "max_candidates": 1,
        "providers": {k: v.model_dump(mode="python") for k, v in providers.items()},
        "routes": {
            stage: (routes or {}).get(stage, [next(iter(providers))])
            for stage in stages
        },
        "allow_metered_fallback": allow_metered_fallback,
        "budget": budget
        or {
            "max_attempts_per_stage": 3,
            "max_output_per_call": 100,
            "max_input_per_call": 10000,
            "max_usd": 10,
            "max_total_tokens": 100000,
            "retry_backoff_seconds": 0.0,
            "request_timeout_seconds": 5.0,
        },
    }
    return Config.model_validate(raw)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


class FakeProvider(ProviderRunnable):
    def __init__(self, profile: Profile, behavior):
        self.profile = profile
        self.behavior = behavior
        self.calls: list[StageRequest] = []

    async def ainvoke(self, request: StageRequest, config=None, **kwargs) -> ProviderResult:
        self.calls.append(request)
        result = self.behavior(self.profile, request, len(self.calls))
        if asyncio.iscoroutine(result):
            result = await result
        return result


def _ok_result(profile: Profile, *, input_tokens: int = 10, output_tokens: int = 5, cost=None):
    usage = TokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
    )
    if cost is None and profile.billing == "metered" and profile.usd_per_million:
        cost = (
            Decimal(input_tokens) * Decimal(str(profile.usd_per_million.input))
            + Decimal(output_tokens) * Decimal(str(profile.usd_per_million.output))
        ) / Decimal(1_000_000)
    return ProviderResult(
        text='{"version":"sg-1","status":"clarification_required","question":"?","missing":["x"]}',
        provider=profile.driver,
        model=profile.model,
        profile=profile.name or "",
        request_id="req-1",
        usage=usage,
        latency_ms=1.0,
        auth_source="local",
        cost_usd=cost,
    )


def test_reserve_race_for_last_budget_allows_one_call_and_waits_then_stops(tmp_path: Path):

    async def run():
        # One request upper bound fits exactly into the token budget.
        profile = _profile("local", billing="local")
        probe_cfg = _config(providers={"local": profile})
        req = _request()
        initial_estimate = estimate_request(req, profile, probe_cfg.budget)
        cfg = _config(
            providers={"local": profile},
            budget={
                "max_attempts_per_stage": 2,
                "max_output_per_call": 100,
                "max_input_per_call": 10000,
                "max_usd": 1,
                "max_total_tokens": initial_estimate.total_tokens,
                "retry_backoff_seconds": 0,
                "request_timeout_seconds": 5,
            },
        )
        manager = BudgetManager(cfg)
        estimate = estimate_request(req, profile, cfg.budget)
        assert estimate.total_tokens == cfg.budget.max_total_tokens
        started = asyncio.Event()
        release = asyncio.Event()

        async def full_usage(profile, request, n):
            started.set()
            await release.wait()
            return _ok_result(
                profile,
                input_tokens=estimate.input_tokens,
                output_tokens=estimate.output_tokens,
            )

        provider = FakeProvider(profile, full_usage)
        coordinator = DispatchCoordinator(
            cfg,
            provider_factory=lambda p: provider,
            budget_manager=manager,
            sleep=asyncio.sleep,
        )
        task1 = asyncio.create_task(
            coordinator.invoke_stage("case1", req, route=["local"])
        )
        await started.wait()
        other_provider = FakeProvider(profile, lambda p, r, n: _ok_result(p))
        coordinator2 = DispatchCoordinator(
            cfg,
            provider_factory=lambda p: other_provider,
            budget_manager=manager,
            sleep=asyncio.sleep,
        )
        task2 = asyncio.create_task(
            coordinator2.invoke_stage("case2", req, route=["local"])
        )
        await asyncio.sleep(0.05)
        release.set()
        result1 = await task1
        assert result1.profile == "local"
        with pytest.raises(ProviderError) as err:
            await task2
        assert err.value.error_class in {"budget_exhausted", "budget_insufficient"}
        assert other_provider.calls == []

    asyncio.run(run())


def test_429_retry_after_and_backoff_respected_and_shared_attempt_limit():
    async def run():
        clock = _FakeClock()
        profile = _profile("local", billing="local", rpm=10)
        cfg = _config(
            providers={"local": profile},
            budget={
                "max_attempts_per_stage": 3,
                "max_output_per_call": 100,
                "max_input_per_call": 10000,
                "max_usd": 10,
                "max_total_tokens": 100000,
                "retry_backoff_seconds": 1.0,
                "request_timeout_seconds": 5,
            },
        )
        attempts = 0

        def behavior(profile, request, n):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ProviderError(
                    "rate_limit",
                    "slow down",
                    status=429,
                    retry_after=7.0,
                )
            if attempts == 2:
                raise ProviderError("rate_limit", "slow down", status=429)
            return _ok_result(profile)

        provider = FakeProvider(profile, behavior)
        coordinator = DispatchCoordinator(
            cfg,
            provider_factory=lambda p: provider,
            clock=clock,
            sleep=clock.sleep,
        )
        result = await coordinator.invoke_stage("case", _request())
        assert result.profile == "local"
        assert attempts == 3
        assert clock.sleeps[0] == pytest.approx(7.0)
        # Exponential backoff for the second 429 without Retry-After.
        assert clock.sleeps[1] == pytest.approx(2.0)

        # Attempt limit is shared across all routes and stops after 3 total.
        calls = []

        def always_429(profile, request, n):
            calls.append(profile.name)
            raise ProviderError("rate_limit", "42", status=429, retry_after=1.0)

        p1 = _profile("local", billing="local")
        p2 = _profile(
            "remote",
            billing="metered",
            driver="openai",
            auth="api_key_env",
            api_key_env="TEST_KEY",
            base_url="https://example.com/v1",
            pricing={"input": 1, "output": 1},
        )
        cfg2 = _config(
            providers={"local": p1, "remote": p2},
            routes={"program": ["local", "remote"]},
            allow_metered_fallback=True,
            budget={
                "max_attempts_per_stage": 3,
                "max_output_per_call": 100,
                "max_input_per_call": 10000,
                "max_usd": 10,
                "max_total_tokens": 100000,
                "retry_backoff_seconds": 0.0,
                "request_timeout_seconds": 5,
            },
        )
        providers = {
            "local": FakeProvider(p1, always_429),
            "remote": FakeProvider(p2, always_429),
        }
        coord2 = DispatchCoordinator(
            cfg2,
            provider_factory=lambda p: providers[p.name],
            clock=clock,
            sleep=clock.sleep,
        )
        with pytest.raises(ProviderError) as err:
            await coord2.invoke_stage("case2", _request())
        assert err.value.error_class == "rate_limit"
        assert len(calls) == 3

    asyncio.run(run())


def test_timeout_after_send_is_uncertain_no_auto_retry(tmp_path: Path):
    async def run():
        profile = _profile("local", billing="local")
        cfg = _config(
            providers={"local": profile},
            budget={
                "max_attempts_per_stage": 3,
                "max_output_per_call": 100,
                "max_input_per_call": 10000,
                "max_usd": 10,
                "max_total_tokens": 100000,
                "retry_backoff_seconds": 0.0,
                "request_timeout_seconds": 0.05,
            },
        )
        store = Store(tmp_path / "runs.sqlite3")
        provider = FakeProvider(
            profile,
            lambda p, r, n: (_ for _ in ()).throw(ProviderError("timeout", "timed out")),
        )
        try:
            coord = DispatchCoordinator(
                cfg,
                provider_factory=lambda p: provider,
                store=store,
                run_id="run-timeout",
                sleep=asyncio.sleep,
            )
            store.create_or_verify_run(
                "run-timeout",
                fingerprint="fp",
                config_json=cfg.config_json(),
                seed=cfg.seed,
                catalog_hash="c",
                template_hash="t",
            )
            with pytest.raises(ProviderError) as err:
                await coord.invoke_stage("case-x", _request())
            assert err.value.error_class == "uncertain"
            assert len(provider.calls) == 1
            attempts = store.attempts_for_run("run-timeout")
            assert len(attempts) == 1
            assert attempts[0]["status"] == "uncertain"
            reservations = store.reservations_for_run("run-timeout")
            assert len(reservations) == 1
            assert reservations[0]["status"] == "uncertain"
            # Reserve is retained (not silently released as free).
            assert manager_reserved(coord) > 0
            # A repeated stage call must not auto-send another paid request.
            with pytest.raises(ProviderError) as err2:
                await coord.invoke_stage("case-x", _request())
            assert err2.value.error_class in {"uncertain", "uncertain_attempt"}
            assert len(provider.calls) == 1
        finally:
            store.close()

    def manager_reserved(coord):
        manager = coord.budget_manager
        return sum(
            r.reserved_usd or Decimal(0)
            for r in manager.reservations.values()
            if r.status in {"reserved", "sent", "uncertain"}
        ) + sum(
            r.reserved_tokens
            for r in manager.reservations.values()
            if r.status in {"reserved", "sent", "uncertain"}
        )

    asyncio.run(run())


def test_tpm_and_rpm_are_sliding_minute_limits_on_virtual_clock():
    async def run():
        clock = _FakeClock()
        profile = _profile("local", billing="local", rpm=2, tpm=1000, concurrency=4)
        cfg = _config(providers={"local": profile})
        limiter = RateLimiter(cfg, clock=clock, sleep=clock.sleep)
        request = _request()
        estimate = estimate_request(request, profile, cfg.budget)
        assert estimate.total_tokens <= 500
        lease1 = await limiter.acquire("local", estimate.total_tokens)
        lease2 = await limiter.acquire("local", estimate.total_tokens)
        assert clock.sleeps == []
        # Third request in the same minute waits until the first expires.
        also_long = asyncio.create_task(limiter.acquire("local", estimate.total_tokens))
        await asyncio.sleep(0.01)
        assert clock.sleeps and clock.sleeps[-1] == pytest.approx(60.0)
        lease3 = await also_long
        assert clock.now == pytest.approx(60.0)
        await lease1.release()
        await lease2.release()
        await lease3.release()

        # TPM exhaustion: token bound > TPM cannot be sent at all.
        tight = _profile("tiny", billing="local", tpm=5)
        cfg2 = _config(providers={"tiny": tight})
        limiter2 = RateLimiter(cfg2, clock=clock, sleep=clock.sleep)
        with pytest.raises(ProviderError) as err:
            await limiter2.acquire("tiny", 100)
        assert "tpm" in err.value.error_class or "rate" in err.value.error_class

    asyncio.run(run())


def test_external_fallback_disabled_by_default_and_explicit_paid_fallback():
    async def run():
        local = _profile("local", billing="local")
        remote = _profile(
            "remote",
            driver="openai",
            auth="api_key_env",
            api_key_env="TEST_KEY",
            billing="metered",
            base_url="https://example.com/v1",
            pricing={"input": 1, "output": 4},
        )
        cfg_denied = _config(
            providers={"local": local, "remote": remote},
            routes={"program": ["local", "remote"]},
            allow_metered_fallback=False,
        )
        providers = {
            "local": FakeProvider(
                local,
                lambda p, r, n: (_ for _ in ()).throw(
                    ProviderError("connection", "local server unavailable")
                ),
            ),
            "remote": FakeProvider(remote, lambda p, r, n: _ok_result(p)),
        }
        coord = DispatchCoordinator(
            cfg_denied,
            env={"TEST_KEY": "sk-secret-must-not-leak"},
            provider_factory=lambda p: providers[p.name],
            sleep=asyncio.sleep,
        )
        with pytest.raises(ProviderError) as err:
            await coord.invoke_stage("c1", _request())
        assert err.value.error_class == "connection"
        assert providers["remote"].calls == []

        cfg_allowed = _config(
            providers={"local": local, "remote": remote},
            routes={"program": ["local", "remote"]},
            allow_metered_fallback=True,
        )
        providers["local"] = FakeProvider(
            local,
            lambda p, r, n: (_ for _ in ()).throw(
                ProviderError("connection", "local server unavailable")
            ),
        )
        providers["remote"] = FakeProvider(remote, lambda p, r, n: _ok_result(p))
        coord2 = DispatchCoordinator(
            cfg_allowed,
            env={"TEST_KEY": "sk-secret-must-not-leak"},
            provider_factory=lambda p: providers[p.name],
            sleep=asyncio.sleep,
        )
        result = await coord2.invoke_stage("c2", _request())
        assert result.profile == "remote"
        assert len(providers["remote"].calls) == 1

        # Profile listed in route is not enough when allow flag is true but
        # tariff/bound is missing: no paid request may leave.
        raw_remote = remote.model_dump(mode="python")
        raw_remote.pop("usd_per_million")
        no_tariff = Profile.model_validate(raw_remote)
        cfg_no_tariff = _config(
            providers={"local": local, "remote": no_tariff},
            routes={"program": ["local", "remote"]},
            allow_metered_fallback=True,
        )
        local_provider = FakeProvider(
            local,
            lambda p, r, n: (_ for _ in ()).throw(
                ProviderError("connection", "down")
            ),
        )
        remote_provider = FakeProvider(no_tariff, lambda p, r, n: _ok_result(p))
        coord3 = DispatchCoordinator(
            cfg_no_tariff,
            env={"TEST_KEY": "sk-secret-must-not-leak"},
            provider_factory=lambda p: {"local": local_provider, "remote": remote_provider}[p.name],
            sleep=asyncio.sleep,
        )
        with pytest.raises(ProviderError) as err3:
            await coord3.invoke_stage("c3", _request())
        assert "cost" in err3.value.error_class or "tariff" in err3.value.error_class
        assert remote_provider.calls == []

    asyncio.run(run())


def test_subscription_exhaustion_unknown_cost_and_implicit_cli_go_transitions():
    async def run():
        go = _profile(
            "go",
            driver="openai_compatible",
            auth="api_key_env",
            api_key_env="GO_KEY",
            billing="subscription",
            base_url="https://opencode.ai/inference/go/openai/v1",
            overage_disabled_confirmed=True,
        )
        zen = _profile(
            "zen",
            driver="openai_compatible",
            auth="api_key_env",
            api_key_env="ZEN_KEY",
            billing="metered",
            base_url="https://opencode.ai/inference/openai/v1",
            pricing={"input": 1, "output": 2},
        )
        cli = _profile(
            "chatgpt",
            driver="codex_cli",
            auth="cli_login",
            billing="subscription",
            base_url="http://127.0.0.1:8000/v1",
            executable="/bin/true",
        )
        # No implicit Go -> Console even though Console is in route.
        cfg = _config(
            providers={"go": go, "zen": zen},
            routes={"program": ["go", "zen"]},
            allow_metered_fallback=False,
        )
        providers = {
            "go": FakeProvider(
                go,
                lambda p, r, n: (_ for _ in ()).throw(
                    ProviderError("quota_exhausted", "subscription quota exhausted")
                ),
            ),
            "zen": FakeProvider(zen, lambda p, r, n: _ok_result(p)),
        }
        coord = DispatchCoordinator(
            cfg,
            env={"GO_KEY": "secret-go", "ZEN_KEY": "secret-zen"},
            provider_factory=lambda p: providers[p.name],
            sleep=asyncio.sleep,
        )
        with pytest.raises(ProviderError) as err:
            await coord.invoke_stage("c1", _request())
        assert "quota" in err.value.error_class or "subscription" in err.value.error_class
        assert providers["zen"].calls == []
        # Subscription success with unknown price records cost None, not 0.
        providers["go"] = FakeProvider(go, lambda p, r, n: _ok_result(p, cost=None))
        coord_ok = DispatchCoordinator(
            cfg,
            env={"GO_KEY": "secret-go", "ZEN_KEY": "secret-zen"},
            provider_factory=lambda p: providers[p.name],
            sleep=asyncio.sleep,
        )
        res = await coord_ok.invoke_stage("c2", _request())
        assert res.cost_usd is None

        # Implicit CLI -> API fallback is forbidden by default.
        api = _profile(
            "api",
            driver="openai",
            auth="api_key_env",
            api_key_env="API_KEY",
            billing="metered",
            base_url="https://example.com/v1",
            pricing={"input": 1, "output": 2},
        )
        cfg_cli = _config(
            providers={"chatgpt": cli, "api": api},
            routes={"program": ["chatgpt", "api"]},
            allow_metered_fallback=False,
        )
        cli_provider = FakeProvider(
            cli,
            lambda p, r, n: (_ for _ in ()).throw(
                ProviderError("connection", "cli failed")
            ),
        )
        api_provider = FakeProvider(api, lambda p, r, n: _ok_result(p))
        coord_cli = DispatchCoordinator(
            cfg_cli,
            env={"API_KEY": "sk-secret"},
            provider_factory=lambda p: {"chatgpt": cli_provider, "api": api_provider}[p.name],
            sleep=asyncio.sleep,
        )
        with pytest.raises(ProviderError):
            await coord_cli.invoke_stage("c3", _request())
        assert api_provider.calls == []

    asyncio.run(run())


def test_paid_call_requires_explicit_tariff_and_bounds_and_no_secrets_logged(
    caplog: pytest.LogCaptureFixture,
):
    async def run():
        metered = _profile(
            "remote",
            driver="openai",
            auth="api_key_env",
            api_key_env="REMOTE_KEY",
            billing="metered",
            base_url="https://example.com/v1",
            pricing=None,
        )
        cfg = _config(providers={"remote": metered})
        provider = FakeProvider(metered, lambda p, r, n: _ok_result(p))
        coord = DispatchCoordinator(
            cfg,
            env={"REMOTE_KEY": "sk-super-secret-token-12345"},
            provider_factory=lambda p: provider,
            sleep=asyncio.sleep,
        )
        with pytest.raises(ProviderError) as err:
            await coord.invoke_stage("c1", _request())
        assert err.value.error_class == "unknown_cost"
        assert provider.calls == []
        assert "sk-super-secret" not in str(err.value)
        assert "sk-super-secret" not in json.dumps(err.value.message)

        # Missing output bound also forbids a paid call.
        priced = _profile(
            "remote",
            driver="openai",
            auth="api_key_env",
            api_key_env="REMOTE_KEY",
            billing="metered",
            base_url="https://example.com/v1",
            pricing={"input": 1, "output": 2},
        )
        cfg2 = _config(
            providers={"remote": priced},
            budget={
                "max_attempts_per_stage": 2,
                "max_input_per_call": 10000,
                "max_output_per_call": None,
                "max_usd": 10,
                "max_total_tokens": 100000,
                "retry_backoff_seconds": 0,
                "request_timeout_seconds": 5,
            },
        )
        p2 = FakeProvider(priced, lambda p, r, n: _ok_result(p))
        coord2 = DispatchCoordinator(
            cfg2,
            env={"REMOTE_KEY": "sk-super-secret-token-12345"},
            provider_factory=lambda p: p2,
            sleep=asyncio.sleep,
        )
        with pytest.raises(ProviderError) as err2:
            await coord2.invoke_stage("c2", _request())
        assert err2.value.error_class in {"missing_output_bound", "unknown_cost"}
        assert p2.calls == []

    asyncio.run(run())
    assert "sk-super-secret" not in caplog.text


def test_usage_reconciliation_and_estimate_when_usage_missing(tmp_path: Path):
    async def run():
        priced = _profile(
            "remote",
            driver="openai",
            auth="api_key_env",
            api_key_env="REMOTE_KEY",
            billing="metered",
            base_url="https://example.com/v1",
            pricing={"input": 1, "output": 4},
        )
        cfg = _config(
            providers={"remote": priced},
            budget={
                "max_attempts_per_stage": 2,
                "max_output_per_call": 100,
                "max_input_per_call": 10000,
                "max_usd": 1,
                "max_total_tokens": 100000,
                "retry_backoff_seconds": 0,
                "request_timeout_seconds": 5,
            },
        )
        store = Store(tmp_path / "r.db")
        try:
            store.create_or_verify_run(
                "r1",
                fingerprint="fp",
                config_json=cfg.config_json(),
                seed=1,
                catalog_hash="c",
                template_hash="t",
            )
            provider = FakeProvider(priced, lambda p, r, n: _ok_result(p))
            coord = DispatchCoordinator(
                cfg,
                env={"REMOTE_KEY": "secret"},
                provider_factory=lambda p: provider,
                store=store,
                run_id="r1",
                sleep=asyncio.sleep,
            )
            await coord.invoke_stage("case1", _request())
            reservations = store.reservations_for_run("r1")
            assert len(reservations) == 1
            row = reservations[0]
            assert row["status"] == "reconciled"
            assert row["estimate"] == 0
            expected_cost = (
                Decimal(10) * Decimal(1) + Decimal(5) * Decimal(4)
            ) / Decimal(1_000_000)
            assert Decimal(row["actual_usd"]) == expected_cost
            assert int(row["actual_tokens"]) == 15

            # No usage reported: charge the reserved upper bound and mark it
            # explicitly as an estimate, never silently free.
            no_usage = FakeProvider(
                priced,
                lambda p, r, n: ProviderResult(
                    text="ok",
                    provider=p.driver,
                    model=p.model,
                    profile=p.name or "",
                    usage=TokenUsage(),
                    cost_usd=None,
                ),
            )
            coord2 = DispatchCoordinator(
                cfg,
                env={"REMOTE_KEY": "secret"},
                provider_factory=lambda p: no_usage,
                store=store,
                run_id="r1",
                sleep=asyncio.sleep,
            )
            await coord2.invoke_stage("case2", _request())
            rows = store.reservations_for_run("r1")
            estimate_row = next(r for r in rows if r["case_id"] == "case2")
            assert estimate_row["estimate"] == 1
            assert Decimal(estimate_row["actual_usd"]) == Decimal(
                estimate_row["reserved_usd"]
            )
            assert int(estimate_row["actual_tokens"]) == int(
                estimate_row["reserved_tokens"]
            )
        finally:
            store.close()

    asyncio.run(run())


def test_continue_without_tariff_change_rejects_changed_tariff(tmp_path: Path):
    async def run():
        priced = _profile(
            "remote",
            driver="openai",
            auth="api_key_env",
            api_key_env="REMOTE_KEY",
            billing="metered",
            base_url="https://example.com/v1",
            pricing={"input": 1, "output": 2},
        )
        cfg = _config(providers={"remote": priced})
        store = Store(tmp_path / "tariff.sqlite3")
        try:
            store.create_or_verify_run(
                "tariff-run",
                fingerprint="fp",
                config_json=cfg.config_json(),
                seed=1,
                catalog_hash="c",
                template_hash="t",
            )
            changed = _profile(
                "remote",
                driver="openai",
                auth="api_key_env",
                api_key_env="REMOTE_KEY",
                billing="metered",
                base_url="https://example.com/v1",
                pricing={"input": 5, "output": 9},
            )
            cfg_changed = _config(providers={"remote": changed})
            provider = FakeProvider(changed, lambda p, r, n: _ok_result(p))
            coord = DispatchCoordinator(
                cfg_changed,
                env={"REMOTE_KEY": "secret"},
                provider_factory=lambda p: provider,
                store=store,
                run_id="tariff-run",
                sleep=asyncio.sleep,
            )
            with pytest.raises(ProviderError) as err:
                await coord.invoke_stage("case", _request())
            assert err.value.error_class == "tariff_changed"
            assert provider.calls == []
        finally:
            store.close()

    asyncio.run(run())
