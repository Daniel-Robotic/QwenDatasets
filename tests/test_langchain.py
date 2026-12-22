from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from qwen_sg.llm.api import ApiProviderRunnable, build_api_provider
from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    StageRequest,
    TokenUsage,
)
from qwen_sg.models import Message
from qwen_sg.providers import Profile, build_provider, profile_status


def _req(stage: str, tag: str = "a") -> StageRequest:
    return StageRequest(
        stage=stage,
        messages=[
            Message(role="system", content=f"system-{stage}-{tag}"),
            Message(role="user", content=f"user-{stage}-{tag}"),
        ],
    )


def _profiles() -> dict[str, tuple[Profile, str, str]]:
    pricing = {"input": 1, "output": 2}
    return {
        "openai": (
            Profile(
                name="openai_api",
                driver="openai",
                model="gpt-test",
                auth="api_key_env",
                api_key_env="TEST_OPENAI_KEY",
                billing="metered",
                usd_per_million=pricing,
            ),
            "TEST_OPENAI_KEY",
            "ChatOpenAI",
        ),
        "anthropic": (
            Profile(
                name="anthropic_api",
                driver="anthropic",
                model="claude-test",
                auth="api_key_env",
                api_key_env="TEST_ANTHROPIC_KEY",
                billing="metered",
                usd_per_million=pricing,
            ),
            "TEST_ANTHROPIC_KEY",
            "ChatAnthropic",
        ),
        "google": (
            Profile(
                name="gemini_api",
                driver="google_genai",
                model="gemini-test",
                auth="api_key_env",
                api_key_env="TEST_GEMINI_KEY",
                billing="metered",
                usd_per_million=pricing,
            ),
            "TEST_GEMINI_KEY",
            "ChatGoogleGenerativeAI",
        ),
        "local": (
            Profile(
                name="local",
                driver="openai_compatible",
                model="local-teacher",
                auth="none",
                billing="local",
                base_url="http://127.0.0.1:8000/v1",
                usd_per_million={"input": 0, "output": 0},
            ),
            "",
            "ChatOpenAI",
        ),
        "go": (
            Profile(
                name="go",
                driver="openai_compatible",
                model="go-teacher",
                auth="api_key_env",
                api_key_env="TEST_GO_KEY",
                billing="subscription",
                base_url="https://opencode.ai/inference/go/openai/v1",
                overage_disabled_confirmed=True,
            ),
            "TEST_GO_KEY",
            "ChatOpenAI",
        ),
        "console": (
            Profile(
                name="zen",
                driver="openai_compatible",
                model="console-teacher",
                auth="api_key_env",
                api_key_env="TEST_ZEN_KEY",
                billing="metered",
                base_url="https://opencode.ai/inference/openai/v1",
                usd_per_million=pricing,
            ),
            "TEST_ZEN_KEY",
            "ChatOpenAI",
        ),
    }


def test_api_providers_use_langchain_classes_without_sdk_retries() -> None:
    for key, (profile, env_name, expected_class) in _profiles().items():
        env = {env_name: f"fixture-secret-{key}"} if env_name else {
            "OPENAI_API_KEY": "sk-must-not-be-used-for-local"
        }
        provider = build_provider(profile, env=env)
        assert isinstance(provider, Runnable)
        assert isinstance(provider, ApiProviderRunnable)
        assert type(provider.chat_model).__name__ == expected_class
        assert provider.chat_model.max_retries == 0
        if key == "local":
            assert (
                provider.chat_model.openai_api_key.get_secret_value()
                == "local-no-key"
            )
            assert provider.auth_source == "local"
        elif key == "anthropic":
            assert (
                provider.chat_model.anthropic_api_key.get_secret_value()
                == "fixture-secret-anthropic"
            )
        elif key == "google":
            assert (
                provider.chat_model.google_api_key.get_secret_value()
                == "fixture-secret-google"
            )
        elif key in {"openai", "go", "console"}:
            assert (
                provider.chat_model.openai_api_key.get_secret_value()
                == f"fixture-secret-{key}"
            )


def test_no_implicit_key_and_profile_checks() -> None:
    missing = Profile(
        driver="anthropic",
        model="claude-test",
        auth="api_key_env",
        api_key_env="TEST_ANTHROPIC_KEY",
        billing="metered",
        usd_per_million={"input": 1, "output": 2},
    )
    provider = build_provider(missing, env={"OPENAI_API_KEY": "sk-other-provider"})
    with pytest.raises(ProviderError) as err:
        asyncio.run(provider.ainvoke(_req("program")))
    assert err.value.error_class == "auth_required"
    assert "OPENAI_API_KEY" not in err.value.message

    metered_no_price = Profile(
        driver="openai",
        model="gpt-test",
        auth="api_key_env",
        api_key_env="TEST_OPENAI_KEY",
        billing="metered",
    )
    assert profile_status(metered_no_price, env={"TEST_OPENAI_KEY": "x"}).status == "unsupported"
    assert (
        profile_status(metered_no_price, env={"TEST_OPENAI_KEY": "x"}).reason
        == "metered_billing_without_tariff"
    )

    go_unconfirmed = Profile(
        driver="openai_compatible",
        model="go",
        auth="api_key_env",
        api_key_env="TEST_GO_KEY",
        billing="subscription",
        base_url="https://opencode.ai/inference/go/openai/v1",
        overage_disabled_confirmed=False,
    )
    check = profile_status(go_unconfirmed, env={"TEST_GO_KEY": "x"})
    assert check.status == "unsupported"
    assert check.reason == "overage_not_disabled"

    local_remote = Profile(
        driver="openai_compatible",
        model="m",
        auth="none",
        billing="local",
        base_url="https://example.com/v1",
    )
    assert profile_status(local_remote).status == "unsupported"

    local = Profile(
        driver="openai_compatible",
        model="m",
        auth="none",
        billing="local",
        base_url="http://127.0.0.1:8000/v1",
    )
    assert profile_status(local).status == "configured"
    auth_missing = profile_status(missing, env={"OPENAI_API_KEY": "x"})
    assert auth_missing.status == "auth_required"
    assert "TEST_ANTHROPIC_KEY" in (auth_missing.login_hint or "")
    assert profile_status(
        Profile(driver="offline", model="fixture", auth="none", billing="local")
    ).status == "configured"


def test_five_stage_routes_and_message_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    async def fake_ainvoke(self, messages, config=None, **kwargs):
        calls.append({"messages": messages, "config": config})
        index = len(calls)
        return AIMessage(
            content=f"final-{index}",
            usage_metadata={
                "input_tokens": 3,
                "output_tokens": 4,
                "total_tokens": 7,
            },
            response_metadata={"id": f"req-{index}", "model_name": "actual-model"},
            additional_kwargs={"reasoning_content": "hidden-chain-of-thought"},
            id=f"resp-{index}",
        )

    for cls in (ChatOpenAI, ChatAnthropic, ChatGoogleGenerativeAI):
        monkeypatch.setattr(cls, "ainvoke", fake_ainvoke)

    profiles = _profiles()
    env = {
        "TEST_OPENAI_KEY": "secret-openai",
        "TEST_ANTHROPIC_KEY": "secret-anthropic",
        "TEST_GEMINI_KEY": "secret-google",
        "TEST_GO_KEY": "secret-go",
        "TEST_ZEN_KEY": "secret-zen",
    }
    for name in ("openai", "anthropic", "google", "local", "go", "console"):
        profile, env_name, _ = profiles[name]
        provider = build_provider(profile, env=env)
        assert isinstance(provider, Runnable)
        calls.clear()
        for index, stage in enumerate(
            ("task", "task_check", "program", "rationale", "rationale_check"), 1
        ):
            request = StageRequest(
                stage=stage,
                messages=[
                    Message(role="system", content=f"system-{name}-{stage}"),
                    Message(role="user", content=f"user-{name}-{stage}"),
                ],
            )
            result = asyncio.run(provider.ainvoke(request))
            assert isinstance(result, ProviderResult)
            assert result.text == f"final-{index}"
            assert result.model == "actual-model"
            assert result.provider == profile.driver
            assert result.request_id == f"req-{index}"
            assert result.usage == TokenUsage(
                input_tokens=3, output_tokens=4, total_tokens=7
            )
            assert result.auth_source == (
                f"env:{env_name}" if env_name else "local"
            )
            assert "hidden-chain-of-thought" not in result.model_dump_json()
            if profile.billing == "metered":
                expected = (
                    Decimal(3) * Decimal(1) + Decimal(4) * Decimal(2)
                ) / Decimal(1_000_000)
                assert result.cost_usd == expected
            elif profile.billing == "subscription":
                assert result.cost_usd is None
        assert len(calls) == 5
        for index, call in enumerate(calls, 1):
            messages = call["messages"]
            assert len(messages) == 2
            assert isinstance(messages[0], SystemMessage)
            assert isinstance(messages[1], HumanMessage)
            assert not isinstance(messages[-1], AIMessage)
            assert messages[0].content.startswith("system-")
            assert messages[1].content.startswith("user-")
            assert call["config"]["callbacks"] == []
            assert call["config"]["tags"] == []
            assert call["config"]["metadata"] == {}
            assert "secret-" not in json.dumps(call["config"], default=str)


def test_tool_call_and_hidden_reasoning_blocks_are_rejected() -> None:
    from qwen_sg.llm.base import extract_response_text

    response = AIMessage(
        content=[
            {"type": "reasoning", "text": "private reasoning"},
            {"type": "text", "text": "visible"},
        ],
        additional_kwargs={"reasoning_content": "private reasoning"},
    )
    assert extract_response_text(response) == "visible"
    with pytest.raises(ProviderError) as err:
        extract_response_text(
            AIMessage(content="x", tool_calls=[{"name": "shell", "args": {}, "id": "1"}])
        )
    assert err.value.error_class == "tool_use"
    with pytest.raises(ProviderError) as err2:
        extract_response_text(AIMessage(content=[]))
    assert err2.value.error_class == "invalid_response"


@pytest.mark.parametrize(
    ("kind", "expected_class", "calls"),
    [("401", "auth", 1), ("429", "rate_limit", 1), ("timeout", "timeout", 1)],
)
def test_api_errors_normalized_without_secret_or_sdk_retry(
    kind: str, expected_class: str, calls: int
) -> None:
    profile = Profile(
        name="local",
        driver="openai_compatible",
        model="local-teacher",
        auth="none",
        billing="local",
        base_url="http://127.0.0.1:9999/v1",
        timeout_seconds=0.05,
        usd_per_million={"input": 0, "output": 0},
    )
    count = 0
    secret = "sk-fixture-secret-999"

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal count
        count += 1
        if kind == "401":
            return httpx.Response(
                401, json={"error": {"message": f"bad key {secret}"}}
            )
        if kind == "429":
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                json={"error": {"message": f"limit {secret}"}},
            )
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = build_api_provider(profile, async_http_client=client)
            await provider.ainvoke(_req("program"))

    with pytest.raises(ProviderError) as err:
        asyncio.run(run())
    assert err.value.error_class == expected_class
    assert count == calls
    assert secret not in err.value.message
