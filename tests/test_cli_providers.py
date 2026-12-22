from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from qwen_sg.llm.base import ProviderError, StageRequest
from qwen_sg.llm.cli import build_cli_provider
from qwen_sg.models import Message
from qwen_sg.providers import Profile, build_provider, profile_status

ROOT = Path(__file__).resolve().parents[1]

_CLI_SPECS = {
    "codex_cli": {
        "exe": "codex",
        "version": "codex-cli 0.50.0",
        "help": "Usage: codex exec --json --ephemeral --sandbox read-only --model MODEL --skip-git-repo-check",
    },
    "claude_cli": {
        "exe": "claude",
        "version": "1.2.3 (Claude Code)",
        "help": "-p --print --output-format json --tools --no-session-persistence --model MODEL",
    },
    "gemini_cli": {
        "exe": "gemini",
        "version": "0.10.0",
        "help": "-p --prompt --output-format json --model MODEL",
    },
}

_SCRIPT_TEMPLATE = '''#!/usr/bin/env python3
import json, os, subprocess, sys, time
INFO = {info!r}
VERSION = {version!r}
HELP = {help_text!r}
MODE = {mode!r}
args = sys.argv[1:]
if "--version" in args:
    print(VERSION)
    sys.exit(0)
if "--help" in args:
    print(HELP)
    sys.exit(0)
prompt = None
if not sys.stdin.isatty():
    try:
        prompt = sys.stdin.read()
    except Exception:
        prompt = None
if not prompt and "-p" in args:
    idx = args.index("-p")
    prompt = args[idx + 1] if idx + 1 < len(args) else None
record = {{"argv": args, "cwd": os.getcwd(), "env": dict(os.environ), "prompt": prompt}}
with open(INFO, "a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\\n")
if MODE == "codex_ok":
    print(json.dumps({{"type": "thread.started", "thread_id": "t"}}), flush=True)
    print("diagnostic line without json", flush=True)
    print(json.dumps({{"type": "item.completed", "item": {{"type": "reasoning", "text": "HIDDEN-REASONING"}}}}), flush=True)
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "финальный ответ"}}}}), flush=True)
    print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 11, "output_tokens": 5}}}}), flush=True)
    print("stderr diagnostic", file=sys.stderr)
elif MODE == "claude_ok":
    print("stderr diagnostic", file=sys.stderr)
    print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "result": "финальный ответ", "usage": {{"input_tokens": 9, "output_tokens": 4}}, "session_id": "sess-1"}}))
elif MODE == "gemini_ok":
    print("stderr diagnostic", file=sys.stderr)
    print(json.dumps({{"response": "финальный ответ", "stats": {{"input_tokens": 7, "output_tokens": 3}}, "session_id": "gem-1"}}))
elif MODE == "codex_tool":
    print(json.dumps({{"type": "item.completed", "item": {{"type": "command_execution", "command": "ls"}}}}))
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "late"}}}}))
elif MODE == "codex_multiple":
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "one"}}}}))
    print(json.dumps({{"type": "item.completed", "item": {{"type": "agent_message", "text": "two"}}}}))
elif MODE == "codex_empty":
    print(json.dumps({{"type": "thread.started"}}))
elif MODE == "claude_error":
    print(json.dumps({{"type": "result", "subtype": "error", "is_error": True, "result": "please log in"}}))
elif MODE == "claude_badjson":
    print("not json at all")
elif MODE == "auth_fail":
    print("Please log in first", file=sys.stderr)
    sys.exit(1)
elif MODE == "timeout":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    with open(INFO + ".pids", "w", encoding="utf-8") as f:
        f.write(str(child.pid))
    time.sleep(30)
'''


def _make_fake(
    tmp_path: Path,
    driver: str,
    mode: str,
    *,
    version: str | None = None,
    help_text: str | None = None,
) -> Path:
    spec = _CLI_SPECS[driver]
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir(exist_ok=True)
    info = tmp_path / f"{driver}_{mode}.jsonl"
    exe = bin_dir / spec["exe"]
    script = _SCRIPT_TEMPLATE.format(
        info=str(info),
        version=version or spec["version"],
        help_text=help_text or spec["help"],
        mode=mode,
    )
    exe.write_text(script, encoding="utf-8")
    exe.chmod(0o755)
    return exe


def _env(tmp_path: Path, bin_dir: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "OPENAI_API_KEY": "sk-openai-must-not-leak",
        "ANTHROPIC_API_KEY": "sk-anthropic-must-not-leak",
        "GEMINI_API_KEY": "sk-gemini-must-not-leak",
        "GOOGLE_API_KEY": "sk-google-must-not-leak",
        "OPENCODE_GO_API_KEY": "sk-go-must-not-leak",
        "SOME_SECRET_TOKEN": "token-must-not-leak",
    }


def _profile(driver: str, **updates) -> Profile:
    data = {
        "driver": driver,
        "model": "fixture-model",
        "auth": "cli_login",
        "billing": "subscription",
        "timeout_seconds": 2.0,
    }
    data.update(updates)
    return Profile.model_validate(data)


def _request(stage: str = "program") -> StageRequest:
    return StageRequest(
        stage=stage,
        messages=[
            Message(role="system", content="system context"),
            Message(role="user", content="пользовательское задание"),
        ],
    )


@pytest.mark.parametrize(
    ("driver", "mode", "usage"),
    [
        ("codex_cli", "codex_ok", (11, 5)),
        ("claude_cli", "claude_ok", (9, 4)),
        ("gemini_cli", "gemini_ok", (7, 3)),
    ],
)
def test_cli_success_event_parsing_and_isolation(
    tmp_path: Path, driver: str, mode: str, usage: tuple[int, int]
) -> None:
    exe = _make_fake(tmp_path, driver, mode)
    env = _env(tmp_path, exe.parent)
    profile = _profile(
        driver,
        executable=str(exe),
        timeout_seconds=3.0,
    )
    assert profile_status(profile, env=env).status == "configured"
    provider = build_cli_provider(profile, env=env)
    result = asyncio.run(provider.ainvoke(_request()))
    assert result.text == "финальный ответ"
    assert result.provider == driver
    assert result.model == "fixture-model"
    assert result.auth_source == "cli_login"
    assert result.usage.input_tokens == usage[0]
    assert result.usage.output_tokens == usage[1]
    assert result.usage.total_tokens == sum(usage)
    assert result.cost_usd is None
    assert "HIDDEN-REASONING" not in result.model_dump_json()
    assert "stderr diagnostic" not in result.model_dump_json()

    info_path = tmp_path / f"{driver}_{mode}.jsonl"
    records = [
        json.loads(line)
        for line in info_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 1
    record = records[0]
    assert record["cwd"] != str(ROOT)
    assert not Path(record["cwd"]).exists()  # temp working directory cleaned up
    leaked = record["env"]
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENCODE_GO_API_KEY",
        "SOME_SECRET_TOKEN",
    ):
        assert key not in leaked
    assert leaked.get("NO_COLOR") == "1"
    assert "system context" in record["prompt"]
    assert "пользовательское задание" in record["prompt"]
    assert "[SYSTEM]" in record["prompt"] and "[USER]" in record["prompt"]
    argv = record["argv"]
    if driver == "codex_cli":
        assert argv[:3] == ["exec", "--json", "--ephemeral"]
        assert "--model" in argv
    elif driver == "claude_cli":
        assert "-p" in argv
        assert argv[argv.index("--output-format") + 1] == "json"
        assert argv[argv.index("--tools") + 1] == ""
        assert "--no-session-persistence" in argv
        assert "--bare" not in argv
    else:
        assert "-p" in argv
        assert argv[argv.index("--output-format") + 1] == "json"
        assert "финальный ответ" not in argv


def test_missing_cli_old_version_and_missing_flags_refuse_to_run(tmp_path: Path) -> None:
    empty = tmp_path / "emptybin"
    empty.mkdir()
    profile = _profile("codex_cli")
    env = _env(tmp_path, empty)
    env["PATH"] = str(empty)
    check = profile_status(profile, env=env)
    assert check.status == "missing_cli"
    provider = build_provider(profile, env=env)
    with pytest.raises(ProviderError) as err:
        asyncio.run(provider.ainvoke(_request()))
    assert err.value.error_class == "missing_cli"

    exe_old = _make_fake(tmp_path, "claude_cli", "claude_ok", version="0.9.0")
    old_profile = _profile("claude_cli", executable=str(exe_old))
    old_env = _env(tmp_path, exe_old.parent)
    assert profile_status(old_profile, env=old_env).status == "unsupported"
    with pytest.raises(ProviderError) as err2:
        asyncio.run(build_provider(old_profile, env=old_env).ainvoke(_request()))
    assert err2.value.error_class == "unsupported"

    exe_flags = _make_fake(tmp_path, "codex_cli", "codex_ok", help_text="codex exec --json")
    flags_profile = _profile("codex_cli", executable=str(exe_flags))
    flags_env = _env(tmp_path, exe_flags.parent)
    check_flags = profile_status(flags_profile, env=flags_env)
    assert check_flags.status == "unsupported"
    assert "--ephemeral" in (check_flags.reason or "")
    with pytest.raises(ProviderError) as err3:
        asyncio.run(build_provider(flags_profile, env=flags_env).ainvoke(_request()))
    assert err3.value.error_class == "unsupported"
    assert not (tmp_path / "codex_cli_codex_ok.jsonl").exists()


@pytest.mark.parametrize(
    ("driver", "mode", "error_class"),
    [
        ("codex_cli", "codex_tool", "tool_use"),
        ("codex_cli", "codex_multiple", "ambiguous_result"),
        ("codex_cli", "codex_empty", "missing_result"),
        ("claude_cli", "claude_error", "auth_required"),
        ("claude_cli", "claude_badjson", "invalid_response"),
        ("gemini_cli", "auth_fail", "auth_required"),
    ],
)
def test_cli_failure_streams_are_rejected(
    tmp_path: Path, driver: str, mode: str, error_class: str
) -> None:
    exe = _make_fake(tmp_path, driver, mode)
    env = _env(tmp_path, exe.parent)
    profile = _profile(driver, executable=str(exe))
    with pytest.raises(ProviderError) as err:
        asyncio.run(build_cli_provider(profile, env=env).ainvoke(_request()))
    assert err.value.error_class == error_class
    assert "приват" not in err.value.message.lower()


def test_cli_timeout_kills_process_group(tmp_path: Path) -> None:
    exe = _make_fake(tmp_path, "codex_cli", "timeout")
    env = _env(tmp_path, exe.parent)
    profile = _profile("codex_cli", executable=str(exe), timeout_seconds=0.3)
    import time

    started = time.monotonic()
    with pytest.raises(ProviderError) as err:
        asyncio.run(build_cli_provider(profile, env=env).ainvoke(_request()))
    elapsed = time.monotonic() - started
    assert err.value.error_class == "timeout"
    assert elapsed < 3.0
    pid_file = tmp_path / "codex_cli_timeout.jsonl.pids"
    assert pid_file.exists()
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.05)
    assert not alive


def test_cli_profile_unsupported_modes_never_spawn(tmp_path: Path) -> None:
    exe = _make_fake(tmp_path, "codex_cli", "codex_ok")
    env = _env(tmp_path, exe.parent)
    bad = Profile.model_validate(
        {
            "driver": "codex_cli",
            "model": "m",
            "auth": "api_key_env",
            "api_key_env": "OPENAI_API_KEY",
            "billing": "metered",
            "executable": str(exe),
        }
    )
    check = profile_status(bad, env=env)
    assert check.status == "unsupported"
    provider = build_provider(bad, env=env)
    with pytest.raises(ProviderError) as err:
        asyncio.run(provider.ainvoke(_request()))
    assert err.value.error_class == "unsupported"
    assert not (tmp_path / "codex_cli_codex_ok.jsonl").exists()
