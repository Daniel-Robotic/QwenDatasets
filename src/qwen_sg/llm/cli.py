"""Asynchronous LangChain Runnables over official non-interactive CLIs.

Supported drivers: ``codex_cli``, ``claude_cli``, ``gemini_cli``.
Each call runs the CLI without a shell in an empty temporary directory, with a
sanitized environment (no API keys/tokens/cookies), a process-group timeout and
strict parsing of the final answer only.  Unsupported flags/versions refuse to
run; raw CLI logs are never stored or logged.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from qwen_sg.llm.base import (
    ProviderError,
    ProviderResult,
    ProviderRunnable,
    StageRequest,
    TokenUsage,
    redact_secrets,
    serialize_cli_messages,
)
from qwen_sg.providers import (
    Profile,
    ProfileCheck,
    profile_executable,
    resolve_profile_key,
)

_MIN_VERSIONS: dict[str, tuple[int, int, int]] = {
    "codex_cli": (0, 1, 0),
    "claude_cli": (1, 0, 0),
    "gemini_cli": (0, 1, 0),
}

_REQUIRED_FLAGS: dict[str, tuple[str, ...]] = {
    "codex_cli": (
        "--json",
        "--ephemeral",
        "--sandbox",
        "read-only",
        "--model",
    ),
    "claude_cli": ("-p", "--output-format", "--tools", "--no-session-persistence"),
    "gemini_cli": ("-p", "--output-format"),
}

_LOGIN_HINTS = {
    "codex_cli": "codex login (official Codex CLI interactive login)",
    "claude_cli": "claude /login or claude setup-token (official Claude Code login)",
    "gemini_cli": "gemini (official Gemini CLI Google sign-in)",
}

_ALLOWED_ENV_KEYS = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TMPDIR",
    "TMP",
    "TEMP",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "PYTHONIOENCODING",
}

_VERSION_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def sanitized_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    source = os.environ if env is None else env
    clean: dict[str, str] = {}
    for key in _ALLOWED_ENV_KEYS:
        value = source.get(key)
        if value is not None:
            clean[key] = value
    clean.setdefault("PATH", os.defpath)
    clean["NO_COLOR"] = "1"
    return clean


@dataclass(frozen=True)
class CliCapabilities:
    executable: str
    driver: str
    version: str
    help_text: str


@dataclass
class _ProcessResult:
    returncode: int
    stdout: str
    stderr: str


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except TimeoutError:
        pass


async def _run_process(
    argv: list[str],
    *,
    env: Mapping[str, str] | None,
    timeout: float,
    stdin_text: str | None = None,
) -> _ProcessResult:
    workdir = tempfile.mkdtemp(prefix="qwen-sg-cli-")
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=workdir,
            env=sanitized_env(env),
            start_new_session=True,
        )
        input_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(input=input_bytes), timeout=timeout
            )
        except TimeoutError:
            await _terminate_process(proc)
            raise ProviderError(
                "timeout",
                f"CLI process exceeded timeout {timeout}s",
            ) from None
        except asyncio.CancelledError:
            await _terminate_process(proc)
            raise
        return _ProcessResult(
            returncode=proc.returncode if proc.returncode is not None else -1,
            stdout=stdout_b.decode("utf-8", errors="replace"),
            stderr=stderr_b.decode("utf-8", errors="replace"),
        )
    except FileNotFoundError:
        raise ProviderError("missing_cli", "CLI executable not found") from None
    except PermissionError:
        raise ProviderError("missing_cli", "CLI executable is not runnable") from None
    finally:
        if proc is not None and proc.returncode is None:
            await _terminate_process(proc)
        shutil.rmtree(workdir, ignore_errors=True)


def _parse_version(text: str) -> tuple[tuple[int, int, int], str] | None:
    match = _VERSION_RE.search(text)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3) or 0)
    return (major, minor, patch), f"{major}.{minor}.{patch}"


async def _probe_capabilities(
    profile: Profile, *, env: Mapping[str, str] | None
) -> CliCapabilities:
    executable = profile_executable(profile, env)
    if not executable:
        name = {"codex_cli": "codex", "claude_cli": "claude", "gemini_cli": "gemini"}[
            profile.driver
        ]
        raise ProviderError(
            "missing_cli",
            f"executable {name!r} not found on PATH",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    help_argv = (
        [executable, "exec", "--help"]
        if profile.driver == "codex_cli"
        else [executable, "--help"]
    )
    try:
        version_res = await _run_process(
            [executable, "--version"], env=env, timeout=5.0
        )
        help_res = await _run_process(help_argv, env=env, timeout=5.0)
    except ProviderError as exc:
        exc.provider = profile.driver
        exc.model = profile.model
        exc.profile = profile.name
        raise
    version_text = f"{version_res.stdout}\n{version_res.stderr}"
    parsed = _parse_version(version_text)
    if parsed is None:
        raise ProviderError(
            "unsupported",
            "could not verify CLI version",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    version_tuple, version_str = parsed
    minimum = _MIN_VERSIONS[profile.driver]
    if version_tuple < minimum:
        raise ProviderError(
            "unsupported",
            f"CLI version {version_str} is below minimum {'.'.join(map(str, minimum))}",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    if help_res.returncode != 0:
        raise ProviderError(
            "unsupported",
            "CLI help command failed; required flags could not be verified",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    help_text = f"{help_res.stdout}\n{help_res.stderr}"
    missing = [
        flag
        for flag in _REQUIRED_FLAGS[profile.driver]
        if flag not in help_text
    ]
    if missing:
        raise ProviderError(
            "unsupported",
            f"CLI does not advertise required flags: {', '.join(missing)}",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    return CliCapabilities(
        executable=executable,
        driver=profile.driver,
        version=version_str,
        help_text=help_text,
    )


def probe_cli_profile(
    profile: Profile, *, env: Mapping[str, str] | None = None
) -> ProfileCheck:
    name = profile.name or "<unnamed>"
    try:
        asyncio.get_running_loop()
        running = True
    except RuntimeError:
        running = False
    if running:
        return ProfileCheck(
            profile=name,
            status="unverified",
            reason="profile check called inside an event loop; use async probe",
            driver=profile.driver,
        )
    try:
        caps = asyncio.run(_probe_capabilities(profile, env=env))
    except ProviderError as exc:
        if exc.error_class == "missing_cli":
            status = "missing_cli"
        elif exc.error_class == "unsupported":
            status = "unsupported"
        else:
            status = "unverified"
        return ProfileCheck(
            profile=name,
            status=status,
            reason=exc.message,
            login_hint=_LOGIN_HINTS.get(profile.driver),
            driver=profile.driver,
        )
    return ProfileCheck(
        profile=name,
        status="configured",
        reason=f"version {caps.version}; flags verified; login is handled by the official CLI",
        login_hint=_LOGIN_HINTS.get(profile.driver),
        driver=profile.driver,
    )


def _cli_command(
    caps: CliCapabilities, profile: Profile, prompt: str
) -> tuple[list[str], str | None]:
    help_text = caps.help_text
    model = profile.model
    if profile.driver == "codex_cli":
        argv = [
            caps.executable,
            "exec",
            "--json",
            "--ephemeral",
            "--sandbox",
            "read-only",
        ]
        if "--model" in help_text:
            argv.extend(["--model", model])
        elif "-m" in help_text:
            argv.extend(["-m", model])
        if "--skip-git-repo-check" in help_text:
            argv.append("--skip-git-repo-check")
        return argv, prompt
    if profile.driver == "claude_cli":
        argv = [
            caps.executable,
            "-p",
            "--output-format",
            "json",
            "--tools",
            "",
            "--no-session-persistence",
        ]
        if "--model" in help_text:
            argv.extend(["--model", model])
        return argv, prompt
    if profile.driver == "gemini_cli":
        argv = [caps.executable, "-p", prompt, "--output-format", "json"]
        if "--model" in help_text:
            argv.extend(["--model", model])
        return argv, None
    raise ProviderError("unsupported", "unknown CLI driver", provider=profile.driver)


def _error_from_cli(
    profile: Profile, stderr: str, message: str = ""
) -> ProviderError:
    text = f"{message}\n{stderr}".strip()
    lower = text.lower()
    if any(
        token in lower
        for token in (
            "not logged in",
            "please log in",
            "login required",
            "authentication",
            "unauthorized",
            "invalid api key",
            "auth",
            "401",
        )
    ):
        error_class = "auth_required"
    elif any(token in lower for token in ("rate limit", "quota", "429", "too many requests")):
        error_class = "rate_limit"
    elif any(token in lower for token in ("unknown option", "unsupported", "not supported")):
        error_class = "unsupported"
    else:
        error_class = "provider_error"
    safe = redact_secrets(text)
    if len(safe) > 300:
        safe = safe[:300]
    return ProviderError(
        error_class,
        safe or f"CLI exited with error ({error_class})",
        provider=profile.driver,
        model=profile.model,
        profile=profile.name,
    )


def _parse_codex(stdout: str, stderr: str, profile: Profile) -> tuple[str, TokenUsage, str | None]:
    finals: list[str] = []
    usage = TokenUsage()
    error_message = ""
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            # Diagnostic text is ignored, never stored or returned.
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            raise ProviderError(
                "invalid_response",
                "codex event stream contained malformed JSON",
                provider=profile.driver,
                model=profile.model,
                profile=profile.name,
            ) from None
        if not isinstance(obj, dict):
            continue
        event_type = obj.get("type")
        if isinstance(event_type, str) and "error" in event_type.lower():
            item = obj.get("error") or obj.get("message") or obj
            error_message = str(item)
            continue
        if event_type == "turn.completed" and isinstance(obj.get("usage"), dict):
            u = obj["usage"]
            usage = TokenUsage(
                input_tokens=int(u.get("input_tokens", 0) or 0),
                output_tokens=int(u.get("output_tokens", 0) or 0),
                total_tokens=int(
                    u.get("total_tokens", 0)
                    or (u.get("input_tokens", 0) or 0) + (u.get("output_tokens", 0) or 0)
                ),
            )
            continue
        item = obj.get("item") if isinstance(obj.get("item"), dict) else None
        item_type = ""
        if item is not None:
            item_type = str(item.get("type", ""))
        elif isinstance(event_type, str):
            item_type = event_type
        lower_type = item_type.lower()
        if any(
            token in lower_type
            for token in (
                "command",
                "tool",
                "function",
                "mcp",
                "file_change",
                "web_search",
                "exec",
            )
        ) and "agent_message" not in lower_type:
            raise ProviderError(
                "tool_use",
                "codex CLI attempted a tool or command",
                provider=profile.driver,
                model=profile.model,
                profile=profile.name,
            )
        if "reasoning" in lower_type or "thinking" in lower_type:
            # Hidden reasoning is ignored and never stored.
            continue
        if item_type in {"agent_message", "assistant_message"} or event_type in {
            "final",
            "final_answer",
        }:
            text_value = None
            if item is not None:
                text_value = item.get("text") or item.get("content")
            if text_value is None:
                text_value = obj.get("text") or obj.get("content")
            if isinstance(text_value, str):
                finals.append(text_value)
    if error_message:
        raise _error_from_cli(profile, stderr, error_message)
    if not finals:
        raise ProviderError(
            "missing_result",
            "codex CLI produced no final answer",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    if len(finals) > 1:
        raise ProviderError(
            "ambiguous_result",
            "codex CLI produced more than one final answer",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    text = finals[0]
    if not text.strip():
        raise ProviderError(
            "missing_result",
            "codex CLI returned an empty final answer",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    return text, usage, None


def _parse_claude(stdout: str, stderr: str, profile: Profile) -> tuple[str, TokenUsage, str | None]:
    try:
        obj = json.loads(stdout.strip())
    except json.JSONDecodeError:
        raise ProviderError(
            "invalid_response",
            "claude CLI did not return one JSON object",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        ) from None
    if not isinstance(obj, dict):
        raise ProviderError(
            "invalid_response",
            "claude CLI output is not a JSON object",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    if obj.get("tool_calls") or obj.get("toolCalls"):
        raise ProviderError(
            "tool_use",
            "claude CLI attempted a tool call",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    is_error = bool(obj.get("is_error"))
    result = obj.get("result")
    if is_error or obj.get("subtype") in {"error", "error_during_execution"}:
        raise _error_from_cli(profile, stderr, str(result or obj.get("error") or ""))
    if not isinstance(result, str) or not result.strip():
        raise ProviderError(
            "missing_result",
            "claude CLI returned no final result",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    usage: TokenUsage
    raw_usage = obj.get("usage")
    if isinstance(raw_usage, dict):
        usage = TokenUsage(
            input_tokens=int(raw_usage.get("input_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("output_tokens", 0) or 0),
            total_tokens=int(
                raw_usage.get("total_tokens", 0)
                or (raw_usage.get("input_tokens", 0) or 0)
                + (raw_usage.get("output_tokens", 0) or 0)
            ),
        )
    else:
        usage = TokenUsage()
    request_id = obj.get("session_id") if isinstance(obj.get("session_id"), str) else None
    return result, usage, request_id


def _parse_gemini(stdout: str, stderr: str, profile: Profile) -> tuple[str, TokenUsage, str | None]:
    try:
        obj = json.loads(stdout.strip())
    except json.JSONDecodeError:
        raise ProviderError(
            "invalid_response",
            "gemini CLI did not return one JSON object",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        ) from None
    if not isinstance(obj, dict):
        raise ProviderError(
            "invalid_response",
            "gemini CLI output is not a JSON object",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    if obj.get("toolCalls") or obj.get("tool_calls"):
        raise ProviderError(
            "tool_use",
            "gemini CLI attempted a tool call",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    if obj.get("error"):
        raise _error_from_cli(profile, stderr, str(obj.get("error")))
    response = obj.get("response")
    if not isinstance(response, str) or not response.strip():
        raise ProviderError(
            "missing_result",
            "gemini CLI returned no final response",
            provider=profile.driver,
            model=profile.model,
            profile=profile.name,
        )
    usage_data = obj.get("stats") if isinstance(obj.get("stats"), dict) else obj.get("usage")
    usage = TokenUsage()
    if isinstance(usage_data, dict):
        input_tokens = (
            usage_data.get("input_tokens")
            or usage_data.get("promptTokenCount")
            or usage_data.get("prompt_token_count")
            or 0
        )
        output_tokens = (
            usage_data.get("output_tokens")
            or usage_data.get("candidatesTokenCount")
            or usage_data.get("candidates_token_count")
            or 0
        )
        total_tokens = usage_data.get("total_tokens") or usage_data.get("totalTokenCount") or 0
        usage = TokenUsage(
            input_tokens=int(input_tokens or 0),
            output_tokens=int(output_tokens or 0),
            total_tokens=int(total_tokens or (int(input_tokens or 0) + int(output_tokens or 0))),
        )
    request_id = obj.get("session_id") if isinstance(obj.get("session_id"), str) else None
    return response, usage, request_id


class CliProviderRunnable(ProviderRunnable):
    def __init__(self, profile: Profile, *, env: Mapping[str, str] | None = None) -> None:
        self.profile = profile
        self._env = env
        self._capabilities: CliCapabilities | None = None

    async def _ensure_capabilities(self) -> CliCapabilities:
        if self._capabilities is None:
            self._capabilities = await _probe_capabilities(self.profile, env=self._env)
        return self._capabilities

    async def ainvoke(
        self,
        input: StageRequest,
        config: Any = None,
        **kwargs: Any,
    ) -> ProviderResult:
        caps = await self._ensure_capabilities()
        prompt = serialize_cli_messages(input.messages)
        argv, stdin_text = _cli_command(caps, self.profile, prompt)
        started = time.monotonic()
        try:
            proc_res = await _run_process(
                argv,
                env=self._env,
                timeout=self.profile.timeout_seconds,
                stdin_text=stdin_text,
            )
        except ProviderError as exc:
            exc.provider = self.profile.driver
            exc.model = self.profile.model
            exc.profile = self.profile.name
            exc.latency_ms = (time.monotonic() - started) * 1000.0
            raise
        latency_ms = (time.monotonic() - started) * 1000.0
        if proc_res.returncode != 0:
            error = _error_from_cli(self.profile, proc_res.stderr, proc_res.stdout[:200])
            raise self._with_latency(error, latency_ms)
        parser = {
            "codex_cli": _parse_codex,
            "claude_cli": _parse_claude,
            "gemini_cli": _parse_gemini,
        }[self.profile.driver]
        text, usage, request_id = parser(proc_res.stdout, proc_res.stderr, self.profile)
        _, auth_source = resolve_profile_key(self.profile, self._env)
        return ProviderResult(
            text=text,
            provider=self.profile.driver,
            model=self.profile.model,
            profile=self.profile.name or "",
            request_id=request_id,
            usage=usage,
            latency_ms=latency_ms,
            auth_source=auth_source,
            cost_usd=None,
            error_class=None,
        )

    @staticmethod
    def _with_latency(error: ProviderError, latency_ms: float) -> ProviderError:
        error.latency_ms = latency_ms
        return error


def build_cli_provider(
    profile: Profile,
    *,
    env: Mapping[str, str] | None = None,
) -> CliProviderRunnable:
    return CliProviderRunnable(profile, env=env)
