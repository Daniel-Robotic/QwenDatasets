"""Streaming training-template/tokenizer compatibility check for exported pairs.

The checker is intentionally separate from generation/export:

* with a real local tokenizer/template and Transformers/Unsloth installed it
  computes exact local revisions and applies the training template without a
  generation prompt, verifying the prefix against the matching inference
  template, masking boundaries, decoded response, reasoning/JSON preservation
  and ``max_seq_length``;
* with the deterministic fixture backend it exercises the same mechanics and
  marks the result ``fixture_ok`` / ``verification_source: fixture``;
* with missing local resources it reports ``unverified`` plus the exact list of
  missing resources.  It never downloads weights/tokenizers and never turns
  missing checks into a false success.

Every row of every exported pair is streamed; exceeding any version or local
revision limit excludes all pairs from publication.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from qwen_sg.llm.base import canonical_json
from qwen_sg.models import StrictModel
from qwen_sg.rationale import validate_rationale_local
from qwen_sg.sg2_models import (
    Sg2Blocked,
    Sg2ClarificationRequired,
    Sg2Ready,
)
from qwen_sg.variants import (
    THINK_CLOSE,
    THINK_OPEN,
    VariantError,
    extract_program,
    extract_rationale,
    serialize_pair,
)
from qwen_sg.v1_models import (
    V1Blocked,
    V1ClarificationRequired,
    V1Ready,
)
from qwen_sg.v1_planner import validate_rationale_v1_local
from qwen_sg.v1_prompts import (
    parse_program_output as parse_v1_program_output,
    serialize_v1_pair,
)

_TAG_RE = re.compile(
    re.escape(THINK_OPEN)
    + "|"
    + re.escape(THINK_CLOSE)
    + r"|<\|im_start\|>|<\|im_end\|>|\n|[\w]+|[^\w\n]+",
    re.UNICODE | re.DOTALL,
)
_TRAIN_END = "<|im_end|>\n"
_LABEL_ERROR_CODES = {
    "prompt_label_leak",
    "label_mismatch",
    "label_length_mismatch",
    "response_fully_masked",
    "rationale_masked",
    "response_json_masked",
}
_REASONING_ERROR_CODES = {
    "rationale_missing",
    "rationale_masked",
    "think_tag_deleted",
    "reasoning_prefix_mismatch",
}
_JSON_ERROR_CODES = {
    "response_json_truncated",
    "response_json_invalid",
    "response_json_missing",
    "response_json_masked",
}


class TrainingProfileError(ValueError):
    pass


class TrainingProfile(StrictModel):
    version: Literal["training-profile-1"] = "training-profile-1"
    backend: Literal["local", "fixture", "auto"] = "local"
    fixture_dir: str | None = None
    tokenizer_path: str | None = None
    tokenizer_revision: str | None = None
    chat_template_sha256: str | None = None
    max_transformers_version: str
    max_unsloth_version: str
    max_seq_length: int = Field(default=8192, ge=1)
    model: str | None = None
    base_model: str | None = None
    seed: int = 42
    training: dict[str, Any] = Field(default_factory=dict)
    contract_version: Literal["sg-1", "sg-2", "v1"] | None = None
    profile_version: str | None = None
    profile_hash: str | None = None


class TrainingFailure(StrictModel):
    case_id: str
    split: str | None = None
    variant: str = "pair"
    errors: list[str]


class TrainingReport(StrictModel):
    version: Literal["training-check-1"] = "training-check-1"
    run_id: str
    profile_path: str | None = None
    backend: str
    verification_source: Literal["fixture", "local_qwen", "none"]
    status: Literal["verified", "fixture_ok", "failed", "unverified"]
    real_stack_verified: bool = False
    publication_allowed: bool = False
    errors: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    exported_cases: int = 0
    pairs_checked: int = 0
    rows_checked: int = 0
    failed_pairs: int = 0
    excluded_case_ids: list[str] = Field(default_factory=list)
    failures: list[TrainingFailure] = Field(default_factory=list)
    versions: dict[str, str | None] = Field(default_factory=dict)
    max_versions: dict[str, str] = Field(default_factory=dict)
    tokenizer_revision: str | None = None
    chat_template_sha256: str | None = None
    tokenizer_path: str | None = None
    template: dict[str, Any] = Field(default_factory=dict)
    max_seq_length: int
    max_observed_seq_length: int = 0
    total_tokens: int = 0
    trainable_tokens_total: int = 0
    template_added_empty_think_rows: int = 0
    labels_boundary_ok: bool = True
    reasoning_preserved: bool = True
    json_complete: bool = True
    response_end_present: bool = True
    base_model: str | None = None
    seed: int = 42
    training: dict[str, Any] = Field(default_factory=dict)
    manifest_version: str | None = None
    contract_version: str | None = None
    profile_version: str | None = None
    profile_hash: str | None = None


def load_training_profile(path: Path) -> TrainingProfile:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, yaml.YAMLError) as exc:
        raise TrainingProfileError(
            f"cannot read training profile: {type(exc).__name__}"
        ) from exc
    if not isinstance(raw, dict):
        raise TrainingProfileError("training profile must be a YAML mapping")
    try:
        return TrainingProfile.model_validate(raw)
    except ValidationError as exc:
        raise TrainingProfileError(str(exc)[:600]) from exc


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dir_revision(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        rel = item.relative_to(path).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha_file(item).encode("ascii"))
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def _version_tuple(value: str) -> tuple[int, ...]:
    parts = [int(item) for item in re.findall(r"\d+", str(value))[:6]]
    return tuple(parts)


def _version_exceeds(installed: str, maximum: str) -> bool:
    have = _version_tuple(installed)
    limit = _version_tuple(maximum)
    width = max(len(have), len(limit))
    have += (0,) * (width - len(have))
    limit += (0,) * (width - len(limit))
    return have > limit


def _resolve(base: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _is_placeholder(value: str | None) -> bool:
    return not value or value.startswith("REPLACE") or "REPLACE_WITH" in value


class _FixtureRenderer:
    """Deterministic char/tag tokenizer and ChatML-like template fixture."""

    source = "fixture"

    def __init__(self, fixture_dir: Path) -> None:
        self.fixture_dir = fixture_dir
        self.spec = json.loads(
            (fixture_dir / "chat_template.json").read_text("utf-8")
        )
        self.meta = json.loads(
            (fixture_dir / "fixture.json").read_text("utf-8")
        )
        self._token_ids: dict[str, int] = {}
        self._id_tokens: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for token in _TAG_RE.findall(text):
            token_id = self._token_ids.get(token)
            if token_id is None:
                token_id = 100 + len(self._token_ids)
                self._token_ids[token] = token_id
                self._id_tokens[token_id] = token
            out.append(token_id)
        return out

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self._id_tokens.get(int(token_id), "") for token_id in ids)

    def _block(self, role: str, content: str) -> str:
        return f"<|im_start|>{role}\n{content}<|im_end|>\n"

    def _response_text(self, raw_assistant: str, mode: str) -> tuple[str, bool]:
        text = raw_assistant
        added_empty = False
        if mode == "reasoning":
            if self.spec.get("think_tag_mode") == "drop":
                text = text.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")
            if self.spec.get("duplicate_open_tag"):
                text = THINK_OPEN + "\n" + text
            if self.spec.get("drop_rationale_text"):
                try:
                    rationale = extract_rationale(raw_assistant)
                except VariantError:
                    rationale = ""
                if rationale:
                    text = text.replace(
                        THINK_OPEN + "\n" + rationale + "\n" + THINK_CLOSE,
                        THINK_OPEN + "\n" + THINK_CLOSE,
                        1,
                    )
        elif mode == "direct" and self.spec.get("auto_empty_think_for_direct"):
            text = THINK_OPEN + "\n" + THINK_CLOSE + "\n\n" + text
            added_empty = True
        truncate = int(self.spec.get("truncate_response_json_chars") or 0)
        if truncate > 0:
            text = text[:-truncate]
        return text, added_empty

    def render(
        self, system: str, user: str, raw_assistant: str, mode: str
    ) -> dict[str, Any]:
        prompt_text = (
            self._block("system", system)
            + self._block("user", user)
            + "<|im_start|>assistant\n"
        )
        response_text, added_empty = self._response_text(raw_assistant, mode)
        end = "" if self.spec.get("omit_end_token") else _TRAIN_END
        full_text = prompt_text + response_text + end
        prompt_ids = self.encode(prompt_text)
        input_ids = self.encode(full_text)
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
        # Simulate label masking of the rationale tokens in the reasoning
        # variant (a future-training mistake the checker must catch).
        if mode == "reasoning" and self.spec.get("mask_rationale"):
            try:
                rationale = extract_rationale(raw_assistant)
            except VariantError:
                rationale = ""
            if rationale:
                span_start = response_text.find(rationale)
                if span_start >= 0:
                    span_end = span_start + len(rationale)
                    offset = 0
                    for index, token in enumerate(
                        _TAG_RE.findall(response_text)
                    ):
                        token_start = offset
                        token_end = offset + len(token)
                        offset = token_end
                        if token_start >= span_start and token_end <= span_end:
                            labels[len(prompt_ids) + index] = -100
        return {
            "prompt_ids": prompt_ids,
            "input_ids": input_ids,
            "labels": labels,
            "prompt_text": prompt_text,
            "response_text": response_text,
            "full_text": full_text,
            "template_added_empty_think": added_empty,
        }


class _LocalTransformersRenderer:
    """Real local tokenizer/template path (never downloads anything)."""

    source = "local_qwen"

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.spec: dict[str, Any] = {}

    def encode(self, text: str) -> list[int]:
        return list(
            self.tokenizer(text, add_special_tokens=False)["input_ids"]
        )

    def decode(self, ids: Iterable[int]) -> str:
        return str(
            self.tokenizer.decode(
                list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        )

    def render(
        self, system: str, user: str, raw_assistant: str, mode: str
    ) -> dict[str, Any]:
        del mode
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": raw_assistant}],
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_ids = self.encode(prompt_text)
        input_ids = self.encode(full_text)
        labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :]
        return {
            "prompt_ids": prompt_ids,
            "input_ids": input_ids,
            "labels": labels,
            "prompt_text": prompt_text,
            "response_text": full_text.removeprefix(prompt_text),
            "full_text": full_text,
            "template_added_empty_think": False,
        }


def _prepare_backend(
    profile: TrainingProfile, profile_path: Path
) -> tuple[
    _FixtureRenderer | _LocalTransformersRenderer | None,
    dict[str, Any],
]:
    info: dict[str, Any] = {
        "missing": [],
        "fatal": [],
        "versions": {"transformers": None, "unsloth": None},
        "tokenizer_revision": None,
        "chat_template_sha256": None,
        "verification_source": "none",
        "backend": profile.backend,
    }
    backend = profile.backend
    if backend == "auto":
        backend = "fixture" if profile.fixture_dir else "local"
        info["backend"] = backend
    base = profile_path.resolve().parent

    if backend == "fixture":
        fixture_dir = _resolve(base, profile.fixture_dir) or base
        fixture_files = {
            "fixture.json": fixture_dir / "fixture.json",
            "tokenizer.json": fixture_dir / "tokenizer.json",
            "chat_template.json": fixture_dir / "chat_template.json",
        }
        missing = [
            f"fixture_file_missing:{name}"
            for name, path in fixture_files.items()
            if not path.is_file()
        ]
        if missing:
            info["missing"].extend(missing)
            return None, info
        try:
            renderer = _FixtureRenderer(fixture_dir)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            info["missing"].append(
                f"fixture_unreadable:{type(exc).__name__}"
            )
            return None, info
        actual_versions = {
            "transformers": str(renderer.meta.get("versions", {}).get("transformers", "")),
            "unsloth": str(renderer.meta.get("versions", {}).get("unsloth", "")),
        }
        actual_tok = "sha256:" + _sha_file(fixture_dir / "tokenizer.json")
        actual_chat = _sha_file(fixture_dir / "chat_template.json")
        info.update(
            {
                "versions": actual_versions,
                "tokenizer_revision": actual_tok,
                "chat_template_sha256": actual_chat,
                "verification_source": "fixture",
                "template_details": {
                    "kind": renderer.spec.get("kind", "chatml-fixture-1"),
                    "training_add_generation_prompt": False,
                    "masking": "response_only",
                    "modes": ["direct", "reasoning"],
                    "spec": renderer.spec,
                },
            }
        )
    else:
        tokenizer_path = _resolve(base, profile.tokenizer_path)
        info["tokenizer_path"] = str(tokenizer_path) if tokenizer_path else None
        missing: list[str] = []
        if tokenizer_path is None or not tokenizer_path.exists():
            missing.append(f"tokenizer_path_missing:{profile.tokenizer_path}")
        if _is_placeholder(profile.tokenizer_revision):
            missing.append("tokenizer_revision_not_configured")
        if _is_placeholder(profile.chat_template_sha256):
            missing.append("chat_template_sha256_not_configured")
        actual_versions: dict[str, str | None] = {}
        for package in ("transformers", "unsloth"):
            if importlib.util.find_spec(package) is None:
                missing.append(f"{package}_unavailable")
                actual_versions[package] = None
            else:
                try:
                    actual_versions[package] = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    try:
                        module = __import__(package)
                        actual_versions[package] = str(
                            getattr(module, "__version__", "unknown")
                        )
                    except Exception:  # noqa: BLE001
                        missing.append(f"{package}_version_unavailable")
                        actual_versions[package] = None
        info["versions"] = actual_versions
        if tokenizer_path is not None and tokenizer_path.exists():
            actual_tok = (
                _dir_revision(tokenizer_path)
                if tokenizer_path.is_dir()
                else "sha256:" + _sha_file(tokenizer_path)
            )
            info["tokenizer_revision"] = actual_tok
            config_file = (
                tokenizer_path / "tokenizer_config.json"
                if tokenizer_path.is_dir()
                else None
            )
            if config_file is not None and config_file.is_file():
                try:
                    cfg = json.loads(config_file.read_text("utf-8"))
                    template = cfg.get("chat_template")
                    if isinstance(template, str):
                        info["chat_template_sha256"] = _sha(
                            template.encode("utf-8")
                        )
                    template_file = tokenizer_path / "chat_template.jinja"
                    if template_file.is_file():
                        info["chat_template_sha256"] = _sha_file(template_file)
                except Exception:  # noqa: BLE001, S110
                    # Unreadable optional template metadata is left missing;
                    # the exact revision check below still reports it.
                    pass
        if missing:
            info["missing"] = sorted(set(missing))
            return None, info
        try:
            from transformers import AutoTokenizer  # type: ignore

            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_path), local_files_only=True, trust_remote_code=False
            )
        except Exception as exc:  # noqa: BLE001
            info["missing"] = [f"tokenizer_load_failed:{type(exc).__name__}"]
            return None, info
        template = getattr(tokenizer, "chat_template", None)
        if isinstance(template, str):
            info["chat_template_sha256"] = _sha(template.encode("utf-8"))
        renderer = _LocalTransformersRenderer(tokenizer)
        info["verification_source"] = "local_qwen"
        info["template_details"] = {
            "kind": "local_transformers_chat_template",
            "training_add_generation_prompt": False,
            "masking": "prompt_-100_response_trainable",
            "modes": ["direct", "reasoning"],
            "spec": {},
        }
        info["backend"] = "local"

    # Exact revision/hash and version-limit checks (fatal, excludes pairs).
    expected_tok = profile.tokenizer_revision
    if (
        not _is_placeholder(expected_tok)
        and info["tokenizer_revision"]
        and info["tokenizer_revision"] != expected_tok
    ):
        info["fatal"].append("tokenizer_revision_mismatch")
    expected_chat = profile.chat_template_sha256
    if (
        not _is_placeholder(expected_chat)
        and info["chat_template_sha256"]
        and info["chat_template_sha256"] != expected_chat
    ):
        info["fatal"].append("chat_template_hash_mismatch")
    max_versions = {
        "transformers": profile.max_transformers_version,
        "unsloth": profile.max_unsloth_version,
    }
    for package, maximum in max_versions.items():
        installed = info["versions"].get(package)
        if installed and _version_exceeds(installed, maximum):
            info["fatal"].append(f"version_exceeded:{package}")
    info["max_versions"] = max_versions
    return renderer, info


def _label_span(
    response_text: str, target: str
) -> tuple[int, int] | None:
    start = response_text.find(target)
    if start < 0:
        return None
    end = start + len(target)
    tokens = _TAG_RE.findall(response_text)
    offset = 0
    first: int | None = None
    last = -1
    for index, token in enumerate(tokens):
        token_start = offset
        token_end = offset + len(token)
        offset = token_end
        if token_end <= start or token_start >= end:
            continue
        if first is None:
            first = index
        last = index
    if first is None:
        return None
    return first, last + 1


def _check_rendered(
    *,
    renderer: _FixtureRenderer | _LocalTransformersRenderer,
    variant: str,
    raw_direct: str,
    raw_reasoning: str,
    raw_rationale: str,
    rendered: dict[str, Any],
    max_seq_length: int,
    fixture_spec: dict[str, Any] | None,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    prompt_ids = rendered["prompt_ids"]
    input_ids = rendered["input_ids"]
    labels = rendered["labels"]
    response_text = rendered["response_text"]
    full_text = rendered["full_text"]

    if len(labels) != len(input_ids):
        errors.append("label_length_mismatch")
    if len(input_ids) > max_seq_length:
        errors.append("max_seq_length_exceeded")
    if input_ids[: len(prompt_ids)] != prompt_ids:
        errors.append("prefix_mismatch")
    if any(label != -100 for label in labels[: len(prompt_ids)]):
        errors.append("prompt_label_leak")
    response_labels = labels[len(prompt_ids) :]
    response_ids = input_ids[len(prompt_ids) :]
    if len(response_labels) != len(response_ids):
        errors.append("label_length_mismatch")
    else:
        for token_id, label in zip(response_ids, response_labels):
            if label != -100 and label != token_id:
                errors.append("label_mismatch")
                break
    trainable = [
        (index, label)
        for index, label in enumerate(response_labels)
        if label != -100
    ]
    if not trainable:
        errors.append("response_fully_masked")

    # Generation prompt must appear once in training template; training
    # template is applied with add_generation_prompt=False.
    if full_text.count("<|im_start|>assistant") != 1:
        errors.append("generation_prompt_duplicated")
    if not full_text.endswith(_TRAIN_END):
        errors.append("response_end_missing")

    raw_answer = raw_direct
    if variant == "reasoning":
        open_tags = response_text.count(THINK_OPEN)
        close_tags = response_text.count(THINK_CLOSE)
        # Be tolerant of malformed templates that add spaces in tags.
        if open_tags == 0 or close_tags == 0:
            errors.append("think_tag_deleted")
        elif open_tags > 1 or close_tags > 1:
            errors.append("duplicate_think_tag")
        if raw_rationale and raw_rationale not in response_text:
            errors.append("rationale_missing")
        if raw_answer not in response_text:
            errors.append("response_json_truncated")
        else:
            # The complete JSON must be intact and at the end of the response
            # (before the assistant end marker).
            try:
                parsed = extract_program(response_text, "reasoning")
                canon = canonical_json(parsed.model_dump(mode="json"))
                if canon != raw_direct:
                    errors.append("response_json_invalid")
            except VariantError as exc:
                code = exc.code
                if code in {"invalid_json", "trailing_data"}:
                    errors.append("response_json_invalid")
                elif code in {"damaged_close_tag", "missing_think_prefix"}:
                    errors.append(
                        "think_tag_deleted"
                        if THINK_CLOSE not in response_text
                        else "reasoning_prefix_mismatch"
                    )
                else:
                    errors.append(code)
        if raw_reasoning != response_text and not any(
            code in errors
            for code in (
                "think_tag_deleted",
                "duplicate_think_tag",
                "rationale_missing",
                "response_json_truncated",
                "response_json_invalid",
            )
        ):
            # Allowed template differences are already classified; any other
            # difference means reasoning/prefix preservation failed.
            errors.append("reasoning_prefix_mismatch")
        # Masking check: locate rationale tokens in rendered response and
        # confirm at least one is trainable.
        if raw_rationale and raw_rationale in response_text:
            span = _label_span(response_text, raw_rationale)
            if span is not None:
                first, last = span
                labels_in_span = response_labels[first:last]
                if labels_in_span and all(lbl == -100 for lbl in labels_in_span):
                    errors.append("rationale_masked")
        # JSON tokens must be trainable.
        span_json = _label_span(response_text, raw_direct)
        if span_json is not None:
            first, last = span_json
            labels_in_json = response_labels[first:last]
            if labels_in_json and any(lbl == -100 for lbl in labels_in_json):
                errors.append("response_json_masked")
    else:
        auto = bool(rendered.get("template_added_empty_think"))
        if auto and (fixture_spec or {}).get("auto_empty_think_for_direct"):
            expected_prefix = THINK_OPEN + "\n" + THINK_CLOSE + "\n\n"
            if response_text != expected_prefix + raw_direct:
                errors.append("direct_template_mismatch")
        elif response_text != raw_direct:
            if raw_direct not in response_text:
                errors.append("response_json_truncated")
            else:
                errors.append("direct_template_mismatch")
        if auto and THINK_OPEN in raw_direct:
            errors.append("duplicate_think_tag")
        span_json = _label_span(response_text, raw_direct)
        if span_json is not None:
            first, last = span_json
            labels_in_json = response_labels[first:last]
            if labels_in_json and any(lbl == -100 for lbl in labels_in_json):
                errors.append("response_json_masked")

    return sorted(set(errors)), {
        "tokens": len(input_ids),
        "trainable_tokens": sum(
            1 for label in labels if label != -100
        ),
        "template_added_empty_think": bool(
            rendered.get("template_added_empty_think")
        ),
    }


def _check_rendered_v1(
    *,
    renderer: Any,
    variant: str,
    raw_direct: str,
    raw_reasoning: str,
    raw_rationale: str,
    rendered: dict[str, Any],
    max_seq_length: int,
    fixture_spec: dict[str, Any] | None,
) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    prompt_ids = rendered["prompt_ids"]
    input_ids = rendered["input_ids"]
    labels = rendered["labels"]
    response_text = rendered["response_text"]
    full_text = rendered["full_text"]
    if len(labels) != len(input_ids):
        errors.append("label_length_mismatch")
    if len(input_ids) > max_seq_length:
        errors.append("max_seq_length_exceeded")
    if input_ids[: len(prompt_ids)] != prompt_ids:
        errors.append("prefix_mismatch")
    if any(label != -100 for label in labels[: len(prompt_ids)]):
        errors.append("prompt_label_leak")
    response_labels = labels[len(prompt_ids) :]
    response_ids = input_ids[len(prompt_ids) :]
    if len(response_labels) != len(response_ids):
        errors.append("label_length_mismatch")
    else:
        for token_id, label in zip(response_ids, response_labels):
            if label != -100 and label != token_id:
                errors.append("label_mismatch")
                break
    if not any(label != -100 for label in response_labels):
        errors.append("response_fully_masked")
    if full_text.count("<|im_start|>assistant") != 1:
        errors.append("generation_prompt_duplicated")
    if not full_text.endswith(_TRAIN_END):
        errors.append("response_end_missing")
    if variant == "direct":
        if response_text != raw_direct:
            if raw_direct not in response_text:
                errors.append("response_json_truncated")
            else:
                errors.append("direct_template_mismatch")
        span_json = _label_span(response_text, raw_direct)
        if span_json is not None:
            first, last = span_json
            labels_in_json = response_labels[first:last]
            if labels_in_json and any(lbl == -100 for lbl in labels_in_json):
                errors.append("response_json_masked")
    else:
        if raw_rationale and raw_rationale not in response_text:
            errors.append("rationale_missing")
        if raw_direct not in response_text and raw_reasoning not in response_text:
            errors.append("response_json_truncated")
        else:
            try:
                parsed_answer, parsed_rationale = parse_v1_program_output(
                    response_text, variant="reasoning"
                )
                if canonical_json(parsed_answer.model_dump(mode="json")) != raw_direct:
                    errors.append("response_json_invalid")
            except Exception:  # noqa: BLE001
                errors.append("response_json_invalid")
        if raw_reasoning != response_text and not any(
            code in errors
            for code in (
                "rationale_missing",
                "response_json_truncated",
                "response_json_invalid",
            )
        ):
            errors.append("reasoning_prefix_mismatch")
        if raw_rationale and raw_rationale in response_text:
            span = _label_span(response_text, raw_rationale)
            if span is not None:
                first, last = span
                labels_in_span = response_labels[first:last]
                if labels_in_span and all(lbl == -100 for lbl in labels_in_span):
                    errors.append("rationale_masked")
        span_json = _label_span(response_text, raw_direct)
        if span_json is not None:
            first, last = span_json
            labels_in_json = response_labels[first:last]
            if labels_in_json and any(lbl == -100 for lbl in labels_in_json):
                errors.append("response_json_masked")
    return sorted(set(errors)), {
        "tokens": len(input_ids),
        "trainable_tokens": sum(1 for label in labels if label != -100),
        "template_added_empty_think": bool(
            rendered.get("template_added_empty_think")
        ),
    }


def _load_manifest_pairs(
    export_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = export_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"export manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    pairs: list[dict[str, Any]] = []
    for case in manifest.get("cases", []):
        positions = case.get("positions") or {}
        direct = positions.get("direct") or {}
        reasoning = positions.get("reasoning") or {}
        if not direct or not reasoning:
            raise ValueError(
                f"manifest case {case.get('case_id')} lacks paired positions"
            )
        pairs.append(
            {
                "case": case,
                "direct_file": direct["file"],
                "direct_line": int(direct["line"]),
                "reasoning_file": reasoning["file"],
                "reasoning_line": int(reasoning["line"]),
            }
        )
    return manifest, pairs


def _iter_pair_lines(
    export_dir: Path, pairs: list[dict[str, Any]]
) -> Iterable[tuple[dict[str, Any], str | None, str | None]]:
    """Stream paired lines; never load the whole corpus in memory."""
    by_files: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in pairs:
        key = (item["direct_file"], item["reasoning_file"])
        by_files.setdefault(key, []).append(item)
    for (direct_file, reasoning_file), items in sorted(by_files.items()):
        items.sort(key=lambda item: item["direct_line"])
        direct_path = export_dir / direct_file
        reasoning_path = export_dir / reasoning_file
        if not direct_path.is_file() or not reasoning_path.is_file():
            for item in items:
                yield item, None, None
            continue
        with direct_path.open("r", encoding="utf-8") as dfh, reasoning_path.open(
            "r", encoding="utf-8"
        ) as rfh:
            direct_iterator = iter(dfh)
            reasoning_iterator = iter(rfh)
            for item in items:
                d_line = next(direct_iterator, None)
                r_line = next(reasoning_iterator, None)
                yield item, d_line, r_line


def _manifest_contract_errors(
    manifest: dict[str, Any],
    pairs: list[dict[str, Any]],
    profile: TrainingProfile,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest_version_mismatch"]
    if manifest.get("version") != "manifest-2":
        errors.append("manifest_version_mismatch")
    versions = manifest.get("versions") or {}
    if isinstance(versions, dict):
        dataset = versions.get("dataset")
        manifest_version = versions.get("manifest")
        if manifest_version not in {None, "manifest-2"}:
            errors.append("manifest_version_mismatch")
    else:
        dataset = None
    contract = manifest.get("contract_version")
    if contract is None:
        contract = dataset if dataset in {"sg-1", "sg-2", "v1"} else "sg-1"
    if contract not in {"sg-1", "sg-2", "v1"}:
        errors.append("manifest_version_mismatch")
        contract = "sg-1"
    if dataset is not None and dataset != contract:
        errors.append("manifest_version_mismatch")
    variants = manifest.get("variants")
    if variants is not None and list(variants) != ["direct", "reasoning"]:
        errors.append("manifest_variants_mismatch")
    if profile.contract_version is not None and profile.contract_version != contract:
        errors.append("contract_version_mismatch")
    manifest_profile_version = manifest.get("profile_version")
    manifest_profile_hash = manifest.get("profile_hash")
    if contract in {"sg-2", "v1"}:
        if not manifest_profile_version or not manifest_profile_hash:
            errors.append("profile_mismatch")
        if (
            profile.profile_version is not None
            and profile.profile_version != manifest_profile_version
        ):
            errors.append("profile_mismatch")
        if (
            profile.profile_hash is not None
            and profile.profile_hash != manifest_profile_hash
        ):
            errors.append("profile_mismatch")
    elif profile.profile_version is not None or profile.profile_hash is not None:
        errors.append("profile_mismatch")
    for item in pairs:
        case = item["case"]
        case_contract = case.get("contract_version", contract)
        if case_contract != contract:
            errors.append("mixed_contract_version")
            break
        if contract in {"sg-2", "v1"}:
            case_pv = case.get("profile_version")
            case_ph = case.get("profile_hash")
            if case_pv is not None and case_pv != manifest_profile_version:
                errors.append("mixed_profile")
                break
            if case_ph is not None and case_ph != manifest_profile_hash:
                errors.append("mixed_profile")
                break
    return sorted(set(errors))


def check_training(
    run_id: str,
    profile_path: Path | str,
    *,
    export_dir: Path | str | None = None,
) -> TrainingReport:
    profile_file = Path(profile_path)
    profile = load_training_profile(profile_file)
    export_path = (
        Path(export_dir)
        if export_dir is not None
        else Path("runs") / run_id / "export"
    )
    _manifest, pairs = _load_manifest_pairs(export_path)
    all_case_ids = sorted(item["case"]["case_id"] for item in pairs)
    manifest_errors = _manifest_contract_errors(_manifest, pairs, profile)
    manifest_versions = (
        _manifest.get("versions")
        if isinstance(_manifest, dict)
        and isinstance(_manifest.get("versions"), dict)
        else {}
    )
    manifest_contract = (
        _manifest.get("contract_version")
        if isinstance(_manifest, dict) and _manifest.get("contract_version")
        else manifest_versions.get("dataset") or "sg-1"
    )
    if manifest_contract not in {"sg-1", "sg-2", "v1"}:
        manifest_contract = "sg-1"
    renderer, info = _prepare_backend(profile, profile_file)
    base_report = {
        "run_id": run_id,
        "profile_path": str(profile_file),
        "backend": str(info.get("backend", profile.backend)),
        "verification_source": info.get("verification_source", "none"),
        "versions": dict(info.get("versions", {})),
        "max_versions": dict(info.get("max_versions", {
            "transformers": profile.max_transformers_version,
            "unsloth": profile.max_unsloth_version,
        })),
        "tokenizer_revision": info.get("tokenizer_revision"),
        "chat_template_sha256": info.get("chat_template_sha256"),
        "tokenizer_path": info.get("tokenizer_path")
        or (
            str((profile_file.resolve().parent / profile.fixture_dir).resolve())
            if profile.fixture_dir
            else profile.tokenizer_path
        ),
        "template": info.get(
            "template_details",
            {
                "training_add_generation_prompt": False,
                "masking": "response_only",
                "modes": ["direct", "reasoning"],
            },
        ),
        "max_seq_length": profile.max_seq_length,
        "base_model": profile.base_model,
        "seed": profile.seed,
        "training": dict(profile.training),
        "exported_cases": len(all_case_ids),
        "manifest_version": _manifest.get("version")
        if isinstance(_manifest, dict)
        else None,
        "contract_version": manifest_contract,
        "profile_version": _manifest.get("profile_version")
        if isinstance(_manifest, dict)
        else None,
        "profile_hash": _manifest.get("profile_hash")
        if isinstance(_manifest, dict)
        else None,
    }
    if manifest_errors:
        return TrainingReport(
            **base_report,
            status="failed",
            real_stack_verified=False,
            publication_allowed=False,
            missing=[],
            errors=manifest_errors,
            excluded_case_ids=all_case_ids,
            pairs_checked=0,
            rows_checked=0,
            failed_pairs=len(all_case_ids),
        )
    if renderer is None:
        missing = sorted(set(info.get("missing", [])))
        return TrainingReport(
            **base_report,
            status="unverified",
            real_stack_verified=False,
            publication_allowed=False,
            missing=missing,
            errors=[],
        )

    fatal = sorted(set(info.get("fatal", [])))
    if fatal:
        return TrainingReport(
            **base_report,
            status="failed",
            real_stack_verified=False,
            publication_allowed=False,
            errors=fatal,
            excluded_case_ids=all_case_ids,
            pairs_checked=0,
            rows_checked=0,
            failed_pairs=len(all_case_ids),
        )

    fixture_spec = (
        info.get("template_details", {}).get("spec")
        if info.get("verification_source") == "fixture"
        else None
    )
    failures: list[TrainingFailure] = []
    excluded: set[str] = set()
    pairs_checked = 0
    rows_checked = 0
    failed_pairs = 0
    total_tokens = 0
    trainable_tokens_total = 0
    max_observed = 0
    added_empty_rows = 0
    all_errors: set[str] = set()
    for item, d_line, r_line in _iter_pair_lines(export_path, pairs):
        case_meta = item["case"]
        case_id = case_meta["case_id"]
        split = case_meta.get("split")
        pairs_checked += 1
        pair_errors: list[str] = []
        if d_line is None or r_line is None:
            pair_errors.append("pair_line_missing")
        else:
            rows_checked += 2
            try:
                d_obj = json.loads(d_line)
                r_obj = json.loads(r_line)
                d_messages = d_obj["messages"]
                r_messages = r_obj["messages"]
                if (
                    not isinstance(d_messages, list)
                    or not isinstance(r_messages, list)
                    or len(d_messages) != 3
                    or len(r_messages) != 3
                ):
                    raise ValueError("expected three messages")
                if [m["role"] for m in d_messages] != [
                    "system",
                    "user",
                    "assistant",
                ] or [m["role"] for m in r_messages] != [
                    "system",
                    "user",
                    "assistant",
                ]:
                    raise ValueError("wrong roles")
                if manifest_contract == "v1":
                    if d_messages[1] != r_messages[1]:
                        raise ValueError("context mismatch")
                elif d_messages[:2] != r_messages[:2]:
                    raise ValueError("context mismatch")
                system = d_messages[0]["content"]
                reasoning_system = r_messages[0]["content"]
                user = d_messages[1]["content"]
                d_content = d_messages[2]["content"]
                r_content = r_messages[2]["content"]
                sg2_types = (Sg2Ready, Sg2Blocked, Sg2ClarificationRequired)
                v1_types = (V1Ready, V1Blocked, V1ClarificationRequired)
                if manifest_contract == "v1":
                    d_answer, _ = parse_v1_program_output(
                        d_content, variant="direct"
                    )
                    r_answer, raw_rationale = parse_v1_program_output(
                        r_content, variant="reasoning"
                    )
                    if not isinstance(d_answer, v1_types) or not isinstance(
                        r_answer, v1_types
                    ):
                        raise VariantError(
                            "contract_version_mismatch",
                            "v1 manifest contains a non-v1 answer",
                        )
                    local_issues = validate_rationale_v1_local(
                        raw_rationale, d_answer, None
                    )
                    if local_issues:
                        raise VariantError(
                            "rationale_invalid",
                            ",".join(str(i["code"]) for i in local_issues),
                        )
                    pair_expected = serialize_v1_pair(d_answer, raw_rationale)
                    if pair_expected.direct != d_content:
                        raise VariantError(
                            "noncanonical_json", "direct bytes not canonical"
                        )
                    if pair_expected.reasoning != r_content:
                        raise VariantError(
                            "pair_mismatch", "reasoning bytes not exact pair"
                        )
                else:
                    d_answer = extract_program(d_content, "direct")
                    r_answer = extract_program(r_content, "reasoning")
                    if manifest_contract == "sg-2":
                        if not isinstance(d_answer, sg2_types) or not isinstance(
                            r_answer, sg2_types
                        ):
                            raise VariantError(
                                "contract_version_mismatch",
                                "sg-2 manifest contains a non-sg-2 answer",
                            )
                    elif isinstance(d_answer, sg2_types) or isinstance(
                        r_answer, sg2_types
                    ):
                        raise VariantError(
                            "contract_version_mismatch",
                            "sg-1 manifest contains an sg-2 answer",
                        )
                    canon_d = canonical_json(d_answer.model_dump(mode="json"))
                    canon_r = canonical_json(r_answer.model_dump(mode="json"))
                    if canon_d != canon_r:
                        raise VariantError("pair_mismatch", "variants differ")
                    raw_rationale = extract_rationale(r_content)
                    if manifest_contract == "sg-2":
                        local_rationale = validate_rationale_local(
                            raw_rationale, d_answer, None
                        )
                        if local_rationale:
                            raise VariantError(
                                "rationale_invalid",
                                ",".join(local_rationale),
                            )
                    # Ensure canonical bytes of direct answer and reasoning pair.
                    pair_expected = serialize_pair(d_answer, raw_rationale)
                    if pair_expected.direct != d_content:
                        raise VariantError(
                            "noncanonical_json", "direct bytes not canonical"
                        )
                    if pair_expected.reasoning != r_content:
                        raise VariantError(
                            "pair_mismatch", "reasoning bytes not exact pair"
                        )
            except VariantError as exc:
                pair_errors.append(exc.code)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                pair_errors.append(f"invalid_pair:{type(exc).__name__}")
            if not pair_errors:
                for variant, raw_content in (
                    ("direct", d_content),
                    ("reasoning", r_content),
                ):
                    chosen_system = (
                        reasoning_system
                        if manifest_contract == "v1" and variant == "reasoning"
                        else system
                    )
                    rendered = renderer.render(
                        chosen_system, user, raw_content, variant
                    )
                    checker = (
                        _check_rendered_v1
                        if manifest_contract == "v1"
                        else _check_rendered
                    )
                    variant_errors, stats = checker(
                        renderer=renderer,
                        variant=variant,
                        raw_direct=d_content,
                        raw_reasoning=r_content,
                        raw_rationale=raw_rationale,
                        rendered=rendered,
                        max_seq_length=profile.max_seq_length,
                        fixture_spec=fixture_spec,
                    )
                    if variant_errors:
                        pair_errors.extend(variant_errors)
                    total_tokens += stats["tokens"]
                    trainable_tokens_total += stats["trainable_tokens"]
                    max_observed = max(max_observed, stats["tokens"])
                    if stats["template_added_empty_think"]:
                        added_empty_rows += 1
        if pair_errors:
            unique = sorted(set(pair_errors))
            failures.append(
                TrainingFailure(
                    case_id=case_id,
                    split=str(split) if split is not None else None,
                    variant="pair",
                    errors=unique,
                )
            )
            excluded.add(case_id)
            failed_pairs += 1
            all_errors.update(unique)

    status = "failed" if failures else (
        "fixture_ok" if info.get("verification_source") == "fixture" else "verified"
    )
    real_verified = status == "verified" and info.get(
        "verification_source"
    ) == "local_qwen"
    labels_ok = not any(code in _LABEL_ERROR_CODES for code in all_errors)
    reasoning_ok = not any(
        code in _REASONING_ERROR_CODES for code in all_errors
    )
    json_ok = not any(code in _JSON_ERROR_CODES for code in all_errors)
    end_ok = "response_end_missing" not in all_errors
    return TrainingReport(
        **base_report,
        status=status,
        real_stack_verified=real_verified,
        publication_allowed=bool(not failures and not fatal),
        errors=sorted(all_errors),
        missing=[],
        pairs_checked=pairs_checked,
        rows_checked=rows_checked,
        failed_pairs=failed_pairs,
        excluded_case_ids=sorted(excluded),
        failures=failures,
        max_observed_seq_length=max_observed,
        total_tokens=total_tokens,
        trainable_tokens_total=trainable_tokens_total,
        template_added_empty_think_rows=added_empty_rows,
        labels_boundary_ok=labels_ok,
        reasoning_preserved=reasoning_ok,
        json_complete=json_ok,
        response_end_present=end_ok,
    )


__all__ = [
    "TrainingFailure",
    "TrainingProfile",
    "TrainingProfileError",
    "TrainingReport",
    "check_training",
    "load_training_profile",
]
