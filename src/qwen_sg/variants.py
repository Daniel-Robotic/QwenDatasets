"""Strict paired serializers/extractors for direct and reasoning variants.

``direct`` is exactly the canonical sg-1 JSON bytes\\n\\n" + direct`` (design §6).
Extraction never cuts JSON out of arbitrary prose with a regular expression:
the single real prefix is checked byte-for-byte and the remaining bytes are
parsed by the strict sg-1 parser.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from qwen_sg.llm.base import canonical_json
from qwen_sg.models import Answer, AnswerParseError, StrictModel, parse_answer

Variant = Literal["direct", "reasoning"]
VARIANTS: tuple[str, ...] = ("direct", "reasoning")
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"

_OPEN_TAG_RE = re.compile(r"(?i)<\s*think\s*>")
_CLOSE_TAG_RE = re.compile(r"(?i)<\s*/\s*think\s*>")


class VariantError(ValueError):
    """Strict variant serialization/extraction failure with stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class Pair(StrictModel):
    direct: str
    reasoning: str


def canonical_answer_json(answer: Answer | dict[str, Any]) -> str:
    if hasattr(answer, "model_dump"):
        data = answer.model_dump(mode="json")
    else:
        data = answer
    return canonical_json(data)


def _validate_rationale_for_pair(rationale: str) -> str:
    if not isinstance(rationale, str):
        raise VariantError("invalid_rationale", "rationale must be a string")
    if not rationale.strip():
        raise VariantError("invalid_rationale", "rationale must not be empty")
    if rationale != rationale.strip():
        raise VariantError(
            "invalid_rationale", "rationale must not have surrounding whitespace"
        )
    if "\n" in rationale or "\r" in rationale:
        raise VariantError("invalid_rationale", "rationale must be one line")
    if _OPEN_TAG_RE.search(rationale):
        if len(_OPEN_TAG_RE.findall(rationale)) > 1:
            raise VariantError(
                "invalid_rationale", "rationale contains duplicated think tags"
            )
        raise VariantError(
            "invalid_rationale", "rationale contains nested think tag"
        )
    if _CLOSE_TAG_RE.search(rationale):
        raise VariantError("invalid_rationale", "rationale contains think close tag")
    if any(token in rationale for token in ("<|", "|>", "[INST]", "<<SYS>>", "```")):
        raise VariantError(
            "invalid_rationale", "rationale contains special or markup tokens"
        )
    if "{" in rationale or "}" in rationale:
        raise VariantError(
            "invalid_rationale", "rationale contains embedded structured data"
        )
    return rationale


def serialize_pair(answer: Answer, rationale: str) -> Pair:
    """Serialize one verified answer and rationale into both variants."""
    rationale = _validate_rationale_for_pair(rationale)
    direct = canonical_answer_json(answer)
    # Validate direct round-trip through the strict parser so a broken answer
    # can never be published as a pair.
    try:
        parse_answer(direct)
    except AnswerParseError as exc:
        raise VariantError("invalid_answer", exc.message) from exc
    reasoning = (
        THINK_OPEN + "\n" + rationale + "\n" + THINK_CLOSE + "\n\n" + direct
    )
    return Pair(direct=direct, reasoning=reasoning)


def _parse_strict_json(json_part: str) -> Answer:
    try:
        return parse_answer(json_part)
    except AnswerParseError as exc:
        if "extra data" in exc.message.lower():
            raise VariantError("trailing_data", "unexpected data after JSON") from exc
        raise VariantError("invalid_json", exc.message) from exc


def extract_rationale(content: str) -> str:
    """Validate a reasoning content string and return its rationale part."""
    if not isinstance(content, str):
        raise VariantError("invalid_content", "content must be a string")
    open_matches = list(_OPEN_TAG_RE.finditer(content))
    close_matches = list(_CLOSE_TAG_RE.finditer(content))

    if not open_matches:
        if close_matches:
            raise VariantError("damaged_close_tag", "close tag without open tag")
        if not content.startswith(THINK_OPEN):
            raise VariantError("missing_think_prefix", "missing think prefix")
        raise VariantError("damaged_prefix", "malformed think prefix")

    if len(open_matches) > 1:
        second = open_matches[1]
        first = open_matches[0]
        # A second opening tag after non-empty text inside the block is a
        # nested tag; adjacent opening tags are duplicates.
        if close_matches and first.end() < second.start() < close_matches[0].start():
            between = content[first.end() : second.start()]
            if between.strip():
                raise VariantError(
                    "nested_think_tag", "nested think tag inside rationale"
                )
            raise VariantError(
                "duplicate_think_tag", "duplicated think opening tag"
            )
        if second.start() > first.end():
            between = content[first.end() : second.start()]
            if between.strip():
                raise VariantError(
                    "nested_think_tag", "nested think tag inside rationale"
                )
        raise VariantError("duplicate_think_tag", "duplicated think opening tag")

    open_match = open_matches[0]
    if open_match.group(0) != THINK_OPEN or open_match.start() != 0:
        raise VariantError("damaged_prefix", "reasoning must start with <think>")

    if len(close_matches) == 0:
        raise VariantError("damaged_close_tag", "missing think closing tag")
    if len(close_matches) > 1:
        raise VariantError(
            "duplicate_close_tag", "duplicated think closing tag"
        )
    close_match = close_matches[0]
    if close_match.group(0) != THINK_CLOSE:
        raise VariantError("damaged_close_tag", "malformed think closing tag")

    rest = content[len(THINK_OPEN) :]
    if not rest.startswith("\n"):
        raise VariantError("damaged_prefix", "opening tag must be followed by LF")
    body_start = len(THINK_OPEN) + 1
    close_index = close_match.start() - body_start
    if close_index < 0:
        raise VariantError("damaged_close_tag", "closing tag occurs before opening")
    before_close = content[body_start : close_match.start()]
    if not before_close.endswith("\n"):
        raise VariantError(
            "damaged_close_tag", "closing tag must be preceded by LF"
        )
    rationale = before_close[:-1]
    if not rationale.strip():
        raise VariantError("empty_rationale", "rationale must not be empty")
    if "\n" in rationale or "\r" in rationale:
        raise VariantError("multiline_rationale", "rationale must be one line")
    if _OPEN_TAG_RE.search(rationale):
        raise VariantError("nested_think_tag", "nested think tag in rationale")
    if _CLOSE_TAG_RE.search(rationale):
        raise VariantError("nested_think_tag", "close tag in rationale")

    after_close = content[close_match.end() :]
    if not after_close.startswith("\n\n"):
        raise VariantError(
            "damaged_separator", "closing tag must be followed by two LF"
        )
    json_part = after_close[2:]
    if not json_part.startswith("{"):
        raise VariantError(
            "damaged_separator", "JSON must immediately follow the two LF"
        )
    return rationale


def extract_program(content: str, variant: str) -> Answer:
    """Strictly extract the sg-1 answer from a direct/reasoning record."""
    if variant not in VARIANTS:
        raise VariantError("invalid_variant", f"unknown variant {variant!r}")
    if not isinstance(content, str):
        raise VariantError("invalid_content", "content must be a string")
    if variant == "direct":
        if _OPEN_TAG_RE.search(content) or _CLOSE_TAG_RE.search(content):
            raise VariantError("think_tag_in_direct", "think tag in direct content")
        if not content.startswith("{"):
            if content.lstrip().startswith("{"):
                raise VariantError(
                    "noncanonical_json", "leading whitespace around JSON"
                )
            raise VariantError("invalid_json", "direct content must be JSON")
        answer = _parse_strict_json(content)
        canonical = canonical_answer_json(answer)
        if content != canonical:
            raise VariantError(
                "noncanonical_json", "direct content is not canonical JSON"
            )
        return answer

    # reasoning variant
    open_matches = list(_OPEN_TAG_RE.finditer(content))
    close_matches = list(_CLOSE_TAG_RE.finditer(content))
    if not open_matches:
        if close_matches:
            raise VariantError("damaged_close_tag", "close tag without open tag")
        raise VariantError("missing_think_prefix", "missing think prefix")
    if len(open_matches) > 1:
        # Run the common rationale validator to classify nested/duplicate.
        extract_rationale(content)

    rationale = extract_rationale(content)
    if not rationale.strip():
        raise VariantError("empty_rationale", "rationale must not be empty")
    close_match = next(iter(_CLOSE_TAG_RE.finditer(content)))
    after_close = content[close_match.end() :]
    if not after_close.startswith("\n\n"):
        raise VariantError(
            "damaged_separator", "closing tag must be followed by two LF"
        )
    json_part = after_close[2:]
    if not json_part.startswith("{"):
        if json_part.startswith(" "):
            raise VariantError(
                "damaged_separator", "JSON must immediately follow the two LF"
            )
        raise VariantError("trailing_data", "unexpected data after prefix")
    if json_part.rstrip() != json_part:
        # Trailing whitespace/prose after the JSON is not a valid pair.
        try:
            parsed = parse_answer(json_part)
        except AnswerParseError as exc:
            if "extra data" in exc.message.lower():
                raise VariantError(
                    "trailing_data", "unexpected data after JSON"
                ) from exc
            raise VariantError("invalid_json", exc.message) from exc
        canonical = canonical_answer_json(parsed)
        if json_part != canonical:
            raise VariantError(
                "noncanonical_json", "JSON after prefix is not canonical"
            )
        return parsed
    answer = _parse_strict_json(json_part)
    canonical = canonical_answer_json(answer)
    if json_part != canonical:
        raise VariantError(
            "noncanonical_json", "JSON after prefix is not canonical"
        )
    return answer


__all__ = [
    "THINK_CLOSE",
    "THINK_OPEN",
    "VARIANTS",
    "Pair",
    "VariantError",
    "canonical_answer_json",
    "extract_program",
    "extract_rationale",
    "serialize_pair",
]
