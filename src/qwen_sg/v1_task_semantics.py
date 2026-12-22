"""Context-aware recognition of requested task effects in v1 instructions.

A substring is not an action: ``нанеси`` alone is not dispensing, ``обход``
inside ``необходимые`` is not a route, and a negated verb does not request an
effect.  The helpers below are intentionally independent of identifiers and
catalog contents; they only use instruction wording and local context.
"""

from __future__ import annotations

import re
from typing import Iterable

_HANDOVER_PATTERNS = (
    r"переда[а-яё]*",
    r"отда[а-яё]*",
    r"вруч(?:и|ите|ить|ил|ила|или|ив|енный)[а-яё]*",
    r"hand\s*over",
    r"handover",
    r"give(?:\s+it|\s+to)?",
    r"pass\s+to",
)
_TRANSFER_PATTERNS = (
    r"перенес[а-яё]*",
    r"перенос[а-яё]*",
    r"перемест[а-яё]*",
    r"перелож[а-яё]*",
    r"полож(?:ить|ите|и|у|им|ат|ил|ила|или|ив|енный|ена|ено|ены)",
    r"улож(?:ить|ите|и|у|им|ат|ил|ила|или|ив|енный|ена|ено|ены)",
    r"уб(?:ери|ерите|ирать|ирал|ирала|ирали|ран|ранный)",
    r"transfer",
    r"move",
    r"place",
    r"bring",
)
_PLACE_PATTERN = r"постав(?:ь|ьте|ить|ил|ила|или|ив|ленный|лена|лено|лены)"
_PLACE_MARK_CONTEXT = re.compile(r"(?:отмет|метк|маркер|mark)")
_MARK_PATTERNS = (
    r"отмет[а-яё]*",
    r"метк[а-яё]*",
    r"маркер[а-яё]*",
    r"mark",
)
_MARK_ACTION_PATTERNS = (
    r"отмет[а-яё]*",
    r"маркер[а-яё]*",
    r"mark",
)
_SCAN_PATTERNS = (
    r"скан[а-яё]*",
    r"scan",
    r"проч(?:итай|итайте|итать|ти)\s+(?:метк|код|штрих)[а-яё]*",
)
_APPLY_PATTERNS = (
    r"примени[а-яё]*",
    r"применить",
    r"apply",
)
_NEGATIONS = frozenset(
    {"не", "ни", "без", "нельзя", "запрещено", "запрещен", "not", "without", "never"}
)
_NON_NEGATING_NEXT = {
    "не": frozenset({"только", "забудь", "забудьте", "забывай"}),
    "not": frozenset({"only", "forget"}),
}


def norm_text(text: str) -> str:
    return text.casefold().replace("ё", "е")


def _boundary_pattern(pattern: str) -> re.Pattern[str]:
    # Patterns are Cyrillic/Latin; boundaries prevent matching inside another
    # word (e.g. "обход" inside "необходимые", "нанес" inside "нанесение").
    return re.compile(rf"(?<![а-яa-z]){pattern}")


def _is_negated(low: str, start: int) -> bool:
    prefix = low[max(0, start - 48) : start]
    clause = re.split(r"[.;:!?\n]", prefix)[-1]
    tokens = re.findall(r"[а-яa-z0-9]+", clause)
    if not tokens:
        return False
    window = tokens[-3:]
    for index, token in enumerate(window):
        if token not in _NEGATIONS:
            continue
        following = window[index + 1 :]
        if following and following[0] in _NON_NEGATING_NEXT.get(token, ()):
            continue
        if any(part in {"а", "но", "однако", "зато"} for part in following):
            continue
        return True
    return False


def _has_unnegated(low: str, patterns: Iterable[str]) -> bool:
    for pattern in patterns:
        for match in _boundary_pattern(pattern).finditer(low):
            if not _is_negated(low, match.start()):
                return True
    return False


def _has_mark_context(low: str) -> bool:
    return _has_unnegated(low, (r"отмет[а-яё]*", r"маркер[а-яё]*", r"mark"))


def has_handover_effect(instruction: str) -> bool:
    return _has_unnegated(norm_text(instruction), _HANDOVER_PATTERNS)


def has_transfer_effect(instruction: str) -> bool:
    low = norm_text(instruction)
    if _has_unnegated(low, _TRANSFER_PATTERNS):
        return True
    for match in _boundary_pattern(_PLACE_PATTERN).finditer(low):
        if _is_negated(low, match.start()):
            continue
        nearby = low[max(0, match.start() - 40) : match.start() + 80]
        if _PLACE_MARK_CONTEXT.search(nearby):
            continue
        return True
    return False


def has_mark_effect(instruction: str) -> bool:
    low = norm_text(instruction)
    if _has_unnegated(low, _MARK_ACTION_PATTERNS):
        return True
    if _has_unnegated(low, _MARK_PATTERNS):
        # "прочитай метку" is scanning, not marking, unless a marking verb or
        # marker tool is explicitly present.
        if _has_unnegated(low, _SCAN_PATTERNS) and not _has_mark_context(low):
            return False
        return True
    return False


def has_dispense_effect(instruction: str) -> bool:
    low = norm_text(instruction)
    if _has_unnegated(low, (r"дозатор[а-яё]*", r"дозир[а-яё]*", r"dispens[а-яё]*")):
        return True
    if _has_unnegated(low, (r"материал[а-яё]*", r"герметик[а-яё]*", r"кле(?:й|я|ем|ить)", r"раствор[а-яё]*")):
        # Material wording only counts as dispensing with an apply/dispense verb.
        return _has_unnegated(low, (r"нанес[а-яё]*", r"dispens[а-яё]*", r"apply\s+material"))
    return False


def has_scan_effect(instruction: str) -> bool:
    return _has_unnegated(norm_text(instruction), _SCAN_PATTERNS)


def has_apply_effect(instruction: str) -> bool:
    return _has_unnegated(norm_text(instruction), _APPLY_PATTERNS)


def requested_effects(instruction: str) -> list[str]:
    effects: list[str] = []
    if has_handover_effect(instruction):
        effects.append("handover")
    if has_mark_effect(instruction):
        effects.append("mark")
    if has_scan_effect(instruction):
        effects.append("scan")
    if has_dispense_effect(instruction):
        effects.append("dispense")
    if has_apply_effect(instruction):
        effects.append("apply")
    if has_transfer_effect(instruction):
        effects.append("transfer")
    return effects


__all__ = [
    "has_apply_effect",
    "has_dispense_effect",
    "has_handover_effect",
    "has_mark_effect",
    "has_scan_effect",
    "has_transfer_effect",
    "norm_text",
    "requested_effects",
]
