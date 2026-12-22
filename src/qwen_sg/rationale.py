"""Authoring and independent checking of short, factual rationales.

The author receives only a public task/case and the already verified sg-1
answer.  The separate checker has no conversation history: it verifies the
rationale against public facts and the program/answer and returns a verdict
with stable error codes.  The offline implementation uses deterministic,
checkable templates and marks their source explicitly.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from qwen_sg.llm.base import canonical_json
from qwen_sg.models import PublicCase, StrictModel

OFFLINE_SOURCE = "offline_template"

_SPECIAL_TOKEN_PATTERNS = (
    re.compile(r"<\|[^>]*\|>"),
    re.compile(r"(?i)<\s*/?\s*(?:system|user|assistant)\b"),
    re.compile(r"\[/?INST\]"),
    re.compile(r"<<\s*/?SYS\s*>>"),
    re.compile(r"```"),
)
_OPEN_TAG_RE = re.compile(r"(?i)<\s*think\s*>")
_CLOSE_TAG_RE = re.compile(r"(?i)<\s*/\s*think\s*>")
_EVENT_NAME_RE = re.compile(
    r"(?i)\b(?:during|before|after|closing)_[A-Za-z0-9_]+\b"
)
_HIDDEN_CLAIM_STEMS = (
    "событ",
    "будущ",
    "перекрыл",
    "произойдет",
    "произойдёт",
    "произошло",
    "случилось",
    "скрыт",
)
_GEOMETRY_STEMS = (
    "координат",
    "сустав",
    "траектори",
    "геометр",
    "сенсор",
)
_HIDDEN_MARKUP_RE = re.compile(
    r"(?i)(?:\bexpected\b|\bworld_facts\b|\bprivate\b|\bhidden\b|"
    r"\btrace_id\b|\bmeta\b|\bseed\b|\banswer_json\b|\bscenario\b|"
    r"\bassistant\b|</?[A-Za-z][A-Za-z0-9_-]*\s*[^>]*>)"
)
_REF_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_ACTION_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")


class RationaleDraft(StrictModel):
    text: str
    source: str = OFFLINE_SOURCE


class RationaleCheckResult(StrictModel):
    verdict: Literal["ok", "reject"]
    errors: list[str]
    source: str = OFFLINE_SOURCE


def _norm(text: str) -> str:
    return " ".join(
        "".join(
            ch for ch in text.casefold().replace("ё", "е") if ch.isalnum() or ch.isspace()
        ).split()
    )


def _collect_actions(answer: dict[str, Any]) -> list[str]:
    actions: list[str] = []
    for procedure in (answer.get("procedures") or {}).values():
        if isinstance(procedure, dict):
            for step in procedure.get("steps") or []:
                if isinstance(step, dict) and isinstance(step.get("action"), str):
                    actions.append(step["action"])
    for task in answer.get("tasks") or []:
        if isinstance(task, dict):
            for step in task.get("steps") or []:
                if isinstance(step, dict) and isinstance(step.get("action"), str):
                    actions.append(step["action"])
    return actions


def _answer_dict(answer: Any) -> dict[str, Any]:
    if hasattr(answer, "model_dump"):
        return answer.model_dump(mode="json")
    if isinstance(answer, dict):
        return answer
    return {}


def author_rationale(
    answer: Any,
    *,
    context: dict[str, Any] | None = None,
    max_tokens: int = 256,
    source: str = OFFLINE_SOURCE,
) -> RationaleDraft:
    """Deterministic offline author; returns explicit source-marked draft."""
    del context, max_tokens
    data = _answer_dict(answer)
    status = data.get("status")
    if status == "blocked":
        text = (
            f"Ответ заблокирован: {data.get('reason', '')}. "
            f"Основание: {', '.join(data.get('evidence') or [])}."
        )
    elif status == "clarification_required":
        text = (
            f"Требуется уточнение: {data.get('question', '')}. "
            f"Не хватает сведений: {', '.join(data.get('missing') or [])}."
        )
    else:
        goals = list(data.get("goals") or [])
        actions = _collect_actions(data)
        if "place_on_seat" in actions or "confirm_placement" in actions:
            if any(
                action in {"mark_point", "scan_label", "dispense_path"}
                for action in actions
            ):
                text = (
                    "Программа сначала выполняет разрешённое действие из каталога, "
                    "затем переносит деталь, отпускает её на свободном разрешённом месте "
                    "и подтверждает результат: " + ", ".join(goals) + "."
                )
            else:
                text = (
                    "Программа переносит деталь, отпускает её на свободном разрешённом месте "
                    "и подтверждает размещение: " + ", ".join(goals) + "."
                )
        elif any(
            action in {"dispense_path", "scan_label", "mark_point"}
            for action in actions
        ):
            text = (
                "Программа использует совместимый инструмент и разрешённое действие каталога "
                "с проверкой условий, затем подтверждает результат: "
                + ", ".join(goals)
                + "."
            )
        else:
            ordered_results: list[str] = []
            tasks = data.get("tasks") or []
            if isinstance(tasks, list):
                for task in sorted(
                    (t for t in tasks if isinstance(t, dict)),
                    key=lambda t: (t.get("priority", 0), str(t.get("id", ""))),
                ):
                    result = task.get("result")
                    if isinstance(result, str):
                        ordered_results.append(result)
            if not ordered_results:
                ordered_results = goals
            text = (
                "Программа передаёт предметы по одному в порядке приоритета задач: "
                + ", ".join(ordered_results)
                + "; после подтверждения каждой передачи выполняется обязательный отвод."
            )
    return RationaleDraft(text=text, source=source)


def generate_rationale(
    answer: Any,
    *,
    context: dict[str, Any] | None = None,
    max_tokens: int = 256,
) -> str:
    return author_rationale(
        answer, context=context, max_tokens=max_tokens
    ).text


def _strict_order_claim(normalized: str) -> bool:
    claims = (
        r"перестав",
        r"поменять местами",
        r"в любом порядке",
        r"порядок[^.;]{0,40}(?:не важ|не имеет знач|произвол|люб)",
        r"допустим любой порядок",
        r"задачи независим",
        r"не ограничивает перестанов",
        r"без ограничений порядка",
        r"ограничений порядка нет",
    )
    for pattern in claims:
        for match in re.finditer(pattern, normalized):
            start = match.start()
            prefix = normalized[:start]
            if pattern == r"перестав" and re.search(
                r"(?:^|\s)(?:не|нельзя|запрещено|запрещен[ао]?)\s+(?:\w+\s+)?$",
                prefix,
            ):
                continue
            return True
    return False


def validate_rationale_local(
    rationale: str,
    answer: Any | None = None,
    case: PublicCase | None = None,
    *,
    max_tokens: int = 256,
) -> list[str]:
    """Local length/link/special-token/tag validation with stable codes."""
    errors: list[str] = []
    if not isinstance(rationale, str) or not rationale.strip():
        return ["empty_rationale"]
    if "\n" in rationale or "\r" in rationale:
        errors.append("multiline_rationale")

    open_tags = list(_OPEN_TAG_RE.finditer(rationale))
    close_tags = list(_CLOSE_TAG_RE.finditer(rationale))
    if open_tags or close_tags:
        if len(open_tags) > 1:
            errors.append("duplicate_think_tag")
        elif close_tags:
            errors.append("nested_think_tag")
        elif open_tags[0].start() > 0:
            # A single tag inside ordinary prose is nested/embedded markup.
            errors.append("nested_think_tag")
        else:
            errors.append("special_tokens")
    for pattern in _SPECIAL_TOKEN_PATTERNS:
        if pattern.search(rationale):
            errors.append("special_tokens")
            break
    if any(ch in rationale for ch in "{}"):
        errors.append("embedded_data")

    if _EVENT_NAME_RE.search(rationale):
        errors.append("event_leak")
    normalized = _norm(rationale)
    if any(stem in normalized for stem in _HIDDEN_CLAIM_STEMS):
        errors.append("hidden_event_claim")
    if _HIDDEN_MARKUP_RE.search(rationale):
        errors.append("hidden_markup")
    if any(stem in normalized for stem in _GEOMETRY_STEMS):
        errors.append("geometry_claim")

    if (
        case is not None
        and case.technology.dependencies
        and _strict_order_claim(normalized)
    ):
        errors.append("strict_order_permutation_claim")

    if case is not None:
        object_ids = {obj.id for obj in case.objects}
        for match in _REF_RE.finditer(rationale):
            ref = match.group(1)
            if ref not in object_ids and ref not in {"object"}:
                errors.append("unknown_reference")
                break

    tokens = len(re.findall(r"\w+|[^\w\s]", rationale, flags=re.UNICODE))
    if tokens > max_tokens or len(rationale) > max_tokens * 8:
        errors.append("too_long")
    if tokens == 0:
        errors.append("empty_rationale")

    if errors:
        return _dedupe(errors)

    if answer is not None:
        data = _answer_dict(answer)
        status = data.get("status")
        if status == "ready":
            if not data.get("goals") or not data.get("tasks"):
                errors.append("program_missing")
        elif status == "blocked":
            if not data.get("reason") or not data.get("evidence"):
                errors.append("blocked_basis_missing")
        elif status == "clarification_required" and (
            not data.get("question") or not data.get("missing")
        ):
            errors.append("clarification_basis_missing")
    return _dedupe(errors)


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


def _grounding_errors(
    answer: Any,
    rationale: str,
    case: PublicCase | None,
) -> list[str]:
    """Independent support check: claims must rest on public facts/answer."""
    data = _answer_dict(answer)
    status = data.get("status")
    normalized = _norm(rationale)

    if status == "blocked":
        evidence = [str(item) for item in (data.get("evidence") or [])]
        if not evidence:
            return ["blocked_basis_missing"]
        tokens: set[str] = set()
        for expr in evidence:
            for part in re.split(r"[^A-Za-z0-9_\u0400-\u04FF]+", expr):
                if len(part) >= 4:
                    tokens.add(part.casefold())
        for part in re.split(
            r"[^A-Za-z0-9_\u0400-\u04FF]+", str(data.get("reason") or "")
        ):
            if len(part) >= 5:
                tokens.add(part.casefold())
        if tokens and not any(token in normalized for token in tokens):
            return ["unsupported_claim"]
        return []

    if status == "clarification_required":
        tokens = set()
        for part in re.split(
            r"[^A-Za-z0-9_\u0400-\u04FF]+", str(data.get("question") or "")
        ):
            if len(part) >= 4:
                tokens.add(part.casefold())
        for item in data.get("missing") or []:
            for part in re.split(r"[^A-Za-z0-9_\u0400-\u04FF]+", str(item)):
                if len(part) >= 3:
                    tokens.add(part.casefold())
        if tokens and not any(token in normalized for token in tokens):
            return ["unsupported_claim"]
        return []

    if status == "ready":
        allowed: set[str] = set()
        for goal in data.get("goals") or []:
            for part in re.split(r"[^A-Za-z0-9_\u0400-\u04FF]+", str(goal)):
                if len(part) >= 3:
                    allowed.add(part.casefold())
        for action in _collect_actions(data):
            allowed.add(action.casefold())
        for task in data.get("tasks") or []:
            if isinstance(task, dict):
                if isinstance(task.get("id"), str):
                    allowed.add(task["id"].casefold())
                if isinstance(task.get("result"), str):
                    for part in re.split(
                        r"[^A-Za-z0-9_\u0400-\u04FF]+", task["result"]
                    ):
                        if len(part) >= 3:
                            allowed.add(part.casefold())
                for step in task.get("steps") or []:
                    if isinstance(step, dict):
                        if isinstance(step.get("action"), str):
                            allowed.add(step["action"].casefold())
                        for option in step.get("motion") or []:
                            if isinstance(option, dict) and isinstance(
                                option.get("planner"), str
                            ):
                                allowed.add(option["planner"].casefold())
                            if isinstance(option, dict) and isinstance(
                                option.get("planners"), list
                            ):
                                for planner in option["planners"]:
                                    if isinstance(planner, str):
                                        allowed.add(planner.casefold())
                                        for part in planner.split("/"):
                                            if len(part) >= 3:
                                                allowed.add(part.casefold())
        allowed.update(
            {
                "порядок",
                "задач",
                "метод",
                "альтернатив",
                "ограничен",
                "зависим",
                "приоритет",
                "подход",
                "переда",
                "захват",
                "отпуск",
                "отвод",
                "цел",
                "инструмент",
                "мест",
                "операц",
                "каталог",
                "услови",
                "обход",
                "детал",
                "кубик",
            }
        )
        if case is not None:
            for obj in case.objects:
                allowed.add(obj.id.casefold())
            for dep in case.technology.dependencies:
                for part in re.split(
                    r"[^A-Za-z0-9_\u0400-\u04FF]+",
                    f"{dep.before} {dep.after}",
                ):
                    if len(part) >= 3:
                        allowed.add(part.casefold())
            for key in case.technology.parameters:
                allowed.add(key.casefold())
        if not any(token in normalized for token in allowed):
            return ["unsupported_claim"]

        # A rationale mentioning a snake_case action not present in the
        # program's actions/goals is an unsupported program claim.
        actions = {action.casefold() for action in _collect_actions(data)}
        prose = {token.casefold() for token in _ACTION_RE.findall(rationale)}
        goal_tokens = {
            part.casefold()
            for goal in data.get("goals") or []
            for part in re.split(r"[^A-Za-z0-9_]+", str(goal))
            if part
        }
        for token in prose:
            if token in actions or token in goal_tokens:
                continue
            if token in {
                "sg_1",
                "place_on_seat",
                "confirm_placement",
            }:
                continue
            # Catalog action names not used by this program.
            if token.startswith(("place_", "move_", "confirm_", "close_", "open_", "retreat", "mark_", "scan_", "dispense_", "dismount_")):
                return ["unsupported_claim"]
        return []
    return ["status_claim_mismatch"]


def rationale_check_result(
    answer: Any,
    rationale: str,
    *,
    context: dict[str, Any] | None = None,
    max_tokens: int = 256,
    source: str = OFFLINE_SOURCE,
) -> dict[str, Any]:
    """Independent checker over public facts + verified answer; no history."""
    case = None
    if isinstance(context, dict) and all(
        key in context for key in ("catalog", "objects")
    ):
        try:
            from qwen_sg.models import public_case_from_raw

            data = dict(context)
            data.setdefault("task", "task")
            case = public_case_from_raw(data)
        except Exception:  # noqa: BLE001
            case = None
    errors = validate_rationale_local(
        rationale, answer, case, max_tokens=max_tokens
    )
    if not errors:
        errors.extend(_grounding_errors(answer, rationale, case))
    errors = _dedupe(errors)
    return RationaleCheckResult(
        verdict="ok" if not errors else "reject",
        errors=errors,
        source=source,
    ).model_dump(mode="json")


__all__ = [
    "OFFLINE_SOURCE",
    "RationaleCheckResult",
    "RationaleDraft",
    "author_rationale",
    "canonical_json",
    "generate_rationale",
    "rationale_check_result",
    "validate_rationale_local",
]
