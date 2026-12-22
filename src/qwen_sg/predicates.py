"""Limited predicate grammar and tri-state evaluation.

The grammar is intentionally tiny: ``name(arg, ...)`` where every argument is
one whole token (identifier, integer, finite decimal number, boolean, simple
quoted string, or a ``$parameter`` whole argument).  No Python, no operators,
no nested calls and no string interpolation are ever evaluated.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # pragma: no cover
    from qwen_sg.catalog import Catalog

Truth = bool | Literal["unknown"]

_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_INT_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_NUM_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)\.[0-9]+$")
_STR_RE = re.compile(r'^"([A-Za-z0-9_./\- ]*)"$')
_STR_ONE_RE = re.compile(r"^'([A-Za-z0-9_./\- ]*)'$")
_VAR_RE = re.compile(r"^\$([A-Za-z][A-Za-z0-9_]*)$")
_HEAD_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\((.*)\)$", re.DOTALL)


class PredicateError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PredicateArg:
    kind: Literal["var", "int", "number", "bool", "string", "identifier"]
    value: Any
    raw: str


@dataclass(frozen=True)
class PredicateCall:
    name: str
    args: tuple[PredicateArg, ...]

    def canonical(self) -> str:
        return f"{self.name}({','.join(_render_arg(arg) for arg in self.args)})"


def _render_arg(arg: PredicateArg) -> str:
    if arg.kind == "var":
        return "$" + str(arg.value)
    if arg.kind == "string":
        return json.dumps(str(arg.value), ensure_ascii=False)
    if arg.kind == "bool":
        return "true" if arg.value else "false"
    return str(arg.value)


def parse_predicate(text: str) -> PredicateCall:
    if not isinstance(text, str):
        raise PredicateError("INVALID_PREDICATE", "predicate must be a string")
    text = text.strip()
    if not text:
        raise PredicateError("INVALID_PREDICATE", "empty predicate")
    if any(ch in text for ch in "\r\n\t;{}[]"):
        raise PredicateError("INVALID_PREDICATE", f"forbidden character in predicate: {text!r}")
    match = _HEAD_RE.fullmatch(text)
    if not match:
        raise PredicateError("INVALID_PREDICATE", f"not a predicate call: {text!r}")
    name, inner = match.group(1), match.group(2).strip()
    if not inner:
        args: list[PredicateArg] = []
    else:
        if "(" in inner or ")" in inner:
            raise PredicateError("INVALID_PREDICATE", f"nested calls are forbidden: {text!r}")
        parts = inner.split(",")
        args = []
        for part in parts:
            raw = part.strip()
            if not raw:
                raise PredicateError("INVALID_PREDICATE", f"empty argument in {text!r}")
            args.append(_parse_arg(raw, text))
    return PredicateCall(name=name, args=tuple(args))


def _parse_arg(raw: str, whole: str) -> PredicateArg:
    if raw.startswith("$"):
        match = _VAR_RE.fullmatch(raw)
        if not match:
            raise PredicateError(
                "INVALID_VARIABLE_REFERENCE",
                f"variable must be a whole argument: {raw!r} in {whole!r}",
            )
        return PredicateArg(kind="var", value=match.group(1), raw=raw)
    if raw in ("true", "false"):
        return PredicateArg(kind="bool", value=raw == "true", raw=raw)
    if _IDENT_RE.fullmatch(raw):
        return PredicateArg(kind="identifier", value=raw, raw=raw)
    if _INT_RE.fullmatch(raw):
        value = int(raw)
        return PredicateArg(kind="int", value=value, raw=raw)
    if _NUM_RE.fullmatch(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise PredicateError("INVALID_PREDICATE", f"non-finite number in {whole!r}")
        return PredicateArg(kind="number", value=value, raw=raw)
    for regex in (_STR_RE, _STR_ONE_RE):
        match = regex.fullmatch(raw)
        if match:
            return PredicateArg(kind="string", value=match.group(1), raw=raw)
    raise PredicateError("INVALID_PREDICATE", f"bad argument {raw!r} in {whole!r}")


def canonical_predicate(text: str) -> str:
    return parse_predicate(text).canonical()


def _arg_from_value(value: Any) -> PredicateArg:
    if isinstance(value, bool):
        return PredicateArg("bool", value, "true" if value else "false")
    if isinstance(value, int):
        return PredicateArg("int", value, str(value))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PredicateError("INVALID_PREDICATE", "non-finite numeric argument")
        return PredicateArg("number", value, str(value))
    if isinstance(value, str):
        if not value:
            raise PredicateError("INVALID_PREDICATE", "empty string argument")
        if _IDENT_RE.fullmatch(value):
            return PredicateArg("identifier", value, value)
        if any(ch in value for ch in "\r\n\t;{}[]()\"'"):
            raise PredicateError("INVALID_PREDICATE", "forbidden characters in argument")
        return PredicateArg("string", value, json.dumps(value, ensure_ascii=False))
    raise PredicateError("INVALID_PREDICATE", f"unsupported argument value: {value!r}")


def substitute_call(call: PredicateCall, variables: dict[str, Any]) -> PredicateCall:
    new_args = []
    for arg in call.args:
        if arg.kind == "var":
            if arg.value not in variables:
                raise PredicateError("UNKNOWN_VARIABLE", f"unknown parameter ${arg.value}")
            new_args.append(_arg_from_value(variables[arg.value]))
        else:
            new_args.append(arg)
    return PredicateCall(name=call.name, args=tuple(new_args))


def _check_expected(arg: PredicateArg, value: Any, expected: str, name: str) -> None:
    if expected == "object":
        if not isinstance(value, str):
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: expected object id")
        if not _IDENT_RE.fullmatch(value):
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: bad object id {value!r}")
        return
    if expected == "identifier":
        if not isinstance(value, str) or not _IDENT_RE.fullmatch(value):
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: expected identifier")
        return
    if expected == "string":
        if not isinstance(value, str):
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: expected string")
        return
    if expected == "integer":
        if type(value) is not int:
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: expected integer")
        return
    if expected == "number":
        if type(value) is bool or not isinstance(value, (int, float)):
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: expected number")
        if not math.isfinite(float(value)):
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: non-finite number")
        return
    if expected == "boolean":
        if type(value) is not bool:
            raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: expected boolean")
        return
    if expected == "any":
        return
    raise PredicateError("PREDICATE_ARG_TYPE", f"{name}: unknown expected type {expected!r}")


def validate_call(
    call: PredicateCall,
    catalog: Catalog,
    object_ids: Iterable[str],
    variables: dict[str, Any] | None = None,
) -> PredicateCall:
    """Validate a call against catalog arity/types and known objects.

    Returns the call with variables substituted.  All diagnostics are raised as
    PredicateError; the caller attaches the path.
    """
    if call.name not in catalog.predicates:
        raise PredicateError("UNKNOWN_PREDICATE", f"unknown predicate {call.name!r}")
    spec = catalog.predicates[call.name]
    if len(call.args) != len(spec.arg_types):
        raise PredicateError(
            "PREDICATE_ARITY",
            f"{call.name} expects {len(spec.arg_types)} args, got {len(call.args)}",
        )
    known = set(object_ids)
    resolved_args: list[PredicateArg] = []
    for arg, expected in zip(call.args, spec.arg_types):
        if arg.kind == "var":
            if variables is None or arg.value not in variables:
                raise PredicateError("UNKNOWN_VARIABLE", f"unknown parameter ${arg.value}")
            value = variables[arg.value]
            _check_expected(arg, value, expected, call.name)
            if expected == "object" and value not in known:
                raise PredicateError("UNKNOWN_OBJECT", f"unknown object {value!r}")
            resolved_args.append(_arg_from_value(value))
        else:
            _check_expected(arg, arg.value, expected, call.name)
            if expected == "object" and arg.value not in known:
                raise PredicateError("UNKNOWN_OBJECT", f"unknown object {arg.value!r}")
            resolved_args.append(arg)
    return PredicateCall(name=call.name, args=tuple(resolved_args))


def validate_and_canonicalize(
    text: str,
    catalog: Catalog,
    object_ids: Iterable[str],
    variables: dict[str, Any] | None = None,
) -> str:
    call = parse_predicate(text)
    resolved = validate_call(call, catalog, object_ids, variables)
    return resolved.canonical()


def and_truth(values: Iterable[Truth]) -> Truth:
    unknown = False
    for value in values:
        if value is False:
            return False
        if value == "unknown":
            unknown = True
    if unknown:
        return "unknown"
    return True


def evaluate_canonical(text: str, truth_of: Any) -> Truth:
    """Evaluate a canonical predicate using a callable ``truth_of(str)``."""
    call = parse_predicate(text)
    return truth_of(call.canonical())
