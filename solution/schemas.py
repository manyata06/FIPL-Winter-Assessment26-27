"""Lightweight validation against the official JSON schemas (no extra dependency)."""
from __future__ import annotations

import re
from pathlib import Path

import json

from solution.config import ROOT

SCHEMA_DIR = ROOT / "data" / "schema"
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _type_ok(v, t):
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def validate(obj, schema: dict, path: str = "$") -> list[str]:
    t = schema.get("type")
    if t and not any(_type_ok(obj, x) for x in (t if isinstance(t, list) else [t])):
        return [f"{path}: expected {t}, got {type(obj).__name__}"]
    if obj is None:
        return []
    errs: list[str] = []
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if isinstance(obj, str):
        if "pattern" in schema and not re.search(schema["pattern"], obj):
            errs.append(f"{path}: does not match {schema['pattern']}")
        if "maxLength" in schema and len(obj) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']}")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: {obj} < {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} > {schema['maximum']}")
    if isinstance(obj, dict):
        errs += [f"{path}: missing '{k}'" for k in schema.get("required", []) if k not in obj]
        if schema.get("additionalProperties") is False:
            errs += [f"{path}: unexpected key '{k}'" for k in obj if k not in schema.get("properties", {})]
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                errs += validate(obj[k], sub, f"{path}.{k}")
    if isinstance(obj, list) and "items" in schema:
        for i, it in enumerate(obj):
            errs += validate(it, schema["items"], f"{path}[{i}]")
    return errs


def _load(name: str) -> dict:
    return json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))


_cache: dict[str, dict] = {}


def schema(name: str) -> dict:
    if name not in _cache:
        _cache[name] = _load(name)
    return _cache[name]


def validate_ticket(ticket) -> list[str]:
    if not isinstance(ticket, dict):
        return ["$: ticket must be a JSON object"]
    errs = validate(ticket, schema("ticket_input.schema.json"))
    ca = ticket.get("created_at")
    if isinstance(ca, str) and not re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", ca):
        errs.append("$.created_at: not a date-time")
    return errs


def validate_prediction(pred) -> list[str]:
    return validate(pred, schema("prediction.schema.json"))
