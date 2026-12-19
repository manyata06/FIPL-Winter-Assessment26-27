"""Server-side identity for the HTTP API. Nothing here reads ticket text or request-body fields.

Configuration (environment, never from callers):
  API_TOKENS        JSON {"<bearer token>": {"role": "developer", "user": "dev_17"}, ...}
  ASSIGNMENTS_FILE  path to JSON {"T-90001": "dev_17", ...}  (trusted ticket -> assigned developer)

Without a valid bearer token the caller is anonymous and gets the least-privileged (client) view.
A malformed token configuration yields no tokens at all (fail closed). The CLI keeps the
assessment-mandated --user/--assigned-to arguments; there the operator running the command is trusted.
"""
from __future__ import annotations

import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path

from solution.security.access import ROLES


@dataclass(frozen=True)
class Identity:
    role: str
    user: str | None = None


ANONYMOUS = Identity("client", None)


def parse_tokens(raw: str | None) -> dict[str, Identity]:
    try:
        data = json.loads(raw) if raw else {}
        out = {}
        for tok, who in data.items():
            if isinstance(tok, str) and tok and isinstance(who, dict) and who.get("role") in ROLES:
                out[tok] = Identity(who["role"], str(who["user"]) if who.get("user") else None)
        return out
    except Exception:
        return {}


def load_tokens() -> dict[str, Identity]:
    return parse_tokens(os.getenv("API_TOKENS"))


def load_assignments(path: str | Path | None = None) -> dict[str, str]:
    path = path or os.getenv("ASSIGNMENTS_FILE")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path else {}
        return {str(k): str(v) for k, v in data.items() if v}
    except Exception:
        return {}


def resolve_identity(authorization: str | None, tokens: dict[str, Identity]) -> Identity | None:
    """None = credentials supplied but invalid (caller should answer 401). No header = anonymous."""
    if not authorization:
        return ANONYMOUS
    scheme, _, tok = authorization.partition(" ")
    if scheme.lower() != "bearer" or not tok.strip():
        return None
    found = None
    for known, ident in tokens.items():  # constant-time compare against every token
        if hmac.compare_digest(known.encode(), tok.strip().encode()):
            found = ident
    return found
