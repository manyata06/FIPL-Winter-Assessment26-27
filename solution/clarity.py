"""Clarity assessment (R2): detect incomplete tickets, list what is missing, suggest a better description."""
from __future__ import annotations

import re

from solution.preprocessing import informative_tokens

ADMIT_RE = re.compile(
    r"\b(?:i|we)?\s*(?:do not|don't|dont|can't|cannot|couldn't)\s+(?:have|know|find|remember)\s+(?:the\s+|an?\s+|our\s+|which\s+|what\s+|any\s+|yet\s+)*([^.,;?!]{2,60})",
    re.I,
)
GENERIC_MISSING = {
    "finance": ["document or bill number", "exact error message or screenshot"],
    "inventory": ["item and store", "exact error message or screenshot"],
    "sales": ["customer and order number", "exact error message or screenshot"],
    "procurement": ["purchase order or supplier", "exact error message or screenshot"],
    "hr_payroll": ["employee and pay period", "exact error message or screenshot"],
    "other": ["what you are trying to do", "exact error message or screenshot"],
}


def assess(text: str, codes: list[str], module: str) -> tuple[bool, list[str], str | None]:
    missing: list[str] = []
    for m in ADMIT_RE.finditer(text):
        item = (m.group(1) or "").strip(" .")
        item = re.split(r"\s+(?:or|and)\s+", item)[0] if item and len(item) > 40 else item
        for part in re.split(r"\s+or\s+|\s+and\s+", item):
            part = part.strip(" .")
            if part and part not in missing and len(part) > 2:
                missing.append(part)
        if not item:
            missing.append("details of the problem")
    n = len(informative_tokens(text))
    vague = (not codes and n <= 7) or (codes and n <= 3)
    unclear = bool(missing) or vague
    if not unclear:
        return True, [], None
    if vague and not missing:
        missing = ["what exactly you were trying to do", "what happened instead"] + GENERIC_MISSING.get(module, GENERIC_MISSING["other"])
        if codes:
            missing = [m for m in missing if "error message" not in m]
    elif not codes:
        missing.append("exact error message or code")
    missing = list(dict.fromkeys(missing))[:5]
    rewrite = (
        "Please describe what you were doing, what you expected and what happened instead, and include: "
        + "; ".join(missing)
        + "."
    )
    return False, missing, rewrite
