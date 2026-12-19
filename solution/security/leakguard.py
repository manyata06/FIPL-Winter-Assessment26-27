"""Keeps developer-fix details out of client-safe text, whatever produced that text (templates or an LLM)."""
from __future__ import annotations

import re

DEV_MARKER = re.compile(r"assigned developer only\s*:", re.I)
# Technical identifiers: SOME_CONFIG_KEY, HF-9.2.6-044, hyphenated service names (valuation-worker), versions.
TECH_TOKEN = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|\bHF-[\w.\-]+\b|\b[a-z]+(?:-[a-z]+)+\b|\b\d+\.\d+\.\d+\b")
TECH_WORD = re.compile(r"\b(?:restart|restore|rebuild|apply|patch|hotfix|database|server|worker|queue|cache|renderer|spooler|repair|clear|kill|stop the|reload|lock)\b", re.I)


def _sentences(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


def split_developer_part(solution_text: str) -> tuple[str, str, list[str]]:
    """Split a KB solution into (public_head, developer_text, safe_tail_sentences)."""
    m = DEV_MARKER.search(solution_text)
    if not m:
        return solution_text.strip(), "", []
    head, rest = solution_text[: m.start()].strip(), solution_text[m.end():].strip()
    sents = _sentences(rest)
    dev = sents[0] if sents else ""
    tail = [s for s in sents[1:] if not TECH_TOKEN.search(s) and not TECH_WORD.search(s)]
    dev_all = " ".join([dev] + [s for s in sents[1:] if s not in tail])
    return head, dev_all, tail


def technical_tokens(tech: dict | None) -> set[str]:
    if not tech:
        return set()
    blob = " ".join([tech.get("root_cause_hypothesis") or ""] + list(tech.get("fix_steps") or []) + list(tech.get("affected_components") or []))
    return {t for t in TECH_TOKEN.findall(blob)} | {t for t in re.findall(r"\b[A-Za-z]+-[\w.]+-\d+\b", blob)}


def redact_leaks(text: str, tokens: set[str]) -> tuple[str, bool]:
    out, hit = text, False
    for t in sorted(tokens, key=len, reverse=True):
        if t and t in out:
            out, hit = out.replace(t, "[redacted]"), True
    return out, hit
