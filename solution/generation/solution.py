"""Grounded solution building: extractive (always available) with optional LLM phrasing."""
from __future__ import annotations

import logging
import re

from solution.config import Settings
from solution.generation.llm import llm_complete
from solution.security.leakguard import redact_leaks, split_developer_part, technical_tokens

log = logging.getLogger("solution.generation")

NO_EVIDENCE = "No close match was found in the knowledge base, so no confident answer can be given. The ticket needs a person to review it."
ESCALATED = "This looks like a technical problem and has been escalated to the technical team."
COMPONENT_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|\b[a-z]+(?:-[a-z]+)+\b")


def _components(text: str) -> list[str]:
    return list(dict.fromkeys(COMPONENT_RE.findall(text)))


def build_extractive(tickets: list[dict], notes: list[dict], need_dev: bool, clear: bool, missing: list[str]) -> dict:
    """tickets/notes: evidence sources (best first). Returns {solution, technical_solution, grounded}."""
    steps: list[str] = []
    tech = None
    grounded = bool(tickets or notes)
    if tickets:
        t = tickets[0]
        head, dev_text, tail = split_developer_part(t["solution"])
        if dev_text:  # developer-only ticket: public text is the head + safe tail only
            summary = head or ESCALATED
            steps = tail[:2]
            if need_dev:
                steps = [ESCALATED] + steps
        else:
            summary = head
            steps = [s for s in (t.get("resolution_steps") or [])]
        if need_dev:
            src = next((x for x in tickets if split_developer_part(x["solution"])[1]), None)
            if src:
                _, d, _ = split_developer_part(src["solution"])
                tech = {
                    "root_cause_hypothesis": src.get("root_cause") or "See similar past ticket.",
                    "fix_steps": [s for s in (src.get("resolution_steps") or [])] + [d],
                    "affected_components": _components(d + " " + " ".join(src.get("resolution_steps") or [])),
                }
    elif notes:
        line = notes[0].get("line") or notes[0]["text"]
        summary = f"Based on the support notes for this module: {line}"
        steps = []
    else:
        summary = NO_EVIDENCE
        steps = ["Support reviews the ticket and contacts the client if needed."]
    if need_dev and not summary.strip().endswith(ESCALATED) and ESCALATED not in steps:
        steps = [ESCALATED] + steps
    if need_dev and tech is None:
        tech = {
            "root_cause_hypothesis": "Unconfirmed: no close developer-resolved precedent in the knowledge base.",
            "fix_steps": ["Reproduce the issue and inspect application and job logs.", "Check for a known hotfix for the installed version."],
            "affected_components": [],
        }
    if not clear and missing:
        steps = [f"To confirm this answer, please provide: {', '.join(missing)}."] + steps
    sol = {"summary": summary.strip(), "steps": steps[:6], "audience": "client"}
    return {"solution": sol, "technical_solution": tech if need_dev else None, "grounded": grounded}


def build_solution(settings: Settings, ticket_text: str, tickets: list[dict], notes: list[dict], need_dev: bool,
                   clear: bool, missing: list[str], tel, opener=None) -> tuple[dict, dict]:
    """Return (result, debug). Uses the LLM when enabled and evidence exists; otherwise (or on failure) extractive."""
    base = build_extractive(tickets, notes, need_dev, clear, missing)
    dbg = {"generation": "extractive-fallback", "llm_error": None}
    if not settings.llm_enabled or not base["grounded"]:
        return base, dbg
    evidence = [{"id": s["id"], "text": s.get("solution") or s.get("line") or s["text"]} for s in (tickets + notes)[:4]]
    try:
        kw = {"opener": opener} if opener else {}
        out, usage = llm_complete(settings, ticket_text, evidence, need_dev, **kw)
        tel.add_llm(usage, settings.llm_model)
        if not isinstance(out.get("summary"), str) or not isinstance(out.get("steps"), list):
            raise ValueError("malformed LLM JSON")
        tech = out.get("technical") if need_dev and isinstance(out.get("technical"), dict) else base["technical_solution"]
        public_steps = [str(s) for s in out["steps"]][:6]
        summary = out["summary"]
        # Safety net in code: strip any developer-fix token from client-safe fields.
        toks = technical_tokens(tech) | technical_tokens(base["technical_solution"])
        summary, h1 = redact_leaks(summary, toks)
        public_steps, h2 = zip(*[redact_leaks(s, toks) for s in public_steps]) if public_steps else ((), ())
        if need_dev and ESCALATED not in public_steps:
            public_steps = (ESCALATED, *public_steps)
        if not clear and missing:
            public_steps = (f"To confirm this answer, please provide: {', '.join(missing)}.", *public_steps)
        dbg.update(generation="llm", llm_leak_redacted=bool(h1 or any(h2)))
        return {"solution": {"summary": summary, "steps": list(public_steps)[:6], "audience": "client"},
                "technical_solution": tech if need_dev else None, "grounded": True}, dbg
    except Exception as e:  # network, timeout, bad JSON, bad key: never fail the ticket
        dbg["llm_error"] = f"{type(e).__name__}: {str(e)[:120]}"
        log.warning("LLM generation failed (%s); using extractive answer", dbg["llm_error"])
        return base, dbg
