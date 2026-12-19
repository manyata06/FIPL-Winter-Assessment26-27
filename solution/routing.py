"""Developer-escalation decision (R4).

Evidence-first: weighted share of nearby knowledge-base tickets that needed a developer, with an exact
error-code match counting fully. Surface signals (post-update regression, duplicate processing, hotfix
versions) only add a capped bonus, so a signal alone cannot flip a ticket.
"""
from __future__ import annotations

import re

SIGNALS = [
    (re.compile(r"\bafter (?:the |an? )?(?:update|upgrade|patch|release)\b|\bsince the (?:update|upgrade)\b", re.I), 0.2),
    (re.compile(r"\b9\.\d+\.\d+\b"), 0.1),
    (re.compile(r"\b(?:twice|duplicate[ds]?|doubled|double[- ]counted|two (?:order|invoice|draft|number)s?)\b", re.I), 0.15),
    (re.compile(r"\b(?:server|database|db|service (?:has )?stopped|hotfix|timed?[- ]?out|deadlock|crash(?:es|ed)?)\b", re.I), 0.15),
]


def is_dev_ticket(src: dict) -> bool:
    return src.get("resolved_by_role") == "developer" or "assigned developer only" in src.get("solution", "").lower()


def developer_score(text_hits: list[list[dict]], sources: dict[str, dict], text: str) -> tuple[float, str | None, dict]:
    """text_hits: retrieval results for the full text and for each sentence. Returns (score, best_dev_ticket, debug)."""
    best_dev, best_dev_s = None, 0.0
    ev = 0.0
    for hits in text_hits:
        tix = [h for h in hits if h["source_type"] == "ticket" and h["score"] >= 0.25][:3]
        if not tix:
            continue
        w = [h["score"] * (2.0 if h["code_match"] else 1.0) for h in tix]
        d = [1.0 if is_dev_ticket(sources[h["id"]]) else 0.0 for h in tix]
        share = sum(wi * di for wi, di in zip(w, d)) / sum(w)
        if tix[0]["code_match"]:
            share = max(share, 1.0 if d[0] else 0.0) if d[0] else share
        top_strength = min(1.0, tix[0]["score"] / 0.45)
        cand = share * top_strength
        if cand > ev:
            ev = cand
        for h, di in zip(tix, d):
            if di and h["score"] > best_dev_s:
                best_dev, best_dev_s = h["id"], h["score"]
    bonus = min(0.3, sum(wt for rx, wt in SIGNALS if rx.search(text)))
    total = min(1.0, ev + (bonus if ev >= 0.2 else bonus * 0.5))
    return round(total, 3), best_dev, {"evidence": round(ev, 3), "signal_bonus": round(bonus, 3)}
