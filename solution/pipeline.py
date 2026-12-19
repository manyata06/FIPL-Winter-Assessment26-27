"""End-to-end ticket processing. Deterministic decisions in code; the LLM (optional) only phrases the answer.

Confidence (R7) is computed from evidence, never taken from an LLM:
    conf = min(1, best_cited_score / 0.6)            retrieval evidence (fused score, exact error-code match included)
           * ticket quality: clear 1.0; unclear x0.6 and capped at 0.45 (see compute_confidence)
           * (0.8 + 0.2 * classification_margin)     how decisively the module was identified
    capped at 0.95, rounded to 2 decimals; <= 0.15 when nothing grounded was found (abstention).
For manual (non-solvable) tickets, confidence is the confidence in that routing decision.
"""
from __future__ import annotations

import logging
import re

from solution.clarity import assess
from solution.classification import classify_module, solvability
from solution.config import Settings, load_settings
from solution.generation import build_solution
from solution.preprocessing import build_ticket_text, extract_codes, screen_injection, split_sentences, tokenize
from solution.retrieval import load_retriever
from solution.routing import developer_score
from solution.schemas import validate_prediction, validate_ticket
from solution.security.leakguard import redact_leaks, technical_tokens
from solution.telemetry import Telemetry

log = logging.getLogger("solution.pipeline")


UNCLEAR_FACTOR = 0.6
UNCLEAR_CAP = 0.45  # an answer to an under-specified ticket is never better than "probably not enough to go on"


def compute_confidence(best_evidence: float, clear: bool, margin: float) -> float:
    """Evidence strength x ticket quality x classification margin. Clear tickets: unchanged formula, cap 0.95.
    Unclear tickets lack the details needed to confirm any retrieved answer applies, so they are scaled down and
    capped below 0.5 however strong a (possibly coincidental) retrieval match is."""
    ev = min(1.0, best_evidence / 0.6)
    conf = ev * (0.8 + 0.2 * margin)
    if clear:
        return round(min(0.95, conf), 2)
    return round(min(UNCLEAR_CAP, conf * UNCLEAR_FACTOR), 2)


def fallback_prediction(ticket_id: str, reason: str, tel: Telemetry, settings: Settings, module: str = "other") -> dict:
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": reason[:380]},
        "clarity": {"is_clear": False, "missing_information": ["manual review needed"],
                    "suggested_rewrite": "A person will review this ticket and contact you if more details are needed."},
        "classification": {"module": module},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "telemetry": tel.finish(settings),
        "debug": {"fallback": True},
    }


class Assistant:
    def __init__(self, settings: Settings | None = None, retriever=None, llm_opener=None):
        self.s = settings or load_settings()
        self._retr = retriever
        self._opener = llm_opener

    @property
    def retriever(self):
        if self._retr is None:
            self._retr = load_retriever(self.s)
        return self._retr

    # ------------------------------------------------------------------
    def predict(self, ticket) -> dict:
        """Always returns a schema-valid prediction; never raises."""
        tel = Telemetry()
        tid = ticket.get("ticket_id") if isinstance(ticket, dict) and isinstance(ticket.get("ticket_id"), str) else "UNKNOWN"
        try:
            errs = validate_ticket(ticket)
            if errs:
                return fallback_prediction(tid, "Malformed ticket: " + "; ".join(errs)[:300], tel, self.s)
            pred = self._predict(ticket, tel)
            verrs = validate_prediction(pred)
            if verrs:
                raise ValueError("invalid prediction: " + "; ".join(verrs[:3]))
            return pred
        except Exception as e:
            log.exception("ticket %s failed", tid)
            return fallback_prediction(tid, f"Processing error ({type(e).__name__}); routed to a person.", tel, self.s)

    def predict_many(self, tickets: list) -> list[dict]:
        return [self.predict(t) for t in tickets]

    # ------------------------------------------------------------------
    def _predict(self, ticket: dict, tel: Telemetry) -> dict:
        s, r = self.s, self.retriever
        raw = build_ticket_text(ticket)
        text, injected = screen_injection(raw)  # manipulative sentences never reach analysis
        text = text or raw[:200]
        codes = extract_codes(text)

        hits = r.search(text)
        seg_hits = [r.search(x, k=4) for x in split_sentences(text)[:6] if len(tokenize(x)) >= 4] if len(split_sentences(text)) > 1 else []
        module, margin, mscores = classify_module(text, codes, ticket.get("module"), hits, r.kb_modules)
        hits = r.search(text, module=module if module != "other" else None)

        solv, sconf, sreason = solvability(text, hits, r.sources)
        clear, missing, rewrite = assess(text, codes, module)
        dev_s, dev_src, dev_dbg = developer_score([hits] + seg_hits, r.sources, text)
        need_dev = solv and dev_s >= s.dev_threshold

        t_hits = [h for h in hits if h["source_type"] == "ticket" and h["score"] >= s.cite_min_score][:3]
        n_hits = [h for h in hits if h["source_type"] == "module_note" and h["score"] >= s.note_min_score][:2]
        pref = [h for h in n_hits if h["id"] == f"MOD-{module.upper()}"] or n_hits
        n_hits = pref[:1]
        cited = t_hits + n_hits if solv else []
        similar = [h["id"] for h in hits if h["source_type"] == "ticket" and h["score"] >= s.similar_min_score][:3]

        best = max((h["score"] for h in cited), default=0.0)
        abstain = solv and best < s.min_evidence
        if abstain:
            cited, t_hits, n_hits = [], [], []

        if not solv:
            conf = round(min(0.95, sconf), 2)
            visibility, solution, tech = "manual", None, None
            need_dev = False
            sol_reason = sreason
        else:
            gen_tickets = [r.sources[h["id"]] for h in t_hits]
            gen_notes = [dict(r.sources[h["id"]], line=h["chunk"].get("line")) for h in n_hits]
            if need_dev and dev_src and dev_src not in [t["id"] for t in gen_tickets]:
                gen_tickets.append(r.sources[dev_src])
            if gen_notes and (not gen_tickets or (t_hits and n_hits[0]["score"] > t_hits[0]["score"] + 0.05)):
                gen_tickets = [t for t in gen_tickets if need_dev and dev_src == t["id"]]
            gen, gdbg = build_solution(s, text, gen_tickets, gen_notes, need_dev, clear, missing, tel, self._opener)
            solution, tech = gen["solution"], gen["technical_solution"]
            visibility = "technical_restricted" if need_dev else "direct"
            sol_reason = sreason
            conf = compute_confidence(best, clear, margin)
            if abstain or not gen["grounded"]:
                conf = min(conf, 0.15)
                solution = {"summary": "No close match was found in the knowledge base, so no confident answer can be given. "
                                       "The ticket needs a person to review it.",
                            "steps": ([ "The technical team has been notified."] if need_dev else []) +
                                     ["Support reviews the ticket and contacts the client if needed."],
                            "audience": "support"}
                if not need_dev:
                    tech = None

        pred = {
            "ticket_id": ticket["ticket_id"],
            "solvable_by_ai": {"value": solv, "confidence": round(sconf, 2), "reason": sol_reason},
            "clarity": {"is_clear": clear, "missing_information": missing, "suggested_rewrite": rewrite},
            "classification": {"module": module},
            "requires_technical_team": bool(need_dev),
            "visibility": visibility,
            "solution": solution,
            "technical_solution": tech if need_dev else None,
            "citations": [
                {"source_type": h["source_type"], "id": h["id"], "relevance": round(h["score"], 2),
                 "quote": _quote(r, h)} for h in cited
            ],
            "similar_ticket_ids": similar,
            "confidence": conf,
        }
        _guard(pred)
        dbg = {
            "retrieval_backend": r.dense_name,
            "top_hits": [{"id": h["id"], "score": h["score"], "dense": h["dense"], "bm25": h["bm25"], "code": h["code_match"]} for h in hits[:5]],
            "module_scores": {k: round(v, 2) for k, v in mscores.items()},
            "classification_margin": margin,
            "developer_score": dev_s, **dev_dbg,
            "injection_flagged": injected,
            "abstained": bool(abstain),
            "generation": locals().get("gdbg", {"generation": "none"}),
            "decision_mode": "rules+hybrid-retrieval",
        }
        dbg["llm_calls"] = tel.llm_calls  # measured; embeddings are local, so no embedding API calls exist
        pred["debug"] = dbg
        pred["telemetry"] = tel.finish(s)
        return pred


def _quote(r, h) -> str | None:
    src = r.sources[h["id"]]
    t = src.get("description") if src["source_type"] == "ticket" else h["chunk"].get("line")
    return re.sub(r"\s+", " ", t or "")[:200] or None  # client-written text or public support note; never the developer fix


def _guard(pred: dict) -> None:
    """Last line of defence: no developer-fix token may appear in any client-visible field."""
    toks = technical_tokens(pred.get("technical_solution"))
    if not toks:
        return
    sol = pred.get("solution")
    if sol:
        sol["summary"], _ = redact_leaks(sol["summary"], toks)
        sol["steps"] = [redact_leaks(x, toks)[0] for x in sol["steps"]]
    pred["solvable_by_ai"]["reason"], _ = redact_leaks(pred["solvable_by_ai"]["reason"], toks)
    for c in pred["citations"]:
        if c.get("quote"):
            c["quote"], _ = redact_leaks(c["quote"], toks)
