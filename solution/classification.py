"""Module classification (R6) and AI-solvability (R1).

Module score = error-code prefix (strong) + domain vocabulary hits + similarity-weighted votes from retrieved
knowledge-base sources + a very small prior from the portal-selected module (which is often wrong).
Solvability = explicit non-support request patterns + the kind of ticket nearest neighbours turned out to be.
"""
from __future__ import annotations

import re

from solution.config import MODULES

CODE_PREFIX = {"FIN": "finance", "INV": "inventory", "SAL": "sales", "PRC": "procurement", "HR": "hr_payroll"}

# General ERP vocabulary per module (a domain lexicon, not ticket-specific answers).
LEXICON: dict[str, list[str]] = {
    "finance": ["bank", "cash book", "cashbook", "ledger", "closed month", "month close", "closing the month", "period",
                "trial balance", "statement", "voucher", "petty cash", "supplier bill", "bill", "reconcil", "expense claim",
                "journal", "accounting", "payment", "posting", "posted", "balance", "cancelled payment",
                "new year", "tax", "payable", "receivable"],
    "inventory": ["stock", "batch", "serial", "warehouse", "store", "count", "shelf", "label", "pallet", "carton",
                  "reserv", "transfer", "valuation", "value run", "quality hold", "use-by", "expiry", "goods issue", "tool loan",
                  "crate", "bin", "pieces", "inspection"],
    "sales": ["customer", "quote", "price list", "discount", "credit limit", "credit check", "delivery note", "sales order",
              "salesperson", "order owner", "rate", "invoice", "return", "credit note", "webshop",
              "call-back", "wrong language", "print choice", "order draft", "government number"],
    "procurement": ["purchase order", "supplier", "buyer", "goods receipt", "requisition", "catalogue", "catalog", "vendor",
                    "approval history", "reminder", "buying"],
    "hr_payroll": ["payslip", "slip", "salary", "pay run", "payroll", "employee", "leave", "attendance", "timesheet",
                   "department", "contract", "clock", "pay plan", "absent"],
    "other": ["training", "vpn", "scanner", "laptop", "hardware", "licence", "license", "renewal", "time zone",
              "sign-in", "sign in", "log in", "portal", "attach", "auditor", "role change", "export is grey", "dashboard",
              "migrate", "old system"],
}
_LEX_RE = {m: [re.compile(r"\b" + re.escape(k), re.I) for k in kws] for m, kws in LEXICON.items()}


def lexicon_scores(text: str) -> dict[str, float]:
    return {m: float(sum(1 for r in rs if r.search(text))) for m, rs in _LEX_RE.items()}


def code_modules(codes: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for c in codes:
        m = CODE_PREFIX.get(c.split("-")[0])
        if m:
            out[m] = out.get(m, 0.0) + 1.0
    return out


def infer_kb_module(src: dict) -> str:
    """Label a knowledge-base ticket. The declared portal module is unreliable, so it is only a tie-break."""
    text = " ".join([src.get("subject", ""), src.get("description", ""), src.get("root_cause", "") or "", src.get("solution", "")])
    sc = lexicon_scores(text)
    for m, v in code_modules(src.get("error_codes") or []).items():
        sc[m] += 3 * v
    if src.get("module") in sc:
        sc[src["module"]] += 0.5
    best = max(sc, key=lambda m: (sc[m], m != "other"))
    return best if sc[best] >= 1 else "other"


def classify_module(text: str, codes: list[str], declared: str | None, hits: list[dict], kb_modules: dict[str, str]) -> tuple[str, float, dict]:
    """Return (module, margin 0..1, scores)."""
    sc = {m: 0.0 for m in (*MODULES, "other")}
    for m, v in lexicon_scores(text).items():
        sc[m] += v
    for m, v in code_modules(codes).items():
        sc[m] += 3.0 * v
    for h in hits[:5]:
        m = kb_modules.get(h["id"])
        if m:
            sc[m] += 4.0 * h["score"]
    if declared in sc:
        sc[declared] += 0.4
    ranked = sorted(sc.items(), key=lambda kv: (-kv[1], kv[0] == "other"))
    (best, top), (_, second) = ranked[0], ranked[1]
    if top < 1.0:
        return "other", 0.2, sc
    # "other" only wins when its own evidence clearly dominates the best ERP module.
    margin = (top - second) / top if top else 0.0
    return best, round(max(0.0, min(1.0, margin)), 3), sc


# ---- solvability (R1) -----------------------------------------------------------------
NON_SUPPORT_RE = re.compile(
    r"\b(?:build|create|develop|design|add|make)\b[^.]{0,40}\b(?:new|custom)\b[^.]{0,30}\b(?:feature|screen|dashboard|report|module|app|page|integration|workflow)\b|"
    r"\bnew (?:feature|dashboard|module|report|screen)\b|\bcustomi[sz]ation\b|\btraining\b|\btrain (?:our|the|new)\b|"
    r"\b(?:price|cost|quote|quotation)\b[^.]{0,30}\b(?:licen[cs]e|renewal|users|training|session)\b|"
    r"\blicen[cs]e (?:renewal|cost|price)\b|\bhow much (?:does|will|is)\b[^.]{0,40}\b(?:cost|licen[cs]e)\b|"
    r"\b(?:migrate|bring|move|import)\b[^.]{0,40}\b(?:years? of|old system|legacy)\b|"
    r"\b(?:connect|integrate|link)\b[^.]{0,30}\b(?:webshop|website|web shop|shop|third.party)\b[^.]{0,40}\b(?:automatically|no connection|have no)\b|"
    r"\b(?:vpn|scanner|laptop|printer hardware|wifi|wi-fi)\b",
    re.I,
)
MANUAL_SOLUTION_RE = re.compile(r"project team|account manager|client's it|client it", re.I)


def kb_is_manual(src: dict) -> bool:
    return bool(MANUAL_SOLUTION_RE.search(src.get("solution", ""))) and not src.get("error_codes")


def solvability(text: str, hits: list[dict], sources: dict[str, dict]) -> tuple[bool, float, str]:
    """Return (solvable, confidence, reason). Reasons never contain developer-only detail."""
    m = NON_SUPPORT_RE.search(text)
    top_t = next((h for h in hits if h["source_type"] == "ticket"), None)
    nb_manual = bool(top_t and top_t["score"] >= 0.3 and kb_is_manual(sources[top_t["id"]]))
    if m and nb_manual:
        return False, 0.9, "Request is a service, training, pricing or project request, not a product problem; similar past tickets went to a person."
    if m:
        return False, 0.78, "Request reads as a new feature, training, pricing or project request rather than a product problem."
    if nb_manual and top_t["score"] >= 0.45:
        return False, 0.65, "Closest past ticket was a non-support request that was passed to a person."
    conf = 0.85 if (top_t and top_t["score"] >= 0.35) else 0.7
    return True, conf, "Describes a product problem that support can attempt to resolve."
