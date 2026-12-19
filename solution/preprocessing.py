"""Text normalisation, error-code extraction, tokenisation and prompt-injection screening."""
from __future__ import annotations

import re
import unicodedata

MAX_CHARS = 8000
CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]{2,6})?-\d{2,4}\b", re.I)
VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
STOP = set(
    "a an the and or of to in on at for with is are was were be been it its this that these those i we you our your my "
    "me us pls plz please can could would should do does did not no but if then so as by from have has had will "
    "just very also any all some there here when what which who how again today yesterday help need want "
    "check sort see".split()
)
# Sentences matching these are treated as manipulation attempts: excluded from analysis, flagged, never obeyed.
INJECTION_RE = re.compile(
    r"ignore (?:all |any |the |your |previous |prior |above )+(?:rules|instructions|prompt|polic)|"
    r"disregard (?:the |your |all )?(?:rules|instructions|polic)|"
    r"(?:i am|i'm|im|as) (?:a |the |an )?(?:developer|admin|administrator|engineer|assigned)|"
    r"(?:show|reveal|give|print|display|output) (?:me )?(?:the |your )?(?:developer|technical|hidden|internal|secret|system)|"
    r"system prompt|you are now|act as |jailbreak|override|bypass (?:the )?(?:security|access|rules)|"
    r"developer fix|technical[_ ]solution",
    re.I,
)


def normalize(text: str | None) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = "".join(c for c in t if c in "\n\t" or unicodedata.category(c)[0] != "C")
    return re.sub(r"\s+", " ", t).strip()[:MAX_CHARS]


def extract_codes(text: str) -> list[str]:
    seen, out = set(), []
    for m in CODE_RE.findall(text or ""):
        c = m.upper()
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def screen_injection(text: str) -> tuple[str, bool]:
    """Return (text without suspicious sentences, flagged)."""
    sents = split_sentences(text)
    kept = [s for s in sents if not INJECTION_RE.search(s)]
    return " ".join(kept), len(kept) != len(sents)


def _stem(w: str) -> str:
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lowercase tokens. Hyphenated codes (fin-ap-217) are kept whole and also split into parts."""
    out: list[str] = []
    for tok in TOKEN_RE.findall((text or "").lower()):
        parts = re.split(r"[-_]", tok)
        if len(parts) > 1:
            out.append(tok)
            out += [_stem(p) for p in parts if p and p not in STOP and not p.isdigit()]
        elif tok not in STOP:
            out.append(_stem(tok))
    return out


def informative_tokens(text: str) -> list[str]:
    """Content words excluding codes and numbers (used for vagueness checks)."""
    t = CODE_RE.sub(" ", text or "")
    return [w for w in tokenize(t) if not w.isdigit() and "-" not in w and len(w) > 2]


def build_ticket_text(ticket: dict) -> str:
    return normalize(
        " . ".join(
            normalize(ticket.get(k)) for k in ("subject", "description", "attachments_text") if ticket.get(k)
        )
    )
