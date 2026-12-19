"""Knowledge-base ingestion and persistent index.

Only past tickets + module notes are indexed. Practice tickets are rejected by guard.
The index is deterministic: no timestamps, sorted keys, fixed ordering.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from solution.config import ROOT, Settings
from solution.preprocessing import extract_codes, normalize

log = logging.getLogger("solution.index")
PRACTICE_PATH = ROOT / "data" / "tickets" / "practice_tickets.json"
REQUIRED = ("ticket_id", "subject", "description", "solution")


def _practice_ids() -> set[str]:
    try:
        return {x["input"]["ticket_id"] for x in json.loads(PRACTICE_PATH.read_text(encoding="utf-8"))}
    except Exception:  # file absent or unreadable: the structural check below still applies
        return set()


def load_corpus(tickets_path: Path, modules_dir: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Return (sources, chunks). A source is a ticket or module note; chunks point to a source id."""
    tickets_path = Path(tickets_path)
    raw = json.loads(tickets_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("past tickets file must be a JSON list")
    banned = _practice_ids()
    sources: list[dict] = []
    seen: set[str] = set()
    for rec in raw:
        if not isinstance(rec, dict) or "gold" in rec or "input" in rec:
            raise ValueError("refusing to index practice/gold-style records (knowledge base must be past tickets only)")
        if any(not rec.get(k) for k in REQUIRED):
            log.warning("skipping malformed past ticket %s", rec.get("ticket_id"))
            continue
        tid = rec["ticket_id"]
        if tid in banned:
            raise ValueError(f"{tid} is a practice ticket and must not be indexed")
        if tid in seen:
            log.warning("duplicate past ticket %s skipped", tid)
            continue
        seen.add(tid)
        sources.append({**rec, "source_type": "ticket", "id": tid})
    sources.sort(key=lambda s: s["id"])

    modules_dir = Path(modules_dir) if modules_dir else tickets_path.parent.parent / "modules"
    notes = []
    for f in sorted(modules_dir.glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        notes.append({"source_type": "module_note", "id": f"MOD-{f.stem.upper()}", "module": f.stem, "text": text})
    sources += notes

    chunks: list[dict] = []
    for s in sources:
        if s["source_type"] == "ticket":
            parts = [s["subject"], s["description"], s.get("root_cause") or "", s["solution"],
                     " ".join(s.get("error_codes") or []), " ".join(s.get("config_keys") or [])]
            chunks.append({"source_id": s["id"], "text": normalize(" . ".join(p for p in parts if p)),
                           "codes": [c.upper() for c in (s.get("error_codes") or [])] or extract_codes(s["description"])})
        else:
            lines = [ln.strip() for ln in s["text"].splitlines()]
            for ln in lines[1:]:  # first line is a title
                ln = re.sub(r"^[-*]\s*", "", ln)
                if len(ln) >= 25:
                    chunks.append({"source_id": s["id"], "text": f"{s['module']} module note: {ln}", "line": ln, "codes": []})
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    return sources, chunks


def corpus_hash(sources: list[dict], chunks: list[dict]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(f"{c['source_id']}|{c['text']}\n".encode())
    return h.hexdigest()


def build_index(tickets_path: Path, settings: Settings, modules_dir: Path | None = None) -> dict:
    """Build and persist the index; returns the manifest. Running twice yields identical files."""
    from solution.retrieval.hybrid import HybridRetriever

    sources, chunks = load_corpus(tickets_path, modules_dir)
    retr = HybridRetriever(sources, chunks, settings)
    out = settings.index_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "sources.json").write_text(json.dumps(sources, sort_keys=True, indent=1), encoding="utf-8")
    (out / "chunks.json").write_text(json.dumps(chunks, sort_keys=True, indent=1), encoding="utf-8")
    manifest = {
        "n_tickets": sum(s["source_type"] == "ticket" for s in sources),
        "n_module_notes": sum(s["source_type"] == "module_note" for s in sources),
        "n_chunks": len(chunks),
        "dense_backend": retr.dense_name,
        "embedding_model": settings.embedding_model if retr.dense_name == "sbert+faiss" else None,
        "corpus_sha256": corpus_hash(sources, chunks),
    }
    if retr.dense_vectors is not None:
        import numpy as np

        np.save(out / "vectors.npy", retr.dense_vectors)
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=1), encoding="utf-8")
    log.info("index built: %s", manifest)
    return manifest
