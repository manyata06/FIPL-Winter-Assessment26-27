import dataclasses
import json
import tempfile
from pathlib import Path

from solution.config import ROOT, load_settings
from solution.pipeline import Assistant

_CACHE: dict = {}


def settings(**kw):
    d = _CACHE.setdefault("dir", tempfile.mkdtemp(prefix="idx_"))
    return dataclasses.replace(load_settings(), index_dir=Path(d), llm_enabled=False, openai_api_key="", **kw)


def assistant(**kw) -> Assistant:
    if "asst" not in _CACHE or kw:
        a = Assistant(settings(**kw))
        if not kw:
            _CACHE["asst"] = a
        return a
    return _CACHE["asst"]


def ticket(tid="T-95001", subject="", description="", module=None, **extra):
    t = {"ticket_id": tid, "created_at": "2026-12-01T09:00:00Z", "client_id": "C-900", "priority": "P3",
         "module": module, "subject": subject, "description": description, "attachments_text": None}
    t.update(extra)
    return t


def practice():
    return json.loads((ROOT / "data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
