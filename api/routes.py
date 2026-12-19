"""HTTP layer only. All logic lives in the solution package.

Every response is built with render_view() for the *authenticated* identity (bearer token -> server-side role/user)
and the *server-side* assignment table. Request bodies cannot carry a role, user or assignment (extra fields are
rejected), and raw predictions (which contain technical_solution and debug data) are never returned.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from solution.config import ROOT
from solution.security.access import render_view
from solution.security.identity import resolve_identity

router = APIRouter()
MAX_STORED = 1000


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^T-[0-9]{4,6}$")
    created_at: str
    client_id: str
    # Official schema: optional, string enum, NOT nullable -> omit it or send a valid value; explicit null is a 422.
    priority: Literal["P1", "P2", "P3", "P4"] = None  # type: ignore[assignment]
    module: Optional[str] = None
    subject: str = Field(max_length=500)
    description: str = Field(max_length=20000)
    attachments_text: Optional[str] = Field(default=None, max_length=20000)


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tickets: list[TicketIn] = Field(max_length=500)


class ViewIn(BaseModel):
    model_config = ConfigDict(extra="forbid")  # role / user / assigned_to in the body -> 422
    ticket_id: str


def _identity(request: Request):
    ident = resolve_identity(request.headers.get("authorization"), request.app.state.tokens)
    if ident is None:
        raise HTTPException(status_code=401, detail="invalid credentials")
    return ident


def _assigned(request: Request, ticket_id: str) -> str | None:
    a = request.app.state.assignments
    table = a() if callable(a) else a
    return table.get(ticket_id)


def _submission_view(request: Request, pred: dict) -> dict:
    """Responses to /predict never carry technical_solution, for any identity (assigned_to is deliberately None).
    Developers read it through /view."""
    ident = _identity(request)
    return render_view(pred, ident.role, ident.user, None)


def _predict(request: Request, t: TicketIn) -> dict:
    # exclude_unset: absent optional fields stay absent (as in the official schema); explicit nulls were already validated.
    p = request.app.state.assistant.predict(t.model_dump(exclude_unset=True))
    store: OrderedDict = request.app.state.predictions
    store[p["ticket_id"]] = p
    while len(store) > MAX_STORED:
        store.popitem(last=False)
    return p


@router.get("/health")
def health(request: Request):
    a = request.app.state.assistant
    return {"status": "ok", "llm_enabled": a.s.llm_enabled, "mode": "llm" if a.s.llm_enabled else "local-extractive-fallback"}


@router.post("/predict")
def predict(t: TicketIn, request: Request):
    _identity(request)  # reject bad credentials before doing work
    return _submission_view(request, _predict(request, t))


@router.post("/predict/batch")
def predict_batch(b: BatchIn, request: Request):
    _identity(request)
    return {"predictions": [_submission_view(request, _predict(request, t)) for t in b.tickets]}


@router.post("/view")
def view(v: ViewIn, request: Request):
    pred = request.app.state.predictions.get(v.ticket_id)
    ident = _identity(request)
    if pred is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    return render_view(pred, ident.role, ident.user, _assigned(request, v.ticket_id))


@router.get("/metrics")
def metrics():
    f = ROOT / "submission" / "metrics.json"
    if not f.exists():
        raise HTTPException(status_code=404, detail="metrics not generated yet; run `python -m solution evaluate`")
    return json.loads(f.read_text(encoding="utf-8"))
