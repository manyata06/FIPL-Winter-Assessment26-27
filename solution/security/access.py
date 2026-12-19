"""Role-based visibility (R5). Enforced here in application code, never by prompts.

The viewer's identity comes only from the caller (CLI/API arguments), never from ticket text.
Views are built from a whitelist of fields, so new fields stay private until added deliberately.
"""
from __future__ import annotations

ROLES = ("client", "support", "functional", "developer")


def can_view_technical(role: str | None, user: str | None, assigned_to: str | None) -> bool:
    if role != "developer":
        return False
    u, a = (user or "").strip(), (assigned_to or "").strip()
    return bool(u) and bool(a) and u == a


def _public(pred: dict) -> dict:
    sol = pred.get("solution")
    return {
        "ticket_id": pred.get("ticket_id"),
        "classification": pred.get("classification"),
        "visibility": pred.get("visibility"),
        "requires_technical_team": bool(pred.get("requires_technical_team")),
        "clarity": pred.get("clarity"),
        "solution": ({"summary": sol.get("summary"), "steps": list(sol.get("steps") or []), "audience": sol.get("audience")}
                     if isinstance(sol, dict) else None),
        "solvable_by_ai": pred.get("solvable_by_ai"),
        "telemetry": pred.get("telemetry"),
        "citations": [{"id": c.get("id"), "source_type": c.get("source_type")} for c in pred.get("citations") or []],
        "confidence": pred.get("confidence"),
    }


def render_view(pred: dict, role: str, user: str | None = None, assigned_to: str | None = None) -> dict:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
    v = _public(pred)
    v["viewer_role"] = role
    technical = bool(pred.get("requires_technical_team"))
    manual = pred.get("visibility") == "manual"
    if role == "client":
        if technical:
            v["status"] = "Your ticket has been escalated to the technical team."
        elif manual:
            v["status"] = "Your ticket has been passed to our team for manual handling."
        if (pred.get("clarity") or {}).get("is_clear"):
            v.pop("clarity", None)
    elif technical:
        v["status"] = "This ticket is technical and is handled by the assigned developer."
    elif manual:
        v["status"] = "Routed to a person (not handled by AI)."
    if technical and can_view_technical(role, user, assigned_to) and isinstance(pred.get("technical_solution"), dict):
        ts = pred["technical_solution"]
        v["technical_solution"] = {
            "root_cause_hypothesis": ts.get("root_cause_hypothesis"),
            "fix_steps": list(ts.get("fix_steps") or []),
            "affected_components": list(ts.get("affected_components") or []),
        }
    return v
