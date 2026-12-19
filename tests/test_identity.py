import json
import os
import tempfile
from pathlib import Path

from solution.security.access import render_view
from solution.security.identity import ANONYMOUS, Identity, load_assignments, parse_tokens, resolve_identity

TOK = parse_tokens(json.dumps({"abc": {"role": "developer", "user": "d1"}, "bad": {"role": "root", "user": "x"}, "s": {"role": "support"}}))


def test_parse_tokens_validates_roles_and_fails_closed_on_garbage():
    assert set(TOK) == {"abc", "s"} and TOK["abc"] == Identity("developer", "d1")
    assert parse_tokens("not json") == {} and parse_tokens(None) == {} and parse_tokens('["x"]') == {}


def test_resolve_identity():
    assert resolve_identity(None, TOK) == ANONYMOUS and ANONYMOUS.role == "client"
    assert resolve_identity("Bearer abc", TOK) == Identity("developer", "d1")
    assert resolve_identity("bearer abc", TOK).user == "d1"
    for bad in ("Bearer nope", "Bearer ", "Basic abc", "abc", "Bearer abcd"):
        assert resolve_identity(bad, TOK) is None


def test_assignments_missing_or_broken_file_is_empty():
    assert load_assignments("/no/such/file.json") == {}
    f = Path(tempfile.mkdtemp()) / "a.json"
    f.write_text("{bad")
    assert load_assignments(f) == {}
    f.write_text(json.dumps({"T-1": "d1", "T-2": ""}))
    assert load_assignments(f) == {"T-1": "d1"}


def test_identity_to_view_end_to_end_without_http():
    pred = {"ticket_id": "T-1", "visibility": "technical_restricted", "requires_technical_team": True,
            "classification": {"module": "inventory"}, "solution": {"summary": "s", "steps": [], "audience": "client"},
            "technical_solution": {"root_cause_hypothesis": "r", "fix_steps": ["secret"], "affected_components": []}, "citations": [], "confidence": 0.5}
    assign = {"T-1": "d1"}
    for header, expect in [(None, False), ("Bearer s", False), ("Bearer abc", True)]:
        ident = resolve_identity(header, TOK)
        v = render_view(pred, ident.role, ident.user, assign.get("T-1"))
        assert ("technical_solution" in v) == expect
    assert "technical_solution" not in render_view(pred, "developer", "d1", assign.get("T-2"))  # unassigned ticket
