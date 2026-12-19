"""Command line: index | predict | evaluate | view (see docs/BUILD.md)."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from solution.config import load_settings
from solution.pipeline import Assistant, fallback_prediction
from solution.security.access import ROLES, render_view
from solution.telemetry import Telemetry


def read_jsonl_tickets(path: Path) -> list:
    """One entry per non-empty line; unparsable lines become a placeholder dict so they still get a prediction."""
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            out.append({"ticket_id": f"INVALID-LINE-{n}", "_malformed": True})
    return out


def cmd_index(a) -> int:
    from solution.retrieval import build_index

    m = build_index(Path(a.tickets), load_settings(), Path(a.modules) if a.modules else None)
    print(json.dumps(m, indent=2, sort_keys=True))
    return 0


def cmd_predict(a) -> int:
    s = load_settings()
    asst = Assistant(s)
    tickets = read_jsonl_tickets(Path(a.input))
    with open(a.output, "w", encoding="utf-8") as f:
        for t in tickets:
            if isinstance(t, dict) and t.get("_malformed"):
                p = fallback_prediction(t["ticket_id"], "Input line is not valid JSON; routed to a person.", Telemetry(), s)
            else:
                p = asst.predict(t)
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"wrote {len(tickets)} predictions to {a.output}", file=sys.stderr)
    return 0


def cmd_evaluate(a) -> int:
    from solution.evaluation import evaluate_file

    s = load_settings()
    name = a.candidate_name or s.candidate_name
    result, preds, extra = evaluate_file(Assistant(s), Path(a.gold), Path(a.out), name)
    print(json.dumps(result, indent=2))
    print("diagnostics (not written to metrics.json):", json.dumps(extra), file=sys.stderr)
    if a.predictions_out:
        Path(a.predictions_out).write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in preds) + "\n", encoding="utf-8")
    return 0


def cmd_view(a) -> int:
    found = None
    for line in Path(a.predictions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            if p.get("ticket_id") == a.ticket_id:
                found = p
                break
    if found is None:
        print(json.dumps({"error": f"ticket {a.ticket_id} not found"}))
        return 1
    print(json.dumps(render_view(found, a.role, a.user, a.assigned_to), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="solution")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index", help="build the knowledge-base index")
    i.add_argument("--tickets", required=True)
    i.add_argument("--modules", help="module notes directory (default: <tickets dir>/../modules)")
    i.set_defaults(fn=cmd_index)
    pr = sub.add_parser("predict", help="analyse tickets from JSONL")
    pr.add_argument("--input", required=True)
    pr.add_argument("--output", required=True)
    pr.set_defaults(fn=cmd_predict)
    e = sub.add_parser("evaluate", help="compute the five metrics")
    e.add_argument("--gold", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--candidate-name")
    e.add_argument("--predictions-out", help="optional: also save predictions as JSONL")
    e.set_defaults(fn=cmd_evaluate)
    v = sub.add_parser("view", help="show a ticket as a given viewer")
    v.add_argument("--predictions", required=True)
    v.add_argument("--ticket-id", required=True)
    v.add_argument("--role", required=True, choices=ROLES)
    v.add_argument("--user")
    v.add_argument("--assigned-to")
    v.set_defaults(fn=cmd_view)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
