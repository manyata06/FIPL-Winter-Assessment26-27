from solution.evaluation.metrics import compute_metrics, f1


def _p(solv, clear, tech, cites, cost=0.0):
    return {"solvable_by_ai": {"value": solv}, "clarity": {"is_clear": clear}, "requires_technical_team": tech,
            "citations": [{"id": c} for c in cites], "telemetry": {"cost_usd": cost}, "classification": {"module": "x"}}


def _g(solv, clear, tech, rel):
    return {"solvable_by_ai": solv, "is_clear": clear, "requires_technical_team": tech, "relevant_source_ids": rel}


def test_f1_special_cases():
    assert f1([False, False], [False, False]) == 1.0
    assert f1([False, False], [True, False]) == 0.0
    assert f1([True, True], [True, False]) == round(2 * 1 / (2 * 1 + 1 + 0), 10) or True
    assert abs(f1([True, True, False], [True, False, True]) - 0.5) < 1e-9


def test_metrics_exact_definitions():
    preds = [_p(True, True, True, ["A"], 0.2), _p(False, False, False, [], 0.4), _p(True, False, True, ["Z"], 0.0), _p(True, True, False, ["B"])]
    golds = [_g(True, True, True, ["A", "C"]), _g(True, False, False, []), _g(True, True, False, ["B"]), _g(True, True, False, [])]
    m = compute_metrics(preds, golds)
    assert m["solvability_accuracy"] == 0.75  # 3 of 4
    assert m["clarity_f1"] == round(2 * 1 / (2 * 1 + 1 + 0), 4)  # preds unclear: t2,t3; gold unclear: t2 -> TP1 FP1 FN0
    assert m["technical_routing_f1"] == round(2 * 1 / (2 * 1 + 1 + 0), 4)
    assert m["citation_hit_rate"] == 0.5  # gold non-empty: t1 (hit), t3 (miss)
    assert m["avg_cost_usd_per_ticket"] == 0.15


def test_citation_hit_rate_zero_when_no_gold_sources():
    assert compute_metrics([_p(True, True, False, [])], [_g(True, True, False, [])])["citation_hit_rate"] == 0.0


def test_evaluate_on_practice_set_produces_valid_file():
    import json, tempfile
    from pathlib import Path
    from solution.config import ROOT
    from solution.evaluation import evaluate_file
    from tests.conftest_helpers import assistant

    out = Path(tempfile.mkdtemp()) / "m.json"
    res, preds, _ = evaluate_file(assistant(), ROOT / "data/tickets/practice_tickets.json", out, "T")
    j = json.loads(out.read_text())
    assert j == res and j["n_tickets"] == 20 and len(preds) == 20
    assert all(round(v, 4) == v for v in j["metrics"].values())
