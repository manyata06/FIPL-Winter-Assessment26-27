"""Evaluation-integrity checks: no practice data in the index/code, metrics recomputed independently, cost basis."""
import glob
import json
from pathlib import Path

from solution.config import ROOT
from solution.retrieval.index import load_corpus
from tests.conftest_helpers import assistant, practice


def test_index_contains_only_past_tickets_and_module_notes():
    a = assistant()
    a.retriever  # make sure the index exists
    idx = Path(a.s.index_dir)
    blob = "".join((idx / f).read_text(encoding="utf-8") for f in ("sources.json", "chunks.json", "manifest.json"))
    practice_ids = {x["input"]["ticket_id"] for x in practice()}
    assert not [i for i in practice_ids if i in blob]
    past = json.loads((ROOT / "data/tickets/past_tickets.json").read_text(encoding="utf-8"))
    expect = {t["ticket_id"] for t in past} | {f"MOD-{Path(f).stem.upper()}" for f in glob.glob(str(ROOT / "data/modules/*.txt"))}
    assert set(a.retriever.sources) == expect
    # nothing from practice *gold* either (reference solutions are unique long strings)
    for x in practice():
        ref = x["gold"].get("reference_solution") or ""
        assert not ref or ref[:60] not in blob


def test_code_contains_no_practice_ids_or_gold_ids():
    code = "".join(open(f, encoding="utf-8").read() for f in glob.glob(str(ROOT / "solution/**/*.py"), recursive=True))
    ids = {x["input"]["ticket_id"] for x in practice()} | {s for x in practice() for s in x["gold"]["relevant_source_ids"]}
    assert not [i for i in ids if i in code]


def test_metrics_recomputed_independently_by_ticket_id():
    from solution.evaluation import evaluate_file

    res, preds, _ = evaluate_file(assistant(), ROOT / "data/tickets/practice_tickets.json", None, "x")
    items = {x["input"]["ticket_id"]: x["gold"] for x in practice()}
    by_id = {p["ticket_id"]: p for p in preds}
    assert set(by_id) == set(items) and len(preds) == 20  # no ticket missing, none excluded
    solv = sum(by_id[i]["solvable_by_ai"]["value"] is items[i]["solvable_by_ai"] for i in items) / 20
    def f1(pos_pred, pos_gold):
        tp = len(pos_pred & pos_gold); fp = len(pos_pred - pos_gold); fn = len(pos_gold - pos_pred)
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    clar = f1({i for i in items if by_id[i]["clarity"]["is_clear"] is False}, {i for i in items if items[i]["is_clear"] is False})
    tech = f1({i for i in items if by_id[i]["requires_technical_team"] is True}, {i for i in items if items[i]["requires_technical_team"] is True})
    rel = [i for i in items if items[i]["relevant_source_ids"]]
    hit = sum(bool({c["id"] for c in by_id[i]["citations"]} & set(items[i]["relevant_source_ids"])) for i in rel) / len(rel)
    cost = sum(by_id[i]["telemetry"]["cost_usd"] for i in items) / 20
    m = res["metrics"]
    assert (m["solvability_accuracy"], m["clarity_f1"], m["technical_routing_f1"], m["citation_hit_rate"], m["avg_cost_usd_per_ticket"]) == \
        (round(solv, 4), round(clar, 4), round(tech, 4), round(hit, 4), round(cost, 4))


def test_cost_is_zero_because_nothing_external_was_called():
    from solution.evaluation import evaluate_file

    _, preds, diag = evaluate_file(assistant(), ROOT / "data/tickets/practice_tickets.json", None, "x")
    assert diag["llm_calls"] == 0 and diag["input_tokens"] == 0 and diag["output_tokens"] == 0 and diag["embedding_api_calls"] == 0
    assert all(p["telemetry"]["cost_usd"] == 0 and "no-llm" in p["telemetry"]["model"] for p in preds)
    assert diag["fallback_predictions"] == 0
