"""The five official metrics, exactly as defined in validation/VALIDATION.md. All values rounded to 4 dp."""
from __future__ import annotations

import json
import math
from pathlib import Path


def f1(pred_pos: list[bool], gold_pos: list[bool]) -> float:
    tp = sum(p and g for p, g in zip(pred_pos, gold_pos))
    fp = sum(p and not g for p, g in zip(pred_pos, gold_pos))
    fn = sum((not p) and g for p, g in zip(pred_pos, gold_pos))
    if tp + fp == 0:
        return 1.0 if not any(gold_pos) else 0.0
    return 2 * tp / (2 * tp + fp + fn)


def compute_metrics(preds: list[dict], golds: list[dict]) -> dict:
    n = len(golds)
    acc = sum(p["solvable_by_ai"]["value"] == g["solvable_by_ai"] for p, g in zip(preds, golds)) / n
    clarity = f1([not p["clarity"]["is_clear"] for p in preds], [not g["is_clear"] for g in golds])
    tech = f1([bool(p["requires_technical_team"]) for p in preds], [bool(g["requires_technical_team"]) for g in golds])
    rel = [(p, g) for p, g in zip(preds, golds) if g.get("relevant_source_ids")]
    hit = (sum(any(c["id"] in g["relevant_source_ids"] for c in p["citations"]) for p, g in rel) / len(rel)) if rel else 0.0
    cost = sum(p["telemetry"]["cost_usd"] for p in preds) / n
    return {
        "solvability_accuracy": round(acc, 4),
        "clarity_f1": round(clarity, 4),
        "technical_routing_f1": round(tech, 4),
        "citation_hit_rate": round(hit, 4),
        "avg_cost_usd_per_ticket": round(cost, 4),
    }


def extra_diagnostics(preds: list[dict], golds: list[dict]) -> dict:
    lat = sorted(p["telemetry"]["latency_ms"] for p in preds)
    p95 = lat[min(len(lat) - 1, math.ceil(0.95 * len(lat)) - 1)] / 1000
    return {
        "module_accuracy": round(sum(p["classification"]["module"] == g["module"] for p, g in zip(preds, golds)) / len(golds), 4),
        "p95_latency_s": round(p95, 3),
        "mean_confidence": round(sum(p["confidence"] for p in preds) / len(preds), 3),
        "fallback_predictions": sum(bool(p.get("debug", {}).get("fallback")) for p in preds),
        "llm_calls": sum(p.get("debug", {}).get("llm_calls", 0) for p in preds),
        "input_tokens": sum(p["telemetry"]["input_tokens"] for p in preds),
        "output_tokens": sum(p["telemetry"]["output_tokens"] for p in preds),
        "embedding_api_calls": 0,
    }


def evaluate_file(assistant, gold_path: Path, out_path: Path | None, candidate_name: str) -> tuple[dict, list[dict], dict]:
    items = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    preds = assistant.predict_many([x["input"] for x in items])
    golds = [x["gold"] for x in items]
    if [p["ticket_id"] for p in preds] != [x["input"]["ticket_id"] for x in items]:
        raise RuntimeError("predictions are not aligned one-to-one with gold tickets")
    metrics = compute_metrics(preds, golds)
    result = {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": Path(gold_path).name,
        "n_tickets": len(items),
        "metrics": metrics,
    }
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result, preds, extra_diagnostics(preds, golds)
