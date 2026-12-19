import json

from solution.pipeline import Assistant
from tests.conftest_helpers import assistant, settings, ticket
import dataclasses


def test_malformed_ticket_gets_safe_fallback():
    p = assistant().predict({"ticket_id": "T-95010", "subject": "x"})  # missing required fields
    assert p["visibility"] == "manual" and p["ticket_id"] == "T-95010" and p["confidence"] == 0.0
    assert assistant().predict("not a dict")["ticket_id"] == "UNKNOWN"


def test_no_retrieval_results_abstains():
    p = assistant().predict(ticket(subject="Unknown thing", description="zzzqx wibble frobnicate quux across the plinth"))
    assert p["citations"] == [] and p["confidence"] <= 0.15
    assert "No close match" in p["solution"]["summary"]


def test_batch_one_prediction_per_ticket_same_ids_and_telemetry():
    ts = [ticket(f"T-9510{i}", "Bill cannot post", "FIN-AP-217 old month bill") for i in range(5)]
    ps = assistant().predict_many(ts + [{"bad": 1}])
    assert [p["ticket_id"] for p in ps[:5]] == [t["ticket_id"] for t in ts] and len(ps) == 6
    for p in ps:
        t = p["telemetry"]
        assert t["latency_ms"] >= 0 and t["input_tokens"] == 0 and t["cost_usd"] == 0 and "no-llm" in t["model"]


def test_missing_api_credentials_uses_marked_fallback():
    a = Assistant(dataclasses.replace(settings(), llm_enabled=False))
    p = a.predict(ticket(subject="Bill cannot post", description="FIN-AP-217 old month bill"))
    assert p["debug"]["generation"]["generation"] == "extractive-fallback" and "no-llm" in p["telemetry"]["model"]


def _llm_settings():
    return dataclasses.replace(settings(), llm_enabled=True, openai_api_key="test-key", llm_model="mock-model", price_in_per_1m=1.0, price_out_per_1m=2.0)


class _Resp:
    def __init__(self, payload): self.payload = payload
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self): return json.dumps(self.payload).encode()


def test_llm_failure_falls_back_without_dropping_ticket():
    def boom(req, timeout=None): raise TimeoutError("slow")
    a = Assistant(_llm_settings(), retriever=assistant().retriever, llm_opener=boom)
    p = a.predict(ticket(subject="Bill cannot post", description="FIN-AP-217 old month bill"))
    assert p["visibility"] != "manual" and p["debug"]["generation"]["llm_error"].startswith("TimeoutError")
    assert p["telemetry"]["cost_usd"] == 0 and "no-llm" in p["telemetry"]["model"]


def test_llm_success_records_measured_tokens_and_cost_and_redacts_leaks():
    content = {"summary": "Run VAL_LOCK cleanup.", "steps": ["Restart valuation-worker now"],
               "technical": {"root_cause_hypothesis": "VAL_LOCK held", "fix_steps": ["clear VAL_LOCK", "restart valuation-worker"], "affected_components": []}}

    def fake(req, timeout=None):
        return _Resp({"choices": [{"message": {"content": json.dumps(content)}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100}})

    a = Assistant(_llm_settings(), retriever=assistant().retriever, llm_opener=fake)
    p = a.predict(ticket(subject="Value run blocked", description="INV-VAL-900 the stock value run has not moved for hours."))
    t = p["telemetry"]
    assert t["input_tokens"] == 1000 and t["output_tokens"] == 100 and t["model"] == "mock-model"
    assert abs(t["cost_usd"] - (1000 * 1.0 + 100 * 2.0) / 1e6) < 1e-9
    public = json.dumps(p["solution"])
    assert "VAL_LOCK" not in public and "valuation-worker" not in public  # leak guard redacted the LLM's mistake
    assert p["technical_solution"]


def test_llm_malformed_json_falls_back():
    def bad(req, timeout=None): return _Resp({"choices": [{"message": {"content": "not json"}}]})
    a = Assistant(_llm_settings(), retriever=assistant().retriever, llm_opener=bad)
    p = a.predict(ticket(subject="Bill cannot post", description="FIN-AP-217 old month bill"))
    assert p["debug"]["generation"]["llm_error"] and p["solution"]["summary"]


def test_unsupported_llm_citations_are_impossible_citations_come_from_retrieval():
    content = {"summary": "See T-99999.", "steps": [], "technical": None}
    def fake(req, timeout=None): return _Resp({"choices": [{"message": {"content": json.dumps(content)}}], "usage": {}})
    a = Assistant(_llm_settings(), retriever=assistant().retriever, llm_opener=fake)
    p = a.predict(ticket(subject="Bill cannot post", description="FIN-AP-217 old month bill"))
    assert all(c["id"] in a.retriever.sources for c in p["citations"])


def test_confidence_unclear_is_capped_below_half_whatever_the_evidence():
    from solution.pipeline import compute_confidence

    for best in (0.0, 0.3, 0.6, 1.0):
        for margin in (0.0, 0.5, 1.0):
            assert compute_confidence(best, False, margin) < 0.5
            assert compute_confidence(best, False, margin) <= compute_confidence(best, True, margin)


def test_confidence_clear_formula_unchanged():
    from solution.pipeline import compute_confidence

    assert compute_confidence(0.6, True, 1.0) == 0.95 and compute_confidence(0.3, True, 0.0) == round(0.5 * 0.8, 2)
    assert compute_confidence(0.0, True, 1.0) == 0.0
