import json
import tempfile
from pathlib import Path

from solution.config import ROOT
from solution.retrieval.index import build_index, load_corpus
from tests.conftest_helpers import assistant, practice, settings


def test_kb_excludes_practice_tickets_and_has_expected_size():
    sources, _ = load_corpus(ROOT / "data/tickets/past_tickets.json")
    ids = {s["id"] for s in sources}
    assert not ids & {x["input"]["ticket_id"] for x in practice()}
    assert sum(s["source_type"] == "ticket" for s in sources) == 60 and sum(s["source_type"] == "module_note" for s in sources) == 5


def test_index_refuses_practice_file():
    try:
        load_corpus(ROOT / "data/tickets/practice_tickets.json")
        assert False
    except ValueError:
        pass


def test_index_is_repeatable():
    s = settings()
    s2 = type(s)(**{**s.__dict__, "index_dir": Path(tempfile.mkdtemp())})
    build_index(ROOT / "data/tickets/past_tickets.json", s2)
    h1 = {p.name: p.read_bytes() for p in s2.index_dir.iterdir()}
    build_index(ROOT / "data/tickets/past_tickets.json", s2)
    assert h1 == {p.name: p.read_bytes() for p in s2.index_dir.iterdir()}


def test_relevant_query_finds_matching_ticket_and_exact_code_ranks_first():
    r = assistant().retriever
    hits = r.search("Supplier bill will not post, FIN-AP-217 closed month")
    assert hits[0]["id"] == "T-10001" and hits[0]["code_match"]


def test_irrelevant_query_has_low_scores_and_no_results_for_empty():
    r = assistant().retriever
    assert r.search("") == []
    assert r.search("zebra giraffe quantum banana")[0]["score"] < 0.2 if r.search("zebra giraffe quantum banana") else True


def test_citations_always_exist_in_kb():
    a = assistant()
    ids = set(a.retriever.sources)
    for x in practice():
        for c in a.predict(x["input"])["citations"]:
            assert c["id"] in ids
