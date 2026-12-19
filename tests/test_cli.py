import contextlib
import io
import json
import tempfile
from pathlib import Path

from solution.cli import main
from solution.config import ROOT
from solution.schemas import validate_prediction
from tests.conftest_helpers import practice


def test_predict_writes_one_valid_line_per_ticket_including_malformed():
    d = Path(tempfile.mkdtemp())
    lines = [json.dumps(x["input"]) for x in practice()[:4]] + ["{not json", json.dumps({"ticket_id": "T-95020"})]
    (d / "in.jsonl").write_text("\n".join(lines) + "\n")
    import os
    os.environ["INDEX_DIR"] = str(d / "idx")
    with contextlib.redirect_stderr(io.StringIO()):
        assert main(["predict", "--input", str(d / "in.jsonl"), "--output", str(d / "out.jsonl")]) == 0
    out = [json.loads(l) for l in (d / "out.jsonl").read_text().splitlines()]
    assert len(out) == 6
    assert [o["ticket_id"] for o in out][:4] == [x["input"]["ticket_id"] for x in practice()[:4]]
    assert out[4]["visibility"] == "manual" and out[5]["ticket_id"] == "T-95020"
    assert all(validate_prediction(o) == [] for o in out)


def test_missing_input_file_returns_error_code():
    with contextlib.redirect_stderr(io.StringIO()):
        assert main(["predict", "--input", "/nonexistent.jsonl", "--output", "/tmp/x.jsonl"]) == 2


def test_view_unknown_ticket():
    d = Path(tempfile.mkdtemp())
    (d / "p.jsonl").write_text("")
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["view", "--predictions", str(d / "p.jsonl"), "--ticket-id", "T-1", "--role", "client"]) == 1
