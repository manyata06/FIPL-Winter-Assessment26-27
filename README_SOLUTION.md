# ERP Support Ticket Assistant: implementation

Original assessment instructions are kept unchanged in `README.md` and `docs/`. This file documents the implementation.

## Setup (Python 3.10+)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optional: add OPENAI_API_KEY and CANDIDATE_NAME
```

No API key is needed. Without one the system runs in **local extractive fallback mode**: answers are assembled from retrieved
knowledge-base text, no LLM is called, and telemetry honestly reports `input_tokens=0`, `output_tokens=0`, `cost_usd=0`,
`model="local-extractive-no-llm"`. With `OPENAI_API_KEY` set, one JSON-mode LLM call per solvable ticket phrases the answer from
the retrieved evidence; token counts come from the API `usage` field and cost from `LLM_PRICE_*` settings.

Dense retrieval uses Sentence-Transformers + FAISS when installed (first run downloads the embedding model). If they cannot be
loaded, a char-n-gram TF-IDF index is used instead and `debug.retrieval_backend` says so.

## Commands

```bash
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
uvicorn api.main:app                 # API: /health /predict /predict/batch /view /metrics
streamlit run frontend/app.py        # minimal UI
pytest -q
python validation/validate_submission.py --submission submission/
```

`my_tickets.jsonl` = the `input` objects of `practice_tickets.json`, one per line. `evaluate` accepts `--candidate-name` (or env
`CANDIDATE_NAME`) and `--predictions-out`. Set your real name before generating the final `metrics.json`.

## Design in brief

- `solution/retrieval`: indexes only the 60 past tickets and 5 module notes (module notes are chunked per line, cited by note ID).
  Practice tickets are rejected by a guard. Fused score = 0.5 dense + 0.5 BM25 + exact error-code bonus.
- `classification.py`, `clarity.py`, `routing.py`: deterministic decisions from vocabulary, error-code prefixes, retrieved
  neighbours and their `resolved_by_role`. The portal-selected module is only a tiny prior (it is often wrong).
- `generation/`: extractive answer by default; optional LLM only phrases text. Its output is validated and leak-redacted;
  any failure falls back to the extractive answer. Citations come from retrieval only, so they cannot be invented.
- `security/`: `render_view` is a whitelist. `technical_solution` is returned only for `role=developer` with non-empty
  `--user == --assigned-to`. The viewer comes from CLI/API arguments, never ticket text. Injection-like sentences are removed
  before analysis, and a leak guard redacts developer-fix tokens from every client-visible field.
- Confidence: evidence strength x clarity x classification margin (see `pipeline.py`), never LLM self-report. Low evidence means
  abstention (no citations, confidence <= 0.15, routed for human review).

## API security model

- `/predict`, `/predict/batch` and `/view` return `render_view()` output only (whitelist). Raw predictions (with `technical_solution`
  and `debug`) never leave the server. `/predict*` omit `technical_solution` for every identity; developers read it via `/view`.
- Identity comes from `Authorization: Bearer <token>` mapped **server-side** (`API_TOKENS` env JSON) to role and user.
  The ticket-to-developer assignment comes from a server-side table (`ASSIGNMENTS_FILE`). Request bodies cannot carry
  role/user/assignment (extra fields -> 422). No token = anonymous = client view; an invalid token = 401; no token
  configuration = everyone anonymous. `technical_solution` needs: valid developer token AND `assignments[ticket] == token user`.
- Not implemented: token issuance/expiry, and per-client ownership of tickets (any caller can request the client view of any
  stored ticket ID). Predictions are kept in memory only. The Streamlit UI has no auth, so it offers no developer view.
- The CLI `view --user/--assigned-to` is mandated by the assessment and trusts the operator who runs it.
- `priority` follows the official schema (optional, non-nullable): omit it, or send P1-P4; `null` is rejected with 422.

## Evaluation integrity and cost

- Metrics use the official definitions (`solution/evaluation/metrics.py`); `tests/test_audit.py` recomputes them independently by
  ticket ID and checks the index/code contain no practice IDs or gold data. Fallback predictions count in every denominator.
- Audit finding: rules and vocabulary were originally written after reading the practice tickets. Items found only in practice text
  (10 lexicon terms, a `workshop` pattern, clarity cues "no sample", "still deciding", "not sure", "no idea") were removed and the
  evaluation rerun; scores fell accordingly. What remains was written with the practice set already seen, so it is **not a clean
  held-out result**. No threshold search against practice scores was run.
- `avg_cost_usd_per_ticket` is the mean of `telemetry.cost_usd` ("a local model has a cost of 0"). Local retrieval makes zero
  external calls, so cost is exactly 0 and evaluation diagnostics print LLM calls, tokens and embedding API calls (all 0 here).
  With `OPENAI_API_KEY` set, tokens come from the API `usage` field and cost from `LLM_PRICE_*`.

## Known limitations

- Built offline: Sentence-Transformers, FAISS, rank-bm25, pytest, FastAPI, Streamlit and the live OpenAI path were not executed
  by the author; run `pytest -q` on your machine (the API tests need fastapi + httpx).
- Leave-one-out on the 60 past tickets (technical routing vs `resolved_by_role`) is far lower than the practice score: routing is
  strong when the issue has precedent and weak for novel issues.
- Tickets with several problems are answered from the best single source, and confidence ignores unanswered parts.

## Report

`submission/report.md` must be written by you without AI help (see `docs/REPORT.md` and `submission_templates/report.md`).
It is intentionally not created here. The validator will report it as missing until you add it.
