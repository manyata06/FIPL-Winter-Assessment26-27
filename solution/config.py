"""Environment-based configuration (see .env.example). No credentials are hardcoded."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:  # optional
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")
ALL_MODULES = MODULES + ("other",)


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return int(default)


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    llm_model: str
    llm_enabled: bool
    llm_timeout_s: float
    llm_base_url: str
    price_in_per_1m: float
    price_out_per_1m: float
    embedding_model: str
    embedding_backend: str  # auto | sbert | tfidf
    index_dir: Path
    top_k: int
    w_dense: float
    w_bm25: float
    code_bonus: float
    module_boost: float
    cite_min_score: float
    note_min_score: float
    similar_min_score: float
    min_evidence: float
    dev_threshold: float
    candidate_name: str


def load_settings() -> Settings:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    flag = os.getenv("LLM_ENABLED", "auto").strip().lower()
    enabled = bool(key) if flag == "auto" else (flag in ("1", "true", "yes") and bool(key))
    return Settings(
        openai_api_key=key,
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        llm_enabled=enabled,
        llm_timeout_s=_f("LLM_TIMEOUT_S", 12.0),
        llm_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        price_in_per_1m=_f("LLM_PRICE_INPUT_PER_1M", 0.15),
        price_out_per_1m=_f("LLM_PRICE_OUTPUT_PER_1M", 0.60),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "auto").lower(),
        index_dir=Path(os.getenv("INDEX_DIR", str(ROOT / "index"))),
        top_k=_i("RETRIEVAL_TOP_K", 8),
        w_dense=_f("RETRIEVAL_W_DENSE", 0.5),
        w_bm25=_f("RETRIEVAL_W_BM25", 0.5),
        code_bonus=_f("RETRIEVAL_CODE_BONUS", 0.30),
        module_boost=_f("RETRIEVAL_MODULE_BOOST", 0.05),
        cite_min_score=_f("CITE_MIN_SCORE", 0.30),
        note_min_score=_f("NOTE_MIN_SCORE", 0.22),
        similar_min_score=_f("SIMILAR_MIN_SCORE", 0.25),
        min_evidence=_f("MIN_EVIDENCE", 0.22),
        dev_threshold=_f("DEV_THRESHOLD", 0.5),
        candidate_name=os.getenv("CANDIDATE_NAME", "Candidate"),
    )
