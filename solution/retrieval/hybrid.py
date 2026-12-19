"""Hybrid retrieval: dense (Sentence-Transformers + FAISS, or char-ngram TF-IDF fallback) + BM25.

Fused score (0..1, comparable across queries so it can feed confidence):
    final = w_dense * cosine + w_bm25 * bm25_norm + code_bonus * [exact error-code match]
bm25_norm = bm25 / (1.5 * sum(idf of all query terms; unseen terms at max idf)), clipped to 1.
Chunk scores collapse to their parent source (max over chunks).
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path

import numpy as np

from solution.config import Settings
from solution.preprocessing import extract_codes, tokenize

log = logging.getLogger("solution.retrieval")


class _BM25:
    """Okapi BM25 (k1=1.5, b=0.75). rank_bm25 is used for raw scores when installed."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = len(docs)
        self.avgdl = (sum(len(d) for d in docs) / self.N) if self.N else 0.0
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(d) for d in docs]
        self._rank = None
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._rank = BM25Okapi(docs, k1=k1, b=b, epsilon=0.25)
        except Exception:
            pass

    def scores(self, q: list[str]) -> np.ndarray:
        if self._rank is not None:
            return np.asarray(self._rank.get_scores(q), dtype=float)
        out = np.zeros(self.N)
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in set(q):
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out[i] = s
        return out

    def upper(self, q: list[str]) -> float:
        # Words absent from the corpus count at maximum idf, so unmatched query words lower the score (coverage).
        top = max(self.idf.values(), default=1.0)
        return 1.5 * sum(self.idf.get(t, top) for t in set(q)) or 1.0


class HybridRetriever:
    def __init__(self, sources: list[dict], chunks: list[dict], settings: Settings, vectors: np.ndarray | None = None):
        self.s = settings
        self.sources = {x["id"]: x for x in sources}
        self.chunks = chunks
        self.kb_modules: dict[str, str] = {}
        self.bm25 = _BM25([tokenize(c["text"]) for c in chunks])
        self.dense_vectors: np.ndarray | None = None
        self.dense_name = "none"
        self._tfidf = None
        self._faiss = None
        self._sbert = None
        self._init_dense(vectors)

    # ---- dense backends -------------------------------------------------
    def _init_dense(self, vectors):
        texts = [c["text"] for c in self.chunks]
        if self.s.embedding_backend in ("auto", "sbert"):
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._sbert = SentenceTransformer(self.s.embedding_model)
                vec = vectors if vectors is not None and len(vectors) == len(texts) else \
                    self._sbert.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                self.dense_vectors = np.asarray(vec, dtype="float32")
                try:
                    import faiss  # type: ignore

                    self._faiss = faiss.IndexFlatIP(self.dense_vectors.shape[1])
                    self._faiss.add(self.dense_vectors)
                    self.dense_name = "sbert+faiss"
                except ImportError:
                    self.dense_name = "sbert+numpy"
                return
            except Exception as e:
                if self.s.embedding_backend == "sbert":
                    raise
                log.warning("sentence-transformers unavailable (%s); using TF-IDF fallback", type(e).__name__)
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
            self._tfidf_matrix = self._tfidf.fit_transform(texts)
            self.dense_name = "tfidf-char-ngram (fallback, not neural embeddings)"
        except ImportError:
            log.warning("no dense backend available; BM25 only")

    def _dense_scores(self, query: str) -> np.ndarray:
        n = len(self.chunks)
        if self._sbert is not None:
            q = np.asarray(self._sbert.encode([query], normalize_embeddings=True, show_progress_bar=False), dtype="float32")
            if self._faiss is not None:
                sims, ids = self._faiss.search(q, n)
                out = np.zeros(n)
                out[ids[0]] = sims[0]
                return np.clip(out, 0, 1)
            return np.clip(self.dense_vectors @ q[0], 0, 1)
        if self._tfidf is not None:
            return np.asarray((self._tfidf_matrix @ self._tfidf.transform([query]).T).todense()).ravel()
        return np.zeros(n)

    # ---- search ---------------------------------------------------------
    def search(self, query: str, k: int | None = None, module: str | None = None, kinds: tuple[str, ...] | None = None) -> list[dict]:
        """Return top sources: {id, source_type, score, dense, bm25, code_match, chunk_text}."""
        k = k or self.s.top_k
        toks = tokenize(query)
        if not toks or not self.chunks:
            return []
        dense = self._dense_scores(query)
        raw = self.bm25.scores(toks)
        bm = np.clip(raw / self.bm25.upper(toks), 0, 1)
        codes = set(extract_codes(query))
        best: dict[str, dict] = {}
        for i, c in enumerate(self.chunks):
            src = self.sources[c["source_id"]]
            if kinds and src["source_type"] not in kinds:
                continue
            code_hit = bool(codes & set(c.get("codes", [])))
            score = self.s.w_dense * dense[i] + self.s.w_bm25 * bm[i] + (self.s.code_bonus if code_hit else 0.0)
            if module and self.kb_modules.get(src["id"]) == module:
                score += self.s.module_boost
            score = float(min(1.0, score))
            cur = best.get(src["id"])
            if cur is None or score > cur["score"]:
                best[src["id"]] = {"id": src["id"], "source_type": src["source_type"], "score": round(score, 4),
                                   "dense": round(float(dense[i]), 4), "bm25": round(float(bm[i]), 4),
                                   "code_match": code_hit, "chunk": c}
        ranked = sorted(best.values(), key=lambda r: (-r["score"], r["id"]))
        return ranked[:k]


def load_retriever(settings: Settings, tickets_path: Path | None = None) -> HybridRetriever:
    """Load the persisted index (building it first if absent). Practice tickets are never read here."""
    from solution.classification import infer_kb_module
    from solution.config import ROOT
    from solution.retrieval.index import build_index, load_corpus

    d = settings.index_dir
    tickets_path = Path(tickets_path or ROOT / "data" / "tickets" / "past_tickets.json")
    if not (d / "manifest.json").exists():
        build_index(tickets_path, settings)
    sources = json.loads((d / "sources.json").read_text(encoding="utf-8"))
    chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
    vec_path = d / "vectors.npy"
    vectors = np.load(vec_path) if vec_path.exists() else None
    r = HybridRetriever(sources, chunks, settings, vectors)
    for s in sources:
        r.kb_modules[s["id"]] = s["module"] if s["source_type"] == "module_note" else infer_kb_module(s)
    return r
