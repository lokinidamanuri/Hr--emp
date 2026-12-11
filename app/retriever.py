"""Semantic retrieval over data/hr_policy.txt with OpenAI embeddings and cosine similarity.
Each non-empty line is one passage. Embeddings are cached in memory and rebuilt if the file changes.
(For thousands of passages, swap the numpy search for FAISS or a vector database.)"""
import time
from pathlib import Path

import numpy as np

from . import config
from .llm import get_embeddings

POLICY_FILE = (Path(__file__).resolve().parent.parent / "data" / "hr_policy.txt")
_cache = {"key": None, "passages": [], "matrix": None}


def _load_index():
    key = (POLICY_FILE.stat().st_mtime, config.OPENAI_EMBEDDING_MODEL)
    if _cache["key"] != key:
        passages = [p.strip() for p in POLICY_FILE.read_text(encoding="utf-8").splitlines() if p.strip()]
        vectors = np.array(get_embeddings().embed_documents(passages), dtype=float)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        _cache.update(key=key, passages=passages, matrix=vectors)
    return _cache["passages"], _cache["matrix"]


def title_of(passage: str) -> str:
    return passage.split(":", 1)[0].strip()


def search(query: str, top_k: int | None = None, min_score: float | None = None) -> dict:
    top_k = top_k or config.RETRIEVAL_TOP_K
    min_score = config.RETRIEVAL_MIN_SCORE if min_score is None else min_score
    t0 = time.perf_counter()
    passages, matrix = _load_index()
    q = np.array(get_embeddings().embed_query(query), dtype=float)
    q /= np.linalg.norm(q)
    scores = matrix @ q
    order = np.argsort(-scores)
    ranked = [{"title": title_of(passages[i]), "score": round(float(scores[i]), 3), "passage": passages[i]} for i in order]
    selected = [r for r in ranked[:top_k] if r["score"] >= min_score]
    return {"query": query, "embedding_model": config.OPENAI_EMBEDDING_MODEL, "top_k": top_k,
            "min_score": min_score, "ranked": ranked, "selected": selected,
            "latency_ms": round((time.perf_counter() - t0) * 1000)}
