"""Sözleşme: answer_question(question, document_id, config) -> dict

Dönen alanlar: answer, status ("ok" / "error"), error, hits (parçalar),
retrieved_chunks, retrieved_sections, retrieval_ms, generation_ms, load_ms,
prompt_tokens, answer_tokens, done_reason, prompt_version, config.
"""
from __future__ import annotations

import time

from rag_core.config import RagConfig
from rag_core.documents import DOCUMENTS
from rag_core.generate import generate
from rag_core.index import Index

_INDEXES: dict[tuple, Index] = {}


def get_index(document_id: str, config: RagConfig) -> Index:
    """Aynı belge + embedding + parça ayarı için indeks bir kez kurulur."""
    key = (document_id, config.embedding, config.chunk_size, config.chunk_overlap, config.bm25_stem)
    if key not in _INDEXES:
        chunks = DOCUMENTS[document_id]["load"](config)
        _INDEXES[key] = Index(chunks, config.embedding, config.bm25_stem)
    return _INDEXES[key]


def answer_question(question: str, document_id: str, config: RagConfig) -> dict:
    result = {
        "question": question, "document_id": document_id,
        "config": config.to_dict(), "prompt_version": config.prompt_version,
        "status": "ok", "error": None, "answer": "", "hits": [],
        "retrieved_chunks": "", "retrieved_sections": "", "retrieval_ms": 0.0,
        "generation_ms": None, "load_ms": None, "prompt_tokens": None,
        "answer_tokens": None, "done_reason": None,
    }
    try:
        hits = []
        if config.use_rag:
            index = get_index(document_id, config)
            t0 = time.perf_counter()
            hits = index.search(question, config.top_k, config.retrieval, config.rrf_k)
            result["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            result["hits"] = [{"rank": h.rank, "chunk_id": h.chunk.id,
                               "section": h.chunk.section_title,
                               "score": round(h.score, 4), "text": h.chunk.text} for h in hits]
            result["retrieved_chunks"] = " | ".join(h.chunk.id for h in hits)
            result["retrieved_sections"] = " | ".join(h.chunk.section_title for h in hits)
        result.update(generate(question, hits, config))
    except Exception as e:  # arayüz çökmesin, hatayı göstersin
        result["status"], result["error"] = "error", f"{type(e).__name__}: {e}"
    return result
