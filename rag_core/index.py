"""Vektör indeksi. Şimdilik NumPy; İA2'de FAISS/Chroma/Qdrant aynı arayüzle eklenir."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rag_core.chunking import Chunk
from rag_core.embedding import embed


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Index:
    def __init__(self, chunks: list[Chunk], embedding: str):
        self.chunks = chunks
        self.embedding = embedding
        t0 = time.perf_counter()
        self.vecs = embed([c.text for c in chunks], embedding, "passage")
        self.index_ms = round((time.perf_counter() - t0) * 1000, 1)

    def search(self, question: str, k: int) -> list[Hit]:
        q_vec = embed([question], self.embedding, "query")[0]
        scores = self.vecs @ q_vec
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(top)]
