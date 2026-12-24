"""Arama indeksi: embedding (dense), BM25 ya da ikisinin birleşimi (hybrid).

dense  : soru ve parça vektörlerinin kosinüs benzerliği (deneylerdeki yöntem)
bm25   : kelime araması
hybrid : iki sıralama Reciprocal Rank Fusion (RRF) ile birleştirilir:
         puan = 1/(rrf_k + dense_sırası) + 1/(rrf_k + bm25_sırası)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from rag_core.bm25 import BM25
from rag_core.chunking import Chunk
from rag_core.embedding import embed

MODES = ("dense", "bm25", "hybrid")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Index:
    def __init__(self, chunks: list[Chunk], embedding: str, bm25_stem: int = 0):
        self.chunks = chunks
        self.embedding = embedding
        t0 = time.perf_counter()
        self.vecs = embed([c.text for c in chunks], embedding, "passage")
        self.index_ms = round((time.perf_counter() - t0) * 1000, 1)
        self.bm25 = BM25([c.text for c in chunks], stem=bm25_stem)

    def rank(self, question: str, mode: str = "dense", rrf_k: int = 60) -> tuple[np.ndarray, np.ndarray]:
        """Bütün parçaların sırası (en iyiden en kötüye) ve 0–1 arası puanları.
        dense: kosinüs; bm25: en yüksek puana bölünmüş; hybrid: RRF / en yüksek olası RRF."""
        if mode not in MODES:
            raise ValueError(f"Bilinmeyen arama yöntemi: {mode}")
        if mode in ("dense", "hybrid"):
            dense = self.vecs @ embed([question], self.embedding, "query")[0]
            if mode == "dense":
                return np.argsort(-dense), dense
        sparse = self.bm25.scores(question)
        if mode == "bm25":
            top = sparse.max()
            return np.argsort(-sparse, kind="stable"), (sparse / top if top > 0 else sparse)
        pos = np.empty(len(self.chunks))
        rrf = np.zeros(len(self.chunks))
        for s in (dense, sparse):
            order = np.argsort(-s, kind="stable")
            pos[order] = np.arange(1, len(order) + 1)
            rrf += 1.0 / (rrf_k + pos)
        return np.argsort(-rrf, kind="stable"), rrf / (2.0 / (rrf_k + 1))

    def search(self, question: str, k: int, mode: str = "dense", rrf_k: int = 60) -> list[Hit]:
        order, scores = self.rank(question, mode, rrf_k)
        return [Hit(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(order[:k])]
