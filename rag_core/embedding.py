"""Embedding. Model bir kez yüklenir ve bellekte tutulur."""
from __future__ import annotations

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def get_model(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name)


def prefixes(model_name: str) -> tuple[str, str]:
    """(soru ön eki, parça ön eki). e5 modelleri 'query: ' / 'passage: ' bekler;
    BGE-M3 ön ek istemez (embedding-comparison dalındaki kuralla aynı)."""
    if "e5" in model_name.lower():
        return "query: ", "passage: "
    return "", ""


def embed(texts: list[str], model_name: str, kind: str) -> np.ndarray:
    """kind: 'query' ya da 'passage'. Normalize vektörler döner (iç çarpım = kosinüs)."""
    q_prefix, p_prefix = prefixes(model_name)
    prefix = q_prefix if kind == "query" else p_prefix
    return get_model(model_name).encode([prefix + t for t in texts], normalize_embeddings=True)
