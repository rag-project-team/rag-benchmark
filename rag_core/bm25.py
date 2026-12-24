"""BM25: klasik kelime (anahtar sözcük) araması.

Embedding anlamca yakın parçaları bulur; BM25 ise sorudaki kelimelerin parçada
birebir geçip geçmediğine bakar. Özel adlar, sayılar ve nadir terimlerde güçlüdür.
Türkçede ekler yüzünden "ormanı", "ormanın", "ormanlar" ayrı kelime sayılır;
stem=5 seçeneği her kelimenin yalnızca ilk 5 harfini kullanır (basit kök bulma).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_WORD = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str, stem: int = 0) -> list[str]:
    """Türkçeye uygun küçük harf: İ -> i, I -> ı (Python'un lower() İ'yi 'i̇' yapar)."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    words = _WORD.findall(text)
    if stem:
        words = [w[:stem] for w in words]
    return words


class BM25:
    def __init__(self, texts: list[str], stem: int = 0, k1: float = 1.5, b: float = 0.75):
        self.stem, self.k1, self.b = stem, k1, b
        self.docs = [Counter(tokenize(t, stem)) for t in texts]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lens.mean()) if len(self.lens) else 0.0
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lens / self.avg_len)
        for w in set(tokenize(query, self.stem)):
            idf = self.idf.get(w)
            if idf is None:
                continue
            tf = np.array([d.get(w, 0) for d in self.docs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out
