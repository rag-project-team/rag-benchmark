"""Vektör veritabanı deneyi: NumPy (referans), FAISS, Chroma ve Qdrant aynı vektörlerle karşılaştırılır.

Bütün sistemlere aynı e5-small vektörleri verilir (get_index(...).vecs), k=3.
Soru vektörleri önceden hesaplanır; yalnızca arama süresi ölçülür, embedding süresi girmez.

İki bölüm:
  1) Gerçek veri (voyager 18, amazon_en ve amazon_tr 240'ar parça):
     NumPy ile aynı ilk 3 parça geliyor mu, hit@3, indeksleme ve sorgu süresi.
  2) Hız: 10.000 rastgele normalize vektör (384 boyut, sabit seed). Burada doğruluk
     raporlanmaz; rastgele vektörlerde yanıltıcı olur.
Süre: önce 10 ısınma sorgusu, sonra en az 100 sorgu (sorular sırayla tekrarlanır); ortanca yazılır.

Ayarlar:
  - NumPy : vecs @ q, tam arama (deneylerdeki yöntem, rag_core/index.py ile aynı)
  - FAISS : IndexFlatIP(384), float32; normalize vektörlerde iç çarpım = kosinüs, tam arama
  - Chroma: HNSW, space = cosine; YAKLAŞIK arama
  - Qdrant: Distance.COSINE, query_points. QDRANT_URL verilirse (ör. http://localhost:6333)
            sunucuyla ölçülür; verilmezse yerel mod (":memory:") kullanılır. Yerel mod test
            amaçlıdır ve hızı gerçek sunucuyu göstermez; sonuçta "yerel" diye yazılır.
Chroma yaklaşık, FAISS Flat ve NumPy tam arama yapar; hızları karşılaştırırken bunu belirtin.

Kullanım (repo kökünden):
  python scripts/vector_db_eval.py
  (Qdrant sunucusuyla: docker run -p 6333:6333 qdrant/qdrant  ve  $env:QDRANT_URL="http://localhost:6333")
Çıktı:
  results/vector_db/summary.csv       (sistem × veri seti özeti)
  results/vector_db/per_question.csv  (soru bazında, yalnızca gerçek veri)
  results/vector_db/run_info.json     (bilgisayar, paket sürümleri)
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_core import DOCUMENTS, PRESETS, get_index  # noqa: E402
from rag_core.embedding import embed  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from hybrid_eval import load_questions, normalize, write_csv  # noqa: E402

OUT_DIR = ROOT / "results" / "vector_db"
K = 3
DATASETS = ["voyager", "amazon_en", "amazon_tr"]
WARMUP, MIN_QUERIES = 10, 100
RANDOM_N, RANDOM_DIM, RANDOM_SEED = 10_000, 384, 42
QDRANT_URL = os.environ.get("QDRANT_URL")


# --- Sistemler: hepsi aynı arayüz: build(vecs) ve search(q, k) -> parça numaraları ---
class NumpyDB:
    name, search_type = "numpy", "tam"

    def build(self, vecs):
        self.vecs = vecs

    def search(self, q, k):
        return [int(i) for i in np.argsort(-(self.vecs @ q))[:k]]


class FaissDB:
    name, search_type = "faiss", "tam (IndexFlatIP)"

    def __init__(self):
        import faiss  # burada yüklenir ki paketin yüklenme süresi indeksleme süresine girmesin
        self.faiss = faiss

    def build(self, vecs):
        self.index = self.faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(np.ascontiguousarray(vecs, dtype=np.float32))

    def search(self, q, k):
        _, ids = self.index.search(np.ascontiguousarray(q[None, :], dtype=np.float32), k)
        return [int(i) for i in ids[0]]


class ChromaDB:
    name, search_type = "chroma", "yaklaşık (HNSW, cosine)"

    def __init__(self):
        import chromadb
        self.client = chromadb.EphemeralClient()
        self.n = 0

    def build(self, vecs):
        self.n += 1
        self.col = self.client.create_collection(
            f"coll{self.n}", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        step = self.client.get_max_batch_size()
        for s in range(0, len(vecs), step):
            part = vecs[s:s + step]
            self.col.add(ids=[str(i) for i in range(s, s + len(part))], embeddings=part.tolist())

    def search(self, q, k):
        return [int(i) for i in self.col.query(query_embeddings=[q.tolist()], n_results=k)["ids"][0]]


class QdrantDB:
    name = "qdrant"

    def __init__(self):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(url=QDRANT_URL) if QDRANT_URL else QdrantClient(":memory:")
        self.search_type = "sunucu" if QDRANT_URL else "yerel mod (:memory:, hız gerçek sunucuyu göstermez)"
        self.n = 0

    def build(self, vecs):
        from qdrant_client.models import Distance, PointStruct, VectorParams
        self.n += 1
        self.col = f"coll{self.n}"
        if self.client.collection_exists(self.col):
            self.client.delete_collection(self.col)
        self.client.create_collection(self.col, vectors_config=VectorParams(size=vecs.shape[1], distance=Distance.COSINE))
        for s in range(0, len(vecs), 1000):
            self.client.upsert(self.col, wait=True, points=[
                PointStruct(id=i, vector=vecs[i].tolist()) for i in range(s, min(s + 1000, len(vecs)))])

    def search(self, q, k):
        return [int(p.id) for p in self.client.query_points(self.col, query=q.tolist(), limit=k).points]


BACKENDS = [NumpyDB, FaissDB, ChromaDB, QdrantDB]


def timed_search(db, qvecs):
    """10 ısınma sorgusu, sonra en az 100 sorgu (sorular sırayla tekrar). Süreler ms."""
    n = max(MIN_QUERIES, len(qvecs))
    for i in range(WARMUP):
        db.search(qvecs[i % len(qvecs)], K)
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        db.search(qvecs[i % len(qvecs)], K)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def run(db, vecs, qvecs):
    t0 = time.perf_counter()
    db.build(vecs)
    build_ms = (time.perf_counter() - t0) * 1000
    results = [db.search(q, K) for q in qvecs]
    times = timed_search(db, qvecs)
    return build_ms, results, times


def summary_row(db, dataset, n_vectors, build_ms, times):
    times = sorted(times)
    return {"system": db.name, "dataset": dataset, "search_type": db.search_type,
            "n_vectors": n_vectors, "build_ms": round(build_ms, 1),
            "query_ms_median": round(statistics.median(times), 3),
            "query_ms_p95": round(times[int(0.95 * (len(times) - 1))], 3),
            "n_timed_queries": len(times)}


def main():
    config = PRESETS["rag_v1"]  # e5-small, k=3, dense (deneylerdeki ayar)
    dbs = [B() for B in BACKENDS]
    summaries, per_q = [], []

    # 1) Gerçek veri
    for ds in DATASETS:
        index = get_index(ds, config)
        vecs = np.asarray(index.vecs, dtype=np.float32)
        chunks = index.chunks
        texts = [normalize(c.text) for c in chunks]
        target = [ds == "voyager" or c.document_id.startswith("amazon") for c in chunks]
        questions = load_questions(DOCUMENTS[ds]["questions"])
        qvecs = np.asarray(embed([q["question"] for q in questions], config.embedding, "query"), dtype=np.float32)
        print(f"\n{ds}: {len(chunks)} parça, {len(questions)} soru")
        reference = None
        for db in dbs:
            build_ms, results, times = run(db, vecs, qvecs)
            if reference is None:
                reference = results  # ilk sistem NumPy
            same = hit = 0
            for q, top, ref in zip(questions, results, reference):
                is_same = top == ref
                is_hit = any(target[i] and s in texts[i] for s in q["snippets"] for i in top)
                same += is_same
                hit += is_hit
                per_q.append({"system": db.name, "dataset": ds, "id": q["id"],
                              "top3": " | ".join(chunks[i].id for i in top),
                              "same_as_numpy": int(is_same), "hit@3": int(is_hit)})
            row = summary_row(db, ds, len(chunks), build_ms, times)
            row.update({"n_questions": len(questions), "same_top3_as_numpy": same, "hit@3": hit})
            summaries.append(row)
            print(f"  {db.name:<7} NumPy ile aynı ilk 3: {same:>2}/{len(questions)}  hit@3 {hit:>2}/{len(questions)}  "
                  f"indeksleme {row['build_ms']:>8.1f} ms  sorgu ortanca {row['query_ms_median']:.3f} ms")

    # 2) Hız: rastgele vektörler (doğruluk raporlanmaz)
    rng = np.random.default_rng(RANDOM_SEED)
    vecs = rng.standard_normal((RANDOM_N, RANDOM_DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    qvecs = rng.standard_normal((MIN_QUERIES, RANDOM_DIM)).astype(np.float32)
    qvecs /= np.linalg.norm(qvecs, axis=1, keepdims=True)
    print(f"\nrandom_10k: {RANDOM_N} vektör, {RANDOM_DIM} boyut (yalnızca hız)")
    for db in dbs:
        build_ms, _, times = run(db, vecs, qvecs)
        row = summary_row(db, "random_10k", RANDOM_N, build_ms, times)
        row.update({"n_questions": "", "same_top3_as_numpy": "", "hit@3": ""})
        summaries.append(row)
        print(f"  {db.name:<7} indeksleme {row['build_ms']:>9.1f} ms  sorgu ortanca {row['query_ms_median']:.3f} ms")

    write_csv(OUT_DIR / "summary.csv", summaries)
    write_csv(OUT_DIR / "per_question.csv", per_q)
    write_run_info(dbs)
    print(f"\nYazıldı: {OUT_DIR}")


def write_run_info(dbs):
    info = {"date": datetime.now().isoformat(timespec="seconds"),
            "os": platform.platform(), "python": platform.python_version(),
            "embedding": PRESETS["rag_v1"].embedding, "k": K,
            "qdrant_mode": "server" if QDRANT_URL else "local (:memory:)",
            "packages": {p: version(p) for p in ("numpy", "faiss-cpu", "chromadb", "qdrant-client")},
            "search_type": {db.name: db.search_type for db in dbs}}
    try:
        import torch
        info["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
