"""Hibrit arama deneyi: dense, BM25 ve ikisinin birleşimi (RRF) retrieval'da karşılaştırılır.

LLM çalışmaz, yalnızca hangi parçaların bulunduğu ölçülür. Kanıt eşleştirme kuralı
src/retrieval_eval.py ve src/amazon_tr_vs_en/retrieval_eval.py ile aynı:
  - hit@k : kanıt metinlerinden EN AZ BİRİ ilk k parçada
  - full@k: kanıt metinlerinin HEPSİ ilk k parçada
  - first_rank: kanıt içeren ilk doğru parçanın sırası; MRR = 1/first_rank ortalaması
  - Amazon'da kanıt yalnızca Amazon paragraflarında sayılır (dikkat dağıtıcılarda değil)
C tipi (kanıtı olmayan) sorular ölçülmez.

Kullanım (repo kökünden):
  python scripts/hybrid_eval.py
Çıktı:
  results/hybrid_search/summary.csv        (yöntem × veri seti özeti)
  results/hybrid_search/per_question.csv   (soru bazında)
"""
from __future__ import annotations

import csv
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag_core import DOCUMENTS, PRESETS, get_index  # noqa: E402

OUT_DIR = ROOT / "results" / "hybrid_search"
K_VALUES = [1, 3, 5, 10]
# yöntem adı -> (arama yöntemi, BM25 kök uzunluğu)
METHODS = {
    "dense": ("dense", 0),
    "bm25": ("bm25", 0),
    "bm25_stem5": ("bm25", 5),
    "hybrid": ("hybrid", 0),
    "hybrid_stem5": ("hybrid", 5),
}
DATASETS = ["voyager", "amazon_en", "amazon_tr"]
# Önceki deneylerin soru bazında sonuçları: dense bunlarla birebir aynı çıkmalı
OLD = {
    "voyager": ROOT / "results" / "retrieval_k.csv",
    "amazon_en": ROOT / "results" / "amazon_tr_vs_en" / "retrieval_k_en.csv",
    "amazon_tr": ROOT / "results" / "amazon_tr_vs_en" / "retrieval_k_tr.csv",
}


def normalize(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def load_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["snippets"] = [normalize(s) for s in (r.get("evidence_snippet") or "").split("|") if s.strip()]
    return [r for r in rows if r["snippets"]]


def evaluate(ds: str, method: str):
    mode, stem = METHODS[method]
    config = replace(PRESETS["rag_v1"], retrieval=mode, bm25_stem=stem)
    index = get_index(ds, config)
    chunks = index.chunks
    texts = [normalize(c.text) for c in chunks]
    target = [ds == "voyager" or c.document_id.startswith("amazon") for c in chunks]
    questions = load_questions(DOCUMENTS[ds]["questions"])

    def found(i, s):
        return target[i] and s in texts[i]

    rows, t0 = [], time.perf_counter()
    for q in questions:
        order, _ = index.rank(q["question"], mode, config.rrf_k)
        row = {"method": method, "dataset": ds, "id": q["id"], "type": q.get("type", "")}
        for k in K_VALUES:
            hits = [any(found(i, s) for i in order[:k]) for s in q["snippets"]]
            row[f"hit@{k}"], row[f"full@{k}"] = int(any(hits)), int(all(hits))
        row["first_rank"] = next((r + 1 for r, i in enumerate(order)
                                  if any(found(i, s) for s in q["snippets"])), None)
        row["top3"] = " | ".join(chunks[i].section_title for i in order[:3])
        rows.append(row)
    query_ms = (time.perf_counter() - t0) * 1000 / max(1, len(rows))

    n, ranks = len(rows), [r["first_rank"] for r in rows]
    summary = {"method": method, "dataset": ds, "n_chunks": len(chunks), "n_questions": n}
    for k in K_VALUES:
        summary[f"hit@{k}"] = sum(r[f"hit@{k}"] for r in rows)
        summary[f"full@{k}"] = sum(r[f"full@{k}"] for r in rows)
    summary["mrr"] = round(sum(1 / r for r in ranks if r) / n, 3)
    summary["max_first_rank"] = max((r for r in ranks if r), default=None)
    summary["query_ms"] = round(query_ms, 1)
    return rows, summary


def check_dense(rows, ds):
    """dense sonuçları eski deney dosyasıyla aynı mı? (aynı değilse kod ya da ortam farklı)"""
    with open(OLD[ds], encoding="utf-8-sig", newline="") as f:
        old = {r["id"]: r for r in csv.DictReader(f)}
    bad = [r["id"] for r in rows if r["id"] in old
           and any(str(r[c]) != str(old[r["id"]][c]) for c in old[r["id"]] if c.startswith(("hit@", "full@")) and c in r)]
    print(f"  kontrol {ds}: dense eski sonuçlarla " + ("AYNI" if not bad else f"FARKLI: {', '.join(bad)}"))
    return not bad


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    all_rows, summaries, ok = [], [], True
    for ds in DATASETS:
        print(f"\n{ds}")
        for method in METHODS:
            rows, s = evaluate(ds, method)
            if method == "dense":
                ok &= check_dense(rows, ds)
            all_rows += rows
            summaries.append(s)
            n = s["n_questions"]
            print(f"  {method:<13} hit@1 {s['hit@1']:>2}/{n}  full@1 {s['full@1']:>2}/{n}  "
                  f"full@3 {s['full@3']:>2}/{n}  MRR {s['mrr']:.3f}  en kötü sıra {s['max_first_rank']}")
    write_csv(OUT_DIR / "summary.csv", summaries)
    write_csv(OUT_DIR / "per_question.csv", all_rows)
    print(f"\nYazıldı: {OUT_DIR / 'summary.csv'}, {OUT_DIR / 'per_question.csv'}")
    if not ok:
        print("UYARI: dense sonuçları eski deneyle aynı değil; önce bunu çözün.")


if __name__ == "__main__":
    main()
