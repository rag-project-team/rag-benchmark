"""
Embedding modeli karşılaştırması — yalnızca retrieval (LLM yok).

Her şey önceki deneylerle aynı kalır (parçalama, sorular, kanıt eşleştirme);
yalnızca soruyu ve parçaları vektöre çeviren embedding modeli değişir.

Modeller:
  - intfloat/multilingual-e5-small  (şimdiye kadar kullanılan, ~118M)
  - intfloat/multilingual-e5-large  (aynı aile, büyük, ~560M)
  - BAAI/bge-m3                     (farklı aile, ~568M)
  - BILGEM-AI/Bilge-embedding-1B    (TÜBİTAK BİLGEM, Türkçe odaklı, ~1B; lisanslı,
                                     önce Hugging Face'te kabul ve `hf auth login`)
e5 modelleri "query: " / "passage: " ön eki ister; BGE-M3 ön ek istemez.
Bilge'nin soru yönergesi (Türkçe) modelin kendi ayar dosyasındadır; encode_query /
encode_document ile eklenir. İngilizce sorulara da aynı Türkçe yönerge eklenir.
Ölçümden önce model kartındaki örnek çalıştırılıp benzerlikler karşılaştırılır.

Veri setleri:
  - voyager   : data/voyager_clean.txt, 200/40 kelimelik parçalar (18 parça)
  - amazon_en : Amazon P1–P5 + 235 dikkat dağıtıcı paragraf (240 parça)
  - amazon_tr : aynısının Türkçesi
Amazon'da kanıt yalnızca Amazon parçasında bulunursa sayılır
(src/amazon_tr_vs_en/retrieval_eval.py ile aynı kural).

Ölçütler:
  - hit@k  : kanıtlardan EN AZ BİRİ ilk k parçada var mı
  - full@k : kanıtların HEPSİ ilk k parçada var mı
  - first_rank : kanıt içeren ilk doğru parçanın sırası
  - MRR    : 1/first_rank ortalaması (1.0 = doğru parça hep 1. sırada)
C tipi (kanıtı olmayan) sorular ölçüme katılmaz.

Kontrol: e5-small sonuçları eski retrieval_k*.csv dosyalarıyla karşılaştırılır;
aynı çıkmalıdır (ölçüm kodunun değişmediğinin kanıtı).

Kullanım:
    python src/embedding_comparison/retrieval_compare.py
    python src/embedding_comparison/retrieval_compare.py --models BILGEM-AI/Bilge-embedding-1B
Yalnızca bazı modeller çalıştırılırsa diğerlerinin kayıtlı sonuçları korunur.
Çıktı:
    results/embedding_comparison/per_question.csv  (model × veri seti × soru)
    results/embedding_comparison/summary.csv       (model × veri seti özeti)
"""
from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from chunking import chunk_document, chunk_by_paragraph  # noqa: E402
from retrieval_eval import normalize, load_questions  # noqa: E402

MODELS = {
    # model adı: (soru ön eki, parça ön eki)
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
    "BILGEM-AI/Bilge-embedding-1B": None,   # ifadeler modelin ayar dosyasından
}
BILGE = "BILGEM-AI/Bilge-embedding-1B"
K_VALUES = [1, 3, 5, 10]
OUT_DIR = Path("results/embedding_comparison")

# e5-small kontrolü için eski sonuç dosyaları
OLD_RESULTS = {
    "voyager": "results/retrieval_k.csv",
    "amazon_en": "results/amazon_tr_vs_en/retrieval_k_en.csv",
    "amazon_tr": "results/amazon_tr_vs_en/retrieval_k_tr.csv",
}


def load_datasets():
    """Her veri seti: (parçalar, doğru-parça işaretleri, sorular)."""
    datasets = {}

    chunks = chunk_document("data/voyager_clean.txt")
    datasets["voyager"] = (chunks, [True] * len(chunks), load_questions("data/sorular.csv"))

    for lang in ("en", "tr"):
        amazon = chunk_by_paragraph(f"data/amazon/amazon_{lang}.txt")
        distractors = chunk_by_paragraph(f"data/xquad/distractors_{lang}.txt")
        for c in distractors:
            c.section_title = "D" + c.section_title[1:]   # P12 -> D12
        chunks = amazon + distractors
        is_target = [c.document_id.startswith("amazon") for c in chunks]
        datasets[f"amazon_{lang}"] = (chunks, is_target,
                                      load_questions(f"data/amazon/sorular_{lang}.csv"))
    return datasets


def load_model(model_name):
    from sentence_transformers import SentenceTransformer

    if model_name != BILGE:
        return SentenceTransformer(model_name)
    import torch
    # Kart bfloat16 öneriyor; CPU'da float32 kullanılır (daha hassas)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = SentenceTransformer(model_name, trust_remote_code=True,
                                model_kwargs={"dtype": dtype})
    check_bilge_example(model)
    return model


def check_bilge_example(model):
    """Model kartındaki örnek aynı benzerlikleri vermeli (model doğru yüklendi mi?)."""
    queries = [
        "Grip aşısı ne sıklıkla yaptırılmalı?",
        "Tansiyonu yüksek olan biri günlük hayatında nelere dikkat etmeli?",
    ]
    documents = [
        "Grip virüsü her yıl değiştiği için grip aşısının her sonbahar yeniden yaptırılması önerilir.",
        "Tetanoz aşısı yaklaşık on yıl koruma sağlar; bu süre dolunca hatırlatma dozu yaptırmak gerekir.",
        "Hipertansiyon hastalarına tuz tüketimini azaltmaları, düzenli yürüyüş yapmaları ve kilo vermeleri önerilir.",
        "Kolesterolü düşürmek için hayvansal yağları azaltmak ve sebze, baklagil gibi lifli besinleri daha sık tüketmek gerekir.",
    ]
    expected = np.array([[0.6774, 0.4317, 0.1490, 0.1257],
                         [0.0958, 0.1642, 0.5617, 0.3338]])
    q = model.encode_query(queries, normalize_embeddings=True)
    d = model.encode_document(documents, normalize_embeddings=True)
    diff = float(np.abs(q @ d.T - expected).max())
    print(f"  Kart örneği: en büyük fark {diff:.4f}")
    if diff > 0.03:
        print(np.round(q @ d.T, 4))
        sys.exit("  HATA: benzerlikler model kartıyla uyuşmuyor, ölçüm yapılmadı.")
    print("  Kontrol OK: benzerlikler model kartıyla uyumlu")


def encode(model, model_name, questions, passages):
    if model_name == BILGE:
        return (model.encode_query(questions, normalize_embeddings=True),
                model.encode_document(passages, normalize_embeddings=True, batch_size=4))
    q_prefix, p_prefix = MODELS[model_name]
    p = model.encode([p_prefix + t for t in passages], normalize_embeddings=True)
    q = model.encode([q_prefix + t for t in questions], normalize_embeddings=True)
    return q, p


def evaluate(model, model_name, ds_name, chunks, is_target, questions):
    texts_norm = [normalize(c.text) for c in chunks]
    evaluated = [q for q in questions if q["snippets"]]

    t0 = time.perf_counter()
    q_vecs, chunk_vecs = encode(model, model_name, [q["question"] for q in evaluated],
                                [c.text for c in chunks])
    encode_s = time.perf_counter() - t0

    ranking = np.argsort(-(q_vecs @ chunk_vecs.T), axis=1, kind="stable")

    def found_in(i, s):
        return is_target[i] and s in texts_norm[i]

    rows = []
    for qi, q in enumerate(evaluated):
        row = {"model": model_name, "dataset": ds_name, "id": q["id"],
               "pair_id": q.get("pair_id", ""), "type": q.get("type", ""),
               "evidence_section": q.get("evidence_section", "")}
        for k in K_VALUES:
            top = ranking[qi, :k]
            found = [any(found_in(i, s) for i in top) for s in q["snippets"]]
            row[f"hit@{k}"] = int(any(found))
            row[f"full@{k}"] = int(all(found))
        first = next((r + 1 for r, i in enumerate(ranking[qi])
                      if any(found_in(i, s) for s in q["snippets"])), None)
        row["first_rank"] = first
        row["top3_sections"] = " | ".join(chunks[i].section_title for i in ranking[qi, :3])
        rows.append(row)

    n = len(rows)
    summary = {"model": model_name, "dataset": ds_name, "n_chunks": len(chunks),
               "n_questions": n}
    for k in K_VALUES:
        summary[f"hit@{k}"] = sum(r[f"hit@{k}"] for r in rows)
        summary[f"full@{k}"] = sum(r[f"full@{k}"] for r in rows)
    ranks = [r["first_rank"] for r in rows]
    summary["mrr"] = round(sum(1 / r for r in ranks if r) / n, 3)
    summary["mean_first_rank"] = round(sum(r for r in ranks if r) / max(1, sum(1 for r in ranks if r)), 2)
    summary["max_first_rank"] = max((r for r in ranks if r), default=None)
    summary["encode_seconds"] = round(encode_s, 1)
    return rows, summary


def check_against_old(rows, ds_name):
    """e5-small sonuçları eski dosyalarla aynı mı?"""
    path = Path(OLD_RESULTS[ds_name])
    if not path.exists():
        print(f"  Kontrol atlandı: {path} yok")
        return
    with open(path, encoding="utf-8", newline="") as f:
        old = {r["id"]: r for r in csv.DictReader(f)}
    diffs = []
    for r in rows:
        o = old.get(r["id"])
        if o is None:
            diffs.append(f"{r['id']}: eski dosyada yok")
            continue
        for col, val in o.items():
            if col.startswith(("hit@", "full@")) or col == "first_rank":
                if str(r.get(col)) != val:
                    diffs.append(f"{r['id']} {col}: eski {val}, yeni {r.get(col)}")
    if diffs:
        print(f"  UYARI: e5-small sonuçları eski {path.name} ile {len(diffs)} yerde farklı:")
        for d in diffs[:10]:
            print("   ", d)
    else:
        print(f"  Kontrol OK: e5-small sonuçları eski {path.name} ile aynı")


def keep_other_models(path, rows, run_models):
    """Bu çalıştırmada olmayan modellerin kayıtlı satırlarını korur."""
    old = []
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            old = [r for r in csv.DictReader(f) if r["model"] not in run_models]
    order = {m: i for i, m in enumerate(MODELS)}
    return sorted(old + rows, key=lambda r: order.get(r["model"], len(order)))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    help="çalıştırılacak modeller (varsayılan: hepsi)")
    args = ap.parse_args()
    for m in args.models:
        if m not in MODELS:
            sys.exit(f"Bilinmeyen model: {m}. Seçenekler: {', '.join(MODELS)}")

    datasets = load_datasets()
    all_rows, summaries = [], []
    for model_name in args.models:
        print(f"\n=== {model_name} ===")
        model = load_model(model_name)
        print(f"  cihaz: {model.device}")
        for ds_name, (chunks, is_target, questions) in datasets.items():
            rows, summary = evaluate(model, model_name, ds_name, chunks, is_target, questions)
            all_rows += rows
            summaries.append(summary)
            print(f"  {ds_name:<10} hit@1 {summary['hit@1']:>2}/{summary['n_questions']}"
                  f"  hit@3 {summary['hit@3']:>2}/{summary['n_questions']}"
                  f"  MRR {summary['mrr']:.3f}  ({summary['encode_seconds']} s)")
            if model_name == "intfloat/multilingual-e5-small":
                check_against_old(rows, ds_name)
        del model
        gc.collect()

    all_rows = keep_other_models(OUT_DIR / "per_question.csv", all_rows, args.models)
    summaries = keep_other_models(OUT_DIR / "summary.csv", summaries, args.models)
    write_csv(OUT_DIR / "per_question.csv", all_rows)
    write_csv(OUT_DIR / "summary.csv", summaries)

    # Özet tablo
    print(f"\n{'model':<32} {'veri':<10} {'hit@1':>6} {'full@1':>7} {'hit@3':>6} "
          f"{'full@3':>7} {'MRR':>6} {'maxRank':>8}")
    for s in summaries:
        n = s["n_questions"]
        print(f"{s['model']:<32} {s['dataset']:<10} {s['hit@1']:>3}/{n:<2} {s['full@1']:>4}/{n:<2} "
              f"{s['hit@3']:>3}/{n:<2} {s['full@3']:>4}/{n:<2} {float(s['mrr']):>6.3f} {str(s['max_first_rank']):>8}")
    print(f"\nSonuçlar: {OUT_DIR}/per_question.csv, {OUT_DIR}/summary.csv")


if __name__ == "__main__":
    main()