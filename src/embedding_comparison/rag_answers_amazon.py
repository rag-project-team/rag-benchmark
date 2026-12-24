"""
Amazon TR/EN RAG cevaplarını başka bir embedding modeliyle yeniden üretir.

Amaç: retrieval'daki iyileşme (ör. e5-large ile A15-TR'nin 1. sıraya çıkması)
cevaba da yansıyor mu? Her şey src/amazon_tr_vs_en/rag_answers.py ile aynıdır
(LLM, istem rag_tren_v1, top_k=3, temperature 0, 240 parçalık indeks);
yalnızca embedding modeli değişir. Kod kopyalanmaz: o script olduğu gibi
yüklenir, sadece embedding modeli ve çıktı klasörü değiştirilir.

Sonda yeni cevaplar eski (e5-small) cevaplarla karşılaştırılır ve cevabı
değişen sorular listelenir: yalnızca bunların yeniden etiketlenmesi gerekir
(sistem deterministik: aynı parçalar -> aynı cevap).

Kullanım (Ollama açıkken, proje klasöründen):
    python src/embedding_comparison/rag_answers_amazon.py
    python src/embedding_comparison/rag_answers_amazon.py --embed-model BAAI/bge-m3
Çıktı:
    results/embedding_comparison/rag_answers_<model>/rag_answers_en.csv
    results/embedding_comparison/rag_answers_<model>/rag_answers_tr.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
import retrieval_eval  # noqa: E402

E5_MODELS = {"intfloat/multilingual-e5-small", "intfloat/multilingual-e5-large"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-model", default="intfloat/multilingual-e5-large")
    args = ap.parse_args()
    model_name = args.embed_model
    if model_name not in E5_MODELS:
        # rag_answers.py "query: "/"passage: " ön eklerini sabit kullanıyor;
        # BGE-M3 gibi modellerde ön ek olmamalı -> embed'i ön eksiz sarıyoruz
        original_embed = retrieval_eval.embed
        retrieval_eval.embed = lambda texts, prefix: original_embed(texts, "")

    # 1) Embedding modelini değiştir (model ilk embed çağrısında yüklenir)
    retrieval_eval.EMBED_MODEL = model_name

    # 2) Amazon cevap script'ini olduğu gibi yükle
    path = SRC / "amazon_tr_vs_en" / "rag_answers.py"
    spec = importlib.util.spec_from_file_location("amazon_rag_answers", path)
    amazon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(amazon)

    # rag_pipeline embed'i kendi içine kopyaladığı için orada da güncelle
    amazon.base.embed = retrieval_eval.embed
    amazon.base.EMBED_MODEL = model_name

    # 3) Eski sonuçların üzerine yazmamak için ayrı klasör
    short = model_name.split("/")[-1].replace("multilingual-", "")
    out_dir = ROOT / "results" / "embedding_comparison" / f"rag_answers_{short}"
    amazon.OUT_DIR = out_dir

    print(f"Embedding modeli: {model_name}")
    print(f"Çıktı klasörü: {out_dir.relative_to(ROOT)}")
    for lang in amazon.LANGS:
        amazon.run(lang)

    # 4) Eski (e5-small) cevaplarla karşılaştır
    print("\nCevabı eski (e5-small) çalıştırmadan farklı olan sorular:")
    total = 0
    for lang in amazon.LANGS:
        old = pd.read_csv(ROOT / "results" / "amazon_tr_vs_en" / f"rag_answers_{lang}.csv")
        new = pd.read_csv(out_dir / f"rag_answers_{lang}.csv")
        m = old.merge(new, on="id", suffixes=("_old", "_new"))
        changed = m[m["answer_rag_old"] != m["answer_rag_new"]]
        same_chunks_changed = changed[changed["retrieved_chunks_old"] == changed["retrieved_chunks_new"]]
        print(f"  [{lang}] {len(changed)}/{len(m)} cevap değişti, "
              f"parçaları değişen soru: {(m['retrieved_chunks_old'] != m['retrieved_chunks_new']).sum()}")
        for _, r in changed.iterrows():
            print(f"    {r['id']}: {r['retrieved_sections_old']}  ->  {r['retrieved_sections_new']}")
        if len(same_chunks_changed):
            print(f"  UYARI [{lang}]: {len(same_chunks_changed)} soruda parçalar aynı ama cevap farklı "
                  f"(sıra farkı ya da Ollama sürümü olabilir)")
        total += len(changed)
    print(f"\nToplam yeniden etiketlenecek satır: {total}")


if __name__ == "__main__":
    main()