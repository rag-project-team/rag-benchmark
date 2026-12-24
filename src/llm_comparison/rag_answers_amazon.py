"""
Amazon TR/EN RAG cevaplarını başka bir dil modeliyle (LLM) yeniden üretir.

Amaç: cevabı yazan model değişince Türkçe ve İngilizce sonuçlar nasıl değişiyor?
Her şey src/amazon_tr_vs_en/rag_answers.py ile aynıdır (e5-small, istem
rag_tren_v1, top_k=3, temperature 0, 240 parçalık indeks); yalnızca LLM değişir.
Kod kopyalanmaz: o script olduğu gibi yüklenir, sadece model adı ve çıktı
klasörü değiştirilir.

Sonda getirilen parçaların qwen3 çalıştırmasıyla aynı olduğu kontrol edilir
(aynı değilse karşılaştırma yalnızca LLM farkını ölçmez).

Kullanım (Ollama açıkken, proje klasöründen):
    python src/llm_comparison/rag_answers_amazon.py
Çıktı:
    results/llm_comparison/rag_answers_tiny-aya-global/rag_answers_en.csv
    results/llm_comparison/rag_answers_tiny-aya-global/rag_answers_tr.csv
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

# kısa ad -> (Ollama adı, `ollama list` çıktısındaki ID)
MODELS = {
    "tiny-aya-global": ("hf.co/CohereLabs/tiny-aya-global-GGUF:Q4_K_M", "33e2ef2c3145"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="tiny-aya-global")
    args = ap.parse_args()
    ollama_name, model_id = MODELS[args.model]

    # 1) Amazon cevap script'ini olduğu gibi yükle
    path = SRC / "amazon_tr_vs_en" / "rag_answers.py"
    spec = importlib.util.spec_from_file_location("amazon_rag_answers", path)
    amazon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(amazon)

    # 2) Yalnızca LLM'i ve çıktı klasörünü değiştir
    amazon.base.MODEL = ollama_name
    amazon.base.MODEL_ID = model_id
    out_dir = ROOT / "results" / "llm_comparison" / f"rag_answers_{args.model}"
    amazon.OUT_DIR = out_dir

    print(f"LLM: {ollama_name} ({model_id})")
    print(f"Çıktı klasörü: {out_dir.relative_to(ROOT)}")
    for lang in amazon.LANGS:
        amazon.run(lang)

    # 3) Kontrol ve kısa özet (qwen3:4b-instruct çalıştırmasıyla)
    print("\nKontrol:")
    for lang in amazon.LANGS:
        old = pd.read_csv(ROOT / "results" / "amazon_tr_vs_en" / f"rag_answers_{lang}.csv")
        new = pd.read_csv(out_dir / f"rag_answers_{lang}.csv")
        m = old.merge(new, on="id", suffixes=("_old", "_new"))
        diff = m[m["retrieved_chunks_old"] != m["retrieved_chunks_new"]]["id"].tolist()
        print(f"  [{lang}] {len(m)} soru, parçalar aynı: {'evet' if not diff else 'HAYIR ' + str(diff)}")
        print(f"  [{lang}] token sınırına takılan cevap: {(new['done_reason'] == 'length').sum()}, "
              f"boş cevap: {new['answer_rag'].fillna('').str.strip().eq('').sum()}")
        print(f"  [{lang}] ortalama istem token: qwen3 {old['prompt_tokens'].mean():.0f}, "
              f"{args.model} {new['prompt_tokens'].mean():.0f} | ortalama üretim: "
              f"qwen3 {old['generation_ms'].mean() / 1000:.2f} sn, "
              f"{args.model} {new['generation_ms'].mean() / 1000:.2f} sn")


if __name__ == "__main__":
    main()