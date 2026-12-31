"""
Kanun deneyi (6502): aynı 24 soruya iki sistemle RAG cevabı üretir.

  başlangıç : e5-small + qwen3:4b-instruct      (Ollama, bu bilgisayarda)
  en iyi    : e5-large + deepseek-v4.1-flash    (EVREN API)

İki sistemde hem embedding hem LLM farklıdır; sonuç iki sistemin toplam farkını
gösterir, farkın ne kadarının hangisinden geldiğini ayırmaz.

Geri kalan her şey aynıdır ve önceki deneylerden alınır: istem rag_tren_v1,
top_k=3, temperature 0, en fazla 256 token. Parçalar src/legal/chunk_law.py'den gelir.
Sonda, getirilen parçaların retrieval ölçümündekilerle aynı olduğu kontrol edilir.

EVREN anahtarı EVREN_API_KEY ortam değişkeninden okunur, dosyaya yazılmaz.
EVREN süreleri ağ gecikmesini içerir, yerel sürelerle karşılaştırılmaz.

Kullanım (repo kök klasöründen, Ollama açıkken):
    python src/legal/rag_answers.py                        # iki sistem
    python src/legal/rag_answers.py --system e5-large_deepseek-v4.1-flash
Çıktı:
    results/legal/rag_answers_<sistem>.csv
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "legal"))
sys.path.insert(0, str(ROOT / "src"))  # en başta: src/retrieval_eval.py, legal'dekiyle aynı adda
from chunk_law import chunk_law  # noqa: E402

QUESTIONS = ROOT / "data" / "legal" / "sorular_tr.csv"
OUT_DIR = ROOT / "results" / "legal"
QWEN, DEEPSEEK = "qwen3:4b-instruct", "deepseek-v4.1-flash"
SYSTEMS = {  # sistem adı: (embedding, LLM)
    "e5-small_qwen3-4b": ("intfloat/multilingual-e5-small", QWEN),
    "e5-large_deepseek-v4.1-flash": ("intfloat/multilingual-e5-large", DEEPSEEK),
}


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# İstem, ayarlar, bağlam biçimi ve EVREN çağrısı önceki betiklerden, kopyalanmadan
amazon = load_script("amazon_rag_answers", ROOT / "src" / "amazon_tr_vs_en" / "rag_answers.py")
llm_comparison = load_script("llm_rag_answers", ROOT / "src" / "llm_comparison" / "rag_answers_amazon.py")
base = amazon.base


def retrieve_all(embedding, chunks, questions):
    """Her soru için en benzer TOP_K parça."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedding)
    chunk_vecs = model.encode(["passage: " + c.text for c in chunks], normalize_embeddings=True)
    q_vecs = model.encode(["query: " + q for q in questions], normalize_embeddings=True)
    del model
    gc.collect()
    order = np.argsort(-(q_vecs @ chunk_vecs.T), axis=1, kind="stable")[:, :amazon.TOP_K]
    return [[chunks[i] for i in row] for row in order]


def run(system, chunks, df):
    embedding, llm = SYSTEMS[system]
    if llm == DEEPSEEK:
        client, model_id = llm_comparison.evren_chat_client(), f"EVREN, {date.today()}, thinking off"
    else:
        client, model_id = amazon.ollama, base.MODEL_ID
    print(f"\n=== {system} ===")
    retrieved = retrieve_all(embedding, chunks, df["question"].tolist())

    results = []
    for n, ((_, row), top) in enumerate(zip(df.iterrows(), retrieved), 1):
        r = client.chat(
            model=llm,
            messages=[
                {"role": "system", "content": amazon.SYSTEM_PROMPT},
                {"role": "user", "content": base.build_user_message(row["question"], top)},
            ],
            options=base.LLM_OPTIONS,
        )
        results.append({
            "id": row["id"], "type": row["type"], "system": system,
            "question": row["question"], "reference_answer": row["reference_answer"],
            "evidence_section": row["evidence_section"],
            "answer_rag": r["message"]["content"],
            "retrieved_chunks": " | ".join(c.id for c in top),
            "retrieved_sections": " | ".join(c.section_title for c in top),
            "generation_ms": round((r["total_duration"] - (r["load_duration"] or 0)) / 1e6, 1),
            "prompt_tokens": r["prompt_eval_count"], "answer_tokens": r["eval_count"],
            "done_reason": getattr(r, "done_reason", None),  # "length" = sınıra takıldı
            "model": f"{llm} ({model_id})", "embedding": embedding,
            "top_k": amazon.TOP_K, "prompt_version": amazon.PROMPT_VERSION,
            "temperature": base.LLM_OPTIONS["temperature"],
            "num_predict": base.LLM_OPTIONS["num_predict"],
        })
        print(f"  {n}/{len(df)} {row['id']} tamamlandı")

    out = pd.DataFrame(results)
    path = OUT_DIR / f"rag_answers_{system}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print("Yazıldı:", path.relative_to(ROOT).as_posix())
    check(out, embedding)


def check(out, embedding):
    measured = pd.read_csv(OUT_DIR / "retrieval_per_question.csv")
    measured = measured[measured["model"] == embedding].set_index("id")["top3_ids"]
    diff = [i for i, ids in zip(out["id"], out["retrieved_chunks"])
            if i in measured.index and measured[i] != ids]
    cut = out[out["done_reason"] == "length"]["id"].tolist()
    empty = out[out["answer_rag"].str.strip() == ""]["id"].tolist()
    print(f"  Kontrol: {len(out)} cevap")
    print(f"  Parçalar retrieval ölçümüyle aynı: {'evet' if not diff else 'HAYIR ' + str(diff)}")
    print(f"  256 token sınırında kesilen: {cut or 'yok'} | boş cevap: {empty or 'yok'}")
    print(f"  En uzun istem: {out['prompt_tokens'].max()} token (pencere {base.LLM_OPTIONS['num_ctx']})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=list(SYSTEMS), help="verilmezse iki sistem de çalışır")
    args = ap.parse_args()
    chunks = chunk_law()
    df = pd.read_csv(QUESTIONS, keep_default_na=False)
    print(f"{len(chunks)} parça, {len(df)} soru")
    for system in [args.system] if args.system else SYSTEMS:
        run(system, chunks, df)


if __name__ == "__main__":
    main()