"""
Kanun deneyi (6502): doğru madde bulunuyor mu? Yalnızca retrieval, LLM yok.

İki embedding modeli aynı parçalar ve aynı sorularla ölçülür:
  - intfloat/multilingual-e5-small  (başlangıç sistemi)
  - intfloat/multilingual-e5-large  (en iyi sistem)

Parçalar: src/legal/chunk_law.py, başlık "full" (bölüm - madde - madde adı).

Kanıt eşleştirme: alıntı, sorudaki maddenin parçasında geçmeli. Aynı cümle başka
maddelerde de geçebiliyor (ör. cayma hakkı); oradan gelirse sayılmaz.

Ölçütler (diğer deneylerle aynı):
  - hit@k      : kanıtlardan EN AZ BİRİ ilk k parçada
  - full@k     : kanıtların HEPSİ ilk k parçada
  - first_rank : kanıt içeren ilk doğru parçanın sırası
  - MRR        : 1/first_rank ortalaması
C tipi (kanıtı olmayan) sorular ölçülmez.

Kullanım (repo kök klasöründen):
    python src/legal/retrieval_eval.py
Çıktı:
    results/legal/retrieval_per_question.csv
    results/legal/retrieval_summary.csv
"""
from __future__ import annotations

import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "legal"))
sys.path.insert(0, str(ROOT / "src"))  # en başta: src/retrieval_eval.py bu dosyayla aynı adda
from chunk_law import chunk_law  # noqa: E402
from retrieval_eval import load_questions, normalize  # noqa: E402  (src/retrieval_eval.py)

QUESTIONS = ROOT / "data" / "legal" / "sorular_tr.csv"
OUT_DIR = ROOT / "results" / "legal"
MODELS = ["intfloat/multilingual-e5-small", "intfloat/multilingual-e5-large"]
K_VALUES = [1, 3, 5, 10]


def load_evidence():
    """Kanıtı olan sorular; q["evidence"] = [("Madde 18", alıntı), ...]"""
    questions = [q for q in load_questions(QUESTIONS) if q["snippets"]]
    for q in questions:
        places = [p.split(",")[0].strip() for p in q["evidence_section"].split("|")]
        q["evidence"] = list(zip(places, q["snippets"], strict=True))
    return questions


def evaluate(model_name, chunks, questions):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    passages = ["passage: " + c.text for c in chunks]
    limit = model.max_seq_length
    lengths = [len(ids) for ids in model.tokenizer(passages, truncation=False)["input_ids"]]
    too_long = sum(n > limit for n in lengths)
    print(f"\n=== {model_name} (cihaz: {model.device}) ===")
    print(f"  en uzun parça {max(lengths)} token, sınır {limit}, sınırı aşan parça: {too_long}")

    t0 = time.perf_counter()
    chunk_vecs = model.encode(passages, normalize_embeddings=True)
    q_vecs = model.encode(["query: " + q["question"] for q in questions], normalize_embeddings=True)
    encode_s = time.perf_counter() - t0
    del model
    gc.collect()

    ranking = np.argsort(-(q_vecs @ chunk_vecs.T), axis=1, kind="stable")
    texts = [normalize(c.text) for c in chunks]

    def found(i, evidence):
        article, snippet = evidence
        return chunks[i].section_title == article and snippet in texts[i]

    rows = []
    for order, q in zip(ranking, questions):
        row = {"model": model_name, "id": q["id"], "type": q["type"],
               "evidence_section": q["evidence_section"]}
        for k in K_VALUES:
            hits = [any(found(i, e) for i in order[:k]) for e in q["evidence"]]
            row[f"hit@{k}"], row[f"full@{k}"] = int(any(hits)), int(all(hits))
        row["first_rank"] = next(r for r, i in enumerate(order, 1)
                                 if any(found(i, e) for e in q["evidence"]))
        row["top3_sections"] = " | ".join(chunks[i].section_title for i in order[:3])
        row["top3_ids"] = " | ".join(chunks[i].id for i in order[:3])
        rows.append(row)

    ranks = [r["first_rank"] for r in rows]
    summary = {"model": model_name, "n_chunks": len(chunks), "n_questions": len(rows)}
    for k in K_VALUES:
        summary[f"hit@{k}"] = sum(r[f"hit@{k}"] for r in rows)
        summary[f"full@{k}"] = sum(r[f"full@{k}"] for r in rows)
    summary["mrr"] = round(sum(1 / r for r in ranks) / len(ranks), 3)
    summary["max_first_rank"] = max(ranks)
    summary["chunks_over_token_limit"] = too_long
    summary["encode_seconds"] = round(encode_s, 1)
    return rows, summary


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Yazıldı:", path.relative_to(ROOT).as_posix())


def main():
    chunks, questions = chunk_law(), load_evidence()
    for q in questions:  # her kanıt kendi maddesinin bir parçasında olmalı
        for article, snippet in q["evidence"]:
            if not any(c.section_title == article and snippet in normalize(c.text) for c in chunks):
                sys.exit(f"HATA: {q['id']} kanıtı {article} parçalarında yok: {snippet[:60]}")
    print(f"{len(chunks)} parça, {len(questions)} soru")

    all_rows, summaries = [], []
    for name in MODELS:
        rows, summary = evaluate(name, chunks, questions)
        all_rows += rows
        summaries.append(summary)

    n = len(questions)
    print(f"\n{'model':<32}" + "".join(f"{f'hit@{k}':>8}{f'full@{k}':>9}" for k in K_VALUES)
          + f"{'MRR':>8}{'en kötü sıra':>14}")
    for s in summaries:
        cells = "".join(f"{s[f'hit@{k}']:>5}/{n}{s[f'full@{k}']:>6}/{n}" for k in K_VALUES)
        print(f"{s['model']:<32}{cells}{s['mrr']:>8.3f}{s['max_first_rank']:>14}")

    print("\nİlk 3 parçada kanıtı eksik kalan sorular:")
    for r in all_rows:
        if not r["full@3"]:
            print(f"  {r['model'].split('-')[-1]:<6} {r['id']}: aranan {r['evidence_section']} | "
                  f"ilk doğru sıra {r['first_rank']} | gelen {r['top3_sections']}")
    print()
    write_csv(OUT_DIR / "retrieval_per_question.csv", all_rows)
    write_csv(OUT_DIR / "retrieval_summary.csv", summaries)


if __name__ == "__main__":
    main()