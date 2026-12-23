"""Regresyon testi: rag_core eski deney koduyla aynı sonucu veriyor mu?

Karşılaştırılanlar: parçalar, getirilen parça ID'leri ve (--llm ile)
cevap metni + prompt/answer token sayıları. Süreler karşılaştırılmaz.

Kullanım (repo kökünden):
  python scripts/check_core.py               # parçalama + retrieval, Ollama gerekmez
  python scripts/check_core.py --llm         # + her veri setinden ilk 3 soru LLM ile
  python scripts/check_core.py --llm --all   # + tüm sorular (~5 dk)
"""
import sys
from pathlib import Path

import ollama
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import chunking as old  # noqa: E402  (src/chunking.py)
from rag_core import PRESETS, answer_question, get_index  # noqa: E402
from rag_core import chunking as new  # noqa: E402

LLM = "--llm" in sys.argv
LIMIT = None if "--all" in sys.argv else 3
failures = 0


def check(name, cond):
    global failures
    print(("OK   " if cond else "HATA ") + name)
    failures += not cond


# 1) Parçalama birebir aynı mı?
p = ROOT / "data/voyager_clean.txt"
a, b = old.chunk_document(p), new.chunk_document(p)
check(f"chunk_document voyager: {len(a)} parça",
      [(c.id, c.section_title, c.text) for c in a] == [(c.id, c.section_title, c.text) for c in b])
for lang in ["en", "tr"]:
    p = ROOT / f"data/amazon/amazon_{lang}.txt"
    a, b = old.chunk_by_paragraph(p), new.chunk_by_paragraph(p)
    check(f"chunk_by_paragraph amazon_{lang}: {len(a)} parça",
          [(c.id, c.text) for c in a] == [(c.id, c.text) for c in b])

# 2) Kayıtlı sonuçlarla karşılaştırma
RUNS = [
    ("voyager", "rag_v1", ROOT / "results/rag_answers.csv"),
    ("amazon_en", "rag_tren_v1", ROOT / "results/amazon_tr_vs_en/rag_answers_en.csv"),
    ("amazon_tr", "rag_tren_v1", ROOT / "results/amazon_tr_vs_en/rag_answers_tr.csv"),
]
for doc_id, preset, path in RUNS:
    config = PRESETS[preset]
    saved = pd.read_csv(path)
    index = get_index(doc_id, config)

    same = 0
    for _, row in saved.iterrows():
        got = " | ".join(h.chunk.id for h in index.search(row["question"], config.top_k))
        same += got == row["retrieved_chunks"]
        if got != row["retrieved_chunks"]:
            print(f"     {row['id']}: kayıtlı [{row['retrieved_chunks']}] yeni [{got}]")
    check(f"{doc_id} retrieval: {same}/{len(saved)} soru aynı parçalar", same == len(saved))

    if LLM:
        # Modeli bellekten at: Ollama önceki veri setinin promptunu önbellekte tutarsa
        # ilk sorunun token sayısı ve cevabı kayıtlıdan farklı çıkabiliyor.
        # Kayıtlı sonuçlar her veri seti ayrı çalıştırılarak üretilmişti.
        ollama.generate(model=config.llm, prompt="", keep_alive=0)
        rows = saved if LIMIT is None else saved.head(LIMIT)
        for _, row in rows.iterrows():
            r = answer_question(row["question"], doc_id, config)
            if r["status"] != "ok":
                check(f"{doc_id} {row['id']}: {r['error']}", False)
                continue
            same_answer = r["answer"].strip() == str(row["answer_rag"]).strip()
            same_tokens = (r["prompt_tokens"], r["answer_tokens"]) == (row["prompt_tokens"], row["answer_tokens"])
            check(f"{doc_id} {row['id']}: cevap {'aynı' if same_answer else 'FARKLI'}, "
                  f"token {'aynı' if same_tokens else 'FARKLI'}", same_answer and same_tokens)

print("\nSONUÇ:", "hepsi tamam" if failures == 0 else f"{failures} kontrol başarısız")
sys.exit(1 if failures else 0)
