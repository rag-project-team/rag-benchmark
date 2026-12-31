"""
Kanun deneyi: iki kişi için boş etiket dosyaları.

  - Cevabın hangi sistemden geldiği yazılmaz. Bir sorunun iki cevabının sırası da
    sabit bir kurala (cevap metninin özetine) göre karışıktır; böylece etiketler
    "bu en iyi sistem" bilgisinden etkilenmez.
  - İki sistem aynı cevabı verdiyse cevap bir kez etiketlenir.
  - evidence_text: sorunun dayandığı fıkraların kanundaki tam metni.
Sistemler, etiketler bitince (id, cevap metni) eşleşmesiyle geri bulunur.

Kullanım (repo kök klasöründen):
    python src/legal/make_label_sheets.py
Çıktı (var olan dosyanın üzerine yazılmaz):
    results/legal/labels/labels_elif.csv
    results/legal/labels/labels_ekin.csv
"""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "legal"
LAW = ROOT / "data" / "legal" / "kanun_6502.txt"
SYSTEMS = ["e5-small_qwen3-4b", "e5-large_deepseek-v4.1-flash"]
EVALUATORS = ["elif", "ekin"]
COLUMNS = ["id", "type", "evidence_section", "evidence_text", "question",
           "reference_answer", "answer",
           "correctness",    # correct / partial / incorrect / abstain
           "hallucination",  # yes / no
           "comment"]


def read_answers(system):
    with open(RESULTS / f"rag_answers_{system}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_clauses():
    """{"Madde 18, fıkra 1": "(1) ..."}"""
    clauses, article = {}, None
    for line in LAW.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            article = line[3:].split(" - ")[0]
        elif line.startswith("("):
            clauses[f"{article}, fıkra {line[1:line.index(')')]}"] = line
    return clauses


def main():
    clauses = read_clauses()
    rows, same = [], []
    for pair in zip(*(read_answers(s) for s in SYSTEMS), strict=True):
        assert len({r["id"] for r in pair}) == 1, "soru sırası farklı"
        answers = {r["answer_rag"]: r for r in pair}   # aynı cevap bir kez
        if len(answers) == 1:
            same.append(pair[0]["id"])
        for text in sorted(answers, key=lambda t: hashlib.sha256((pair[0]["id"] + t).encode()).hexdigest()):
            r = answers[text]
            places = list(dict.fromkeys(p.strip() for p in r["evidence_section"].split("|") if p.strip()))
            rows.append({
                "id": r["id"], "type": r["type"],
                "evidence_section": " | ".join(places),
                "evidence_text": "\n".join(f"{p}: {clauses[p]}" for p in places),
                "question": r["question"], "reference_answer": r["reference_answer"],
                "answer": text, "correctness": "", "hallucination": "",
                "comment": "256 token sınırında kesildi" if r["done_reason"] == "length" else "",
            })
    print(f"Etiketlenecek cevap: {len(rows)}")
    print(f"İki sistemde aynı olup bir kez etiketlenecek: {len(same)} ({', '.join(same)})")

    out_dir = RESULTS / "labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in EVALUATORS:
        path = out_dir / f"labels_{name}.csv"
        if path.exists():
            print(f"Atlandı, zaten var: {path.relative_to(ROOT).as_posix()}")
            continue
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"Yazıldı: {path.relative_to(ROOT).as_posix()} ({len(rows)} satır)")


if __name__ == "__main__":
    main()