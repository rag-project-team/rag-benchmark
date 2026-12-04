"""
Summary of the final human labels for the Amazon TR vs EN experiment.

Reads results/amazon_tr_vs_en/labels/labels_final.csv (50 rows: 25 question
pairs x en/tr) and writes one row per question pair, EN and TR side by side:
    results/amazon_tr_vs_en/summary_labels.csv

Counts per language and per language x question type are only printed.
RAGAS faithfulness is not joined here yet (the Amazon RAGAS run is not
finished); it can be added the same way as in src/summarize_voyager.py.

Usage (from the repo root):
    python src/amazon_tr_vs_en/summarize_labels.py
"""
import csv
from pathlib import Path

LABELS_FILE = Path("results/amazon_tr_vs_en/labels/labels_final.csv")
SUMMARY_FILE = Path("results/amazon_tr_vs_en/summary_labels.csv")

LANGS = ["en", "tr"]
TYPES = ["A", "B", "C", "D"]
CORRECTNESS = ["correct", "partial", "incorrect", "abstain"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def count(rows):
    row = {"n": len(rows)}
    for c in CORRECTNESS:
        row[c] = sum(r["correctness_final"] == c for r in rows)
    row["hallucination_yes"] = sum(r["hallucination_final"] == "yes" for r in rows)
    return row


def main():
    rows = read_csv(LABELS_FILE)
    labels = {(r["id"], r["system"]): r for r in rows}

    ids = sorted({qid for qid, _ in labels})
    for qid in ids:
        for lang in LANGS:
            if (qid, lang) not in labels:
                raise SystemExit(f"{qid}: no {lang} row in {LABELS_FILE}")
            r = labels[(qid, lang)]
            if r["correctness_final"] not in CORRECTNESS:
                raise SystemExit(f"{qid}-{lang}: unexpected correctness {r['correctness_final']!r}")
            if r["hallucination_final"] not in ("yes", "no"):
                raise SystemExit(f"{qid}-{lang}: unexpected hallucination {r['hallucination_final']!r}")

    # 1) one row per question pair, EN and TR side by side
    summary = []
    for qid in ids:
        en, tr = labels[(qid, "en")], labels[(qid, "tr")]
        summary.append({
            "id": qid,
            "type": en["type"],
            "correctness_en": en["correctness_final"],
            "correctness_tr": tr["correctness_final"],
            "hallucination_en": en["hallucination_final"],
            "hallucination_tr": tr["hallucination_final"],
            "same_correctness": "yes" if en["correctness_final"] == tr["correctness_final"] else "no",
        })
    write_csv(SUMMARY_FILE, summary, list(summary[0].keys()))

    # 2) counts per language, then per language x type (printed only)
    print("Per language:")
    for lang in LANGS:
        print({"language": lang, **count([labels[(q, lang)] for q in ids])})

    print("\nPer language x type:")
    for t in TYPES:
        for lang in LANGS:
            sel = [labels[(q, lang)] for q in ids if labels[(q, lang)]["type"] == t]
            if sel:
                print({"type": t, "language": lang, **count(sel)})

    diff = [s for s in summary if s["same_correctness"] == "no"]
    print(f"\nPairs where EN and TR correctness differ: {len(diff)}/{len(summary)}")
    for s in diff:
        print(f"  {s['id']} ({s['type']}): en={s['correctness_en']} tr={s['correctness_tr']}")
    print(f"\nWritten: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()