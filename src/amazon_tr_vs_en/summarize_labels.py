"""
Summary of the Amazon TR vs EN experiment: final human labels + RAGAS
faithfulness.

Joins, by answer id (e.g. A01_en):
- the final human labels   results/amazon_tr_vs_en/labels/labels_final.csv
  (50 rows: 25 question pairs x en/tr)
- the RAGAS faithfulness   results/amazon_tr_vs_en/ragas/ragas_scores_gemma-4-31b.csv

The RAGAS file is a raw run log (the run was spread over several sessions):
rows that failed (e.g. APIConnectionError) stay in it and the answer appears
again later. For each answer the latest row with a score, or the latest
"skipped: abstention" row, counts. The seconds column is not used: it
includes time the computer was asleep.

Output: results/amazon_tr_vs_en/summary_labels.csv (one row per question
pair, EN and TR side by side). Counts per language and per language x
question type, and mean faithfulness per language, are only printed.

Usage (from the repo root):
    python src/amazon_tr_vs_en/summarize_labels.py
"""
import csv
from pathlib import Path

LABELS_FILE = Path("results/amazon_tr_vs_en/labels/labels_final.csv")
RAGAS_FILE = Path("results/amazon_tr_vs_en/ragas/ragas_scores_gemma-4-31b.csv")
SUMMARY_FILE = Path("results/amazon_tr_vs_en/summary_labels.csv")
SKIP_ABSTENTION = "skipped: abstention (no claims to verify)"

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


def load_faithfulness():
    """answer id (e.g. A01_en) -> score string ("1.0", "0.5", "nan"); latest valid row wins."""
    scores = {}
    for r in read_csv(RAGAS_FILE):
        if r["metric"] != "faithfulness":
            continue
        if r["score"] not in ("", "nan"):
            scores[r["id"]] = r["score"]
        elif r["error"] == SKIP_ABSTENTION:
            scores[r["id"]] = "nan"
    return scores


def count(rows):
    row = {"n": len(rows)}
    for c in CORRECTNESS:
        row[c] = sum(r["correctness_final"] == c for r in rows)
    row["hallucination_yes"] = sum(r["hallucination_final"] == "yes" for r in rows)
    return row


def main():
    rows = read_csv(LABELS_FILE)
    labels = {(r["id"], r["system"]): r for r in rows}
    faith = load_faithfulness()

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
            if f"{qid}_{lang}" not in faith:
                raise SystemExit(f"{qid}_{lang}: no faithfulness score in {RAGAS_FILE}")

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
            "faithfulness_en": faith[f"{qid}_en"],
            "faithfulness_tr": faith[f"{qid}_tr"],
            "same_correctness": "yes" if en["correctness_final"] == tr["correctness_final"] else "no",
        })
    write_csv(SUMMARY_FILE, summary, list(summary[0].keys()))

    # 2) counts per language, then per language x type (printed only)
    print("Per language:")
    for lang in LANGS:
        scored = [float(faith[f"{q}_{lang}"]) for q in ids if faith[f"{q}_{lang}"] != "nan"]
        print({"language": lang, **count([labels[(q, lang)] for q in ids]),
               "faithfulness_scored": len(scored),
               "faithfulness_mean": round(sum(scored) / len(scored), 3)})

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
    low = [(f"{s['id']}_{lang}", s[f"faithfulness_{lang}"], s[f"correctness_{lang}"], s[f"hallucination_{lang}"])
           for s in summary for lang in LANGS
           if s[f"faithfulness_{lang}"] != "nan" and float(s[f"faithfulness_{lang}"]) < 1.0]
    print(f"\nAnswers with faithfulness < 1.0: {len(low)}")
    for aid, f, c, h in low:
        print(f"  {aid}: faithfulness={float(f):.3f}  human={c}/{h}")
    print(f"\nWritten: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()