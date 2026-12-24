"""
Blank labeling sheets for the Amazon TR/EN answers regenerated with
another embedding model (default: multilingual-e5-large).

Only rows whose answer text changed compared to the original e5-small run
(results/amazon_tr_vs_en/rag_answers_*.csv) are included: unchanged answers
keep their final labels from results/amazon_tr_vs_en/labels/labels_final.csv
(the system is deterministic: same answer text -> same label).
Rows whose answer text is identical to an answer that already has a final
label from another model (results/embedding_comparison/labels_*/labels_final.csv)
are also skipped: that label is reused by resolve_labels.py.

Columns are the same as src/amazon_tr_vs_en/make_label_sheets.py, so the
same rubric and resolve script logic apply. The old answer and old labels
are NOT shown, so the labeling stays independent and unbiased.

Usage (from the repo root):
    python src/embedding_comparison/make_label_sheets.py
    python src/embedding_comparison/make_label_sheets.py --model e5-large
Output:
    results/embedding_comparison/labels_<model>/labels_elif.csv
    results/embedding_comparison/labels_<model>/labels_ekin.csv
"""
import argparse
import csv
from pathlib import Path

OLD_DIR = Path("results/amazon_tr_vs_en")
NEW_ROOT = Path("results/embedding_comparison")
EVALUATORS = ["elif", "ekin"]
LANGS = ["en", "tr"]

OUTPUT_COLUMNS = [
    "id", "type", "evidence_section", "question", "reference_answer",
    "system", "answer",
    "correctness",    # correct / partial / incorrect / abstain
    "hallucination",  # yes / no
    "comment",
]


def read_answers(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["pair_id"]: r for r in csv.DictReader(f)}


def already_labeled(model):
    """(pair_id, lang) -> set of answer texts that already have a final label (other models)."""
    done = {}
    for path in NEW_ROOT.glob("labels_*/labels_final.csv"):
        if path.parent.name == f"labels_{model}":
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                done.setdefault((r["id"], r["system"]), set()).add(r["answer"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e5-large",
                    help="short model name used in the answers folder (default: e5-large)")
    args = ap.parse_args()

    new_dir = NEW_ROOT / f"rag_answers_{args.model}"
    out_dir = NEW_ROOT / f"labels_{args.model}"

    old = {lang: read_answers(OLD_DIR / f"rag_answers_{lang}.csv") for lang in LANGS}
    new = {lang: read_answers(new_dir / f"rag_answers_{lang}.csv") for lang in LANGS}

    done = already_labeled(args.model)
    reused = []
    rows = []
    for pair_id in new["en"]:              # same order as the original sheets
        for lang in LANGS:
            n, o = new[lang][pair_id], old[lang][pair_id]
            if n["answer_rag"] == o["answer_rag"]:
                continue                   # unchanged -> old final label carries over
            if n["answer_rag"] in done.get((pair_id, lang), set()):
                reused.append(f"{pair_id}-{lang}")
                continue                   # same text already labeled for another model
            rows.append({
                "id": pair_id,
                "type": n["type"],
                "evidence_section": n["evidence_section"],
                "question": n["question"],
                "reference_answer": n["reference_answer"],
                "system": lang,
                "answer": n["answer_rag"],
                "correctness": "",
                "hallucination": "",
                "comment": "",
            })

    if reused:
        print(f"Same text already labeled for another model (label reused): {', '.join(reused)}")
    print(f"Changed answers to label: {len(rows)} "
          f"(en {sum(r['system'] == 'en' for r in rows)}, tr {sum(r['system'] == 'tr' for r in rows)})")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in EVALUATORS:
        out_path = out_dir / f"labels_{name}.csv"
        if out_path.exists():
            print(f"Skipped {out_path} (already exists, not overwritten)")
            continue
        with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {out_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()