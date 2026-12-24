"""
Blank labeling sheets for the Amazon TR/EN answers written by another LLM
(default: tiny-aya-global).

Rows whose answer text is identical to an answer that already has a final
label (qwen3:4b-instruct, any embedding model) are skipped: same question and
same answer text -> same label. They are listed when the script runs, and the
resolve step reuses those labels.

Columns are the same as src/amazon_tr_vs_en/make_label_sheets.py. The qwen3
answers and labels are NOT shown, so the labeling stays independent.

Usage (from the repo root):
    python src/llm_comparison/make_label_sheets.py
Output:
    results/llm_comparison/labels_<model>/labels_elif.csv
    results/llm_comparison/labels_<model>/labels_ekin.csv
"""
import argparse
import csv
from pathlib import Path

RESULTS = Path("results")
NEW_ROOT = RESULTS / "llm_comparison"
EVALUATORS = ["elif", "ekin"]
LANGS = ["en", "tr"]

OUTPUT_COLUMNS = [
    "id", "type", "evidence_section", "question", "reference_answer",
    "system", "answer",
    "correctness",    # correct / partial / incorrect / abstain
    "hallucination",  # yes / no
    "comment",
]


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def already_labeled():
    """Set of (pair_id, lang, answer text) that already have a final label."""
    paths = [RESULTS / "amazon_tr_vs_en" / "labels" / "labels_final.csv",
             *sorted((RESULTS / "embedding_comparison").glob("labels_*/labels_final.csv"))]
    return {(r["id"], r["system"], r["answer"]) for p in paths for r in read_rows(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny-aya-global",
                    help="short model name used in the answers folder")
    args = ap.parse_args()

    answers = {lang: {r["pair_id"]: r for r in
                      read_rows(NEW_ROOT / f"rag_answers_{args.model}" / f"rag_answers_{lang}.csv")}
               for lang in LANGS}
    done = already_labeled()

    rows, reused = [], []
    for pair_id in answers["en"]:          # same order as the original sheets
        for lang in LANGS:
            r = answers[lang][pair_id]
            if (pair_id, lang, r["answer_rag"]) in done:
                reused.append(f"{pair_id}-{lang}")
                continue
            rows.append({
                "id": pair_id,
                "type": r["type"],
                "evidence_section": r["evidence_section"],
                "question": r["question"],
                "reference_answer": r["reference_answer"],
                "system": lang,
                "answer": r["answer_rag"],
                "correctness": "",
                "hallucination": "",
                # neutral note: the answer was cut by the 256-token limit
                "comment": "256 token sınırında kesildi" if r["done_reason"] == "length" else "",
            })

    print(f"Label reused, same text already labeled ({len(reused)}): {', '.join(reused)}")
    print(f"Answers to label: {len(rows)} "
          f"(en {sum(r['system'] == 'en' for r in rows)}, tr {sum(r['system'] == 'tr' for r in rows)})")

    out_dir = NEW_ROOT / f"labels_{args.model}"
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