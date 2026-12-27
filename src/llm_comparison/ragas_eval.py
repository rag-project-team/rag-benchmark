"""
LLM comparison (Amazon TR/EN): RAGAS faithfulness of the answers written by
another LLM (default: tiny-aya-global), next to the qwen3:4b-instruct scores.

Same method as src/amazon_tr_vs_en/ragas_eval.py (faithfulness only, EVREN
judge gemma-4-31b, abstentions skipped, resumable). That script is loaded as
it is and is NOT changed: only the answers folder, the output file, the list
of rows to score and the abstention check are swapped.

Which rows are scored?
Both LLMs got the same retrieved paragraphs (checked below), so a row is
scored only if its answer text differs from the qwen3 answer. For identical
answers the qwen3 score carries over.

Abstentions: tiny-aya sometimes says "the text gives no information" in its
own words instead of "I don't know". The annotators counted these as
abstentions, so they are skipped here as well. They are read from
labels_final.csv: correctness "abstain", or a C-type question (answer not in
the text) labeled "correct".

Usage (from the repo root, EVREN_API_KEY set):
    python src/llm_comparison/ragas_eval.py --dry-run   # only list the rows
    python src/llm_comparison/ragas_eval.py             # stop and rerun to continue
Output (results/llm_comparison/ragas/):
    ragas_scores_<model>_gemma-4-31b.csv   raw run log (new scores only)
    faithfulness_<model>.csv               all 50 rows: qwen3-4b vs <model>
"""
import argparse
import asyncio
import csv
import importlib.util
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
OLD_DIR = ROOT / "results" / "amazon_tr_vs_en"
OLD_SCORES = OLD_DIR / "ragas" / "ragas_scores_gemma-4-31b.csv"
NEW_ROOT = ROOT / "results" / "llm_comparison"
BASE = "qwen3-4b"
LANGS = ["en", "tr"]
# Same values as src/amazon_tr_vs_en/ragas_eval.py (checked after loading it)
JUDGE_MODEL = "gemma-4-31b"
SKIP_ABSTENTION = "skipped: abstention (no claims to verify)"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def rows_to_score(answers):
    """Answer ids (e.g. A15_tr) whose text differs from the qwen3 answer."""
    ids = set()
    for lang in LANGS:
        old = {r["id"]: r for r in read_csv(OLD_DIR / f"rag_answers_{lang}.csv")}
        for r in answers[lang]:
            o = old[r["id"]]
            if r["retrieved_chunks"] != o["retrieved_chunks"]:
                raise SystemExit(f"{r['id']}: retrieved paragraphs differ from the qwen3 run")
            if r["answer_rag"] != o["answer_rag"]:
                ids.add(r["id"])
    return ids


def abstention_texts(model):
    """Answers the annotators counted as "I don't know"."""
    rows = read_csv(NEW_ROOT / f"labels_{model}" / "labels_final.csv")
    return {r["answer"]: f"{r['id']}_{r['system']}" for r in rows
            if r["correctness_final"] == "abstain"
            or (r["type"] == "C" and r["correctness_final"] == "correct")}


def latest_scores(path):
    """id -> score string; failed rows are ignored, skipped abstentions are "nan"."""
    scores = {}
    if path.exists():
        for r in read_csv(path):
            if r["metric"] != "faithfulness":
                continue
            if r["score"] not in ("", "nan"):
                scores[r["id"]] = r["score"]
            elif r["error"] == SKIP_ABSTENTION:
                scores[r["id"]] = "nan"
    return scores


def is_score(value):
    return value not in ("", "nan")


def mean(values):
    nums = [float(v) for v in values if is_score(v)]
    return (sum(nums) / len(nums), len(nums)) if nums else (math.nan, 0)


def write_summary(model, answers, out_file, to_score):
    old, new = latest_scores(OLD_SCORES), latest_scores(out_file)
    missing = sorted(i for i in to_score if i not in new)
    if missing:
        print(f"\nNot scored yet ({len(missing)}): {', '.join(missing)}")
        print("Run the script again to continue; the summary is written when all rows are scored.")
        return

    a, b = f"faithfulness_{BASE}", f"faithfulness_{model}"
    rows = [{"id": r["id"], "pair_id": r["pair_id"], "language": lang, "type": r["type"],
             a: old.get(r["id"], ""),
             b: new[r["id"]] if r["id"] in to_score else old.get(r["id"], ""),
             "rescored": int(r["id"] in to_score)}
            for lang in LANGS for r in answers[lang]]
    out = NEW_ROOT / "ragas" / f"faithfulness_{model}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out.relative_to(ROOT)} ({len(rows)} rows)\n")

    print(f"{'':4s} {BASE:>16s} {model:>16s}")
    for lang in LANGS:
        lr = [r for r in rows if r["language"] == lang]
        (ma, na), (mb, nb) = mean(r[a] for r in lr), mean(r[b] for r in lr)
        print(f"{lang:4s} {ma:>9.3f} (n={na:>2}) {mb:>9.3f} (n={nb:>2})")
    print("\nRows below 1.0:")
    for r in rows:
        if any(is_score(v) and float(v) < 1 for v in (r[a], r[b])):
            print(f"  {r['id']}: {BASE} {r[a]}  ->  {model} {r[b]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny-aya-global")
    ap.add_argument("--dry-run", action="store_true", help="only list the rows that will be scored")
    args = ap.parse_args()

    new_dir = NEW_ROOT / f"rag_answers_{args.model}"
    answers = {lang: read_csv(new_dir / f"rag_answers_{lang}.csv") for lang in LANGS}
    to_score = rows_to_score(answers)
    abstentions = abstention_texts(args.model)
    print(f"Rows to score for {args.model}: {len(to_score)} "
          f"(en {sum(i.endswith('_en') for i in to_score)}, tr {sum(i.endswith('_tr') for i in to_score)})")
    print("  " + ", ".join(sorted(to_score)))
    print(f"Skipped as abstention, judge not called: {', '.join(sorted(abstentions.values())) or '-'}")

    out_file = NEW_ROOT / "ragas" / f"ragas_scores_{args.model}_{JUDGE_MODEL}.csv"
    if args.dry_run:
        return

    # Load the Amazon RAGAS script as it is
    spec = importlib.util.spec_from_file_location(
        "amazon_ragas", SRC / "amazon_tr_vs_en" / "ragas_eval.py")
    amazon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(amazon)
    assert amazon.JUDGE_MODEL == JUDGE_MODEL and amazon.SKIP_ABSTENTION == SKIP_ABSTENTION

    amazon.ANSWERS_DIR = new_dir
    amazon.OUT_FILE = out_file
    original_build, original_abstention = amazon.build_samples, amazon.is_abstention
    amazon.build_samples = lambda lang: [s for s in original_build(lang) if s["id"] in to_score]
    amazon.is_abstention = lambda text: text in abstentions or original_abstention(text)

    sys.argv = [sys.argv[0]]          # the Amazon script parses its own arguments
    asyncio.run(amazon.main())
    write_summary(args.model, answers, out_file, to_score)


if __name__ == "__main__":
    main()