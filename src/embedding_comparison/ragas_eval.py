"""
Embedding comparison (Amazon TR/EN): RAGAS faithfulness of the answers
regenerated with another embedding model (e5-large or bge-m3).

Same method as src/amazon_tr_vs_en/ragas_eval.py (faithfulness only, EVREN
judge gemma-4-31b, abstentions skipped, resumable). That script is loaded
as it is and is NOT changed: only the answers folder, the output file and
the list of rows to score are swapped.

Which rows are scored?
Faithfulness = "is every claim of the answer supported by the retrieved
paragraphs?" It depends on the answer AND on the retrieved paragraphs.
A row is scored again only if, compared to the original e5-small run,
  - the answer text changed, or
  - the SET of retrieved paragraphs changed.
If only the order of the same three paragraphs changed and the answer is
the same, the judge sees the same claims and the same paragraphs, so the
original e5-small score carries over.

After scoring, the full 50-row table (new scores + carried-over scores) is
written and the mean faithfulness per language is printed for e5-small and
the chosen model.

Usage (from the repo root, EVREN_API_KEY set):
    python src/embedding_comparison/ragas_eval.py --model e5-large --dry-run   # only list the rows
    python src/embedding_comparison/ragas_eval.py --model e5-large
    python src/embedding_comparison/ragas_eval.py --model bge-m3
Output (results/embedding_comparison/ragas/):
    ragas_scores_<model>_gemma-4-31b.csv   raw run log (new scores only)
    faithfulness_<model>.csv               all 50 rows: e5-small vs <model>
"""
import argparse
import asyncio
import csv
import importlib.util
import math
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
OLD_DIR = ROOT / "results" / "amazon_tr_vs_en"
OLD_SCORES = OLD_DIR / "ragas" / "ragas_scores_gemma-4-31b.csv"
NEW_ROOT = ROOT / "results" / "embedding_comparison"
LANGS = ["en", "tr"]
# Same values as src/amazon_tr_vs_en/ragas_eval.py (checked after loading it)
JUDGE_MODEL = "gemma-4-31b"
SKIP_ABSTENTION = "skipped: abstention (no claims to verify)"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def chunk_set(value):
    return frozenset(v.strip() for v in value.split("|") if v.strip())


def rows_to_score(new_dir):
    """answer ids (e.g. A15_tr) whose answer or set of retrieved paragraphs changed."""
    ids = set()
    for lang in LANGS:
        old = {r["id"]: r for r in read_csv(OLD_DIR / f"rag_answers_{lang}.csv")}
        for r in read_csv(new_dir / f"rag_answers_{lang}.csv"):
            o = old[r["id"]]
            if (r["answer_rag"] != o["answer_rag"]
                    or chunk_set(r["retrieved_chunks"]) != chunk_set(o["retrieved_chunks"])):
                ids.add(r["id"])
    return ids


def latest_scores(path, skip_text):
    """id -> score string ("0.833", "nan"); the latest valid row wins (raw logs may hold failed rows)."""
    scores = {}
    if not path.exists():
        return scores
    for r in read_csv(path):
        if r["metric"] != "faithfulness":
            continue
        if r["score"] not in ("", "nan"):
            scores[r["id"]] = r["score"]
        elif r["error"] == skip_text:
            scores[r["id"]] = "nan"
    return scores


def mean(values):
    nums = [float(v) for v in values if v not in ("", "nan")]
    return (sum(nums) / len(nums), len(nums)) if nums else (math.nan, 0)


def write_summary(model, new_dir, out_file, to_score, skip_text):
    old = latest_scores(OLD_SCORES, skip_text)
    new = latest_scores(out_file, skip_text)
    missing = sorted(i for i in to_score if i not in new)
    if missing:
        print(f"\nNot scored yet ({len(missing)}): {', '.join(missing)}")
        print("Run the script again to continue; the summary is written when all rows are scored.")
        return

    rows = []
    for lang in LANGS:
        for r in read_csv(new_dir / f"rag_answers_{lang}.csv"):
            i = r["id"]
            rescored = i in to_score
            rows.append({
                "id": i, "pair_id": r["pair_id"], "language": lang, "type": r["type"],
                "faithfulness_e5-small": old.get(i, ""),
                f"faithfulness_{model}": new[i] if rescored else old.get(i, ""),
                "rescored": int(rescored),
            })
    out = NEW_ROOT / "ragas" / f"faithfulness_{model}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {out.relative_to(ROOT)} ({len(rows)} rows)\n")
    print(f"{'':4s} {'e5-small':>16s} {model:>16s}")
    for lang in LANGS:
        lr = [r for r in rows if r["language"] == lang]
        (m_old, n_old) = mean(r["faithfulness_e5-small"] for r in lr)
        (m_new, n_new) = mean(r[f"faithfulness_{model}"] for r in lr)
        print(f"{lang:4s} {m_old:>9.3f} (n={n_old:>2}) {m_new:>9.3f} (n={n_new:>2})")
    print("\nRows below 1.0:")
    for r in rows:
        a, b = r["faithfulness_e5-small"], r[f"faithfulness_{model}"]
        if any(v not in ("", "nan") and float(v) < 1 for v in (a, b)):
            print(f"  {r['id']}: e5-small {a}  ->  {model} {b}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="short model name, e.g. e5-large or bge-m3")
    ap.add_argument("--dry-run", action="store_true", help="only list the rows that will be scored")
    args = ap.parse_args()

    new_dir = NEW_ROOT / f"rag_answers_{args.model}"
    if not new_dir.exists():
        raise SystemExit(f"Answers folder not found: {new_dir.relative_to(ROOT)}")
    to_score = rows_to_score(new_dir)
    print(f"Rows to score for {args.model}: {len(to_score)} "
          f"(en {sum(i.endswith('_en') for i in to_score)}, tr {sum(i.endswith('_tr') for i in to_score)})")
    print("  " + ", ".join(sorted(to_score)))

    out_file = NEW_ROOT / "ragas" / f"ragas_scores_{args.model}_{JUDGE_MODEL}.csv"
    if args.dry_run:
        write_summary(args.model, new_dir, out_file, to_score, SKIP_ABSTENTION)
        return

    # Load the Amazon RAGAS script as it is
    spec = importlib.util.spec_from_file_location(
        "amazon_ragas", SRC / "amazon_tr_vs_en" / "ragas_eval.py")
    amazon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(amazon)
    assert amazon.JUDGE_MODEL == JUDGE_MODEL and amazon.SKIP_ABSTENTION == SKIP_ABSTENTION

    # Swap: answers folder, output file, and only the rows that need a new score
    amazon.ANSWERS_DIR = new_dir
    amazon.OUT_FILE = out_file
    original_build = amazon.build_samples
    amazon.build_samples = lambda lang: [s for s in original_build(lang) if s["id"] in to_score]

    import sys
    sys.argv = [sys.argv[0]]          # the Amazon script parses its own arguments
    asyncio.run(amazon.main())

    write_summary(args.model, new_dir, out_file, to_score, SKIP_ABSTENTION)


if __name__ == "__main__":
    main()