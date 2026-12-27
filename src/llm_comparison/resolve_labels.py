"""
LLM comparison (Amazon TR/EN): resolve the two annotators' labels for the
answers written by another LLM (default: tiny-aya-global), then build the full
50-row comparison qwen3:4b-instruct vs that model.

Steps
1) Agreement (raw + Cohen's kappa, overall / en / tr) between labels_elif.csv
   and labels_ekin.csv, always computed from the original labels. The scope
   "all_excl_consulted" leaves out the rows in CONSULTED: one annotator
   discussed them with an AI assistant before labeling.
2) Final labels; the team decisions are in RESOLUTIONS. A decision can also
   change a row on which both annotators agreed (consistency with earlier
   decisions).
3) Full comparison over all 50 answers. Answers that were not labeled here
   have the same text as an already labeled qwen3 answer, so that final label
   is reused.

Usage (from the repo root):
    python src/llm_comparison/resolve_labels.py
Output (results/llm_comparison/):
    labels_<model>/agreement.csv
    labels_<model>/labels_final.csv
    labels_compare_qwen3-4b_vs_<model>.csv
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from resolve_labels import cohen_kappa  # noqa: E402  (src/resolve_labels.py, same kappa)

RESULTS = Path("results")
ROOT = RESULTS / "llm_comparison"
OLD_FINAL = RESULTS / "amazon_tr_vs_en" / "labels" / "labels_final.csv"

BASE = "qwen3-4b"
NAME_A, NAME_B = "elif", "ekin"
LANGS = ["en", "tr"]
VALID = {
    "correctness": ["correct", "partial", "incorrect", "abstain"],
    "hallucination": ["yes", "no"],
}

CONSULTED = {"tiny-aya-global": {
    ("B04", "en"), ("B04", "tr"), ("C01", "tr"), ("C02", "tr"), ("C03", "tr"),
    ("D01", "en"), ("D01", "tr"), ("D02", "en"), ("D02", "tr"),
}}

RESOLUTIONS = {"tiny-aya-global": {
    ("B04", "en"): {
        "correctness": "partial",
        "hallucination": "yes",
        "note": "Both connections asked by the question are given, but the added claims that "
                "soybean farming is a major component of cattle ranching and that it partly "
                "drove the 18% increase are not in the text (rule: correct answer + "
                "unsupported extra information = partial + yes).",
    },
    ("B04", "tr"): {
        "correctness": "partial",
        "hallucination": "yes",
        "note": "Both connections asked by the question are given, but the text says there was "
                "no economic advantage from converting rainforest to pasture, not from "
                "soybean farming (same rule as B04-en).",
    },
    ("B02", "tr"): {
        "correctness": "partial",
        "hallucination": "no",
        "note": "Says the rainforest covers 7,000,000 km2, which is the basin area, and then "
                "also gives the correct 5,500,000 km2. Both annotators had labeled it "
                "correct; changed by team decision for consistency with the qwen3 B02-tr "
                "answer, which has the same confusion.",
    },
}}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def read_labels(path):
    rows = {}
    for r in read_csv(path):
        if not r["id"].strip():
            continue
        for c, valid in VALID.items():
            r[c] = r[c].strip().lower()
            if r[c] not in valid:
                raise SystemExit(f"Invalid {c} {r[c]!r} for {r['id']}-{r['system']} in {path}")
        rows[(r["id"], r["system"])] = r
    return rows


def agreement(a, b, consulted):
    scopes = {"all": list(a)}
    for lang in LANGS:
        scopes[lang] = [k for k in a if k[1] == lang]
    if consulted:
        scopes["all_excl_consulted"] = [k for k in a if k not in consulted]
    out = []
    for scope, keys in scopes.items():
        for col in VALID:
            la, lb = [a[k][col] for k in keys], [b[k][col] for k in keys]
            agree = sum(x == y for x, y in zip(la, lb))
            single = len(set(la) | set(lb)) == 1
            kappa = "undefined" if single else round(cohen_kappa(la, lb), 3)
            raw = round(agree / len(keys), 3)
            out.append({"scope": scope, "label": col, "n_rows": len(keys), "n_agree": agree,
                        "raw_agreement": raw, "cohen_kappa": kappa})
            print(f"{scope:19s} {col:14s} agree {agree}/{len(keys)}  raw={raw:.3f}  kappa={kappa}")
    return out


def earlier_final_labels():
    """(pair_id, lang, answer text) -> final row; the original run has priority."""
    paths = [OLD_FINAL, *sorted((RESULTS / "embedding_comparison").glob("labels_*/labels_final.csv"))]
    out = {}
    for p in paths:
        for r in read_csv(p):
            out.setdefault((r["id"], r["system"], r["answer"]), r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny-aya-global")
    model = ap.parse_args().model
    label_dir = ROOT / f"labels_{model}"
    decisions = RESOLUTIONS.get(model, {})

    a = read_labels(label_dir / f"labels_{NAME_A}.csv")
    b = read_labels(label_dir / f"labels_{NAME_B}.csv")
    if set(a) != set(b):
        raise SystemExit(f"Row mismatch between files: {sorted(set(a) ^ set(b))}")

    # 1) Agreement
    write_csv(label_dir / "agreement.csv", agreement(a, b, CONSULTED.get(model, set())))

    # 2) Final labels
    disagree = [k for k in a if any(a[k][c] != b[k][c] for c in VALID)]
    print(f"\nDisagreements: {len(disagree)} {disagree}")
    unresolved = [k for k in disagree if k not in decisions]
    if unresolved:
        raise SystemExit(f"Add decisions to RESOLUTIONS and run again: {unresolved}")

    final = {}
    for k, ra in a.items():
        rb, dec = b[k], decisions.get(k)
        row = {c: ra[c] for c in ("id", "type", "system", "question", "answer")}
        for c in VALID:
            row[f"{c}_{NAME_A}"], row[f"{c}_{NAME_B}"] = ra[c], rb[c]
        row[f"comment_{NAME_A}"] = ra["comment"].strip()
        row[f"comment_{NAME_B}"] = rb["comment"].strip()
        for c in VALID:
            row[f"{c}_final"] = dec[c] if dec else ra[c]
        row["resolution_note"] = dec["note"] if dec else ""
        final[k] = row
    write_csv(label_dir / "labels_final.csv", list(final.values()))

    # 3) Full 50-row comparison
    old = {(r["id"], r["system"]): r for r in read_csv(OLD_FINAL)}
    earlier = earlier_final_labels()
    answers = {(r["pair_id"], lang): r["answer_rag"] for lang in LANGS
               for r in read_csv(ROOT / f"rag_answers_{model}" / f"rag_answers_{lang}.csv")}
    compare = []
    for (pid, lang), o in old.items():
        n, source = final.get((pid, lang)), f"labeled for {model}"
        if n is None:
            n, source = earlier.get((pid, lang, answers[(pid, lang)])), "reused (same answer text)"
        if n is None:
            raise SystemExit(f"{pid}-{lang} has no label")
        row = {"id": pid, "type": o["type"], "system": lang, "label_source": source}
        for c in VALID:
            row[f"{c}_{BASE}"] = o[f"{c}_final"].strip()
            row[f"{c}_{model}"] = n[f"{c}_final"].strip()
        compare.append(row)
    write_csv(ROOT / f"labels_compare_{BASE}_vs_{model}.csv", compare)

    print(f"\n{'':19s} " + " ".join(f"{c:>9s}" for c in VALID["correctness"]) + "   halluc.")
    for lang in LANGS:
        rows = [r for r in compare if r["system"] == lang]
        for m in (BASE, model):
            counts = [sum(r[f"correctness_{m}"] == c for r in rows) for c in VALID["correctness"]]
            hall = sum(r[f"hallucination_{m}"] == "yes" for r in rows)
            print(f"{lang} {m:16s} " + " ".join(f"{x:>9d}" for x in counts) + f" {hall:>9d}")
    print("\nRows whose label differs:")
    for r in compare:
        x = "/".join(r[f"{c}_{BASE}"] for c in VALID)
        y = "/".join(r[f"{c}_{model}"] for c in VALID)
        if x != y:
            print(f"  {r['id']}-{r['system']}: {x} -> {y}")


if __name__ == "__main__":
    main()