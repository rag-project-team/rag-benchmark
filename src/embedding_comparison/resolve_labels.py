"""
Embedding comparison (Amazon TR/EN): resolve the two annotators' labels for
the answers that changed with another embedding model (e5-large, bge-m3),
then build the full 50-row comparison e5-small vs that model.

Steps
1) Agreement (raw + Cohen's kappa, overall / en / tr) between
   labels_elif.csv and labels_ekin.csv (only the changed answers).
   Same kappa / reading code as src/resolve_labels.py (Voyager) and
   src/amazon_tr_vs_en/resolve_labels.py.
2) Final labels for the changed answers; disagreements are resolved by the
   team decisions in RESOLUTIONS.
3) Full comparison over all 50 answers (25 pairs x en/tr):
   - e5-small label = final label of the original run
     (results/amazon_tr_vs_en/labels/labels_final.csv)
   - new label = final label from step 2 if the answer changed; if the
     changed text is identical to an answer already labeled for another
     model, that model's final label is reused; if the answer did not
     change, the e5-small label carries over (same answer text -> same label)

Labels are stripped of surrounding spaces ("partial " -> "partial").

Usage (from the repo root):
    python src/embedding_comparison/resolve_labels.py                  # e5-large
    python src/embedding_comparison/resolve_labels.py --model bge-m3
Output (results/embedding_comparison/):
    labels_<model>/agreement.csv
    labels_<model>/labels_final.csv
    labels_compare_e5-small_vs_<model>.csv
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from resolve_labels import cohen_kappa  # noqa: E402  (Voyager script, same kappa)

ROOT = Path("results/embedding_comparison")
OLD_FINAL = Path("results/amazon_tr_vs_en/labels/labels_final.csv")
OLD_ANSWERS = Path("results/amazon_tr_vs_en")

NAME_A, NAME_B = "elif", "ekin"
LABEL_COLUMNS = ["correctness", "hallucination"]
LANGS = ["en", "tr"]
CORRECTNESS = ["correct", "partial", "incorrect", "abstain"]

# Team decisions per model, consistent with the 2026-11-27 Amazon decisions.
RESOLUTIONS = {"e5-large": {   # 2026-12-12
    ("B04", "en"): {
        "correctness": "correct",
        "hallucination": "yes",
        "note": "Both connections asked by the question are given (soy farmers' needs "
                "justified the highways; highways led to settlement and deforestation). "
                "'Second-largest soybean producer' is not asked by the question (same "
                "decision as B04-tr on 2026-11-27). The claims that soy land comes from "
                "clearing rainforest and that highways enable more soy farming are not "
                "in the text -> hallucination yes.",
    },
    ("D02", "en"): {
        "correctness": "partial",
        "hallucination": "no",
        "note": "D-type question: gives the research side but not the popular "
                "perception that it brought an advantage (same as the e5-small "
                "answer's final label).",
    },
}, "bge-m3": {   # 2026-12-16
    ("A09", "tr"): {
        "correctness": "incorrect",
        "hallucination": "yes",
        "note": "Gives 19,018 km2 as the 2000-2005 rate; in the text that is the previous "
                "five years' value (correct: 22,392 km2). The claim is not supported by "
                "the document -> hallucination yes, same decision as the e5-small B04-en "
                "answer with the same error (2026-11-27). Both annotators had labeled "
                "hallucination no; changed by team decision for consistency.",
    },
    ("D02", "en"): {
        "correctness": "correct",
        "hallucination": "no",
        "note": "D-type question: unlike the e5-small and e5-large answers, this one gives "
                "both sides (the research finding and the popular perception it contradicts).",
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


def read_labels(path):
    rows = {}
    for r in read_csv(path):
        if not r["id"].strip():  # blank trailing row added by the spreadsheet editor
            continue
        for c in LABEL_COLUMNS:
            r[c] = r[c].strip().lower()
        rows[(r["id"], r["system"])] = r
    return rows


def agreement(a, b, keys):
    out = []
    print(f"Changed answers labeled: {len(keys)}\n")
    for scope in ["all"] + LANGS:
        sk = keys if scope == "all" else [k for k in keys if k[1] == scope]
        if not sk:
            continue
        for col in LABEL_COLUMNS:
            la, lb = [a[k][col] for k in sk], [b[k][col] for k in sk]
            agree = sum(x == y for x, y in zip(la, lb))
            single = len(set(la) | set(lb)) == 1
            kappa = "undefined" if single else round(cohen_kappa(la, lb), 3)
            out.append({"scope": scope, "label": col, "n_rows": len(sk), "n_agree": agree,
                        "raw_agreement": round(agree / len(sk), 3), "cohen_kappa": kappa})
            print(f"{scope:4s} {col:14s} agree {agree}/{len(sk)}  raw={agree / len(sk):.3f}  "
                  f"kappa={kappa}")
    return out


def other_final_labels(model):
    """(pair_id, lang, answer text) -> final row, from other models' labels_final.csv."""
    out = {}
    for path in ROOT.glob("labels_*/labels_final.csv"):
        if path.parent.name == f"labels_{model}":
            continue
        for r in read_csv(path):
            out[(r["id"], r["system"], r["answer"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e5-large")
    MODEL = ap.parse_args().model
    label_dir = ROOT / f"labels_{MODEL}"
    FILE_A, FILE_B = label_dir / "labels_elif.csv", label_dir / "labels_ekin.csv"
    OUT_AGREEMENT = label_dir / "agreement.csv"
    OUT_FINAL = label_dir / "labels_final.csv"
    OUT_COMPARE = ROOT / f"labels_compare_e5-small_vs_{MODEL}.csv"
    NEW_ANSWERS = ROOT / f"rag_answers_{MODEL}"
    resolutions = RESOLUTIONS.get(MODEL, {})

    a, b = read_labels(FILE_A), read_labels(FILE_B)
    if set(a) != set(b):
        raise SystemExit(f"Row mismatch between files: {sorted(set(a) ^ set(b))}")
    keys = list(a)
    for k in keys:
        for c in LABEL_COLUMNS:
            for name, r in ((NAME_A, a[k]), (NAME_B, b[k])):
                if not r[c]:
                    raise SystemExit(f"Empty {c} for {k} in {name}'s file")

    # 1) Agreement
    write_csv(OUT_AGREEMENT, agreement(a, b, keys))

    # 2) Final labels for the changed answers
    disagree = [k for k in keys if any(a[k][c] != b[k][c] for c in LABEL_COLUMNS)]
    unresolved = [k for k in disagree if k not in resolutions]
    print(f"\nDisagreements: {len(disagree)} {disagree}")
    if unresolved:
        for k in unresolved:
            print(f"  UNRESOLVED {k}: {NAME_A} {[a[k][c] for c in LABEL_COLUMNS]}  "
                  f"{NAME_B} {[b[k][c] for c in LABEL_COLUMNS]}")
        raise SystemExit("Add decisions to RESOLUTIONS and run again.")

    final = {}
    final_rows = []
    for k in keys:
        ra, rb = a[k], b[k]
        row = {"id": ra["id"], "type": ra["type"], "system": ra["system"],
               "question": ra["question"], "answer": ra["answer"]}
        for c in LABEL_COLUMNS:
            row[f"{c}_{NAME_A}"] = ra[c]
            row[f"{c}_{NAME_B}"] = rb[c]
        row[f"comment_{NAME_A}"] = ra.get("comment", "").strip()
        row[f"comment_{NAME_B}"] = rb.get("comment", "").strip()
        dec = resolutions.get(k)
        for c in LABEL_COLUMNS:
            row[f"{c}_final"] = dec[c] if dec else ra[c]
        row["resolution_note"] = dec["note"] if dec else ""
        final[k] = row
        final_rows.append(row)
    write_csv(OUT_FINAL, final_rows)
    print(f"Wrote {OUT_FINAL} ({len(final_rows)} rows)")

    # 3) Full 50-row comparison
    old = {(r["id"], r["system"]): r for r in read_csv(OLD_FINAL)}
    answers = {}
    for lang in LANGS:
        for tag, folder in (("old", OLD_ANSWERS), ("new", NEW_ANSWERS)):
            for r in read_csv(folder / f"rag_answers_{lang}.csv"):
                answers[(tag, r["pair_id"], lang)] = r

    others = other_final_labels(MODEL)
    compare = []
    for (pid, lang), o in old.items():
        new_text = answers[("new", pid, lang)]["answer_rag"]
        changed = answers[("old", pid, lang)]["answer_rag"] != new_text
        n, source = None, "e5-small (answer unchanged)"
        if changed:
            if (pid, lang) in final:
                n, source = final[(pid, lang)], f"labeled for {MODEL}"
            elif (pid, lang, new_text) in others:
                n, source = others[(pid, lang, new_text)], "reused (same text labeled for another model)"
            else:
                raise SystemExit(f"{pid}-{lang} changed but has no new label")
        compare.append({
            "id": pid, "type": o["type"], "system": lang,
            "answer_changed": int(changed),
            "label_source": source,
            "retrieved_e5-small": answers[("old", pid, lang)]["retrieved_sections"],
            f"retrieved_{MODEL}": answers[("new", pid, lang)]["retrieved_sections"],
            "correctness_e5-small": o["correctness_final"].strip(),
            f"correctness_{MODEL}": n["correctness_final"] if n else o["correctness_final"].strip(),
            "hallucination_e5-small": o["hallucination_final"].strip(),
            f"hallucination_{MODEL}": n["hallucination_final"] if n else o["hallucination_final"].strip(),
        })
    write_csv(OUT_COMPARE, compare)
    print(f"Wrote {OUT_COMPARE} ({len(compare)} rows)\n")

    # Printed summary
    print(f"{'':10s} " + " ".join(f"{c:>9s}" for c in CORRECTNESS) + f" {'halluc.':>8s}")
    for lang in LANGS:
        for model in ("e5-small", MODEL):
            rows = [r for r in compare if r["system"] == lang]
            counts = [sum(r[f"correctness_{model}"] == c for r in rows) for c in CORRECTNESS]
            hall = sum(r[f"hallucination_{model}"] == "yes" for r in rows)
            print(f"{lang} {model:7s} " + " ".join(f"{x:>9d}" for x in counts) + f" {hall:>8d}")
    print("\nRows whose label changed:")
    for r in compare:
        cs, cl = r["correctness_e5-small"], r[f"correctness_{MODEL}"]
        hs, hl = r["hallucination_e5-small"], r[f"hallucination_{MODEL}"]
        if (cs, hs) != (cl, hl):
            print(f"  {r['id']}-{r['system']}: {cs}/{hs} -> {cl}/{hl}")


if __name__ == "__main__":
    main()