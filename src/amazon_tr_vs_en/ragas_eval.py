"""
Amazon TR vs EN — RAGAS faithfulness of the RAG answers.

Same method as the Voyager script (src/ragas_eval.py), which stays unchanged:
- only faithfulness is computed (why the other metrics were dropped is
  explained in src/ragas_eval.py, metric_calls());
- there is no no-RAG run in this experiment, so every row is a RAG answer;
- "I don't know" (abstention) answers have no claims, so they are not sent
  to the judge; a row with score "nan" and error "skipped: abstention" is
  written instead.

Differences from Voyager:
- Judge LLM: EVREN (https://evren-llmapi.ssyz.org.tr/v1, OpenAI-compatible)
  instead of Gemini. The API key is read from the EVREN_API_KEY environment
  variable; it is never written to code or files. The model name is written
  explicitly ("auto" routing is not used) so every row is judged by the
  same model.
- Retrieved chunk texts: each language's index is Amazon P1–P5 + 235
  distractor paragraphs D1–D235, so a retrieved chunk may be a distractor.
  The index is rebuilt with the same build_index() call rag_answers.py
  uses, and the section titles are checked against the retrieved_sections
  column of rag_answers_<lang>.csv.

Results are appended row by row to
results/amazon_tr_vs_en/ragas/ragas_scores_<judge model>.csv
(one file per judge model, so runs with different judges never mix).
Rows that already have a score are skipped, so the script can be stopped
and simply be run again to continue.

Usage (from the repo root):
    python src/amazon_tr_vs_en/ragas_eval.py --limit 1   # test: first question pair (EN + TR)
    python src/amazon_tr_vs_en/ragas_eval.py             # all 25 pairs
"""
import argparse
import asyncio
import csv
import importlib.util
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import AsyncOpenAI
import ragas
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Same build_index as rag_answers.py (240-chunk index per language)
spec = importlib.util.spec_from_file_location("amazon_eval", HERE / "retrieval_eval.py")
amazon_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(amazon_eval)

LANGS = ["en", "tr"]
ANSWERS_DIR = ROOT / "results" / "amazon_tr_vs_en"

JUDGE_MODEL = "gemma-4-31b"
EVREN_URL = "https://evren-llmapi.ssyz.org.tr/v1"
OUT_FILE = ANSWERS_DIR / "ragas" / f"ragas_scores_{JUDGE_MODEL}.csv"

PAUSE_BETWEEN_CALLS = 1      # seconds between judge calls
RATE_LIMIT_WAIT = 65         # seconds to wait after a rate-limit error
MAX_RETRIES = 4

OUT_COLUMNS = ["id", "pair_id", "language", "type", "metric", "score", "error",
               "seconds", "judge_model", "ragas_version", "timestamp"]

ABSTENTION_ANSWERS = {"i don't know", "i do not know", "bilmiyorum"}
SKIP_ABSTENTION = "skipped: abstention (no claims to verify)"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_list(value):
    return [v.strip() for v in value.split("|") if v.strip()]


def build_samples(lang):
    """One sample per question, with the retrieved chunk texts."""
    chunks = {c.id: c for c in amazon_eval.build_index(lang)}
    samples = []
    for r in read_csv(ANSWERS_DIR / f"rag_answers_{lang}.csv"):
        ids = split_list(r["retrieved_chunks"])
        sections = split_list(r["retrieved_sections"])
        for cid, sec in zip(ids, sections):
            if cid not in chunks:
                raise SystemExit(f"[{lang}] {r['id']}: chunk {cid} not found when rebuilding the index")
            if chunks[cid].section_title != sec:
                raise SystemExit(f"[{lang}] {r['id']}: chunk {cid} section is "
                                 f"'{chunks[cid].section_title}', expected '{sec}'")
        samples.append({
            "id": r["id"], "pair_id": r["pair_id"], "language": lang, "type": r["type"],
            "question": r["question"], "answer": r["answer_rag"],
            "contexts": [chunks[c].text for c in ids],
        })
    return samples


def is_abstention(answer):
    """True if the answer is just "I don't know" / "Bilmiyorum" (case/punctuation ignored)."""
    text = answer.strip().lower().replace("’", "'").rstrip(".!")
    return text in ABSTENTION_ANSWERS


def is_rate_limit(err):
    text = str(err).lower()
    return "429" in text or "rate limit" in text or "quota" in text


def load_done():
    """(id, language, metric) triples that already have a score or were skipped on purpose."""
    if not OUT_FILE.exists():
        return set()
    done = set()
    for r in read_csv(OUT_FILE):
        if r["score"] not in ("", "nan") or r["error"] == SKIP_ABSTENTION:
            done.add((r["id"], r["language"], r["metric"]))
    return done


def row(s, score, error, seconds):
    return {
        "id": s["id"], "pair_id": s["pair_id"], "language": s["language"],
        "type": s["type"], "metric": "faithfulness",
        "score": score, "error": error, "seconds": seconds,
        "judge_model": JUDGE_MODEL, "ragas_version": ragas.__version__,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="only evaluate the first N question pairs (for testing)")
    args = parser.parse_args()

    api_key = os.environ.get("EVREN_API_KEY")
    if not api_key:
        raise SystemExit("EVREN_API_KEY environment variable is not set")

    client = AsyncOpenAI(api_key=api_key, base_url=EVREN_URL, timeout=120)
    llm = llm_factory(JUDGE_MODEL, provider="openai", client=client,
                      temperature=0, max_tokens=8192)

    samples = [s for lang in LANGS for s in build_samples(lang)]
    if args.limit:
        pairs = []
        for s in samples:
            if s["pair_id"] not in pairs:
                pairs.append(s["pair_id"])
        keep = set(pairs[:args.limit])
        samples = [s for s in samples if s["pair_id"] in keep]

    done = load_done()
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not OUT_FILE.exists()

    with open(OUT_FILE, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_COLUMNS)
        if new_file:
            writer.writeheader()

        for s in samples:
            label = f"[{s['language']}] {s['id']:<4}"
            if (s["id"], s["language"], "faithfulness") in done:
                continue

            if is_abstention(s["answer"]):
                writer.writerow(row(s, "nan", SKIP_ABSTENTION, 0))
                f.flush()
                print(f"{label} faithfulness nan  (abstention, judge not called)")
                continue

            score, error, start = math.nan, "", time.time()
            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    result = await Faithfulness(llm=llm).ascore(
                        user_input=s["question"], response=s["answer"],
                        retrieved_contexts=s["contexts"])
                    score, error = float(result.value), ""
                    break
                except Exception as e:  # keep going; record the error
                    error = f"{type(e).__name__}: {str(e)[:300]}"
                    if is_rate_limit(e) and attempt < MAX_RETRIES:
                        print(f"  rate limit, waiting {RATE_LIMIT_WAIT}s "
                              f"(attempt {attempt}/{MAX_RETRIES})")
                        await asyncio.sleep(RATE_LIMIT_WAIT)
                    else:
                        break

            seconds = round(time.time() - start, 1)
            writer.writerow(row(s, "" if math.isnan(score) else round(score, 4), error, seconds))
            f.flush()

            shown = "ERROR" if error else f"{score:.3f}"
            print(f"{label} faithfulness {shown}  ({seconds}s)")
            if error:
                print(f"    {error}")
            await asyncio.sleep(PAUSE_BETWEEN_CALLS)

    print(f"\nScores written to {OUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())