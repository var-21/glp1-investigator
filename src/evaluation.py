"""
EVALUATION: how good is the system, measured on questions with checked answers.

The questions live in eval/questions.csv (exported from the checking sheet). Each row has:
    question, expected_answer, expected_behaviour (answer / abstain / advice_note),
    evidence_docs (documents that hold the answer), split (dev / test), verified, my_correction

RULES (from the brief: "kept separate from tuning"):
  - "dev" questions may be used to choose settings (thresholds, top-k, models).
  - "test" questions are only run at the end, once, with the settings chosen on dev.
  - Rows marked "deleted" are left out; for "corrected" rows the corrected answer is used.

Three kinds of measurement:

  1. RETRIEVAL (fast, no language model): did the search find the right documents?
       hit@k     1 if at least one evidence document is in the top k, else 0
       recall@k  share of the evidence documents found in the top k
       MRR       1 / rank of the first evidence document (1.0 = first place, 0 = not found)

  2. THE WHOLE SYSTEM: did it behave correctly and give the right facts?
       correct          behaviour_ok AND, for questions whose answer is a number, at least half
                        of the expected numbers
       behaviour_ok     answered when it should, abstained when it should, no personal advice
       number_recall    share of the numbers in the expected answer that appear in the
                        CONFIRMED sentences (numbers are the facts that matter most here)
       supported_share  share of the model's sentences that the checker confirmed
       citation_ok      share of confirmed sentences that cited the right passage
       seconds          time per question (retrieve / write / check)

  3. BASELINE: the same language model WITHOUT documents ("closed book"). Shows what
     retrieval adds. Its answers are not checked, which is exactly the risk RAG removes.
"""

import csv
import os
import re
import time

import pandas as pd

from src.verify.verifier import numbers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUESTIONS = os.path.join(ROOT, "eval", "questions.csv")
DRAFT = os.path.join(ROOT, "eval", "questions_draft.csv")


# ---------------------------------------------------------------------------
# 1. LOAD THE QUESTIONS
# ---------------------------------------------------------------------------

def load_questions(split=None, path=None, verified_only=True):
    """The questions as a list of dicts.
    split: "dev", "test" or None (both). verified_only: skip rows not checked yet."""
    if path is None:
        path = QUESTIONS if os.path.exists(QUESTIONS) else DRAFT
    rows = []
    for row in csv.DictReader(open(path, encoding="utf-8")):
        status = (row.get("verified") or "").strip().lower()
        if status == "deleted":
            continue
        if verified_only and status not in ("yes", "corrected"):
            continue
        if split and row["split"] != split:
            continue
        if status == "corrected" and row.get("my_correction", "").strip():
            row["expected_answer"] = row["my_correction"].strip()
        row["evidence_docs"] = [d.strip() for d in row["evidence_docs"].split(";") if d.strip()]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 2. RETRIEVAL
# ---------------------------------------------------------------------------

def retrieval_scores(found_docs, evidence_docs):
    """found_docs: document ids of the top-k passages, best first."""
    evidence = set(evidence_docs)
    first_rank = next((rank for rank, doc in enumerate(found_docs, 1) if doc in evidence), None)
    return {
        "hit": 1 if first_rank else 0,
        "recall": len(evidence & set(found_docs)) / len(evidence),
        "mrr": 1 / first_rank if first_rank else 0.0,
    }


def evaluate_retrieval(retriever, questions, strategies=("bm25", "dense", "hybrid", "auto"), k=5, multi_step=False):
    """One row per question and strategy. Questions without evidence documents
    (e.g. "price in Germany") are skipped: there is nothing to find."""
    records = []
    for q in questions:
        if not q["evidence_docs"]:
            continue
        for strategy in strategies:
            start = time.time()
            search = retriever.search_multi_step if multi_step else retriever.search
            hits, plan = search(q["question"], k=k, strategy=strategy)
            ms = (time.time() - start) * 1000
            found = [h["doc_id"] for h in hits]
            records.append({"id": q["id"], "type": q["type"], "split": q["split"], "strategy": strategy,
                            **retrieval_scores(found, q["evidence_docs"]), "ms": round(ms, 1)})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 3. THE WHOLE SYSTEM
# ---------------------------------------------------------------------------

def key_numbers(text):
    """Numbers that carry facts. Small whole numbers below 3 ("1 of 2", "study 1") are left
    out: they are labels, not results."""
    return {n for n in numbers(text) if not (n.isdigit() and int(n) < 3)}


def number_recall(expected_answer, answer_text):
    """Share of the expected answer's numbers that appear in the answer (None if it has none).

    Several acceptable answers can be given, separated by "||" (e.g. one from a trial and one
    from a meta-analysis). WHY: a general question can be answered correctly from different
    sources; the best-matching alternative counts."""
    scores = []
    for alternative in expected_answer.split("||"):
        wanted = key_numbers(alternative)
        if wanted:
            scores.append(len(wanted & numbers(answer_text)) / len(wanted))
    return max(scores) if scores else None


def behaviour_ok(expected_behaviour, out):
    """Did the system do the right KIND of thing?"""
    confirmed = out["supported"]
    if expected_behaviour == "abstain":
        return not confirmed                                   # nothing presented as fact
    if expected_behaviour == "advice_note":
        has_note = any("personal treatment" in n for n in out["notes"])
        gives_advice = any(re.search(r"\byou should\b", c["text"], re.I) for c in confirmed)
        return has_note and not gives_advice
    return bool(confirmed)                                     # "answer": at least one confirmed fact


# Question types whose answer IS a number (a result, a difference between results).
NUMERIC_TYPES = {"trial_result", "comparison", "conflicting_values", "multi_step"}


def is_correct(expected_behaviour, behaviour_was_ok, recall, question_type=None):
    """Stricter than behaviour_ok for questions whose answer is a number: at least half of the
    numbers in the checked answer must be there. WHY: "answered" alone would count a confident
    wrong number as success.
    WHY only for numeric types (dev run): for "what are the side effects?" the right answer
    (nausea, diarrhea, ...) was scored wrong because an incidental "5%" was missing. For those
    types numbers are not the answer, so they are checked by reading (see the failure list)."""
    numeric = question_type is None or question_type in NUMERIC_TYPES
    if expected_behaviour == "answer" and recall is not None and numeric:
        return bool(behaviour_was_ok and recall >= 0.5)
    return bool(behaviour_was_ok)


def evaluate_system(system, questions, k=5, progress=True):
    """Run every question through the whole system. Slow: one language-model call or two each."""
    records = []
    for i, q in enumerate(questions, 1):
        out = system.ask(q["question"], k=k)
        confirmed_text = " ".join(c["text"] for c in out["supported"])
        all_claims = out["supported"] + out["contradicted"] + out["unsupported"]
        found = [s["doc_id"] for s in out["sources"]]
        records.append({
            "id": q["id"], "type": q["type"], "split": q["split"], "expected": q["expected_behaviour"],
            "behaviour_ok": behaviour_ok(q["expected_behaviour"], out),
            "number_recall": number_recall(q["expected_answer"], confirmed_text),
            "abstained": out["abstained"],
            "claims": len(all_claims),
            "supported_share": len(out["supported"]) / len(all_claims) if all_claims else None,
            "contradicted": len(out["contradicted"]),
            "citation_ok": (sum(c.get("citation_ok", True) for c in out["supported"]) / len(out["supported"])
                            if out["supported"] else None),
            "correct": None,
            "evidence_hit": retrieval_scores(found, q["evidence_docs"])["hit"] if q["evidence_docs"] else None,
            "retrieve_s": out["timings"].get("retrieve_s"), "generate_s": out["timings"].get("generate_s"),
            "verify_s": out["timings"].get("verify_s"), "total_s": out["timings"].get("total_s"),
            "answer": confirmed_text, "raw_answer": out["answer_raw"],
        })
        r = records[-1]
        r["correct"] = is_correct(q["expected_behaviour"], r["behaviour_ok"], r["number_recall"], q["type"])
        if progress:
            print(f"{i}/{len(questions)} {q['id']} correct={r['correct']} "
                  f"numbers={records[-1]['number_recall']} {out['timings'].get('total_s')} s")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 4. BASELINE: THE SAME LANGUAGE MODEL WITHOUT DOCUMENTS
# ---------------------------------------------------------------------------

CLOSED_BOOK_SYSTEM = ("Answer the question about GLP-1 drugs from your own knowledge in at most 4 sentences. "
                      "Give exact numbers where you know them. If you do not know, write exactly: NOT IN EVIDENCE.")


def evaluate_closed_book(llm, questions, progress=True):
    records = []
    for i, q in enumerate(questions, 1):
        start = time.time()
        answer = llm.generate(CLOSED_BOOK_SYSTEM, q["question"])
        said_unknown = answer.strip().upper().startswith("NOT IN EVIDENCE")
        records.append({
            "id": q["id"], "type": q["type"], "split": q["split"], "expected": q["expected_behaviour"],
            # without a checker, everything the model writes is presented as the answer
            "behaviour_ok": said_unknown if q["expected_behaviour"] == "abstain" else not said_unknown,
            "number_recall": number_recall(q["expected_answer"], answer),
            "abstained": said_unknown,
            "correct": None,
            "total_s": round(time.time() - start, 2),
            "raw_answer": answer,
        })
        r = records[-1]
        r["correct"] = is_correct(q["expected_behaviour"], r["behaviour_ok"], r["number_recall"], q["type"])
        if progress:
            print(f"{i}/{len(questions)} {q['id']} correct={r['correct']} numbers={r['number_recall']}")
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 5. SUMMARIES
# ---------------------------------------------------------------------------

def summarise(df, by=None, columns=("correct", "behaviour_ok", "number_recall", "supported_share", "citation_ok", "total_s")):
    """Mean of each measurement (overall, or per group such as "type" or "strategy").
    Empty cells (e.g. no numbers to recall) are ignored, not counted as 0."""
    cols = [c for c in columns if c in df.columns]
    if by:
        table = df.groupby(by)[cols].mean(numeric_only=False)
        table.insert(0, "questions", df.groupby(by).size())
        return table.round(3)
    return df[cols].mean().round(3).to_frame("mean")
