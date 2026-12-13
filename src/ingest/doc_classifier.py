"""
DOCUMENT-TYPE CLASSIFIER (requirement A: document classification)

Our 42 documents get their type from where they came from (folder and file format).
An UPLOADED file has no such clue, so its type is predicted from its text:

    trial_registration   a ClinicalTrials.gov record (design, eligibility, posted results)
    us_label             a US prescribing information (FDA)
    eu_product_info      an EU summary of product characteristics / package leaflet (EMA)
    eu_assessment        an EU public assessment report (EMA)
    research_article     a journal article (review, meta-analysis, trial publication)

The region follows from the type (US label -> US, EU document -> EU), so the region filter
of the search works for uploads too ("what does the EU label say ...").

Model: TF-IDF word weights + logistic regression (as in class), trained on the passages of
our own documents. A document's type = the type with the highest AVERAGE probability over
all its passages (one odd passage cannot decide).

WHY the labels we added are removed first: every passage starts with a marker we wrote
("Trial SURMOUNT-1 (NCT...), result: ...", "Wegovy US label, warnings: ..."). Left in, the
classifier would simply read our marker. An uploaded file has no marker, so the model must
learn from the real text.

WHY leave-one-DOCUMENT-out testing: passages of one document are very alike. If some of a
document's passages were in training and others in testing, the test would be far too easy.
"""

import json
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHUNKS = os.path.join(ROOT, "data", "processed", "chunks.jsonl")
TYPES = ["trial_registration", "us_label", "eu_product_info", "eu_assessment", "research_article"]
REGION_OF_TYPE = {"us_label": "US", "eu_product_info": "EU", "eu_assessment": "EU",
                  "trial_registration": "global", "research_article": "global"}

# the markers our loaders put in front of passages (see src/ingest/loaders.py)
OUR_MARKERS = [r"^Trial .+? \(NCT\d+\), [^:]{1,80}: ",
               r"^Trial .+? \(NCT\d+\): ",
               r"^\w+ US label, [^:]{1,80}: ",
               r"^\w+ EU [a-z ]{3,40}: "]


def remove_our_markers(text):
    for pattern in OUR_MARKERS:
        text = re.sub(pattern, "", text)
    return text


def training_passages(chunks):
    """(texts, types, document ids) from our own documents. Uploads are left out:
    their type was predicted, not known."""
    rows = [c for c in chunks if c["source"] != "upload" and c["doc_type"] in TYPES]
    return ([remove_our_markers(c["text"]) for c in rows], [c["doc_type"] for c in rows],
            [c["doc_id"] for c in rows])


def new_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    # WHY class_weight="balanced": EU assessment reports have 2,400 passages, trials only 650;
    # without it the model would favour the big types.
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def train(chunks):
    texts, types, _ = training_passages(chunks)
    model = new_model()
    model.fit(texts, types)
    return model


def classify_document(model, passages):
    """passages: the texts of ONE document -> (type, confidence 0-1, {type: probability})."""
    probabilities = model.predict_proba([remove_our_markers(p) for p in passages]).mean(axis=0)
    ranked = dict(sorted(zip(model.classes_, probabilities.round(3)), key=lambda x: -x[1]))
    best = next(iter(ranked))
    return best, float(ranked[best]), ranked


def evaluate_leave_one_document_out(chunks, progress=False):
    """Each document is classified by a model trained on all OTHER documents.
    Returns one row per document: true type, predicted type, confidence."""
    import pandas as pd
    texts, types, doc_ids = training_passages(chunks)
    texts, types, doc_ids = np.array(texts, dtype=object), np.array(types), np.array(doc_ids)
    rows = []
    for doc in sorted(set(doc_ids)):
        held_out = doc_ids == doc
        model = new_model()
        model.fit(list(texts[~held_out]), list(types[~held_out]))
        predicted, confidence, _ = classify_document(model, list(texts[held_out]))
        rows.append({"doc_id": doc, "true": types[held_out][0], "predicted": predicted,
                     "confidence": round(confidence, 3), "passages": int(held_out.sum())})
        if progress:
            print(f"{doc:<40} {rows[-1]['true']:<20} -> {predicted} ({confidence:.2f})")
    return pd.DataFrame(rows)


_model = None


def get_model():
    """The classifier, trained once from the current passages (a few seconds)."""
    global _model
    if _model is None:
        _model = train([json.loads(line) for line in open(CHUNKS, encoding="utf-8")])
    return _model
