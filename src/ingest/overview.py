"""
What is in the collection? (requirement A, made visible)

Small helper functions for the app's "Document collection" tab and for the document card
shown after an upload. They only READ what scripts/build_corpus.py already wrote:
    data/processed/documents.jsonl   one line per document
    data/processed/chunks.jsonl      one line per passage, with its extracted metadata
    data/processed/duplicates.csv    exact and near-duplicate pairs found by MinHash + LSH
"""
import json
import os
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED = os.path.join(ROOT, "data", "processed")

# The file format is simply the file ending. WHY show it: the brief asks for >= 3 formats.
FORMAT_NAMES = {"json": "JSON", "xml": "XML", "pdf": "PDF", "html": "HTML", "htm": "HTML",
                "txt": "Text", "md": "Markdown"}
TYPE_NAMES = {"trial_registration": "Trial record", "us_label": "US drug label (FDA)",
              "eu_product_info": "EU product information (EMA)", "eu_assessment": "EU assessment report (EMA)",
              "research_article": "Research article", "unknown": "Unknown"}
# The entity kinds our extractor finds in every passage (src/ingest/metadata.py).
ENTITY_FIELDS = {"molecules": "Drug (molecule)", "brands": "Brand", "doses_mg": "Dose (mg)",
                 "weeks": "Time point (weeks)", "populations": "Population", "topics": "Topic"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_format(path):
    return FORMAT_NAMES.get(str(path).rsplit(".", 1)[-1].lower(), "Other")


def load_documents():
    """One row per document: what it is, where it came from, how big it is."""
    docs = pd.DataFrame(read_jsonl(os.path.join(PROCESSED, "documents.jsonl")))
    docs["format"] = docs["path"].map(file_format)
    docs["type"] = docs["doc_type"].map(lambda t: TYPE_NAMES.get(t, t))
    return docs


def load_chunks():
    return read_jsonl(os.path.join(PROCESSED, "chunks.jsonl"))


def load_duplicates():
    path = os.path.join(PROCESSED, "duplicates.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["type", "chunk_a", "chunk_b", "similarity"])


def entity_counts(chunks):
    """How often each entity appears, counted once per DOCUMENT (not per passage).
    WHY per document: a 300-passage EMA report would otherwise outweigh everything."""
    seen = set()
    for c in chunks:
        for field in ENTITY_FIELDS:
            for value in c.get(field) or []:
                seen.add((c["doc_id"], field, str(value)))
    counts = Counter((field, value) for _, field, value in seen)
    rows = [{"kind": ENTITY_FIELDS[f], "entity": v, "documents": n} for (f, v), n in counts.items()]
    return pd.DataFrame(rows).sort_values(["kind", "documents"], ascending=[True, False]) if rows else \
        pd.DataFrame(columns=["kind", "entity", "documents"])


def document_card(doc_id, chunks, duplicates=None):
    """Everything we extracted from ONE document: metadata, entities, near-duplicates."""
    mine = [c for c in chunks if c["doc_id"] == doc_id]
    if not mine:
        return None
    entities = {}
    for field, name in ENTITY_FIELDS.items():
        values = Counter(str(v) for c in mine for v in (c.get(field) or []))
        entities[name] = [v for v, _ in values.most_common(8)]
    # A passage is "grouped" when its dup_group points to ANOTHER passage (a near-duplicate).
    grouped = [c for c in mine if c.get("dup_group") and c["dup_group"] != c["chunk_id"]]
    other_docs = Counter(g.split("::")[0] for g in (c["dup_group"] for c in grouped))
    exact_removed = 0
    if duplicates is not None and len(duplicates):
        exact = duplicates[duplicates["type"] == "exact"]
        exact_removed = int(exact["chunk_a"].str.startswith(doc_id + "::").sum())
    first = mine[0]
    return {
        "doc_id": doc_id, "title": first["title"], "type": TYPE_NAMES.get(first["doc_type"], first["doc_type"]),
        "region": first["region"], "date": first.get("doc_date"), "passages": len(mine),
        "sections": len({c["section"] for c in mine}), "entities": entities,
        "near_duplicate_passages": len(grouped), "near_duplicate_of": dict(other_docs),
        "exact_duplicates_removed": exact_removed,
    }


def relations_table(graph, subject=None):
    """The relation graph's (subject, relation, object) facts as a table."""
    rows = [{"subject": s, "relation": r, "object": o} for s, r, o in sorted(graph.triples)
            if subject is None or s == subject]
    return pd.DataFrame(rows, columns=["subject", "relation", "object"])
