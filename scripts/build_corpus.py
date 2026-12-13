"""
Build the searchable corpus from data/raw, or add new documents to it.

    python scripts/build_corpus.py                       # full build (kept documents only)
    python scripts/build_corpus.py --add new_file.pdf    # add documents, no rebuild
    python scripts/build_corpus.py --chunk-size 300      # other chunk size (experiment G)

Writes to data/processed/:
    documents.jsonl   one line per document (metadata, no text)
    chunks.jsonl      one line per chunk (text + metadata + duplicate flags)
    duplicates.csv    exact and near-duplicate pairs found

WHY --add appends instead of rebuilding: the brief requires adding documents without
reconstructing the whole system. New chunks are checked for duplicates against the
existing ones; a document that is almost entirely a duplicate is refused.
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.ingest.chunking import chunk_document  # noqa: E402
from src.ingest.dedup import find_duplicates      # noqa: E402
from src.ingest.loaders import load_any           # noqa: E402

OUT = os.path.join(ROOT, "data", "processed")


def kept_paths():
    """Files marked keep (or left blank) in data/inventory.csv, located via data/sources.csv."""
    # WHY replace("\\", "/"): sources.csv written on Windows uses backslashes;
    # forward slashes work on Windows, macOS and Linux alike.
    src = {(r["source"], r["id"]): r["path"].replace("\\", "/")
           for r in csv.DictReader(open(os.path.join(ROOT, "data", "sources.csv"), encoding="utf-8"))}
    paths, dropped = [], []
    for r in csv.DictReader(open(os.path.join(ROOT, "data", "inventory.csv"), encoding="utf-8")):
        p = src.get((r["source"], r["id"]))
        if not p:
            continue
        # WHY blank = keep: only an explicit decision removes a document
        (dropped if r["decision"].strip().lower() == "drop" else paths).append(os.path.join(ROOT, p))
    return paths, dropped


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []


def write_jsonl(path, rows, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def mark_duplicates(chunks, exact, near):
    """Exact duplicates are removed; near-duplicates are kept but grouped.
    WHY keep near-duplicates: 'Wegovy 2.4 mg' and 'Ozempic 2 mg' paragraphs can be 90%
    identical and still differ in the one number that matters. Retrieval shows only one
    chunk per group, but the others remain available."""
    group = {}
    for a, b, _ in near:
        group.setdefault(a, a)
        group[b] = group[a]
    for c in chunks:
        c["dup_group"] = group.get(c["chunk_id"], c["chunk_id"])
    return [c for c in chunks if c["chunk_id"] not in exact]


def doc_record(doc, n_chunks):
    return {k: doc.get(k) for k in ["doc_id", "source", "doc_type", "title", "date", "region", "path", "brands"]} \
        | {"n_chunks": n_chunks, "path": os.path.relpath(doc["path"], ROOT)}


def full_build(size, overlap):
    paths, dropped = kept_paths()
    docs, chunks = [], []
    for p in paths:
        d = load_any(p)
        c = chunk_document(d, size, overlap)
        docs.append(doc_record(d, len(c)))
        chunks += c
        print(f"  {d['doc_id']:40} {len(c):5} chunks")
    exact, near = find_duplicates(chunks)
    chunks = mark_duplicates(chunks, exact, near)
    os.makedirs(OUT, exist_ok=True)
    write_jsonl(os.path.join(OUT, "documents.jsonl"), docs)
    write_jsonl(os.path.join(OUT, "chunks.jsonl"), chunks)
    with open(os.path.join(OUT, "duplicates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["type", "chunk_a", "chunk_b", "similarity"])
        w.writerows(("exact", a, b, 1.0) for a, b in exact.items())
        w.writerows(("near", a, b, s) for a, b, s in near)
    print(f"\n{len(docs)} documents ({len(dropped)} dropped by inventory), {len(chunks)} chunks; "
          f"{len(exact)} exact duplicates removed, {len(near)} near-duplicate pairs grouped")
    print("Chunks per source:", dict(Counter(c["source"] for c in chunks)))


def add_documents(files, size, overlap, refuse_at=0.8):
    old = read_jsonl(os.path.join(OUT, "chunks.jsonl"))
    old_docs = {d["doc_id"] for d in read_jsonl(os.path.join(OUT, "documents.jsonl"))}
    report = []
    for p in files:
        d = load_any(os.path.abspath(p))
        if d["doc_id"] in old_docs:
            report.append((p, "skipped: a document with this id is already indexed"))
            continue
        new = chunk_document(d, size, overlap)
        # Uploads have no folder or format that tells their type: predict it from the text
        # (requirement A), and take the region from the type (US label -> US, EU document -> EU).
        type_note = ""
        if d["doc_type"] == "unknown" and new:
            from src.ingest.doc_classifier import REGION_OF_TYPE, classify_document, get_model
            doc_type, confidence, _ = classify_document(get_model(), [c["text"] for c in new])
            d["doc_type"], d["region"] = doc_type, REGION_OF_TYPE[doc_type]
            for c in new:
                c["doc_type"], c["region"] = doc_type, d["region"]
            type_note = f", detected type: {doc_type} ({confidence:.0%}), region: {d['region']}"
        exact, near = find_duplicates(old + new)
        new_ids = {c["chunk_id"] for c in new}
        dup_new = {cid for cid in exact if cid in new_ids} | \
                  {b for a, b, _ in near if b in new_ids and a not in new_ids} | \
                  {a for a, b, _ in near if a in new_ids and b not in new_ids}
        share = len(dup_new) / max(1, len(new))
        if share >= refuse_at:
            report.append((p, f"refused: {share:.0%} of its chunks duplicate existing documents"))
            continue
        kept = mark_duplicates(new, {k: v for k, v in exact.items() if k in new_ids},
                               [t for t in near if t[0] in new_ids or t[1] in new_ids])
        write_jsonl(os.path.join(OUT, "chunks.jsonl"), kept, mode="a")
        write_jsonl(os.path.join(OUT, "documents.jsonl"), [doc_record(d, len(kept))], mode="a")
        old += kept
        old_docs.add(d["doc_id"])
        report.append((p, f"added: {len(kept)} chunks ({share:.0%} overlap with existing documents){type_note}"))
    for p, msg in report:
        print(f"  {os.path.basename(p)}: {msg}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs="+", help="files to add to the existing corpus")
    ap.add_argument("--chunk-size", type=int, default=150)
    ap.add_argument("--overlap", type=int, default=30)
    a = ap.parse_args()
    if a.add:
        add_documents(a.add, a.chunk_size, a.overlap)
    else:
        full_build(a.chunk_size, a.overlap)
