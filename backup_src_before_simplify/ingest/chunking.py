"""
Split documents into overlapping chunks and attach metadata to each chunk.

WHY chunks at all: retrieval returns passages, not whole documents. A 200-page EMA
report as one unit would match every query and tell the LLM nothing specific.

WHY ~150 words: the MiniLM embedding model reads at most 256 word-pieces (~190 English
words); anything longer is silently cut off. Chunk size is a parameter because the
brief asks us to measure its effect (requirement G).
"""

import re

from .metadata import extract_metadata


def split_words(text, size, overlap):
    """Sliding window over words. WHY overlap: a fact that sits on a chunk boundary
    ("...weight loss was" | "22.5% at 72 weeks") stays complete in at least one chunk."""
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(doc, size=150, overlap=30):
    chunks = []
    for s_idx, section in enumerate(doc["sections"]):
        for c_idx, piece in enumerate(split_words(section["text"], size, overlap)):
            chunk = {
                "chunk_id": f"{doc['doc_id']}::{s_idx}.{c_idx}",
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "doc_type": doc["doc_type"],
                "title": doc["title"],
                "doc_date": doc["date"],
                "region": doc["region"],
                "section": section["heading"],
                "page": section["page"],
                "text": piece,
            }
            # WHY per chunk, not per document: a meta-analysis mentions both drugs, but
            # one paragraph may be only about tirzepatide 15 mg at 72 weeks.
            chunk.update(extract_metadata(piece, doc))
            chunks.append(chunk)
    return chunks
