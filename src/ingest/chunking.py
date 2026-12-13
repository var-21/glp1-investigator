"""
CUT DOCUMENTS INTO PASSAGES ("CHUNKS") AND LABEL EACH ONE

WHY chunks: search returns passages, not whole documents. A 200-page EMA report as one
piece would match every question and tell the language model nothing specific.

WHY ~150 words: the MiniLM model reads at most 256 word pieces (~190 English words) and
silently cuts the rest. The size is a setting because the brief asks us to measure its
effect (requirement G).
"""

from .metadata import extract_metadata


def split_words(text, size, overlap):
    """Windows of `size` words; each new window starts `size - overlap` words later.
    WHY overlap: a fact on a border ("...weight loss was" | "22.5% at 72 weeks") stays
    complete in at least one chunk."""
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):          # this piece reached the end
            break
    return pieces


def chunk_document(doc, size=150, overlap=30):
    """A document -> a list of chunks. Each chunk keeps where it came from (document,
    section, page, date, region), so every answer can cite it."""
    chunks = []
    for section_number, section in enumerate(doc["sections"]):
        for piece_number, piece in enumerate(split_words(section["text"], size, overlap)):
            chunk = {
                "chunk_id": f"{doc['doc_id']}::{section_number}.{piece_number}",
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
            # WHY labels per chunk, not per document: an article mentions both drugs, but one
            # paragraph may be only about tirzepatide 15 mg at 72 weeks.
            chunk.update(extract_metadata(piece, doc))
            chunks.append(chunk)
    return chunks
