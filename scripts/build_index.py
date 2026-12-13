"""
Encode every chunk with MiniLM and save the vectors for dense search.

    python scripts/build_index.py

Run after scripts/build_corpus.py. Downloads the model (~90 MB) on first use and needs
roughly 3-8 minutes on a laptop CPU for ~6,000 chunks. Writes:
    data/processed/embeddings.npy      (n_chunks x 384 float32)
    data/processed/embedding_ids.txt   chunk id per row

WHY a separate step: BM25 builds in under a second at start-up, but encoding takes
minutes, so the vectors are computed once and loaded from disk afterwards.
"""

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.retrieval.dense import DenseIndex  # noqa: E402

PROCESSED = os.path.join(ROOT, "data", "processed")

if __name__ == "__main__":
    chunks = [json.loads(line) for line in open(os.path.join(PROCESSED, "chunks.jsonl"), encoding="utf-8")]
    t = time.time()
    index = DenseIndex()
    index.add([c["chunk_id"] for c in chunks], [c["text"] for c in chunks])
    index.save(PROCESSED)
    print(f"Encoded {len(chunks)} chunks in {time.time() - t:.0f} s -> data/processed/embeddings.npy")
