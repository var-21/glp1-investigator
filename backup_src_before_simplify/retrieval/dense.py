"""
Dense (semantic) retrieval with a pretrained sentence encoder.

Each chunk becomes one 384-number vector E(chunk). Similar meaning -> nearby vectors,
so "stomach problems" can find "gastrointestinal adverse reactions" with no shared word.
Score = cosine similarity; with unit-length vectors that is just a dot product.

Model: sentence-transformers/all-MiniLM-L6-v2 (pretrained, used as-is, Apache 2.0).
WHY this one: small (~90 MB), fast on a laptop CPU, 384 dimensions; it reads at most
256 word pieces, which is why chunks are ~150 words.

Two search modes (requirement G compares them):
    exact   - compare the query with every chunk vector (numpy dot product)
    approx  - FAISS HNSW graph index: visits only part of the vectors, faster on large
              collections, may miss a few true neighbours
"""

import os

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class DenseIndex:
    def __init__(self, model_name=MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # WHY here: heavy import, only when used
        self.model = SentenceTransformer(model_name, device="cpu")
        self.ids, self.vectors, self.hnsw = [], None, None

    def encode(self, texts, batch_size=64):
        # normalize_embeddings=True -> unit vectors, so cosine == dot product
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 200).astype("float32")

    def add(self, chunk_ids, texts):
        """Append vectors. WHY: adding documents encodes only the new chunks."""
        v = self.encode(texts)
        self.ids += list(chunk_ids)
        self.vectors = v if self.vectors is None else np.vstack([self.vectors, v])
        self.hnsw = None                     # approximate index is rebuilt lazily

    def save(self, folder):
        np.save(os.path.join(folder, "embeddings.npy"), self.vectors)
        with open(os.path.join(folder, "embedding_ids.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.ids))

    def load(self, folder):
        self.vectors = np.load(os.path.join(folder, "embeddings.npy"))
        self.ids = open(os.path.join(folder, "embedding_ids.txt"), encoding="utf-8").read().split("\n")
        return self

    def search(self, query, k=10, allowed=None, mode="exact"):
        q = self.encode([query])[0]
        if mode == "approx":
            return self._search_hnsw(q, k, allowed)
        scores = self.vectors @ q                        # cosine similarity with every chunk
        if allowed is not None:
            mask = np.full(len(scores), -np.inf, dtype="float32")
            idx = np.fromiter(allowed, dtype=int)
            mask[idx] = scores[idx]
            scores = mask
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], float(scores[i])) for i in top if np.isfinite(scores[i])]

    def _search_hnsw(self, q, k, allowed):
        import faiss
        if self.hnsw is None:
            self.hnsw = faiss.IndexHNSWFlat(self.vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.hnsw.add(self.vectors)
        # WHY search more than k when filtering: HNSW cannot filter, so we over-fetch and
        # drop the chunks that fail the metadata filter afterwards.
        fetch = k if allowed is None else min(len(self.ids), k * 20)
        scores, idx = self.hnsw.search(q[None, :], fetch)
        out = [(self.ids[i], float(s)) for s, i in zip(scores[0], idx[0])
               if i >= 0 and (allowed is None or i in allowed)]
        return out[:k]
