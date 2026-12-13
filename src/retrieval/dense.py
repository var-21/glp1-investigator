"""
MEANING SEARCH: dense retrieval with a pretrained sentence model.

Every passage becomes a list of 384 numbers (a "vector" or "embedding"). Texts with a
similar meaning get similar vectors, so "stomach problems" can find "gastrointestinal
adverse reactions" without one shared word. The question is turned into a vector the
same way, and passages are ranked by cosine similarity.

Model: sentence-transformers/all-MiniLM-L6-v2 (pretrained, used as-is).
WHY this one: small (~90 MB), fast on a laptop CPU. It reads at most 256 word pieces,
which is why passages are ~150 words long.

Two ways to search (requirement G compares them):
    exact   compare the question with EVERY passage vector (numpy)
    approx  FAISS HNSW: a graph of vectors that visits only some of them; faster on very
            large collections, but may miss a few of the true best passages
"""

import os

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class DenseIndex:
    def __init__(self, model_name=MODEL_NAME):
        from sentence_transformers import SentenceTransformer   # WHY here: heavy, load only when used
        self.model = SentenceTransformer(model_name, device="cpu")
        self.ids = []            # chunk_id of each vector
        self.vectors = None      # one row per passage
        self.hnsw = None         # the approximate index, built when first needed

    def encode(self, texts, batch_size=64):
        """Texts -> vectors of length 1. WHY length 1: then cosine similarity is just a dot product."""
        vectors = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                    show_progress_bar=len(texts) > 200)
        return vectors.astype("float32")

    def add(self, chunk_ids, texts):
        """Add new passages (only the new ones are encoded)."""
        new_vectors = self.encode(texts)
        self.ids += list(chunk_ids)
        self.vectors = new_vectors if self.vectors is None else np.vstack([self.vectors, new_vectors])
        self.hnsw = None         # the approximate index must be rebuilt with the new vectors

    def save(self, folder):
        np.save(os.path.join(folder, "embeddings.npy"), self.vectors)
        with open(os.path.join(folder, "embedding_ids.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(self.ids))

    def load(self, folder):
        self.vectors = np.load(os.path.join(folder, "embeddings.npy"))
        self.ids = open(os.path.join(folder, "embedding_ids.txt"), encoding="utf-8").read().split("\n")
        return self

    def search(self, query, k=10, allowed=None, mode="exact"):
        """Best k passages as [(chunk_id, cosine similarity)].
        allowed: passage numbers that passed the filters, or None for all."""
        query_vector = self.encode([query])[0]
        if mode == "approx":
            return self.search_approximate(query_vector, k, allowed)

        similarities = self.vectors @ query_vector          # one number per passage
        if allowed is not None:
            # passages that fail the filters get -infinity, so they never come first
            filtered = np.full(len(similarities), -np.inf, dtype="float32")
            keep = np.fromiter(allowed, dtype=int)
            filtered[keep] = similarities[keep]
            similarities = filtered
        best = np.argsort(-similarities)[:k]
        return [(self.ids[i], float(similarities[i])) for i in best if np.isfinite(similarities[i])]

    def search_approximate(self, query_vector, k, allowed):
        import faiss
        if self.hnsw is None:
            self.hnsw = faiss.IndexHNSWFlat(self.vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            self.hnsw.add(self.vectors)
        # WHY fetch more when filtering: HNSW cannot filter while searching, so we take
        # extra results and drop those that fail the filters afterwards.
        fetch = k if allowed is None else min(len(self.ids), k * 20)
        scores, numbers = self.hnsw.search(query_vector[None, :], fetch)
        results = [(self.ids[i], float(s)) for s, i in zip(scores[0], numbers[0])
                   if i >= 0 and (allowed is None or i in allowed)]
        return results[:k]
