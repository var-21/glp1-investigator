"""
Exact and near-duplicate detection with MinHash + LSH, written from scratch.

Idea (Jaccard similarity from Module 3, made fast):
  1. Represent a chunk as its SET of 5-word shingles ("the dose was increased to").
  2. Jaccard(A, B) = |A ∩ B| / |A ∪ B|  -> 1.0 identical, 0.0 nothing shared.
  3. Comparing all shingle sets pairwise is slow (n² pairs). MinHash compresses each set
     into K numbers such that P(minhash_i(A) == minhash_i(B)) = Jaccard(A, B).
     So the fraction of equal signature positions ESTIMATES Jaccard.
  4. LSH: cut the K numbers into B bands of R rows. Two chunks become a candidate pair
     if ANY band is identical. Only candidates are compared, so the cost stays near n.

WHY this matters here: EMA product information repeats the same leaflet text for
several pack sizes, and Ozempic/Wegovy/Rybelsus share long safety paragraphs. Without
de-duplication, five near-identical chunks could fill the whole top-5 result list.
"""

import hashlib
import re
import zlib
from collections import defaultdict

import numpy as np

K, BANDS = 64, 16            # 16 bands x 4 rows; threshold ≈ (1/16)^(1/4) ≈ 0.5
ROWS = K // BANDS
PRIME = (1 << 31) - 1         # prime for the hash family (a*x + b) mod p
# WHY 2^31-1: a, b, x < 2^31, so a*x + b < 2^62 never overflows a 64-bit integer
_rng = np.random.default_rng(42)  # WHY fixed seed: same signatures on every run
A = _rng.integers(1, PRIME, size=K, dtype=np.uint64)
B = _rng.integers(0, PRIME, size=K, dtype=np.uint64)


def normalise(text):
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def shingles(text, n=5):
    w = normalise(text)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def signature(sh):
    """K minimum hash values over the shingle set."""
    x = np.array([zlib.crc32(s.encode()) % PRIME for s in sh], dtype=np.uint64)
    # (a*x + b) mod p for every hash function at once: shape (K, n_shingles)
    h = (np.outer(A, x) + B[:, None]) % np.uint64(PRIME)
    return h.min(axis=1)


def exact_key(text):
    return hashlib.sha1(" ".join(normalise(text)).encode()).hexdigest()


def find_duplicates(chunks, threshold=0.8):
    """Return (exact, near) where exact maps chunk_id -> id of the first identical chunk,
    and near is a list of (id_a, id_b, estimated Jaccard) with similarity >= threshold."""
    exact, seen = {}, {}
    for c in chunks:
        k = exact_key(c["text"])
        if k in seen:
            exact[c["chunk_id"]] = seen[k]
        else:
            seen[k] = c["chunk_id"]

    keep = [c for c in chunks if c["chunk_id"] not in exact]
    sigs = {c["chunk_id"]: signature(shingles(c["text"])) for c in keep}
    buckets = defaultdict(list)
    for cid, sig in sigs.items():
        for b in range(BANDS):
            buckets[(b, sig[b * ROWS:(b + 1) * ROWS].tobytes())].append(cid)

    candidates = set()
    for ids in buckets.values():
        if 1 < len(ids) < 200:        # WHY cap: a huge bucket is boilerplate; skip it
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    candidates.add((ids[i], ids[j]))

    near = []
    for a, b in candidates:
        sim = float(np.mean(sigs[a] == sigs[b]))     # estimated Jaccard
        if sim >= threshold:
            near.append((a, b, round(sim, 3)))
    return exact, sorted(near, key=lambda t: -t[2])
