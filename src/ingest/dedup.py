"""
FIND DUPLICATE PASSAGES with MinHash + LSH, written from scratch.

The idea (Jaccard similarity from Module 3, made fast):
  1. A passage becomes the SET of its 5-word pieces ("shingles"), e.g. "the dose was increased to".
  2. Jaccard(A, B) = shared shingles / all shingles   (1.0 identical, 0.0 nothing shared)
  3. Comparing all pairs of 6,000 passages is ~18 million comparisons: too slow.
     MinHash squeezes each set into 64 numbers ("signature"). The share of positions where
     two signatures agree is an ESTIMATE of their Jaccard similarity.
  4. LSH: cut the 64 numbers into 16 bands of 4. Two passages are only compared if at
     least one band is exactly the same. So only likely pairs are compared.

WHY it matters here: EMA documents repeat the same leaflet text, and Ozempic, Wegovy and
Rybelsus share long safety paragraphs. Without this, five near-copies could fill the
whole top-5 of a search.
"""

import hashlib
import re
import zlib
from collections import defaultdict

import numpy as np

NUM_HASHES = 64                     # length of a signature
BANDS = 16                          # 16 bands x 4 numbers -> pairs above ~0.5 similarity become candidates
ROWS = NUM_HASHES // BANDS
PRIME = (1 << 31) - 1               # 2^31 - 1, a prime. WHY: a*x + b stays below 2^62, no overflow

# 64 hash functions of the form  h(x) = (a * x + b) mod PRIME
# WHY a fixed seed: the same signatures on every run
_random = np.random.default_rng(42)
A = _random.integers(1, PRIME, size=NUM_HASHES, dtype=np.uint64)
B = _random.integers(0, PRIME, size=NUM_HASHES, dtype=np.uint64)


def words_of(text):
    """Lowercase words without punctuation."""
    return re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()


def shingles(text, n=5):
    """All runs of 5 consecutive words."""
    words = words_of(text)
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}


def signature(shingle_set):
    """For each of the 64 hash functions: the smallest hash over all shingles."""
    x = np.array([zlib.crc32(s.encode()) % PRIME for s in shingle_set], dtype=np.uint64)
    hashes = (np.outer(A, x) + B[:, None]) % np.uint64(PRIME)     # 64 rows, one column per shingle
    return hashes.min(axis=1)


def exact_key(text):
    """Same words in the same order -> same key."""
    return hashlib.sha1(" ".join(words_of(text)).encode()).hexdigest()


def find_exact_duplicates(chunks):
    """{chunk_id: id of the first chunk with exactly the same text}."""
    exact, first_with_key = {}, {}
    for c in chunks:
        key = exact_key(c["text"])
        if key in first_with_key:
            exact[c["chunk_id"]] = first_with_key[key]
        else:
            first_with_key[key] = c["chunk_id"]
    return exact


def candidate_pairs(signatures):
    """LSH: pairs of chunks that share at least one whole band of their signatures."""
    buckets = defaultdict(list)
    for chunk_id, sig in signatures.items():
        for band in range(BANDS):
            band_values = sig[band * ROWS:(band + 1) * ROWS].tobytes()
            buckets[(band, band_values)].append(chunk_id)
    pairs = set()
    for ids in buckets.values():
        if 1 < len(ids) < 200:          # WHY skip huge buckets: that is boilerplate text
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pairs.add((ids[i], ids[j]))
    return pairs


def find_duplicates(chunks, threshold=0.8):
    """Returns (exact, near):
         exact: {chunk_id: id of the identical chunk seen first}
         near:  [(id_a, id_b, estimated similarity)] for pairs with similarity >= threshold"""
    exact = find_exact_duplicates(chunks)
    signatures = {c["chunk_id"]: signature(shingles(c["text"])) for c in chunks if c["chunk_id"] not in exact}
    near = []
    for a, b in candidate_pairs(signatures):
        similarity = float(np.mean(signatures[a] == signatures[b]))     # estimated Jaccard
        if similarity >= threshold:
            near.append((a, b, round(similarity, 3)))
    # WHY sort by id too: equal similarities then always come in the same order
    return exact, sorted(near, key=lambda pair: (-pair[2], pair[0], pair[1]))
