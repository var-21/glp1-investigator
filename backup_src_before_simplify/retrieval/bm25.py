"""
BM25 written from scratch (requirement B: one retrieval method implemented by hand).

For a query q and a chunk d:

    BM25(q, d) = sum over query terms t of
                 IDF(t) * f(t,d) * (k1 + 1) / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )

    f(t,d)  how often t occurs in d
    |d|     length of d in tokens;  avgdl = average length over all chunks
    k1      term-frequency saturation (1.2-2.0): the 10th "nausea" adds far less than the 1st
    b       length normalisation (0.75): long chunks are penalised for matching by chance

    IDF(t) = ln( (N - n(t) + 0.5) / (n(t) + 0.5) + 1 )

WHY "+ 1" inside the log (differs from the lecture slide): without it, a term that
occurs in more than half the chunks gets a NEGATIVE weight, so matching "semaglutide"
in a semaglutide corpus would LOWER a score (the lecture's AI/algae example showed
exactly this). With +1 the IDF is always positive and still small for common terms.
Lucene/Elasticsearch use the same variant.

WHY an inverted index: for each term we store only the chunks that contain it
(a "postings list"), so a query touches a few thousand entries, not all 6,000 chunks
times every term.
"""

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from nltk.stem.snowball import SnowballStemmer

_stemmer = SnowballStemmer("english")


@lru_cache(maxsize=200_000)   # WHY cache: the same words repeat thousands of times
def stem(word):
    """Snowball (Porter2) stemming: "enrolled", "enrollment" -> "enrol".
    WHY: without it "How many were enrolled?" misses "Enrollment: 1961 participants"
    (found in testing). Numbers are left unchanged."""
    return word if word[0].isdigit() else _stemmer.stem(word)

# WHY a short stopword list without negations: "not", "no" and "without" change medical
# meaning ("without diabetes"), so they must stay searchable (Module 2 lesson).
STOP = set("""a an the and or of to in on for with by at from as is are was were be been being
this that these those it its into than then there their which who whom what when where how
also may can could should would will shall has have had do does did such per vs""".split())

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")   # keeps decimals: "2.4" stays one token


# Trial names like "STEP 1", "SURMOUNT-1", "OASIS 1": "step" and "1" are both common, so
# separately they barely help. We ALSO emit the joined form ("step1"), which is rare and
# therefore gets a high IDF: an exact trial name now matches strongly.
NAME_RE = re.compile(r"\b([a-z]{3,})[- ]?(\d{1,2})\b")


def tokenize(text):
    low = text.lower()
    tokens = [stem(t) for t in TOKEN_RE.findall(low) if t not in STOP]
    return tokens + [a + b for a, b in NAME_RE.findall(low)]


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.postings = defaultdict(dict)   # term -> {chunk index: term frequency}
        self.lengths = []                   # tokens per chunk
        self.ids = []                       # chunk_id per chunk index

    @property
    def N(self):
        return len(self.ids)

    @property
    def avgdl(self):
        return sum(self.lengths) / max(1, self.N)

    def add(self, chunk_id, text):
        """Index one chunk. WHY incremental: adding a document only appends postings and
        a length; IDF and avgdl are computed at query time, so nothing is rebuilt."""
        idx = self.N
        toks = tokenize(text)
        self.ids.append(chunk_id)
        self.lengths.append(len(toks))
        for term, tf in Counter(toks).items():
            self.postings[term][idx] = tf

    def idf(self, term):
        n = len(self.postings.get(term, ()))
        return math.log((self.N - n + 0.5) / (n + 0.5) + 1)

    def search(self, query, k=10, allowed=None):
        """Return [(chunk_id, score)] best first. `allowed` = set of chunk indices that
        pass metadata filters (e.g. only EU documents), or None for all."""
        scores = defaultdict(float)
        avgdl = self.avgdl
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for idx, tf in self.postings.get(term, {}).items():
                if allowed is not None and idx not in allowed:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[idx] / avgdl)
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        best = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(self.ids[i], s) for i, s in best]

    def explain(self, query, chunk_id):
        """Per-term contribution for one chunk: shows WHY it ranked where it did."""
        idx = self.ids.index(chunk_id)
        avgdl, out = self.avgdl, {}
        for term in set(tokenize(query)):
            tf = self.postings.get(term, {}).get(idx, 0)
            if tf:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[idx] / avgdl)
                out[term] = round(self.idf(term) * tf * (self.k1 + 1) / (tf + norm), 3)
        return out
