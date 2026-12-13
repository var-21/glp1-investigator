"""
WORD SEARCH: BM25, written from scratch (requirement B: one retriever implemented by hand).

The idea in three parts (the formula is below):
  1. Count the question's words in the passage.
  2. Rare words count more (IDF): "surmount1" says much more than "weight".
  3. Repeats help less and less (k1), and long passages get a small penalty (b),
     because they contain many words just by chance.

    score(question, passage) = sum over the question's words w of
        IDF(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))

    tf      how often w is in the passage
    IDF(w)  = ln( (N - n + 0.5) / (n + 0.5) + 1 )      N = all passages, n = passages with w

WHY "+ 1" inside the log (the lecture slide has no +1): without it, a word that is in more
than half of the passages gets a NEGATIVE weight, so matching "semaglutide" in a semaglutide
collection would LOWER the score. Lucene and Elasticsearch use the +1 version too.
"""

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from nltk.stem.snowball import SnowballStemmer

STEMMER = SnowballStemmer("english")

# Words that carry no meaning for search. WHY no "not", "no", "without" in this list:
# they change medical meaning ("without diabetes"), so they must stay searchable.
STOPWORDS = set("""a an the and or of to in on for with by at from as is are was were be been being
this that these those it its into than then there their which who whom what when where how
also may can could should would will shall has have had do does did such per vs""".split())


# ---------------------------------------------------------------------------
# 1. TURN TEXT INTO SEARCH WORDS ("tokens")
# ---------------------------------------------------------------------------

@lru_cache(maxsize=200_000)        # WHY: the same words repeat thousands of times; remember them
def stem(word):
    """Cut a word to its stem: "enrolled", "enrollment" -> "enrol".
    WHY: without it "How many were enrolled?" misses "Enrollment: 1961" (seen in testing).
    Numbers stay as they are."""
    if word[0].isdigit():
        return word
    return STEMMER.stem(word)


def trial_name_tokens(low_text):
    """Trial names like "STEP 1", "SURMOUNT-1", "OASIS 1" -> "step1", "surmount1", "oasis1".
    WHY: "step" and "1" are common words, so separately they barely help. The joined form
    is rare, so it gets a high IDF and an exact trial name matches strongly."""
    return [word + number for word, number in re.findall(r"\b([a-z]{3,})[- ]?(\d{1,2})\b", low_text)]


def tokenize(text):
    """Lowercase words and numbers ("2.4" stays one token), stopwords removed, stemmed,
    plus the joined trial names."""
    low = text.lower()
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", low)
    tokens = [stem(w) for w in words if w not in STOPWORDS]
    return tokens + trial_name_tokens(low)


# ---------------------------------------------------------------------------
# 2. THE INDEX AND THE SEARCH
# ---------------------------------------------------------------------------

class BM25:
    """An "inverted index": for every word, the passages that contain it and how often.
        index["surmount1"] = {12: 3, 57: 1}   -> passage 12 has it 3 times, passage 57 once
    WHY: a search then only looks at passages that share a word with the question,
    not at all 6,159 passages."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1                        # how fast repeats stop helping
        self.b = b                          # how strongly long passages are penalised
        self.index = defaultdict(dict)      # word -> {passage number: count}
        self.lengths = []                   # number of tokens in each passage
        self.ids = []                       # chunk_id of each passage

    def add(self, chunk_id, text):
        """Add one passage. WHY this works for new uploads: IDF and the average length are
        computed at search time, so adding a passage never needs a rebuild."""
        number = len(self.ids)
        tokens = tokenize(text)
        self.ids.append(chunk_id)
        self.lengths.append(len(tokens))
        for word, count in Counter(tokens).items():
            self.index[word][number] = count

    def idf(self, word):
        N = len(self.ids)
        n = len(self.index.get(word, {}))
        return math.log((N - n + 0.5) / (n + 0.5) + 1)

    def word_score(self, word, passage_number, average_length):
        """The contribution of one question word to one passage's score."""
        tf = self.index.get(word, {}).get(passage_number, 0)
        if tf == 0:
            return 0.0
        length_part = 1 - self.b + self.b * self.lengths[passage_number] / average_length
        return self.idf(word) * tf * (self.k1 + 1) / (tf + self.k1 * length_part)

    def search(self, query, k=10, allowed=None):
        """Best k passages as [(chunk_id, score)].
        allowed: passage numbers that passed the filters (e.g. only EU documents), or None."""
        average_length = sum(self.lengths) / max(1, len(self.ids))
        scores = defaultdict(float)
        # WHY sorted(): a fixed word order gives exactly the same scores on every run
        for word in sorted(set(tokenize(query))):
            for passage_number in self.index.get(word, {}):
                if allowed is not None and passage_number not in allowed:
                    continue
                scores[passage_number] += self.word_score(word, passage_number, average_length)
        # best first; equal scores keep the passage order (also for repeatable results)
        best = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [(self.ids[number], score) for number, score in best]

    def explain(self, query, chunk_id):
        """Each question word's share of one passage's score: shows WHY it ranked there."""
        number = self.ids.index(chunk_id)
        average_length = sum(self.lengths) / max(1, len(self.ids))
        parts = {}
        for word in sorted(set(tokenize(query))):
            score = self.word_score(word, number, average_length)
            if score:
                parts[word] = round(score, 3)
        return parts
