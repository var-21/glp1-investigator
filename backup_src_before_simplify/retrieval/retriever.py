"""
One entry point for all retrieval strategies, plus metadata filters and a router.

    r = Retriever.load()                     # reads data/processed/
    hits, plan = r.search("tirzepatide weight loss at 72 weeks", strategy="auto")

Strategies
    bm25    exact word matching (src/retrieval/bm25.py, written from scratch)
    dense   meaning matching with MiniLM vectors (src/retrieval/dense.py)
    hybrid  both, fused with Reciprocal Rank Fusion
    auto    the router looks at the query and picks filters + strategy + weights

WHY Reciprocal Rank Fusion (RRF) instead of adding scores: BM25 scores run 0-30,
cosine scores 0-1; adding them lets BM25 dominate. RRF uses only the RANK in each list:
    score(d) = sum over retrievers r of  w_r / (60 + rank_r(d))
60 is the standard constant that stops the very first rank from dominating.
"""

import json
import os
import re
from collections import defaultdict

from src.ingest.metadata import BRAND_TO_MOLECULE, MOLECULES
from src.retrieval.bm25 import BM25
from src.retrieval.graph import EntityGraph

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROCESSED = os.path.join(ROOT, "data", "processed")

REGION_WORDS = {
    "EU": r"\b(eu|europe|european|ema|chmp|smpc)\b",
    "US": r"\b(us|usa|united states|fda|american)\b",
}
EXACT_SIGNALS = r"\bNCT\d{8}\b|\"[^\"]+\"|\b\d+(\.\d+)?\s?mg\b|\b(STEP|SURMOUNT|SELECT|OASIS|SUMMIT)[- ]?\w*"


def analyse_query(query):
    """Rule-based router v0: extract filters and choose a strategy.
    The fine-tuned intent classifier (step 7) replaces the strategy guess; the
    filters stay rule-based because brands, regions and years are closed vocabularies."""
    low = query.lower()
    brands = [b for b in BRAND_TO_MOLECULE if b in low]
    molecules = sorted({m for m in MOLECULES if m in low} | {BRAND_TO_MOLECULE[b] for b in brands})
    regions = [r for r, rx in REGION_WORDS.items() if re.search(rx, low)]
    years = [int(y) for y in re.findall(r"\b(20[0-3]\d)\b", query)]
    exact = bool(re.search(EXACT_SIGNALS, query, flags=re.I))

    if exact:
        strategy, weights, why = "hybrid", {"bm25": 2.0, "dense": 1.0}, \
            "query contains exact identifiers (trial name, NCT id, dose or quoted phrase): BM25 weighted up"
    else:
        strategy, weights, why = "hybrid", {"bm25": 1.0, "dense": 2.0}, \
            "free-text question: meaning matters more than exact words, dense weighted up"
    return {"molecules": molecules, "brands": brands, "regions": regions, "years": years,
            "strategy": strategy, "weights": weights, "why": why}


def norm_name(name):
    """'SURMOUNT-1', 'surmount 1', 'Surmount1' -> 'surmount1'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


class Retriever:
    def __init__(self, chunks, dense=None):
        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.index_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self.bm25 = BM25()
        for c in chunks:
            self.bm25.add(c["chunk_id"], c["text"])
        self.dense = dense
        # WHY molecules per DOCUMENT: a trial's eligibility chunk never says "tirzepatide",
        # but the whole trial is about it. Filtering by document keeps such chunks.
        self.doc_molecules = defaultdict(set)
        for c in chunks:
            self.doc_molecules[c["doc_id"]].update(c["molecules"])
        self.graph = EntityGraph.build(chunks)
        # Trial names known in the corpus, e.g. "surmount1" -> "NCT04184622".
        # WHY: dense search treats "SURMOUNT-1" and "SURMOUNT-5" as the same meaning,
        # so a question naming a trial must be restricted to that trial's evidence.
        self.trial_names = {}
        for c in chunks:
            if c["source"] == "trial" and c["section"] == "Overview":
                m = re.match(r"Trial (.+?) \((NCT\d+)\)", c["text"])
                if m and m.group(1) != m.group(2):
                    self.trial_names[norm_name(m.group(1))] = (m.group(1), m.group(2))
        # One pattern per name: "SURMOUNT-1" also matches "surmount 1" / "SURMOUNT1".
        # WHY case-sensitive for names without a digit: "SELECT" and "STEP UP" are trials,
        # but "select" and "step up" are ordinary words in a question.
        self.trial_patterns = []
        for name, nct in self.trial_names.values():
            body = r"[- ]?".join(re.escape(p) for p in re.split(r"[- ]", name))
            flags = re.I if re.search(r"\d", name) else 0
            self.trial_patterns.append((name, nct, re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", flags)))

    @classmethod
    def load(cls, folder=PROCESSED, with_dense=True):
        chunks = [json.loads(line) for line in open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8")]
        dense = None
        if with_dense and os.path.exists(os.path.join(folder, "embeddings.npy")):
            from src.retrieval.dense import DenseIndex
            dense = DenseIndex().load(folder)
        return cls(chunks, dense)

    def allowed(self, plan):
        """Chunk indices passing the hard filters (named trial, region, molecule). None = no filter."""
        if not plan["regions"] and not plan["molecules"] and not plan.get("trials"):
            return None
        trial_ids = {nct for _, nct in plan.get("trials", [])}
        trial_rx = [re.compile(r"\b" + re.escape(name).replace(r"\-", r"[- ]?").replace(r"\ ", r"[- ]?") + r"\b", re.I)
                    for name, _ in plan.get("trials", [])]
        keep = set()
        for i, c in enumerate(self.chunks):
            # WHY: a named trial's evidence is its own record, or a passage that names it
            # (e.g. the EU label describing SURMOUNT-1 results).
            if trial_ids and c["doc_id"] not in trial_ids and not any(rx.search(c["text"]) for rx in trial_rx):
                continue
            # WHY region filter only on regulatory documents: a trial or article is not
            # "US" or "EU"; a question about EU approval should still see trial evidence
            # only if it asks for it, so regional questions keep just that region's labels.
            if plan["regions"] and c["region"] in ("US", "EU") and c["region"] not in plan["regions"]:
                continue
            if plan["molecules"] and not (self.doc_molecules[c["doc_id"]] & set(plan["molecules"])):
                continue
            keep.add(i)
        return keep

    def search(self, query, k=8, strategy="auto", use_filters=True, dense_mode="exact"):
        plan = analyse_query(query)
        if strategy != "auto":
            plan["strategy"], plan["weights"], plan["why"] = strategy, {"bm25": 1.0, "dense": 1.0}, "chosen by user"
        if plan["strategy"] in ("dense", "hybrid") and self.dense is None:
            plan["strategy"], plan["why"] = "bm25", plan["why"] + " (no embeddings built yet: BM25 only)"
        # Named trials: look for each known trial name (or its NCT id) in the question.
        plan["trials"] = [(name, nct) for name, nct, rx in self.trial_patterns
                          if rx.search(query) or nct.lower() in query.lower()]
        allowed = self.allowed(plan) if use_filters else None
        # WHY a fixed pool of at least 50: fusion must see the same candidates whatever k
        # is asked for. With pool = k * 5, asking for 1 result fused two lists of only 5
        # and could rank differently than asking for 5 (found in testing). Over-fetching
        # also leaves room for near-duplicates collapsed below.
        pool = max(50, k * 5)

        ranked = {}
        # Relationship questions: follow graph edges first, then fuse with text search.
        plan["graph"] = []
        if strategy in ("auto", "graph") and self.graph.is_relationship_query(query):
            found = self.graph.search(query, plan["molecules"])
            plan["graph"] = [(e, why) for e, why, _ in found]
            graph_hits = [(cid, 1.0) for _, _, cids in found for cid in cids[:1]]
            if graph_hits:
                ranked["graph"] = graph_hits
                plan["weights"]["graph"] = 3.0      # WHY high: a matching relation is direct evidence
                plan["why"] += "; relationship question: entity graph used"
        if plan["strategy"] in ("bm25", "hybrid"):
            ranked["bm25"] = self.bm25.search(query, pool, allowed)
        if plan["strategy"] in ("dense", "hybrid"):
            ranked["dense"] = self.dense.search(query, pool, allowed, mode=dense_mode)

        fused = defaultdict(float)
        for name, hits in ranked.items():
            for rank, (cid, _) in enumerate(hits, start=1):
                fused[cid] += plan["weights"].get(name, 1.0) / (60 + rank)

        # Temporal preference: chunks mentioning a year the query names get a small boost.
        for cid in fused:
            if plan["years"] and set(map(str, plan["years"])) & set(self.by_id[cid]["years"]):
                fused[cid] *= 1.2

        results, seen_groups = [], set()
        for cid, score in sorted(fused.items(), key=lambda x: -x[1]):
            g = self.by_id[cid].get("dup_group", cid)
            if g in seen_groups:                      # WHY: one near-duplicate per group
                continue
            seen_groups.add(g)
            results.append({**self.by_id[cid], "score": round(score, 5),
                            "ranks": {n: next((r for r, (c, _) in enumerate(h, 1) if c == cid), None)
                                      for n, h in ranked.items()}})
        if len(plan["brands"]) >= 2:
            results = self._balance_brands(results, plan["brands"], k)
            plan["why"] += "; several brands named: results balanced across them"
        return results[:k], plan

    @staticmethod
    def _balance_brands(results, brands, k):
        """WHY: "I take Ozempic. Should I switch to Wegovy?" retrieved 8 Ozempic passages and
        no Wegovy passage, so the answer could not say anything about Wegovy (seen in
        testing). When a question names several brands, take turns between their documents
        (best-ranked first), then fill up with the rest in rank order."""
        queues = [[h for h in results if b.lower() in h["title"].lower()] for b in brands]
        picked, ids = [], set()
        while len(picked) < k and any(queues):
            for q in queues:
                while q and q[0]["chunk_id"] in ids:
                    q.pop(0)
                if q and len(picked) < k:
                    picked.append(q.pop(0)); ids.add(picked[-1]["chunk_id"])
        return picked + [h for h in results if h["chunk_id"] not in ids]

    def add_chunks(self, new_chunks):
        """Make newly ingested chunks searchable without rebuilding the index."""
        for c in new_chunks:
            self.index_of[c["chunk_id"]] = len(self.chunks)
            self.chunks.append(c)
            self.by_id[c["chunk_id"]] = c
            self.bm25.add(c["chunk_id"], c["text"])
            self.doc_molecules[c["doc_id"]].update(c["molecules"])
        if self.dense is not None:
            self.dense.add([c["chunk_id"] for c in new_chunks], [c["text"] for c in new_chunks])
