"""
STEP 1 OF EVERY QUESTION: FIND THE PASSAGES

    r = Retriever.load()                                   # reads data/processed/
    hits, plan = r.search("tirzepatide weight loss at 72 weeks")

What search() does, in order:
  1. Router: read the question (drugs, US/EU, years, trial names) and choose weights.
  2. Filters: keep only passages about the drug / region / trial the question names.
  3. Ask each search method for its ranking:
        word search (BM25), meaning search (MiniLM), and the relation graph if useful.
  4. Merge the rankings with Reciprocal Rank Fusion (RRF).
  5. Small fixes: boost named years, keep one passage per group of near-duplicates,
     and take turns between brands when several are named.

Search methods you can choose: "bm25", "dense", "hybrid" (both) or "auto" (the router).

WHY RRF instead of adding scores: BM25 scores run 0-30, cosine scores 0-1, so adding them
lets BM25 win every time. RRF uses only each passage's RANK in each list:
    score = sum over methods of  weight / (60 + rank)
60 is the usual constant; it stops the very first place from counting too much.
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
# Signs that a question asks for something exact: an NCT number, a quoted phrase, a dose,
# or a trial name. Then word search gets more weight.
# When a question names a trial, the trial's own record is the primary source for its results.
# WHY: the EMA report for Wegovy mentions "STEP 2" on many pages, so word search ranked those
# pages above STEP 2's own result passage (dev question Q06). 1.25 = the smallest value that
# fixed all dev questions naming a trial (1.0 -> 67%, 1.25 / 1.5 / 2.0 -> 100%).
OWN_TRIAL_BOOST = 1.25
EXACT_SIGNALS = r"\bNCT\d{8}\b|\"[^\"]+\"|\b\d+(\.\d+)?\s?mg\b|\b(STEP|SURMOUNT|SELECT|OASIS|SUMMIT)[- ]?\w*"


# Everyday words -> the words the medical documents use. Added to the question for WORD
# search only (meaning search already understands synonyms).
# WHY (dev questions): "approved for" missed "indicated for" (Q32), "side effects" missed
# "adverse reactions" (Q72), "stop" missed "switched to placebo" / "withdrawal" (Q28).
MEDICAL_SYNONYMS = {
    r"\bapprov\w*": "indicated indication authorisation",
    r"\bused for\b": "indicated indication",
    r"\bside effects?\b": "adverse reactions adverse events",
    r"\bstop\w*|\bquit\w*": "discontinue discontinuation withdrawal switched placebo randomized",
    r"\bheart attacks?\b": "myocardial infarction",
    r"\bheart problems?\b": "cardiovascular",
    r"\bkidney\b": "renal",
    r"\blose weight\b|\bweight loss\b": "body weight reduction change",
    r"\bteenagers?\b|\bchildren\b|\bkids\b": "pediatric adolescents aged 12",
    r"\bhow (are|is|do|should) .* taken\b|\bhow to take\b": "administer administration dosage once weekly",
    r"\bsleep apnea\b": "obstructive apnea-hypopnea index",
    r"\bpregnan\w*": "pregnancy contraception",
    r"\bwho (must|should) not\b": "contraindicated contraindications",
}


# Which label section answers which kind of question (FDA section names / EMA SmPC headings).
# WHY: for "what are the side effects?" research articles that DISCUSS side effects outranked
# the label section that LISTS them (dev question Q72); the same for "approved for" (Q32, Q77).
SECTION_HINTS = [
    (r"\bapprov\w*|\bindicat\w*|\bused for\b|\bwho can use\b|\bteenagers?\b|\bchildren\b",
     r"indications and usage|therapeutic indications"),
    (r"\bside effects?\b|\badverse\b|\bcommon\b.*\beffects\b",
     r"adverse reactions|undesirable effects"),
    (r"\bdose\b|\bdosage\b|\bhow (are|is|do|should) .* taken\b|\bhow to take\b|\binject",
     r"dosage and administration|posology"),
    (r"\bwho (must|should) not\b|\bcontraindicat\w*", r"contraindications"),
    # questions about what a trial FOUND: its result passages, not its overview or eligibility (dev Q14)
    (r"\bwhat did .* (do|find|show)\b|\bresults?\b|\bhow much\b|\blos[est]\b|\bchange\b|\breduc\w*|\bshare of\b",
     r"^result:|outcome result"),
]
SECTION_BOOST = 1.25
USE_SYNONYMS = True          # switch off to measure what the expansion adds


def expand_query(query):
    """The question plus the medical words for any everyday words in it."""
    if not USE_SYNONYMS:
        return query
    extra = [words for pattern, words in MEDICAL_SYNONYMS.items() if re.search(pattern, query, re.I)]
    return query + (" " + " ".join(extra) if extra else "")


# ---------------------------------------------------------------------------
# 1. THE ROUTER
# ---------------------------------------------------------------------------

def analyse_query(query):
    """Read the question with simple rules and return a "plan".
    WHY rules: brands, regions and years are short fixed lists, so rules are exact and
    easy to explain. (The trained question classifier comes later.)"""
    low = query.lower()
    brands = [brand for brand in BRAND_TO_MOLECULE if brand in low]
    molecules = {m for m in MOLECULES if m in low} | {BRAND_TO_MOLECULE[b] for b in brands}
    regions = [region for region, pattern in REGION_WORDS.items() if re.search(pattern, low)]
    years = [int(y) for y in re.findall(r"\b(20[0-3]\d)\b", query)]

    if re.search(EXACT_SIGNALS, query, flags=re.I):
        weights = {"bm25": 2.0, "dense": 1.0}
        why = "query contains exact identifiers (trial name, NCT id, dose or quoted phrase): BM25 weighted up"
    else:
        # WHY equal (dev run with real embeddings): giving meaning search double weight made the
        # router WORSE than its parts (evidence found: auto 75%, word 94%, hybrid 94%, meaning 63%).
        weights = {"bm25": 1.0, "dense": 1.0}
        why = "free-text question: word search and meaning search weighted equally"

    return {"molecules": sorted(molecules), "brands": brands, "regions": regions, "years": years,
            "strategy": "hybrid", "weights": weights, "why": why}


def norm_name(name):
    """'SURMOUNT-1', 'surmount 1', 'Surmount1' -> 'surmount1'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


# ---------------------------------------------------------------------------
# 2. HELPERS FOR THE STEPS OF search()
# ---------------------------------------------------------------------------

def rrf_merge(rankings, weights):
    """Reciprocal Rank Fusion. rankings: {method: [(chunk_id, score), ...]} best first.
    Returns {chunk_id: fused score}."""
    fused = defaultdict(float)
    for method, ranking in rankings.items():
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            fused[chunk_id] += weights.get(method, 1.0) / (60 + rank)
    return fused


def rank_in(ranking, chunk_id):
    """Place of a passage in one method's ranking (1 = first), or None if not in it."""
    for place, (cid, _) in enumerate(ranking, start=1):
        if cid == chunk_id:
            return place
    return None


def balance_brands(results, brands, k):
    """WHY: "I take Ozempic. Should I switch to Wegovy?" found 8 Ozempic passages and no
    Wegovy passage, so the answer could say nothing about Wegovy (seen in testing).
    When several brands are named, take turns between their documents (best first),
    then fill up with the rest in rank order."""
    queues = [[h for h in results if brand.lower() in h["title"].lower()] for brand in brands]
    picked, picked_ids = [], set()
    while len(picked) < k and any(queues):
        for queue in queues:
            while queue and queue[0]["chunk_id"] in picked_ids:     # already taken via another brand
                queue.pop(0)
            if queue and len(picked) < k:
                hit = queue.pop(0)
                picked.append(hit)
                picked_ids.add(hit["chunk_id"])
    return picked + [h for h in results if h["chunk_id"] not in picked_ids]


# ---------------------------------------------------------------------------
# 3. THE RETRIEVER
# ---------------------------------------------------------------------------

class Retriever:
    def __init__(self, chunks, dense=None):
        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.index_of = {c["chunk_id"]: i for i, c in enumerate(chunks)}

        # word search
        self.bm25 = BM25()
        for c in chunks:
            self.bm25.add(c["chunk_id"], c["text"])
        # meaning search (None until scripts/build_index.py has made the vectors)
        self.dense = dense
        # relation search
        self.graph = EntityGraph.build(chunks)

        # Which drugs each DOCUMENT is about. WHY per document: a trial's eligibility
        # passage never says "tirzepatide", but the whole trial is about it.
        self.doc_molecules = defaultdict(set)
        for c in chunks:
            self.doc_molecules[c["doc_id"]].update(c["molecules"])

        self.find_trial_names()

    def find_trial_names(self):
        """Trial names in the collection, e.g. 'surmount1' -> ('SURMOUNT-1', 'NCT04184622'),
        and one search pattern per name.
        WHY: meaning search treats "SURMOUNT-1" and "SURMOUNT-5" as almost the same, so a
        question that names a trial must be limited to that trial's evidence."""
        self.trial_names = {}
        for c in self.chunks:
            if c["source"] == "trial" and c["section"] == "Overview":
                m = re.match(r"Trial (.+?) \((NCT\d+)\)", c["text"])
                if m and m.group(1) != m.group(2):
                    self.trial_names[norm_name(m.group(1))] = (m.group(1), m.group(2))

        self.trial_patterns = []
        for name, nct in self.trial_names.values():
            # "SURMOUNT-1" also matches "surmount 1" and "SURMOUNT1"
            body = r"[- ]?".join(re.escape(part) for part in re.split(r"[- ]", name))
            # WHY case-sensitive for names without a digit: "SELECT" and "STEP UP" are trials,
            # but "select" and "step up" are ordinary words in a question.
            flags = re.I if re.search(r"\d", name) else 0
            pattern = re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", flags)
            self.trial_patterns.append((name, nct, pattern))

    @classmethod
    def load(cls, folder=PROCESSED, with_dense=True):
        chunks = [json.loads(line) for line in open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8")]
        dense = None
        if with_dense and os.path.exists(os.path.join(folder, "embeddings.npy")):
            from src.retrieval.dense import DenseIndex
            dense = DenseIndex().load(folder)
        return cls(chunks, dense)

    # ----- step 2: filters

    def allowed(self, plan):
        """Numbers of the passages that pass the filters, or None if there is no filter."""
        if not plan["regions"] and not plan["molecules"] and not plan.get("trials"):
            return None
        trial_ids = {nct for _, nct in plan.get("trials", [])}
        trial_patterns = [re.compile(r"\b" + re.escape(name).replace(r"\-", r"[- ]?").replace(r"\ ", r"[- ]?") + r"\b", re.I)
                          for name, _ in plan.get("trials", [])]
        keep = set()
        for number, c in enumerate(self.chunks):
            # Named trial: its own record, or a passage that names it (e.g. an EU label
            # describing SURMOUNT-1 results)
            if trial_ids and c["doc_id"] not in trial_ids and not any(p.search(c["text"]) for p in trial_patterns):
                continue
            # Region: only labels have a region; trials and articles always pass
            if plan["regions"] and c["region"] in ("US", "EU") and c["region"] not in plan["regions"]:
                continue
            # Drug: the document must be about one of the named drugs
            if plan["molecules"] and not (self.doc_molecules[c["doc_id"]] & set(plan["molecules"])):
                continue
            keep.add(number)
        return keep

    # ----- the whole search

    def search(self, query, k=8, strategy="auto", use_filters=True, dense_mode="exact",
               molecules=None, regions=None):
        # Step 1: the router (molecules / regions can be fixed by the caller: multi-step search)
        plan = analyse_query(query)
        if molecules is not None:
            plan["molecules"] = molecules
        if regions is not None:
            plan["regions"] = regions
        if strategy != "auto":
            plan["strategy"], plan["weights"], plan["why"] = strategy, {"bm25": 1.0, "dense": 1.0}, "chosen by user"
        if plan["strategy"] in ("dense", "hybrid") and self.dense is None:
            plan["strategy"] = "bm25"
            plan["why"] += " (no embeddings built yet: BM25 only)"
        plan["trials"] = [(name, nct) for name, nct, pattern in self.trial_patterns
                          if pattern.search(query) or nct.lower() in query.lower()]

        # Step 2: the filters
        allowed = self.allowed(plan) if use_filters else None

        # Step 3: each method's ranking.
        # WHY always at least 50 candidates: the merge must see the same candidates however
        # many results are asked for (with fewer, k=1 and k=5 ranked differently in testing).
        pool = max(50, k * 5)
        rankings = {}
        plan["graph"] = []
        if strategy in ("auto", "graph") and self.graph.is_relationship_query(query):
            found = self.graph.search(query, plan["molecules"])
            plan["graph"] = [(subject, reason) for subject, reason, _ in found]
            graph_hits = [(cids[0], 1.0) for _, _, cids in found if cids]
            if graph_hits:
                rankings["graph"] = graph_hits
                plan["weights"]["graph"] = 3.0        # WHY high: a matching relation is direct evidence
                plan["why"] += "; relationship question: entity graph used"
        if plan["strategy"] in ("bm25", "hybrid"):
            rankings["bm25"] = self.bm25.search(expand_query(query), pool, allowed)
        if plan["strategy"] in ("dense", "hybrid"):
            rankings["dense"] = self.dense.search(query, pool, allowed, mode=dense_mode)

        # Step 4: merge the rankings
        fused = rrf_merge(rankings, plan["weights"])

        # Step 5a: passages that mention a year named in the question get a small boost
        if plan["years"]:
            asked_years = set(map(str, plan["years"]))
            for chunk_id in fused:
                if asked_years & set(self.by_id[chunk_id]["years"]):
                    fused[chunk_id] *= 1.2

        # Step 5a (2): a named trial's own passages come before passages that only mention it
        if plan["trials"]:
            own_records = {nct for _, nct in plan["trials"]}
            for chunk_id in fused:
                if self.by_id[chunk_id]["doc_id"] in own_records:
                    fused[chunk_id] *= OWN_TRIAL_BOOST

        # Step 5a (3): label sections that answer this kind of question come first
        wanted_sections = [section for question_pattern, section in SECTION_HINTS
                           if re.search(question_pattern, query, re.I)]
        if wanted_sections and SECTION_BOOST != 1.0:
            for chunk_id in fused:
                c = self.by_id[chunk_id]
                where = (c["section"] + " " + c["text"][:300]).lower()
                if any(re.search(section, where) for section in wanted_sections):
                    fused[chunk_id] *= SECTION_BOOST

        # Step 5b: best first, but only one passage per group of near-duplicates
        results, groups_seen = [], set()
        for chunk_id, score in sorted(fused.items(), key=lambda item: -item[1]):
            group = self.by_id[chunk_id].get("dup_group", chunk_id)
            if group in groups_seen:
                continue
            groups_seen.add(group)
            ranks = {method: rank_in(ranking, chunk_id) for method, ranking in rankings.items()}
            results.append({**self.by_id[chunk_id], "score": round(score, 5), "ranks": ranks})

        # Step 5c: several brands named -> take turns between them
        if len(plan["brands"]) >= 2:
            results = balance_brands(results, plan["brands"], k)
            plan["why"] += "; several brands named: results balanced across them"
        return results[:k], plan

    # ----- multi-step search (requirement D)

    def sub_questions(self, query):
        """Split a question that needs several separate searches into parts.
        WHY (dev question Q77): "approved for weight management in the US and in the EU?" needs
        US labels AND EU documents for both drugs. One search returns a top 5 dominated by one
        document, so the other parts are never found.
        Parts: one per drug (both drugs when the question says "these drugs" or names two),
        times one per region when both US and EU are named."""
        plan = analyse_query(query)
        molecules = plan["molecules"]
        if not molecules and re.search(r"\b(these|both|the two|all) (drugs|medicines|medications|treatments)\b|"
                                       r"\bglp-1 (drugs|medicines)\b", query, re.I):
            molecules = ["semaglutide", "tirzepatide"]
        regions = plan["regions"] if len(plan["regions"]) > 1 else [None]
        if len(molecules) < 2 and regions == [None]:
            return []                                 # one search is enough
        if len(molecules) < 2:
            molecules = [molecules[0]] if molecules else [None]
        parts = []
        for molecule in molecules:
            for region in regions:
                parts.append({"molecules": [molecule] if molecule else plan["molecules"],
                              "regions": [region] if region else plan["regions"],
                              "label": " / ".join(x for x in (molecule, region) if x)})
        return parts

    def search_multi_step(self, query, k=8, strategy="auto"):
        """Search each part separately, then take turns between the parts' results.
        Falls back to one normal search when the question has only one part."""
        parts = self.sub_questions(query)
        if not parts:
            return self.search(query, k=k, strategy=strategy)
        results_per_part, plan = [], None
        for part in parts:
            hits, part_plan = self.search(query, k=k, strategy=strategy,
                                          molecules=part["molecules"], regions=part["regions"])
            results_per_part.append(hits)
            plan = plan or part_plan
        merged, seen = [], set()
        while len(merged) < k and any(results_per_part):
            for hits in results_per_part:            # one from each part in turn
                while hits and hits[0]["chunk_id"] in seen:
                    hits.pop(0)
                if hits and len(merged) < k:
                    merged.append(hits.pop(0))
                    seen.add(merged[-1]["chunk_id"])
        plan = dict(plan, steps=[p["label"] for p in parts])
        plan["why"] += f"; multi-step: {len(parts)} separate searches ({', '.join(plan['steps'])})"
        return merged, plan

    def add_chunks(self, new_chunks):
        """Make the passages of a newly added document searchable (no rebuild needed)."""
        for c in new_chunks:
            self.index_of[c["chunk_id"]] = len(self.chunks)
            self.chunks.append(c)
            self.by_id[c["chunk_id"]] = c
            self.bm25.add(c["chunk_id"], c["text"])
            self.doc_molecules[c["doc_id"]].update(c["molecules"])
            self.graph.add_chunk(c)           # new relations become searchable too
        if self.dense is not None:
            self.dense.add([c["chunk_id"] for c in new_chunks], [c["text"] for c in new_chunks])
