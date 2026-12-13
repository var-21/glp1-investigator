"""
RELATION SEARCH: an entity graph (requirement B: relationship questions).

Word search and meaning search cannot answer "Which trial compared tirzepatide WITH
semaglutide?": both drug names appear in hundreds of passages. The answer is a RELATION:
the trial that tests both drugs. So we store facts as (subject, relation, object) triples:

    (SURMOUNT-5, tests_drug, tirzepatide)
    (SURMOUNT-5, tests_drug, semaglutide)
    (SURMOUNT-5, sponsored_by, eli lilly and company)
    (Wegovy, brand_of, semaglutide)
    (Wegovy, label_in, eu)

A relationship question is answered by looking up these facts, and the system then
returns the passages that state them (e.g. the trial's overview).

The facts come from structured fields only (the trial overview's Sponsor / Conditions /
Interventions / Phase, and which brand a label belongs to), so every fact is certainly true.
"""

import re
from collections import defaultdict

from src.ingest.metadata import BRAND_TO_MOLECULE, MOLECULES

# Words that show a question is about a relation
RELATION_WORDS = (r"\b(compar\w*|versus|vs\.?|head[- ]to[- ]head|sponsor\w*|funded|which trials?|"
                  r"what trials?|studied in|tested in|brand\w*|same (drug|molecule|medicine|medication|substance|as)|"
                  r"different (drug|medicine)s?)\b")

# Fields of a trial overview and the relation each one gives
TRIAL_FIELDS = [("Sponsor", "sponsored_by"), ("Conditions", "studies_condition"),
                ("Interventions", "uses_intervention"), ("Phase", "has_phase")]


LABEL_TYPES = ("us_label", "eu_product_info", "eu_assessment")


class EntityGraph:
    def __init__(self):
        self.triples = set()                  # all (subject, relation, object) facts
        self.out = defaultdict(set)           # subject -> {(relation, object)}
        self.chunks_of = defaultdict(list)    # subject -> passages that state its facts

    def add(self, subject, relation, obj, chunk_id=None):
        fact = (subject, relation, obj.lower().strip())
        if fact not in self.triples:
            self.triples.add(fact)
            self.out[subject].add((relation, fact[2]))
        if chunk_id and chunk_id not in self.chunks_of[subject]:
            self.chunks_of[subject].append(chunk_id)

    def add_trial(self, chunk):
        """Facts from one trial overview passage."""
        match = re.match(r"Trial (.+?) \((NCT\d+)\)", chunk["text"])
        trial = match.group(1) if match else chunk["doc_id"]
        for field, relation in TRIAL_FIELDS:
            found = re.search(rf"{field}: ([^.]+)\.", chunk["text"])
            if found:
                for value in found.group(1).split(","):
                    if value.strip():
                        self.add(trial, relation, value, chunk["chunk_id"])
        # WHY an extra "tests_drug" fact: intervention names vary ("Tirzepatide",
        # "Semaglutide 2.4 mg", "LY3298176"); this fact holds the plain molecule name.
        interventions = chunk["text"].lower().split("interventions:")[-1]
        for molecule in MOLECULES:
            if molecule in interventions:
                self.add(trial, "tests_drug", molecule, chunk["chunk_id"])

    def add_label(self, chunk):
        """Facts from a drug label passage (FDA or EMA): which molecule, which region."""
        for brand in chunk["brands"]:
            name = brand.title()
            self.add(name, "brand_of", BRAND_TO_MOLECULE.get(brand.lower(), "?"))
            self.add(name, "label_in", chunk["region"])
            # WHY only "indications" passages as evidence: they say what the brand IS and
            # what it is approved for. Keep at most 3.
            is_indication = (chunk["section"].lower().startswith("indications")
                             or "therapeutic indications" in chunk["text"].lower())
            if is_indication and len(self.chunks_of[name]) < 3:
                self.chunks_of[name].append(chunk["chunk_id"])

    def add_chunk(self, chunk):
        """Add the facts of one passage. Used for the whole corpus AND for uploads.
        WHY by doc_type and not by source: an uploaded label has source "upload", but the
        document classifier gives it a type (us_label, eu_product_info...), so its facts count too."""
        if chunk["doc_type"] == "trial_registration" and chunk["section"] == "Overview":
            self.add_trial(chunk)
        if chunk["doc_type"] in LABEL_TYPES:
            self.add_label(chunk)

    @classmethod
    def build(cls, chunks):
        graph = cls()
        for chunk in chunks:
            graph.add_chunk(chunk)
        return graph

    def is_relationship_query(self, query):
        return bool(re.search(RELATION_WORDS, query, flags=re.I))

    def search(self, query, molecules):
        """Subjects whose facts answer the question: [(subject, reason, chunk_ids)].
        Three kinds of question are handled:
          - two drugs named       -> trials that test BOTH ("compared with")
          - one drug + "which trials" -> trials that test it
          - one drug + "brand / same / different" -> brands of that molecule"""
        found = []
        wanted = set(molecules)
        if not wanted:
            return found
        one_drug = next(iter(wanted))
        for subject, facts in self.out.items():
            drugs_tested = {obj for relation, obj in facts if relation == "tests_drug"}
            if len(wanted) > 1 and wanted <= drugs_tested:
                found.append((subject, f"tests all of: {', '.join(sorted(wanted))}", self.chunks_of[subject]))
            elif len(wanted) == 1 and wanted <= drugs_tested and re.search(r"which trials?|what trials?", query, re.I):
                found.append((subject, f"tests {one_drug}", self.chunks_of[subject]))
            elif ("brand_of", one_drug) in facts and re.search(r"brand|same|different", query, re.I):
                found.append((subject, f"is a brand of {one_drug}", self.chunks_of[subject]))
        return found

    def describe(self, subject):
        return sorted(self.out.get(subject, []))
