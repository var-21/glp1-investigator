"""
Entity-relationship graph retrieval (requirement B: relationship-based queries).

Word or meaning search cannot answer "Which trial compared tirzepatide WITH semaglutide?":
both drug names appear in hundreds of chunks. The answer is a RELATION: the trial whose
interventions include both drugs. So we store relations as triples

    (SURMOUNT-5, tests_drug, tirzepatide)
    (SURMOUNT-5, tests_drug, semaglutide)
    (SURMOUNT-5, sponsored_by, Eli Lilly and Company)
    (SURMOUNT-5, studies_condition, obesity)
    (Wegovy, brand_of, semaglutide)
    (Wegovy, label_in, EU)

and answer relationship questions by following edges, then return the chunks of the
entities found (the trial overview carries the evidence for the relation).

Relations come from two places:
  1. Structured fields (trial overview: Sponsor / Conditions / Interventions / Phase).
  2. Document metadata (which brand a label belongs to, its region).
"""

import re
from collections import defaultdict

from src.ingest.metadata import BRAND_TO_MOLECULE, MOLECULES

RELATION_WORDS = r"\b(compar\w*|versus|vs\.?|head[- ]to[- ]head|sponsor\w*|funded|which trials?|" \
                 r"what trials?|studied in|tested in|brand\w*|same (drug|molecule|medicine|medication|substance|as)|" \
                 r"different (drug|medicine)s?)\b"


class EntityGraph:
    def __init__(self):
        self.triples = set()
        self.out = defaultdict(set)          # subject -> {(relation, object)}
        self.chunks_of = defaultdict(list)   # entity -> chunk ids that state its relations

    def add(self, s, rel, o, chunk_id=None):
        t = (s, rel, o.lower().strip())
        if t not in self.triples:
            self.triples.add(t)
            self.out[s].add((rel, t[2]))
        if chunk_id and chunk_id not in self.chunks_of[s]:
            self.chunks_of[s].append(chunk_id)

    @classmethod
    def build(cls, chunks):
        g = cls()
        for c in chunks:
            if c["source"] == "trial" and c["section"] == "Overview":
                m = re.match(r"Trial (.+?) \((NCT\d+)\)", c["text"])
                trial = m.group(1) if m else c["doc_id"]
                for field, rel in [("Sponsor", "sponsored_by"), ("Conditions", "studies_condition"),
                                   ("Interventions", "uses_intervention"), ("Phase", "has_phase")]:
                    fm = re.search(rf"{field}: ([^.]+)\.", c["text"])
                    for value in (fm.group(1).split(",") if fm else []):
                        if value.strip():
                            g.add(trial, rel, value, c["chunk_id"])
                # WHY a separate tests_drug edge: intervention names vary ("Tirzepatide",
                # "Semaglutide 2.4 mg", "LY3298176"); this edge is the normalised molecule.
                for mol in MOLECULES:
                    if mol in c["text"].lower().split("interventions:")[-1]:
                        g.add(trial, "tests_drug", mol, c["chunk_id"])
            if c["source"] in ("fda", "ema"):
                for brand in c["brands"]:
                    g.add(brand.title(), "brand_of", BRAND_TO_MOLECULE.get(brand.lower(), "?"))
                    g.add(brand.title(), "label_in", c["region"])
                    # WHY only indication sections: they state what the brand IS and is
                    # approved for, which is the evidence for a brand relation
                    is_indication = c["section"].lower().startswith("indications") or \
                        "therapeutic indications" in c["text"].lower()
                    if is_indication and len(g.chunks_of[brand.title()]) < 3:
                        g.chunks_of[brand.title()].append(c["chunk_id"])
        return g

    def is_relationship_query(self, query):
        return bool(re.search(RELATION_WORDS, query, flags=re.I))

    def search(self, query, molecules):
        """Entities whose relations match the query; returns [(entity, reason, chunk_ids)]."""
        found = []
        mols = set(molecules)
        if not mols:
            return found
        for ent, edges in self.out.items():
            drugs = {o for r, o in edges if r == "tests_drug"}
            if len(mols) > 1 and mols <= drugs:
                found.append((ent, f"tests all of: {', '.join(sorted(mols))}", self.chunks_of[ent]))
            elif len(mols) == 1 and mols <= drugs and re.search(r"which trials?|what trials?", query, re.I):
                found.append((ent, f"tests {next(iter(mols))}", self.chunks_of[ent]))
            elif ("brand_of", next(iter(mols))) in edges and re.search(r"brand|same|different", query, re.I):
                found.append((ent, f"is a brand of {next(iter(mols))}", self.chunks_of[ent]))
        return found

    def describe(self, entity):
        return sorted(self.out.get(entity, []))
