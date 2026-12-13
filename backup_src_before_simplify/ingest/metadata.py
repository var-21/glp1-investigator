"""
Rule-based metadata extraction for each chunk: drugs, brands, doses, durations, years,
population and topic.

WHY rules here (not a model): these are closed vocabularies and fixed patterns
("2.4 mg", "72 weeks"). Rules are exact, fast and easy to explain. The transformer
models are used where language is open-ended (NER, similarity, contradiction).

The brand -> molecule map is the core of entity resolution in this domain:
"Ozempic" and "Wegovy" are both semaglutide, so evidence about one is evidence about
the molecule, but NOT automatically about the other brand's dose or approved use.
"""

import re

BRAND_TO_MOLECULE = {
    "ozempic": "semaglutide", "wegovy": "semaglutide", "rybelsus": "semaglutide",
    "mounjaro": "tirzepatide", "zepbound": "tirzepatide",
}
MOLECULES = ["semaglutide", "tirzepatide", "liraglutide", "dulaglutide", "exenatide",
             "orforglipron", "retatrutide", "cagrilintide"]
POPULATIONS = {
    "type 2 diabetes": r"type 2 diabetes|t2d\b|t2dm",
    "obesity": r"obes|overweight|\bbmi\b",
    "heart failure": r"heart failure|hfpef",
    "cardiovascular": r"cardiovascular|myocardial|stroke|mace\b",
    "sleep apnea": r"sleep apnea|sleep apnoea|\bosa\b",
    "adolescents": r"adolescent|pediatric|paediatric|aged 12",
    "kidney": r"kidney|renal|ckd\b",
}
TOPICS = {
    "efficacy": r"weight loss|body weight|% change|percent change|efficacy|hba1c|reduction",
    "safety": r"adverse|nausea|vomiting|pancreatitis|thyroid|gallbladder|cholelithiasis|discontinu|safety|warning",
    "dosing": r"\bmg\b|dose|titrat|escalat|once weekly|once daily",
    "approval": r"indicated|indication|authori[sz]|approv|marketing|chmp",
}

DOSE_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s?mg\b", re.I)
WEEKS_RE = re.compile(r"\b(\d{2,3})\s?(?:weeks|week|wk)\b", re.I)
YEAR_RE = re.compile(r"\b(20[0-3]\d)\b")


def extract_metadata(text, doc):
    low = text.lower()
    brands = sorted({b for b in BRAND_TO_MOLECULE if b in low} | {b.lower() for b in doc.get("brands", [])})
    molecules = sorted({m for m in MOLECULES if m in low} | {BRAND_TO_MOLECULE[b] for b in brands})
    return {
        "molecules": molecules,
        "brands": brands,
        # WHY sorted unique floats: "2.4 mg" twice is one dose; floats allow range filters
        "doses_mg": sorted({float(d) for d in DOSE_RE.findall(text)})[:10],
        "weeks": sorted({int(w) for w in WEEKS_RE.findall(text)})[:10],
        "years": sorted(set(YEAR_RE.findall(text)))[:10],
        "populations": [p for p, rx in POPULATIONS.items() if re.search(rx, low)],
        "topics": [t for t, rx in TOPICS.items() if re.search(rx, low)],
    }
