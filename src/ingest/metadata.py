"""
LABELS FOR EACH CHUNK, FOUND WITH SIMPLE RULES: drugs, brands, doses, weeks, years,
patient groups and topics.

WHY rules and not a model: these are short fixed lists (5 brands, 2 main drugs) and fixed
patterns ("2.4 mg", "72 weeks"). Rules are exact, fast and easy to explain.

The brand -> drug map is the key fact of this domain: Ozempic and Wegovy are both
semaglutide, so evidence about one is evidence about the drug, but NOT automatically
about the other brand's dose or approved use.
"""

import re

BRAND_TO_MOLECULE = {
    "ozempic": "semaglutide", "wegovy": "semaglutide", "rybelsus": "semaglutide",
    "mounjaro": "tirzepatide", "zepbound": "tirzepatide",
}
MOLECULES = ["semaglutide", "tirzepatide", "liraglutide", "dulaglutide", "exenatide",
             "orforglipron", "retatrutide", "cagrilintide"]

# label -> pattern that shows it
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


def extract_metadata(text, doc):
    low = text.lower()
    brands = {b for b in BRAND_TO_MOLECULE if b in low} | {b.lower() for b in doc.get("brands", [])}
    molecules = {m for m in MOLECULES if m in low} | {BRAND_TO_MOLECULE[b] for b in brands}
    doses = {float(d) for d in re.findall(r"\b(\d+(?:\.\d+)?)\s?mg\b", text, re.I)}    # "2.4 mg"
    weeks = {int(w) for w in re.findall(r"\b(\d{2,3})\s?(?:weeks|week|wk)\b", text, re.I)}  # "72 weeks"
    years = set(re.findall(r"\b(20[0-3]\d)\b", text))                                   # "2024"
    return {
        "molecules": sorted(molecules),
        "brands": sorted(brands),
        "doses_mg": sorted(doses)[:10],          # WHY sets: "2.4 mg" twice is one dose
        "weeks": sorted(weeks)[:10],
        "years": sorted(years)[:10],
        "populations": [name for name, pattern in POPULATIONS.items() if re.search(pattern, low)],
        "topics": [name for name, pattern in TOPICS.items() if re.search(pattern, low)],
    }
