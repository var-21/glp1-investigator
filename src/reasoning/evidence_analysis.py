"""
CONTRADICTION INTELLIGENCE (requirement E)

After the system has answered, this step sorts what it found into four groups:

    FACTS        confirmed sentences, each with its source
    CONFLICTS    different values for the same thing, each with the KIND of difference:
                   period       different time point            (week 68 vs week 72)
                   dose         different dose                  (10 mg vs 15 mg)
                   population   different patients              (with vs without type 2 diabetes)
                   region       different regulator             (US label vs EU product information)
                   scope        different analysis or source    (in-trial vs on-treatment period,
                                                                  trial vs meta-analysis vs real-world study)
                   terminology  different names, same medicine  (Wegovy vs semaglutide)
                   unexplained  none of the above: possibly a real contradiction
                 plus every sentence the checker found CONTRADICTED by a source
    INFERENCES   sentences where the model concluded something ("therefore ...") instead of
                 reporting what a source says
    GAPS         parts of the question with no confirmed answer (a drug, a region or a trial that
                 the question names but no confirmed sentence covers)

WHY this matters in this domain: most "contradictions" between GLP-1 sources are not errors.
SURMOUNT-5 reports -20.2% and -21.8% for tirzepatide because two analyses use different dose
definitions; STEP 1 reports -15.6% and -16.9% for two observation periods. A system that says
"the sources disagree" is wrong; one that picks one number silently hides information.

How a difference is explained: for each value we read the words around it (the "context":
which week, dose, group, region and analysis), and compare the contexts of the two values.
All rules, no model: every explanation can be traced to the words it came from.
"""

import re

from src.ingest.metadata import BRAND_TO_MOLECULE, MOLECULES, POPULATIONS
from src.verify.verifier import numbers, regions_named

ANALYSIS_WORDS = {
    "primary outcome": r"primary outcome",
    "secondary outcome": r"secondary outcome",
    "in-trial observation period": r"in-trial",
    "on-treatment observation period": r"on-treatment",
    "treatment-regimen estimand": r"treatment.regimen",
    "efficacy estimand": r"efficacy estimand",
    "pooled doses": r"pooled",
    "maximum tolerated dose": r"\bMTD\b|maximum tolerated",
    "real-world data": r"real.world|observational|claims data",
    "meta-analysis": r"meta-analys|network meta|pooled analysis",
    "per-protocol": r"per.protocol",
    "intention-to-treat": r"intention.to.treat|\bITT\b",
}
INFERENCE_WORDS = (r"\b(therefore|thus|hence|consequently|this (means|suggests|indicates)|suggests? that|"
                   r"implies|likely|overall|in summary|in conclusion|we can (conclude|consider))\b")
KIND_ORDER = ["period", "dose", "population", "region", "scope", "terminology"]


# ---------------------------------------------------------------------------
# 1. THE CONTEXT OF A VALUE
# ---------------------------------------------------------------------------

def context_of(text):
    """What the words around a value say about it."""
    low = text.lower()
    weeks = {int(a or b) for a, b in re.findall(r"week\s*(\d{1,3})|(\d{1,3})\s*weeks", low)}
    return {
        "period": weeks,
        "dose": {float(d) for d in re.findall(r"(\d+(?:\.\d+)?)\s?mg\b", low)},
        "population": {name for name, pattern in POPULATIONS.items() if re.search(pattern, low)},
        "region": regions_named(text),
        "scope": {name for name, pattern in ANALYSIS_WORDS.items() if re.search(pattern, text, re.I)},
        "terminology": {b for b in BRAND_TO_MOLECULE if b in low} | {m for m in MOLECULES if m in low},
    }


def explain_difference(context_a, context_b):
    """The kinds of difference between two contexts, e.g. ["period", "scope"]."""
    kinds = []
    for kind in KIND_ORDER:
        a, b = context_a[kind], context_b[kind]
        if a and b and a != b:
            if kind == "terminology":
                # different names count only if they are the SAME medicine (Wegovy vs semaglutide)
                molecules_a = {BRAND_TO_MOLECULE.get(x, x) for x in a}
                molecules_b = {BRAND_TO_MOLECULE.get(x, x) for x in b}
                if molecules_a != molecules_b:
                    continue
            kinds.append(kind)
    return kinds or ["unexplained"]


def describe(kind, context_a, context_b):
    """One readable line, e.g. "period: week 68 vs week 72"."""
    def show(values):
        return ", ".join(f"week {v}" if kind == "period" else f"{v:g} mg" if kind == "dose" else str(v)
                         for v in sorted(values, key=str)) or "not stated"
    if kind == "unexplained":
        return "no difference in time point, dose, population, region or analysis found: possibly a real contradiction"
    return f"{kind}: {show(context_a[kind])} vs {show(context_b[kind])}"


# ---------------------------------------------------------------------------
# 2. FIND VALUES AND THEIR CONTEXT
# ---------------------------------------------------------------------------

def value_context(source, value):
    """The context of one value in one passage, in two parts:
       - the HEADING: what the passage is about (outcome title, time frame, measure)
       - the LABEL: the words right before the value, after the last "|" or ";"
         (e.g. "On-treatment observation period: Semaglutide 2.4 mg:")
    WHY two parts (dev test): in "In-trial ...: -15.6 | On-treatment ...: -16.9" a wide window
    around -16.9 contains BOTH analysis names; only the nearest label belongs to the value.
    And SURMOUNT-5's -20.2 and -21.8 have identical labels; the difference is in the headings
    (primary outcome "15 mg or MTD" vs secondary outcome "comparing 15 mg and 2.4 mg").
    Returns (context, heading) or None if the value is not in the passage."""
    text = source["text"]
    m = re.search(rf"(?<![\d.]){re.escape(value)}(?![\d])", text)
    if not m:
        return None
    before = text[:m.start()]
    cut = max(before.rfind("|"), before.rfind(";"))
    label = before[cut + 1:] if cut >= 0 else before[-160:]
    heading_end = before.find("Measure:")
    heading = (source.get("section", "") + " " + (before[:heading_end] if heading_end > 0 else before[:300]))
    context = context_of(heading)
    label_context = context_of(label)
    for kind in ("dose", "scope", "population"):          # the nearest label wins where it says something
        if label_context[kind]:
            context[kind] = label_context[kind] | (context[kind] if kind == "scope" and
                                                   label_context["scope"] <= {"primary outcome", "secondary outcome"} else set())
    context["scope"] |= {x for x in context_of(heading)["scope"] if x in ("primary outcome", "secondary outcome")}
    return context, source.get("section", "") or heading[:80]


def values_asked_about(question):
    """Results the question names: numbers with % or kg, or with decimals ("15.6% and 16.9%").
    WHY not every number: "15 mg" is a dose and the 5 in "SURMOUNT-5" is part of a name."""
    values = re.findall(r"(?<![A-Za-z-])(\d+(?:\.\d+)?)\s?(?:%|percent|kg)", question)
    values += [v for v in re.findall(r"(?<![A-Za-z\d-])(\d+\.\d+)(?!\s?mg)", question) if v not in values]
    return values


def conflicts_from_question(question, sources):
    """The question names two or more values: find each in the sources and explain the difference."""
    asked = values_asked_about(question)
    if len(asked) < 2:
        return []
    found = {}
    for value in asked:
        for s in sources:
            result = value_context(s, value)
            if result:
                found[value] = (result[0], result[1], s)
                break
    conflicts = []
    values = list(found)
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            (context_a, heading_a, source_a), (context_b, heading_b, source_b) = found[values[i]], found[values[j]]
            kinds = explain_difference(context_a, context_b)
            explanation = [describe(k, context_a, context_b) for k in kinds]
            if source_a["doc_id"] != source_b["doc_id"] and kinds != ["unexplained"]:
                kinds.append("different studies")
                explanation.append(f"different studies: {source_a['title'][:45]} vs {source_b['title'][:45]}")
            # same document, different outcome heading: a different measurement, not a contradiction
            if kinds == ["unexplained"] and heading_a != heading_b:
                kinds = ["scope"]
                explanation = [f"scope: different outcome measures: \"{heading_a[:90]}\" vs \"{heading_b[:90]}\""]
            elif kinds == ["unexplained"] and source_a["doc_id"] != source_b["doc_id"]:
                kinds = ["scope"]
                explanation = [f"scope: different sources: {source_a['title'][:50]} vs {source_b['title'][:50]}"]
            conflicts.append({"values": f"{values[i]} vs {values[j]}", "kinds": kinds, "explanation": explanation,
                              "sources": sorted({source_a["title"][:60], source_b["title"][:60]})})
    return conflicts


def same_measure(text_a, text_b):
    """Two sentences talk about the same kind of value if they share a measure word and a unit."""
    measures = [r"body weight|weight", r"\bkg\b", r"kccq", r"apnea|ahi", r"\bbmi\b", r"waist",
                r"events?", r"hba1c"]
    unit = lambda t: "%" if "%" in t else "kg" if re.search(r"\bkg\b", t) else "other"
    shared = any(re.search(m, text_a, re.I) and re.search(m, text_b, re.I) for m in measures)
    return shared and unit(text_a) == unit(text_b)


def conflicts_between_claims(confirmed):
    """Two confirmed sentences about the same drug and measure with different numbers."""
    conflicts = []
    for i in range(len(confirmed)):
        for j in range(i + 1, len(confirmed)):
            a, b = confirmed[i]["text"], confirmed[j]["text"]
            drugs_a = {BRAND_TO_MOLECULE.get(x, x) for x in context_of(a)["terminology"]}
            drugs_b = {BRAND_TO_MOLECULE.get(x, x) for x in context_of(b)["terminology"]}
            if not (drugs_a & drugs_b) or not same_measure(a, b):
                continue
            if not (numbers(a) - numbers(b)) or not (numbers(b) - numbers(a)):
                continue
            kinds = explain_difference(context_of(a), context_of(b))
            conflicts.append({"values": f"\"{a[:70]}\" vs \"{b[:70]}\"", "kinds": kinds,
                              "explanation": [describe(k, context_of(a), context_of(b)) for k in kinds],
                              "sources": []})
    return conflicts


# ---------------------------------------------------------------------------
# 3. GAPS
# ---------------------------------------------------------------------------

def gaps(question, confirmed_text, abstained):
    """Drugs, regions and trials the question names that no confirmed sentence covers."""
    found = []
    low_q, low_a = question.lower(), confirmed_text.lower()
    for brand in BRAND_TO_MOLECULE:
        if brand in low_q and brand not in low_a and BRAND_TO_MOLECULE[brand] not in low_a:
            found.append(f"nothing confirmed about {brand.title()}")
    for molecule in ("semaglutide", "tirzepatide"):
        brands = [b for b, m in BRAND_TO_MOLECULE.items() if m == molecule]
        if molecule in low_q and molecule not in low_a and not any(b in low_a for b in brands):
            found.append(f"nothing confirmed about {molecule}")
    for region in regions_named(question) - regions_named(confirmed_text):
        found.append(f"nothing confirmed about the {region}")
    for trial in re.findall(r"\b(STEP|SURMOUNT|OASIS|SELECT|SUMMIT)[- ]?(\d+|[A-Z]{1,4})?\b", question):
        name = " ".join(t for t in trial if t)
        if name.lower().replace(" ", "") not in low_a.replace("-", "").replace(" ", ""):
            found.append(f"nothing confirmed from {name}")
    if abstained and not confirmed_text:
        found.append("no confirmed answer at all")
    return found


# ---------------------------------------------------------------------------
# 4. EVERYTHING TOGETHER
# ---------------------------------------------------------------------------

def analyse_evidence(question, out):
    """out: the result of InvestigationSystem.ask(). Returns facts, conflicts, inferences, gaps."""
    confirmed = out["supported"]
    inferences = [{"text": c["text"], "confirmed": c["verdict"] == "supported"}
                  for c in out["supported"] + out["unsupported"] + out["contradicted"]
                  if re.search(INFERENCE_WORDS, c["text"], re.I)]
    inference_texts = {i["text"] for i in inferences}
    facts = [{"text": c["text"], "source": out["sources"][c["support_passage"] - 1]["title"][:70]
              if c.get("support_passage") and c["support_passage"] <= len(out["sources"]) else ""}
             for c in confirmed if c["text"] not in inference_texts]

    conflicts = conflicts_from_question(question, out["sources"]) + conflicts_between_claims(confirmed)
    for c in out["contradicted"]:
        conflicts.append({"values": f"model: \"{c['text'][:90]}\"", "kinds": ["contradicted by source"],
                          "explanation": [c["why"]], "sources": []})

    return {"facts": facts, "conflicts": conflicts, "inferences": inferences,
            "gaps": gaps(question, " ".join(c["text"] for c in confirmed), out["abstained"])}
