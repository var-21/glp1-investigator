"""
READ EVERY FILE FORMAT INTO ONE COMMON STRUCTURE

    doc = {
        "doc_id":   "NCT04184622",
        "source":   "trial" | "fda" | "ema" | "pmc" | "upload",
        "doc_type": "trial_registration" | "us_label" | "eu_product_info" | "eu_assessment"
                    | "research_article" | "unknown",
        "title":    "...",
        "date":     "2024-07-06" | "2023" | "",     # the date the content refers to
        "region":   "US" | "EU" | "global" | "",
        "path":     "data/raw/...",
        "sections": [{"heading": "...", "text": "...", "page": 12 or None}, ...],
    }

WHY one structure: chunking, duplicate detection, search and citations all work on it,
so a new file format only needs one new reader here.

Readers:  load_trial (ClinicalTrials.gov JSON), load_fda (openFDA JSON),
          load_ema / load_pdf (PDF), load_pmc (PubMed Central XML),
          load_text (HTML, TXT, MD), and load_any, which picks the right one.
"""

import html
import json
import os
import re
import xml.etree.ElementTree as ET

from pypdf import PdfReader


def clean(text):
    """Turn all line breaks and runs of spaces into single spaces.
    WHY: PDFs and tables are full of them, and they would break word counts and search."""
    return re.sub(r"\s+", " ", text or "").strip()


def section(heading, text, page=None):
    return {"heading": heading, "text": text, "page": page}


# ---------------------------------------------------------------------------
# 1. CLINICAL TRIALS (ClinicalTrials.gov JSON)
# ---------------------------------------------------------------------------

def result_sentence(outcome):
    """One posted result -> one readable sentence with its numbers, e.g.
    "Primary outcome result: Percent Change From Baseline in Body Weight. Time frame: Week 72.
     ... Placebo: -2.4 (spread 0.40); 15 mg Tirzepatide: -22.5 (spread 0.39)"
    WHY: in the JSON the numbers are nested 6 levels deep; search and the language model
    can only use them as text."""
    group_names = {g["id"]: g["title"] for g in outcome.get("groups", [])}
    parts = []
    for result_class in outcome.get("classes", []):
        class_title = f"{result_class['title']}: " if result_class.get("title") else ""
        for category in result_class.get("categories", []):
            category_title = f"{category['title']} - " if category.get("title") else ""
            values = []
            for m in category.get("measurements", []):
                value = f"{group_names.get(m['groupId'], m['groupId'])}: {m.get('value', 'NA')}"
                if m.get("spread"):
                    value += f" (spread {m['spread']})"
                values.append(value)
            parts.append(class_title + category_title + "; ".join(values))
    return clean(
        f"{outcome.get('type', '').title()} outcome result: {outcome.get('title', '')}. "
        f"Time frame: {outcome.get('timeFrame', '')}. "
        f"Measure: {outcome.get('paramType', '').replace('_', ' ').lower()} in {outcome.get('unitOfMeasure', '')}. "
        + " | ".join(parts))


def trial_overview(protocol, name, nct):
    """The key facts in one paragraph (title, sponsor, phase, size, dates, conditions, drugs)."""
    ident = protocol["identificationModule"]
    status = protocol.get("statusModule", {})
    design = protocol.get("designModule", {})
    arms = protocol.get("armsInterventionsModule", {})
    sponsor = protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "")
    return clean(
        f"Trial {name} ({nct}): {ident.get('officialTitle') or ident.get('briefTitle')}. "
        f"Sponsor: {sponsor}. "
        f"Phase: {', '.join(design.get('phases', []))}. "
        f"Enrollment: {design.get('enrollmentInfo', {}).get('count', '?')} participants. "
        f"Status: {status.get('overallStatus', '')}. "
        f"Start: {status.get('startDateStruct', {}).get('date', '')}. "
        f"Completion: {status.get('completionDateStruct', {}).get('date', '')}. "
        f"Conditions: {', '.join(protocol.get('conditionsModule', {}).get('conditions', []))}. "
        f"Interventions: {', '.join(i['name'] for i in arms.get('interventions', []))}.")


def trial_adverse_events(adverse, name):
    """Up to two sections: the 15 most frequent serious and other side effects.
    WHY only the top 15: hundreds of rare events would bury the common ones."""
    group_names = {g["id"]: g["title"] for g in adverse.get("eventGroups", [])}
    sections = []
    for kind, word in [("seriousEvents", "serious"), ("otherEvents", "other")]:
        events = adverse.get(kind, [])
        events = sorted(events, key=lambda e: -sum(s.get("numEvents", 0) for s in e.get("stats", [])))[:15]
        lines = []
        for e in events:
            counts = "; ".join(f"{group_names.get(s['groupId'], s['groupId'])} "
                               f"{s.get('numAffected', '?')}/{s.get('numAtRisk', '?')}" for s in e.get("stats", []))
            lines.append(f"{e['term']}: {counts}")
        if lines:
            text = clean(f"{name} {word} adverse events (participants affected / at risk): " + " | ".join(lines))
            sections.append(section(f"Adverse events ({word})", text))
    return sections


def load_trial(path):
    data = json.load(open(path, encoding="utf-8"))
    protocol = data["protocolSection"]
    ident = protocol["identificationModule"]
    nct = ident["nctId"]
    name = ident.get("acronym") or nct              # e.g. "SURMOUNT-1"

    sections = [section("Overview", trial_overview(protocol, name, nct))]

    description = protocol.get("descriptionModule", {})
    for key, heading in [("briefSummary", "Brief summary"), ("detailedDescription", "Detailed description")]:
        if description.get(key):
            sections.append(section(heading, clean(description[key])))

    for arm in protocol.get("armsInterventionsModule", {}).get("armGroups", []):
        sections.append(section(f"Arm: {arm.get('label', '')}",
                                clean(f"{arm.get('label', '')}: {arm.get('description', '')}")))

    criteria = protocol.get("eligibilityModule", {}).get("eligibilityCriteria")
    if criteria:
        sections.append(section("Eligibility", clean(criteria)))

    # WHY planned AND posted outcomes: a difference between what a trial planned to measure
    # and what it reported is itself worth finding.
    for o in protocol.get("outcomesModule", {}).get("primaryOutcomes", []):
        sections.append(section("Planned primary outcome", clean(
            f"{o.get('measure', '')}. {o.get('description', '')} Time frame: {o.get('timeFrame', '')}")))

    results = data.get("resultsSection", {})
    for outcome in results.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []):
        sections.append(section(f"Result: {outcome.get('title', '')}", result_sentence(outcome)))
    if results.get("adverseEventsModule"):
        sections += trial_adverse_events(results["adverseEventsModule"], name)

    # WHY the trial name in front of every section: a result passage ("Percent change in
    # body weight ...") otherwise never says WHICH trial it is from, and a question about
    # SURMOUNT-1 found other trials' results (seen in testing).
    for s in sections[1:]:
        s["text"] = f"Trial {name} ({nct}), {s['heading'].lower()}: {s['text']}"

    return {"doc_id": nct, "source": "trial", "doc_type": "trial_registration",
            "title": f"{name}: {ident.get('briefTitle', '')}",
            "date": protocol.get("statusModule", {}).get("completionDateStruct", {}).get("date", ""),
            "region": "global", "path": path, "sections": sections}


# ---------------------------------------------------------------------------
# 2. US DRUG LABELS (openFDA JSON)
# ---------------------------------------------------------------------------

# WHY skip these: product codes, package text and step-by-step injection instructions add
# many words but answer no question we care about.
FDA_SKIP = {"spl_product_data_elements", "package_label_principal_display_panel", "instructions_for_use",
            "instructions_for_use_table", "spl_medguide_table", "set_id", "id", "effective_time",
            "version", "openfda", "spl_unclassified_section"}


def html_table_to_text(table):
    """'<tr><td>Nausea</td><td>20%</td></tr>' -> 'Nausea | 20% | ;;'"""
    table = re.sub(r"</t[dh]>", " | ", table)       # end of a cell
    table = re.sub(r"</tr>", " ;; ", table)          # end of a row
    table = re.sub(r"<[^>]+>", " ", table)           # remove all other tags
    return clean(html.unescape(table))


def load_fda(path):
    label = json.load(open(path, encoding="utf-8"))
    # WHY the brand from the file name: one label can cover several brands (the 2026 Rybelsus
    # label says "RYBELSUS and OZEMPIC tablets"). All brand names are kept in "brands".
    brand = os.path.basename(path).split("_")[0].title()
    brands = sorted({b.title() for b in label.get("openfda", {}).get("brand_name", [])} | {brand})

    sections = []
    for key, values in label.items():
        if key in FDA_SKIP or not isinstance(values, list):
            continue
        parts = [html_table_to_text(v) if key.endswith("_table") else clean(v) for v in values]
        text = " ".join(parts)
        if text:
            name = key.replace("_", " ")
            # WHY the brand in every section: a passage from the middle of a label must still
            # say which drug it is about, or search cannot tell Ozempic from Wegovy.
            sections.append(section(name.capitalize(), f"{brand} US label, {name}: {text}"))

    date = label.get("effective_time", "")                    # "20260730" -> "2026-07-30"
    date = f"{date[:4]}-{date[4:6]}-{date[6:8]}" if len(date) == 8 else ""
    return {"doc_id": f"fda-{brand.lower()}", "source": "fda", "doc_type": "us_label",
            "title": f"{brand} US prescribing information (FDA)", "date": date,
            "region": "US", "path": path, "sections": sections, "brands": brands}


# ---------------------------------------------------------------------------
# 3. PDFs (EMA documents and uploads)
# ---------------------------------------------------------------------------

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
DATE_PATTERN = rf"\d{{1,2}} (?:{MONTHS}) \d{{4}}"              # "21 September 2026"


def load_pdf(path, doc_id=None, source="upload", doc_type="unknown", title=None, region=""):
    """One section per page."""
    sections = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = clean(page.extract_text() or "")
        # WHY remove the running header: "Assessment report EMA/... Page 6/212" is on every
        # page and would make all pages look alike to search and duplicate detection.
        text = re.sub(r"Assessment report\s+EMA/\S+\s+Page \d+/\d+", " ", text)
        if len(text.split()) < 15:                   # blank or image-only page
            continue
        sections.append(section(f"Page {number}", clean(text), number))

    first_pages = " ".join(s["text"] for s in sections[:5])
    found = re.search(rf"\b({DATE_PATTERN})\b", first_pages)
    return {"doc_id": doc_id or os.path.splitext(os.path.basename(path))[0], "source": source,
            "doc_type": doc_type, "title": title or os.path.basename(path),
            "date": found.group(1) if found else "", "region": region, "path": path, "sections": sections}


def load_ema(path):
    """File names look like 'wegovy_product-information.pdf' or 'wegovy_assessment-report.pdf'."""
    brand, kind = os.path.splitext(os.path.basename(path))[0].split("_", 1)
    doc_type = "eu_assessment" if kind.startswith("assessment") else "eu_product_info"
    kind_words = kind.replace("-", " ")
    doc = load_pdf(path, doc_id=f"ema-{brand}-{kind}", source="ema", doc_type=doc_type,
                   title=f"{brand.title()} EU {kind_words} (EMA)", region="EU")

    if doc_type == "eu_product_info":
        # WHY: product information has no single date line; the renewal (or first
        # authorisation) date is the best "as of" date it gives.
        full_text = " ".join(s["text"] for s in doc["sections"])
        found = (re.search(rf"latest renewal:? ({DATE_PATTERN})", full_text)
                 or re.search(rf"first authorisation:? ({DATE_PATTERN})", full_text))
        if found:
            doc["date"] = found.group(1)

    for s in doc["sections"]:                        # same reason as for FDA labels
        s["text"] = f"{brand.title()} EU {kind_words}: {s['text']}"
    doc["brands"] = [brand.title()]
    return doc


# ---------------------------------------------------------------------------
# 4. RESEARCH ARTICLES (PubMed Central BioC XML)
# ---------------------------------------------------------------------------

# WHY skip references, funding, author lists...: they repeat names and journal titles,
# which match questions without answering them.
PMC_SKIP = {"REF", "ACK_FUND", "AUTH_CONT", "COMP_INT", "ABBR", "SUPPL", "REVIEW_INFO"}


def load_pmc(path):
    root = ET.parse(path).getroot()
    title, year, sections = "", "", []
    for passage in root.iter("passage"):
        info = {i.get("key"): (i.text or "") for i in passage.findall("infon")}
        section_type = info.get("section_type", "")       # TITLE, ABSTRACT, RESULTS, REF, ...
        passage_type = info.get("type", "")               # paragraph, title_1, ...
        text = clean(passage.findtext("text"))
        if section_type == "TITLE" and not title:
            title, year = text, info.get("year", "")
            continue
        is_heading = passage_type.startswith("title") or passage_type == "abstract_title_1"
        if section_type in PMC_SKIP or is_heading or not text:
            continue
        sections.append(section(section_type.title(), text))
    return {"doc_id": os.path.splitext(os.path.basename(path))[0], "source": "pmc",
            "doc_type": "research_article", "title": title, "date": year,
            "region": "global", "path": path, "sections": sections}


# ---------------------------------------------------------------------------
# 5. PLAIN TEXT AND HTML (uploads)
# ---------------------------------------------------------------------------

def load_text(path):
    raw = open(path, encoding="utf-8", errors="replace").read()
    raw = re.sub(r"<(script|style).*?</\1>|<[^>]+>", " ", raw, flags=re.S)   # strip HTML
    return {"doc_id": os.path.splitext(os.path.basename(path))[0], "source": "upload",
            "doc_type": "unknown", "title": os.path.basename(path), "date": "", "region": "",
            "path": path, "sections": [section("Text", clean(html.unescape(raw)))]}


# ---------------------------------------------------------------------------
# 6. PICK THE RIGHT READER
# ---------------------------------------------------------------------------

def load_any(path):
    """Choose the reader from the file itself, so uploads of unknown origin work too."""
    extension = os.path.splitext(path)[1].lower()
    folder = os.path.basename(os.path.dirname(path))
    if extension == ".json":
        content = json.load(open(path, encoding="utf-8"))
        if "protocolSection" in content:
            return load_trial(path)
        if "indications_and_usage" in content or "set_id" in content:
            return load_fda(path)
        raise ValueError(f"Unknown JSON structure: {path}")
    if extension == ".pdf":
        return load_ema(path) if folder == "ema" else load_pdf(path)
    if extension == ".xml":
        return load_pmc(path)
    if extension in (".html", ".htm", ".txt", ".md"):
        return load_text(path)
    raise ValueError(f"Unsupported format: {path}")
