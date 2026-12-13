"""
Read every supported file format into ONE common document structure.

    doc = {
        "doc_id":   "NCT04184622",              # unique id
        "source":   "trial" | "fda" | "ema" | "pmc" | "upload",
        "doc_type": "trial_registration" | "us_label" | "eu_product_info"
                    | "eu_assessment" | "research_article" | "unknown",
        "title":    "...",
        "date":     "2024-07-06" | "2023" | "",  # the date the content refers to
        "region":   "US" | "EU" | "global" | "",
        "path":     "data/raw/...",
        "sections": [{"heading": "...", "text": "...", "page": 12 | None}, ...],
    }

WHY one structure: chunking, de-duplication, indexing and citation all work on this
format, so a new format only needs a new loader here and nothing else changes.
"""

import html
import json
import os
import re
import xml.etree.ElementTree as ET

from pypdf import PdfReader


def clean(text):
    """Collapse whitespace. WHY: PDFs and HTML tables contain line breaks and runs of
    spaces that would break word counts, shingles and BM25 tokens."""
    return re.sub(r"\s+", " ", text or "").strip()


# ------------------------------------------------------------------ ClinicalTrials.gov
def _result_sentence(om):
    """Turn one posted outcome measure into a readable sentence with its numbers.
    WHY: the raw JSON nests values 6 levels deep; a retriever and an LLM can only use
    them as text like 'Placebo: -2.4; 15 mg Tirzepatide: -22.5'."""
    groups = {g["id"]: g["title"] for g in om.get("groups", [])}
    parts = []
    for cls in om.get("classes", []):
        prefix = f"{cls['title']}: " if cls.get("title") else ""
        for cat in cls.get("categories", []):
            cat_prefix = f"{cat['title']} - " if cat.get("title") else ""
            vals = "; ".join(
                f"{groups.get(m['groupId'], m['groupId'])}: {m.get('value', 'NA')}"
                + (f" (spread {m['spread']})" if m.get("spread") else "")
                for m in cat.get("measurements", []))
            parts.append(prefix + cat_prefix + vals)
    return clean(
        f"{om.get('type', '').title()} outcome result: {om.get('title', '')}. "
        f"Time frame: {om.get('timeFrame', '')}. "
        f"Measure: {om.get('paramType', '').replace('_', ' ').lower()} in {om.get('unitOfMeasure', '')}. "
        + " | ".join(parts))


def load_trial(path):
    s = json.load(open(path, encoding="utf-8"))
    p = s["protocolSection"]
    ident, status = p["identificationModule"], p.get("statusModule", {})
    design, arms = p.get("designModule", {}), p.get("armsInterventionsModule", {})
    nct = ident["nctId"]
    name = ident.get("acronym") or nct

    overview = clean(
        f"Trial {name} ({nct}): {ident.get('officialTitle') or ident.get('briefTitle')}. "
        f"Sponsor: {p.get('sponsorCollaboratorsModule', {}).get('leadSponsor', {}).get('name', '')}. "
        f"Phase: {', '.join(design.get('phases', []))}. "
        f"Enrollment: {design.get('enrollmentInfo', {}).get('count', '?')} participants. "
        f"Status: {status.get('overallStatus', '')}. "
        f"Start: {status.get('startDateStruct', {}).get('date', '')}. "
        f"Completion: {status.get('completionDateStruct', {}).get('date', '')}. "
        f"Conditions: {', '.join(p.get('conditionsModule', {}).get('conditions', []))}. "
        f"Interventions: {', '.join(i['name'] for i in arms.get('interventions', []))}.")

    sections = [{"heading": "Overview", "text": overview, "page": None}]
    desc = p.get("descriptionModule", {})
    for key, head in [("briefSummary", "Brief summary"), ("detailedDescription", "Detailed description")]:
        if desc.get(key):
            sections.append({"heading": head, "text": clean(desc[key]), "page": None})
    for a in arms.get("armGroups", []):
        sections.append({"heading": f"Arm: {a.get('label', '')}",
                         "text": clean(f"{a.get('label', '')}: {a.get('description', '')}"), "page": None})
    if p.get("eligibilityModule", {}).get("eligibilityCriteria"):
        sections.append({"heading": "Eligibility", "page": None,
                         "text": clean(p["eligibilityModule"]["eligibilityCriteria"])})
    # WHY both planned and posted outcomes: a mismatch between what a trial planned to
    # measure and what it reported is itself evidence worth finding.
    for o in p.get("outcomesModule", {}).get("primaryOutcomes", []):
        sections.append({"heading": "Planned primary outcome", "page": None,
                         "text": clean(f"{o.get('measure', '')}. {o.get('description', '')} Time frame: {o.get('timeFrame', '')}")})
    res = s.get("resultsSection", {})
    for om in res.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []):
        sections.append({"heading": f"Result: {om.get('title', '')}", "text": _result_sentence(om), "page": None})
    ae = res.get("adverseEventsModule", {})
    if ae:
        groups = {g["id"]: g["title"] for g in ae.get("eventGroups", [])}
        for kind in ["seriousEvents", "otherEvents"]:
            # WHY top 15 by total count: hundreds of rare events would bury the common ones
            events = sorted(ae.get(kind, []), key=lambda e: -sum(st.get("numEvents", 0) for st in e.get("stats", [])))[:15]
            lines = [f"{e['term']}: " + "; ".join(
                f"{groups.get(st['groupId'], st['groupId'])} {st.get('numAffected', '?')}/{st.get('numAtRisk', '?')}"
                for st in e.get("stats", [])) for e in events]
            if lines:
                sections.append({"heading": f"Adverse events ({'serious' if kind == 'seriousEvents' else 'other'})",
                                 "text": clean(f"{name} {'serious' if kind == 'seriousEvents' else 'other'} adverse events "
                                               f"(participants affected / at risk): " + " | ".join(lines)), "page": None})
    # WHY prefix every section with the trial name: a result chunk ("Percent change in
    # body weight ...") otherwise never says WHICH trial it belongs to, so a question
    # about SURMOUNT-1 retrieves other trials' results (found in BM25 testing).
    for sec in sections[1:]:
        sec["text"] = f"Trial {name} ({nct}), {sec['heading'].lower()}: {sec['text']}"
    return {"doc_id": nct, "source": "trial", "doc_type": "trial_registration",
            "title": f"{name}: {ident.get('briefTitle', '')}",
            "date": status.get("completionDateStruct", {}).get("date", ""),
            "region": "global", "path": path, "sections": sections}


# ------------------------------------------------------------------ openFDA labels
# WHY skip these: product codes, package text and step-by-step injection instructions
# add many words but answer no investigation question.
FDA_SKIP = {"spl_product_data_elements", "package_label_principal_display_panel", "instructions_for_use",
            "instructions_for_use_table", "spl_medguide_table", "set_id", "id", "effective_time",
            "version", "openfda", "spl_unclassified_section"}


def _strip_html_table(t):
    t = re.sub(r"</t[dh]>", " | ", t)            # keep cell boundaries readable
    t = re.sub(r"</tr>", " ;; ", t)
    return clean(html.unescape(re.sub(r"<[^>]+>", " ", t)))


def load_fda(path):
    lab = json.load(open(path, encoding="utf-8"))
    # WHY the file name, not openfda.brand_name: one label can cover several brands
    # (the 2026 Rybelsus label lists "RYBELSUS and OZEMPIC tablets"). The file name says
    # which product we downloaded; all brand names are kept in "brands" below.
    brand = os.path.basename(path).split("_")[0].title()
    brands = sorted({b.title() for b in lab.get("openfda", {}).get("brand_name", [])} | {brand})
    eff = lab.get("effective_time", "")
    sections = []
    for key, val in lab.items():
        if key in FDA_SKIP or not isinstance(val, list):
            continue
        text = " ".join(_strip_html_table(v) if key.endswith("_table") else clean(v) for v in val)
        if text:
            # WHY the brand in every section: a chunk cut from the middle of a label must
            # still say which drug it is about, or retrieval cannot tell Ozempic from Wegovy.
            sections.append({"heading": key.replace("_", " ").capitalize(),
                             "text": f"{brand} US label, {key.replace('_', ' ')}: {text}", "page": None})
    return {"doc_id": f"fda-{brand.lower()}", "source": "fda", "doc_type": "us_label",
            "title": f"{brand} US prescribing information (FDA)",
            "date": f"{eff[:4]}-{eff[4:6]}-{eff[6:8]}" if len(eff) == 8 else "",
            "region": "US", "path": path, "sections": sections, "brands": brands}


# ------------------------------------------------------------------ EMA PDFs
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def load_pdf(path, doc_id=None, source="upload", doc_type="unknown", title=None, region=""):
    reader = PdfReader(path)
    sections, first_text = [], ""
    for i, page in enumerate(reader.pages, start=1):
        text = clean(page.extract_text() or "")
        # WHY remove running headers: "Assessment report EMA/... Page 6/212" repeats on
        # every page and would make all pages look alike to search and de-duplication.
        text = re.sub(r"Assessment report\s+EMA/\S+\s+Page \d+/\d+", " ", text)
        if len(text.split()) < 15:        # blank or image-only page
            continue
        if not first_text:
            first_text = text
        sections.append({"heading": f"Page {i}", "text": clean(text), "page": i})
    m = re.search(rf"\b(\d{{1,2}} (?:{MONTHS}) \d{{4}})\b", " ".join(s["text"] for s in sections[:5]))
    return {"doc_id": doc_id or os.path.splitext(os.path.basename(path))[0], "source": source,
            "doc_type": doc_type, "title": title or os.path.basename(path),
            "date": m.group(1) if m else "", "region": region, "path": path, "sections": sections}


def load_ema(path):
    brand, kind = os.path.splitext(os.path.basename(path))[0].split("_", 1)
    doc_type = "eu_assessment" if kind.startswith("assessment") else "eu_product_info"
    doc = load_pdf(path, doc_id=f"ema-{brand}-{kind}", source="ema", doc_type=doc_type,
                   title=f"{brand.title()} EU {kind.replace('-', ' ')} (EMA)", region="EU")
    if doc_type == "eu_product_info":
        # WHY: product information has no single date line; the renewal (or first
        # authorisation) date is the best "as of" date it states.
        full = " ".join(s["text"] for s in doc["sections"])
        m = (re.search(rf"latest renewal:? (\d{{1,2}} (?:{MONTHS}) \d{{4}})", full)
             or re.search(rf"first authorisation:? (\d{{1,2}} (?:{MONTHS}) \d{{4}})", full))
        doc["date"] = m.group(1) if m else doc["date"]
    for s in doc["sections"]:
        s["text"] = f"{brand.title()} EU {kind.replace('-', ' ')}: {s['text']}"
    doc["brands"] = [brand.title()]
    return doc


# ------------------------------------------------------------------ PMC BioC XML
PMC_SKIP = {"REF", "ACK_FUND", "AUTH_CONT", "COMP_INT", "ABBR", "SUPPL", "REVIEW_INFO"}


def load_pmc(path):
    root = ET.parse(path).getroot()
    title, year, sections = "", "", []
    for passage in root.iter("passage"):
        inf = {i.get("key"): (i.text or "") for i in passage.findall("infon")}
        stype, ptype = inf.get("section_type", ""), inf.get("type", "")
        text = clean(passage.findtext("text"))
        if stype == "TITLE" and not title:
            title, year = text, inf.get("year", "")
            continue
        # WHY skip references, funding and headings: they repeat author names and
        # journal titles, which match queries without answering them.
        if stype in PMC_SKIP or ptype.startswith("title") or ptype == "abstract_title_1" or not text:
            continue
        sections.append({"heading": stype.title(), "text": text, "page": None})
    pmcid = os.path.splitext(os.path.basename(path))[0]
    return {"doc_id": pmcid, "source": "pmc", "doc_type": "research_article", "title": title,
            "date": year, "region": "global", "path": path, "sections": sections}


# ------------------------------------------------------------------ dispatcher
def load_any(path):
    """Pick the loader from the file itself, so uploads of unknown origin work too."""
    ext = os.path.splitext(path)[1].lower()
    folder = os.path.basename(os.path.dirname(path))
    if ext == ".json":
        head = json.load(open(path, encoding="utf-8"))
        if "protocolSection" in head:
            return load_trial(path)
        if "indications_and_usage" in head or "set_id" in head:
            return load_fda(path)
        raise ValueError(f"Unknown JSON structure: {path}")
    if ext == ".pdf":
        return load_ema(path) if folder == "ema" else load_pdf(path)
    if ext == ".xml":
        return load_pmc(path)
    if ext in (".html", ".htm", ".txt", ".md"):
        raw = open(path, encoding="utf-8", errors="replace").read()
        text = clean(html.unescape(re.sub(r"<(script|style).*?</\1>|<[^>]+>", " ", raw, flags=re.S)))
        return {"doc_id": os.path.splitext(os.path.basename(path))[0], "source": "upload",
                "doc_type": "unknown", "title": os.path.basename(path), "date": "", "region": "",
                "path": path, "sections": [{"heading": "Text", "text": text, "page": None}]}
    raise ValueError(f"Unsupported format: {path}")
