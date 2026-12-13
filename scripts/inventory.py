"""
List every document in data/raw/ and write the provenance file.

    python scripts/inventory.py          # print the list, write data/sources.csv
    python scripts/inventory.py --csv    # also write data/inventory.csv for keep/drop review

data/sources.csv  = provenance of every file on disk (source, id, URL, licence, date).
                    Built from the files themselves, so it also covers files you
                    downloaded by hand.
data/inventory.csv = the same list with empty 'decision' and 'reason' columns for your
                    manual curation (keep / drop and why).
"""

import argparse
import csv
import datetime as dt
import glob
import json
import os
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

LICENCE = {
    "trial": "Data from ClinicalTrials.gov (attribute source, show processing date)",
    "fda": "Public domain (CC0 1.0), U.S. Food and Drug Administration via openFDA",
    "ema": "Source: European Medicines Agency (reuse permitted with acknowledgement)",
    "pmc": "CC BY / CC0 open-access article; courtesy of the U.S. National Library of Medicine",
}


def file_date(p):
    # WHY the file's own date: it is the retrieval date, also for files added by hand
    return dt.date.fromtimestamp(os.path.getmtime(p)).isoformat()


def trials():
    for p in sorted(glob.glob(os.path.join(RAW, "clinicaltrials", "*.json"))):
        s = json.load(open(p, encoding="utf-8"))["protocolSection"]
        ident = s["identificationModule"]
        nct = ident["nctId"]
        yield {
            "source": "trial", "id": nct,
            "short": ident.get("acronym", ""),  # trials are known as STEP 1, SURMOUNT-1, ...
            "title": ident.get("briefTitle", ""),
            "detail": f"n={s.get('designModule', {}).get('enrollmentInfo', {}).get('count', '?')}; "
                      f"done {s.get('statusModule', {}).get('completionDateStruct', {}).get('date', '?')}; "
                      f"{', '.join(s.get('conditionsModule', {}).get('conditions', []))[:50]}",
            "url": f"https://clinicaltrials.gov/study/{nct}", "file": p,
        }


def fda():
    for p in sorted(glob.glob(os.path.join(RAW, "openfda", "*.json"))):
        lab = json.load(open(p, encoding="utf-8"))
        set_id = lab.get("set_id", "")
        yield {
            "source": "fda", "id": set_id,
            "short": os.path.basename(p).split("_")[0].title(),
            "title": "US prescribing information",
            "detail": f"effective {lab.get('effective_time', '?')}",
            "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}", "file": p,
        }


def ema():
    for p in sorted(glob.glob(os.path.join(RAW, "ema", "*.pdf"))):
        brand, kind = os.path.basename(p)[:-4].split("_", 1)
        yield {
            "source": "ema", "id": f"{brand}-{kind}", "short": brand.title(),
            "title": kind.replace("-", " "), "detail": f"{os.path.getsize(p) // 1024} KB",
            "url": f"https://www.ema.europa.eu/en/medicines/human/EPAR/{brand}", "file": p,
        }


def pmc():
    for p in sorted(glob.glob(os.path.join(RAW, "pmc", "*.xml"))):
        pmcid = os.path.basename(p)[:-4]
        title, year, words = "", "", 0
        try:
            for passage in ET.parse(p).getroot().iter("passage"):
                infons = {i.get("key"): (i.text or "") for i in passage.findall("infon")}
                text = passage.findtext("text") or ""
                words += len(text.split())
                # WHY: in BioC XML the article title is the passage with section_type TITLE
                if not title and infons.get("section_type") == "TITLE":
                    title, year = text, infons.get("year", "")
        except ET.ParseError:
            title = "(unreadable XML)"
        yield {
            "source": "pmc", "id": pmcid, "short": year, "title": title,
            "detail": f"{words} words",
            "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/", "file": p,
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="also write data/inventory.csv for review")
    args = ap.parse_args()

    rows = [*trials(), *fda(), *ema(), *pmc()]
    for r in rows:
        print(f"{r['source']:6} {r['id'][:22]:22} {r['short'][:14]:14} {r['title'][:65]:65} {r['detail']}")
    print(f"\n{len(rows)} documents")

    with open(os.path.join(ROOT, "data", "sources.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "id", "title", "url", "licence", "format", "retrieved", "path"])
        for r in rows:
            w.writerow([r["source"], r["id"], r["title"], r["url"], LICENCE[r["source"]],
                        r["file"].rsplit(".", 1)[1], file_date(r["file"]),
                        os.path.relpath(r["file"], ROOT)])
    print("Wrote data/sources.csv")

    review = os.path.join(ROOT, "data", "inventory.csv")
    if args.csv and os.path.exists(review):
        # WHY: never overwrite your keep/drop decisions by accident
        print("data/inventory.csv already exists (your decisions are kept). Delete it to rebuild.")
    elif args.csv:
        with open(review, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source", "id", "short", "title", "detail", "decision", "reason"])
            for r in rows:
                w.writerow([r["source"], r["id"], r["short"], r["title"], r["detail"], "", ""])
        print("Wrote data/inventory.csv: fill in 'decision' (keep/drop) and 'reason'")


if __name__ == "__main__":
    main()