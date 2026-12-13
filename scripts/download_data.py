"""
Download the GLP-1 corpus from four public sources into data/raw/.

    python scripts/download_data.py --email you@example.com

Files that already exist are skipped, so the script can be rerun safely.
Anything that still fails is printed; download it by hand (see README).
Provenance (data/sources.csv) is written afterwards by scripts/inventory.py.
"""

import argparse
import json
import os
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

US_BRANDS = ["OZEMPIC", "WEGOVY", "RYBELSUS", "MOUNJARO", "ZEPBOUND"]
EU_BRANDS = ["ozempic", "wegovy", "rybelsus", "mounjaro"]


def fetch(url, params=None, pause=1.0):
    """GET a URL. On failure wait 30 s and try once more, then give up.
    WHY the pause: EMA and NCBI block clients that ask too fast (HTTP 429)."""
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=60)
            time.sleep(pause)
            if r.status_code == 200:
                return r
            print(f"  ! HTTP {r.status_code}: {r.url}")
        except requests.RequestException as e:
            print(f"  ! {type(e).__name__}: {url}")
        if attempt == 0:
            time.sleep(30)
    return None


def path(folder, name):
    return os.path.join(RAW, folder, name)


def trials():
    print("\n[1/4] ClinicalTrials.gov")
    for drug in ["semaglutide", "tirzepatide"]:
        r = fetch("https://clinicaltrials.gov/api/v2/studies",
                  {"query.intr": drug, "query.cond": "obesity OR overweight", "pageSize": 1000})
        if r is None:
            continue
        studies = r.json()["studies"]
        # WHY this filter: phase 3 trials with posted results are the large, decisive
        # trials (STEP, SURMOUNT) whose numbers we can check. Biggest 10 per drug.
        big = [s for s in studies
               if "PHASE3" in s["protocolSection"].get("designModule", {}).get("phases", [])
               and s.get("hasResults")]
        big.sort(key=lambda s: s["protocolSection"]["designModule"]
                 .get("enrollmentInfo", {}).get("count", 0), reverse=True)
        for s in big[:10]:
            nct = s["protocolSection"]["identificationModule"]["nctId"]
            p = path("clinicaltrials", f"{nct}.json")  # same NCT id = same file, so no duplicates
            if not os.path.exists(p):
                json.dump(s, open(p, "w", encoding="utf-8"), indent=1)
        print(f"  {drug}: {len(studies)} found, kept {min(len(big), 10)}")


def fda_labels():
    print("\n[2/4] openFDA labels")
    for brand in US_BRANDS:
        p = path("openfda", f"{brand.lower()}_label.json")
        if os.path.exists(p):
            continue
        r = fetch("https://api.fda.gov/drug/label.json",
                  {"search": f'openfda.brand_name:"{brand}"', "limit": 10})
        if r is None:
            print(f"  ! {brand}: get it manually from DailyMed")
            continue
        # WHY max(): several label versions exist; effective_time is YYYYMMDD, newest wins
        label = max(r.json()["results"], key=lambda x: x.get("effective_time", ""))
        json.dump(label, open(p, "w", encoding="utf-8"), indent=1)
        print(f"  {brand}: effective {label.get('effective_time')}")


def ema_documents():
    print("\n[3/4] EMA documents")
    for b in EU_BRANDS:
        for kind, file in [("product-information", f"{b}-epar-product-information_en.pdf"),
                           ("assessment-report", f"{b}-epar-public-assessment-report_en.pdf")]:
            p = path("ema", f"{b}_{kind}.pdf")
            if os.path.exists(p):
                continue
            r = fetch(f"https://www.ema.europa.eu/en/documents/{kind}/{file}", pause=5)
            if r is None or not r.content.startswith(b"%PDF"):  # an error page is not a PDF
                print(f"  ! {b} {kind}: get it manually from "
                      f"https://www.ema.europa.eu/en/medicines/human/EPAR/{b}")
                continue
            open(p, "wb").write(r.content)
            print(f"  {b} {kind}: {len(r.content) // 1024} KB")


# WHY a fixed list: these 12 articles were chosen on 2026-12-10 from a PubMed Central
# relevance search, (semaglutide OR tirzepatide) AND (obesity OR "weight loss") AND
# (randomized OR trial) AND cc by license[filter], then curated by hand
# (see data/inventory.csv). A fixed list gives the same corpus on every run;
# a search ranking can change from day to day.
PMC_IDS = [
    "PMC10338217", "PMC10446893", "PMC10864442", "PMC11153294", "PMC11970626",
    "PMC12146062", "PMC12313391", "PMC12452214", "PMC12591819", "PMC12673470",
    "PMC12887578", "PMC13343302",
]


def pmc_articles():
    print("\n[4/4] PubMed Central open-access articles")
    for pmcid in PMC_IDS:
        p = path("pmc", f"{pmcid}.xml")
        if os.path.exists(p):
            continue
        a = fetch("https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi"
                  f"/BioC_xml/{pmcid}/unicode", pause=1.5)
        if a is None or "<collection" not in a.text:
            print(f"  ! {pmcid}: not available, skipped")
            continue
        # WHY bytes, not a.text: the server sends no charset, so requests guesses Latin-1
        # and turns "GLP‑1" into "GLPâ1". Saving the raw bytes keeps the original UTF-8.
        open(p, "wb").write(a.content)
    n = len([f for f in os.listdir(os.path.join(RAW, "pmc")) if f.endswith(".xml")])
    print(f"  {n} of {len(PMC_IDS)} articles on disk")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", required=True, help="contact email, sent to NCBI as its usage policy asks")
    args = ap.parse_args()
    HEADERS = {"User-Agent": f"glp1-investigator student project ({args.email})"}
    for folder in ["clinicaltrials", "openfda", "ema", "pmc"]:
        os.makedirs(os.path.join(RAW, folder), exist_ok=True)

    trials()
    fda_labels()
    ema_documents()
    pmc_articles()
    print("\nDone. Next: python scripts/inventory.py --csv")