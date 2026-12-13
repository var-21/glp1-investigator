# GLP-1 Evidence Investigator

Multi-document investigation system for evidence on GLP-1-based drugs
(semaglutide: Ozempic, Wegovy, Rybelsus; tirzepatide: Mounjaro, Zepbound).
NLP Examination WS2026, SRH University Heidelberg.

> Research tool only. Not medical advice.

## Setup (Windows, Anaconda prompt)

```
cd glp1-investigator
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1: download the data

```
python scripts/download_data.py --email your.name@example.com
```

Takes a few minutes. Files land in `data/raw/<source>/`, and every file is listed
with its URL, licence and retrieval date in `data/sources.csv`.
Run one source again with `--only trials|fda|ema|pmc`.
If an EMA document fails, the script prints the EPAR page: download that PDF by hand
into `data/raw/ema/` and add a row to `data/sources.csv`.

## Data sources and acknowledgements

| Source | Format | Terms |
| --- | --- | --- |
| ClinicalTrials.gov API v2 | JSON | Data from ClinicalTrials.gov, processed on the retrieval date in `data/sources.csv` |
| openFDA drug labels | JSON | Public domain (CC0 1.0), U.S. Food and Drug Administration |
| EMA EPAR documents | PDF | Source: European Medicines Agency |
| PubMed Central Open Access subset (CC BY / CC0 only) | XML | Courtesy of the U.S. National Library of Medicine |

The rest of this README (configuration, running the app, evaluation) is added as the system is built.
