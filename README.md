# GLP-1 Investigator

An intelligent multi-document investigation system for evidence on GLP-1 weight-loss drugs:
semaglutide (Ozempic, Wegovy, Rybelsus) and tirzepatide (Mounjaro, Zepbound).
NLP Examination WS2026, SRH University Heidelberg. Author: Vardhan Nukala.

> Research and course project only. Not medical advice.

The system answers questions **only from 42 official documents**, cites every sentence, checks
every sentence with a separate model before showing it, explains why sources differ, and refuses
when the evidence is missing.

## Results (60 held-out test questions)

| | Full system (search + answer + checking) | Same language model alone |
| --- | --- | --- |
| Correct | **0.717** | 0.467 |
| Behaviour as expected (answer / refuse / no advice) | **0.900** | 0.683 |
| Expected numbers found | **0.358** | 0.087 |
| Citations correct | 0.946 | – |
| Seconds per question (laptop CPU) | 25.7 | 6.4 |

| Retrieval (hit@5 / MRR) | Router | Hybrid | Meaning search (MiniLM) | Word search (BM25) |
| --- | --- | --- | --- | --- |
| Test | **0.891 / 0.814** | 0.891 / 0.802 | 0.818 / 0.728 | 0.800 / 0.710 |

The test set was run twice (four answer styles, then one); both runs are kept in `experiments/`.
Details, the checker ablation and the failure analysis are in the technical report.

## How it works

```
Prepared once:      42 documents (JSON, XML, PDF) -> load + 150-word chunks -> duplicates (MinHash + LSH)
                    -> metadata, entities, relations, document type -> 3 indexes (BM25, MiniLM, entity graph)

For every question: question -> personal-advice check -> router + multi-step search (top 5, RRF)
                    -> Qwen2.5 3B writes a cited answer -> every sentence checked (NLI + number, name, region rules)
                    -> at least half confirmed? show confirmed sentences + evidence analysis
                       otherwise search again once, then refuse
```

| Brief requirement | Where |
| --- | --- |
| A. Ingestion: 3 formats, classification, near-duplicates, entities + relations, metadata, adding documents | `src/ingest/`, `scripts/build_corpus.py`, notebooks 01, 07 |
| B. 3 retrievers (BM25 from scratch, MiniLM, entity graph), router, temporal and relationship queries | `src/retrieval/`, notebook 02 |
| C. Transformer tasks + fine-tuning (DistilBERT intent classifier vs TF-IDF baseline) | `src/nlu/intent.py`, notebook 05 |
| D. Multi-step retrieval | `Retriever.search_multi_step` in `src/retrieval/retriever.py` |
| E. Conflicts, facts, inferences, gaps | `src/reasoning/evidence_analysis.py`, notebook 08 |
| F. Self-verification without self-grading (NLI + rules, re-retrieve or refuse) | `src/verify/verifier.py`, `src/pipeline.py`, notebook 03 |
| G. Resource experiments (top-k, chunk size, exact vs approximate, embedding model, model size, latency) | notebook 06, `experiments/g_*.csv` |
| Evaluation: 77 verified questions (17 dev, 60 test), baselines, ablation | `eval/questions.csv`, `src/evaluation.py`, notebook 04 |

## Setup (Windows, Anaconda Prompt)

```
conda create -n glp1 python=3.11
conda activate glp1
cd glp1-investigator
pip install -r requirements.txt
```

**Answer model.** Install [Ollama](https://ollama.com), then:
```
ollama pull qwen2.5:3b
```
The answer model runs locally; no API key or Hugging Face token is needed. The embedding model
(MiniLM) and the checking model (NLI DeBERTa-v3-small) download automatically on first use.
Settings (model names, top-k, thresholds) are in `src/config.py`.

**Intent model.** The fine-tuned DistilBERT is not in the repository (257 MB). Run
`notebooks/05_intent_classifier.ipynb` once to recreate `models/intent_distilbert/`.
Without it, the system uses the personal-advice rule only.

## The data

The repository includes the dataset: `data/raw/` (the 44 downloaded documents as downloaded: 42 kept,
2 dropped) and `data/processed/` (chunks, metadata, duplicates, embeddings). Every file is listed
with its URL, licence and retrieval date in `data/sources.csv`; the keep/drop decisions are in
`data/inventory.csv`.

To rebuild from scratch:
```
python scripts/download_data.py --email your.name@example.com   # data/raw
python scripts/inventory.py                                       # data/sources.csv
python scripts/build_corpus.py                                    # data/processed: chunks, duplicates
python scripts/build_index.py                                     # MiniLM embeddings (3-8 min)
```
Add a document without rebuilding: `python scripts/build_corpus.py --add new_file.pdf`
(or use the "Add a document" tab in the app). Try a search: `python scripts/search.py "Wegovy dose in the EU" --compare`.

| Source | Format | Terms |
| --- | --- | --- |
| ClinicalTrials.gov API v2 | JSON | Data from ClinicalTrials.gov, processed on the retrieval date in `data/sources.csv` |
| openFDA drug labels | JSON | Public domain (CC0 1.0), U.S. Food and Drug Administration |
| EMA EPAR documents | PDF | Source: European Medicines Agency |
| PubMed Central Open Access subset (CC BY / CC0 only) | XML | Courtesy of the U.S. National Library of Medicine |

## Run the app

```
streamlit run app/app.py
```
Tabs: **Ask** (checked answer with sources and evidence analysis), **Compare searches**
(the same question through each retriever), **Document collection** (formats, types, duplicates,
entities, relations), **Add a document** (upload, type prediction, duplicate check),
**How it works**. Keep Ollama running in the background.

## Notebooks (run from the `notebooks/` folder, in order)

| Notebook | What it shows |
| --- | --- |
| 00_project_walkthrough | the whole pipeline step by step on small examples (start here) |
| 01_data_and_ingestion | loading, chunking, metadata, duplicates |
| 02_retrieval | BM25, MiniLM, graph, router, multi-step |
| 03_answering_and_verification | prompt, answer, sentence checking, refusals, personal advice |
| 04_evaluation | dev set evaluation (`SPLIT = "dev"`) |
| 04_evaluation_test | final test run (run 2, one answer style) |
| 04_evaluation_test_run1_four_styles | first test run, kept for the record |
| 05_intent_classifier | fine-tuning DistilBERT vs TF-IDF baseline |
| 06_resource_experiments | requirement G |
| 07_document_classifier | document type prediction, leave-one-document-out |
| 08_contradictions | requirement E on the questions about differing values |

Running the full evaluation takes 30-40 minutes on a laptop CPU; all results are already saved in
`experiments/`.

## Folder structure

```
app/            Streamlit app
src/            ingest/ retrieval/ nlu/ reasoning/ verify/ pipeline.py evaluation.py config.py
scripts/        download, inventory, corpus build, embeddings, command-line search, intent data
notebooks/      00-08
eval/           questions.csv (77 verified questions), intent_labels.csv
experiments/    all result tables (dev runs 1-3, test runs 1-2, ablation, experiments G)
data/           raw/ processed/ intent/ sources.csv inventory.csv
```

## Use of AI tools

Claude (Anthropic) was used as a coding and writing assistant. Design decisions, the question set
and its verification against the sources were done by the author; every AI suggestion was run,
tested and reviewed before it was kept. The full log (instruction, AI contribution, decision,
verification) is submitted with the report.
