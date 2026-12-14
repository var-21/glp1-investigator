# GLP-1 Investigator

**Can a small local language model answer questions about GLP-1 drugs without inventing facts?**

NLP Examination WS2026, SRH University Heidelberg, Prof. Swati Chandna. Author: Megha Sri Sai Vardhan Nukala.
Topic: semaglutide (Ozempic, Wegovy, Rybelsus) and tirzepatide (Mounjaro, Zepbound).

> Research and course project only. Not medical advice.

| Read this | File |
| --- | --- |
| Technical report (16 pages) | [`report/GLP1_Investigator_Technical_Report.pdf`](report/GLP1_Investigator_Technical_Report.pdf) |
| AI usage log | [`report/AI_Usage_Log_NLP_WS2026.pdf`](report/AI_Usage_Log_NLP_WS2026.pdf) |
| Try it | `streamlit run app/app.py` (setup below) |

## The project in one minute

A plain chatbot answers drug questions from memory and can make up numbers. This system answers
**only from 42 official documents** (17 clinical trials, 5 US FDA labels, 8 EU EMA documents,
12 open-access articles). It:

1. finds the right passages with three search methods and a router,
2. lets a small local model (Qwen2.5 3B) write an answer where every sentence cites a passage,
3. **checks every sentence with a separate model** (NLI) plus number, name and region rules,
   and removes sentences the sources do not support,
4. searches once more or **refuses** when less than half of the answer is supported,
5. shows where sources agree, differ or say nothing (facts, conflicts, gaps),
6. does not give personal medical advice (rule + fine-tuned DistilBERT).

## Architecture

```mermaid
flowchart LR
  subgraph once["Prepared once"]
    D["42 documents<br/>JSON, XML, PDF"] --> C["Load, 150-word chunks,<br/>near-duplicates (MinHash + LSH)"]
    C --> M["Metadata, entities, relations,<br/>document type"]
    M --> I[("3 indexes:<br/>BM25, MiniLM, entity graph")]
  end
  subgraph ask["For every question"]
    Q["Question"] --> P["Personal-advice check<br/>rule + DistilBERT"]
    P --> S["Router + multi-step search<br/>fusion (RRF), top 5 passages"]
    S --> L["Qwen2.5 3B writes<br/>a cited answer"]
    L --> V["Check every sentence<br/>NLI + number, name, region rules"]
    V -->|"half or more supported"| O["Answer with sources<br/>+ evidence analysis"]
    V -->|"less than half"| R["Search once more,<br/>else refuse"]
  end
  I --> S
```

## Models used

| Job | Model | Trained by me? |
| --- | --- | --- |
| Write the answer | Qwen2.5 3B Instruct, 4-bit, local with Ollama, temperature 0 | No, used as-is |
| Meaning search | sentence-transformers/all-MiniLM-L6-v2 | No, used as-is |
| Check each sentence | cross-encoder/nli-deberta-v3-small (NLI) | No, used as-is |
| Personal-advice intent | distilbert-base-uncased, fine-tuned on 401 template questions about 18 other drugs (baseline: TF-IDF + logistic regression) | **Yes, fine-tuned** |
| Document type | TF-IDF + logistic regression | Yes, trained |
| Word search, duplicates | BM25 and MinHash + LSH | Written from scratch |

Everything runs on a laptop CPU. No API key and no GPU are needed.

## Final results (60 held-out test questions)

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

What the numbers say:

- Grounding the model in the documents raises correct answers from 47% to 72% and found numbers from 9% to 36%.
- The router is the best search method; meaning search alone misses trial names and doses.
- The checker is strict: it blocks wrong sentences but also removes some correct ones
  (answers before checking scored 0.800, after checking 0.717). Exact numbers remain the main weakness.
- Document-type classifier: 42 of 42 correct (leave-one-document-out, notebook 07).
  Evidence analysis: 2 of 8 expected differences found (notebook 08).

The test set was run twice (four answer styles, then one); both runs are kept in `experiments/`.
Two known bugs were found after the final run and left in, so the code matches the tested system
(report, section 10).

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
report/         technical report and AI usage log (PDF)
```

## Use of AI tools

Claude (Anthropic) was used as a coding and writing assistant. It proposed much of the design and wrote
most of the code. I chose the topic, set the constraints, checked every expected answer in the question
set against the sources, ran every notebook and experiment on my laptop, and decided what to keep.
The full log (instruction, AI contribution, decision, verification) is in `report/AI_Usage_Log_NLP_WS2026.pdf`.
