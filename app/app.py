"""
GLP-1 Investigator: the application.

Run from the project folder:   streamlit run app/app.py

Tabs:
  Ask              - ask a question, see the checked answer, the removed sentences and the sources
  Compare searches - the same question through each search method, side by side
  Document collection - what the system holds: formats, document types, duplicates, entities, relations
  Add a document   - upload a file; it is checked for duplicates and becomes searchable at once
  How it works     - the pipeline in one picture, in plain words
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

import pandas as pd
import streamlit as st

from src import config

st.set_page_config(page_title="GLP-1 Investigator", page_icon="💊", layout="wide")

# ------------------------------------------------------------------ plain-language names
SEARCHES = {
    "Automatic (recommended)": ("auto", "The system looks at your question and picks the best mix."),
    "Word search (BM25)": ("bm25", "Finds passages with the same words. Best for names and numbers."),
    "Meaning search (MiniLM)": ("dense", "Finds passages with the same meaning, even in other words."),
    "Both combined (hybrid)": ("hybrid", "Word search and meaning search, rankings merged."),
}
RETRIEVER_NAMES = {"bm25": "word search", "dense": "meaning search", "graph": "relation graph"}
# WHY these: each was answered in the final test run with confirmed sentences, and together they
# show the main abilities: a trial result in plain words, limits of a study, comparing two labels,
# results with their placebo comparison, routing a plain question to the right trial, a US label,
# the checker removing invented sentences (dosage question), and a refusal (not in the documents).
EXAMPLES = [
    "Does tirzepatide help with sleep apnea?",
    "What does the 2026 network meta-analysis conclude about tirzepatide versus semaglutide for obesity, and what are its limits?",
    "Can teenagers use these drugs?",
    "Does semaglutide help heart failure symptoms in people with diabetes?",
    "How much weight do people with type 2 diabetes lose on tirzepatide?",
    "What is Zepbound approved for in the US?",
    "At what dosage did tirzepatide outperform placebo?",
    "What is the price of Wegovy in Germany?",
]
UPLOADS = os.path.join(ROOT, "data", "uploads")


# ------------------------------------------------------------------ loading
# WHY cache_resource: loading the models and indexes takes several seconds. Streamlit re-runs
# this whole file on every click, so we build the system once and keep it in memory.
@st.cache_resource(show_spinner="Loading the models and the document index (first time only)...")
def load_system():
    from src.pipeline import InvestigationSystem
    return InvestigationSystem.load()


def answer_model_name():
    return f"Qwen2.5 3B via Ollama ({config.OLLAMA_MODEL})" if config.LLM_BACKEND == "ollama" else config.LLM_MODEL


def use_example(text):
    st.session_state["question"] = text


# ------------------------------------------------------------------ result display (one function per part)
def show_steps(out):
    """The three steps of the pipeline, as numbers."""
    t = out["timings"]
    n_ok, n_bad, n_no = len(out["supported"]), len(out["contradicted"]), len(out["unsupported"])
    c1, c2, c3 = st.columns(3)
    c1.metric("1. Passages found", len(out["sources"]), help="Pieces of documents given to the language model.")
    c2.metric("2. Sentences written", n_ok + n_bad + n_no, help="The model's answer, split into sentences.")
    c3.metric("3. Sentences confirmed", f"{n_ok} of {n_ok + n_bad + n_no}",
              help="Sentences that a separate checking model found in the passages.")
    st.caption(f"Time: finding {t.get('retrieve_s', 0)} s · writing {t.get('generate_s', 0)} s · "
               f"checking {t.get('verify_s', 0)} s · total {t.get('total_s', 0)} s")


def source_label(out, n):
    s = out["sources"][n - 1]
    return f"{s['title'][:60]} – {s['section'] or ''}".strip(" –")


def show_answer(out):
    """The confirmed sentences as one paragraph with [1] [2] source numbers, like a normal
    chat answer, and a short source list under it.
    WHY only confirmed sentences: the user only ever sees text that was checked. The model is
    not asked to rewrite them into nicer text, because a rewrite would be new, unchecked text."""
    for note in out["notes"]:
        st.info(note)
    with st.container(border=True):
        st.markdown("#### ✅ Checked answer")
        if out["supported"]:
            # number the sources in the order the answer uses them: [1], [2], ...
            order = []
            for c in out["supported"]:
                if c["support_passage"] not in order:
                    order.append(c["support_passage"])
            sentences = []
            for c in out["supported"]:
                text = c["text"].rstrip(".")
                sentences.append(f"{text} [{order.index(c['support_passage']) + 1}].")
            st.markdown(" ".join(sentences))
            sources = [f"[{i}] {source_label(out, n)}" for i, n in enumerate(order, 1)]
            st.caption("Sources: " + "  ·  ".join(sources))
        if out["abstained"]:
            if out["supported"]:
                st.warning("Only part of the answer could be confirmed. The text above is backed by "
                           "the sources; the rest was removed (see below).")
            else:
                st.warning("The documents do not contain enough evidence to answer this question, "
                           "so the system does not answer it.")


def show_removed(out):
    """Sentences the model wrote but the checker did not confirm."""
    removed = out["contradicted"] + out["unsupported"]
    if not removed:
        return
    with st.expander(f"🚫 Sentences removed by the checker ({len(removed)})"):
        st.caption("The language model wrote these, but the checking model could not find them in the "
                   "passages. Red = a passage says the opposite. Orange = no passage says it.")
        for c in out["contradicted"]:
            st.markdown(f"- :red[{c['text']}]  \n  <small>{c['why']}</small>", unsafe_allow_html=True)
        for c in out["unsupported"]:
            st.markdown(f"- :orange[{c['text']}]  \n  <small>{c['why']}</small>", unsafe_allow_html=True)
    with st.expander("📝 What the language model wrote (before checking)"):
        st.text(out["answer_raw"] or "(nothing)")


def show_analysis(out):
    """Requirement E: what is fact, where sources differ and why, what the model concluded, what is missing."""
    analysis = out.get("analysis")
    if not analysis:
        return
    with st.expander(f"🔍 Evidence analysis: {len(analysis['conflicts'])} conflict(s), "
                     f"{len(analysis['inferences'])} inference(s), {len(analysis['gaps'])} gap(s)",
                     expanded=bool(analysis["conflicts"] or analysis["gaps"])):
        st.markdown("**Facts** (confirmed by a source)")
        for f in analysis["facts"] or [{"text": "none", "source": ""}]:
            st.markdown(f"- {f['text']}  \n  <small>{f['source']}</small>", unsafe_allow_html=True)
        st.markdown("**Conflicts** (different values, and the kind of difference)")
        if not analysis["conflicts"]:
            st.caption("none found")
        for c in analysis["conflicts"]:
            st.markdown(f"- **{c['values']}**: " + "; ".join(c["explanation"]))
        st.markdown("**Inferences** (the model concluded this; it is not stated in a source)")
        if not analysis["inferences"]:
            st.caption("none")
        for i in analysis["inferences"]:
            st.markdown(f"- {i['text']} " + ("✅ confirmed" if i["confirmed"] else "⚠️ not confirmed"))
        st.markdown("**Gaps** (asked, but nothing confirmed)")
        if not analysis["gaps"]:
            st.caption("none")
        for g in analysis["gaps"]:
            st.markdown(f"- {g}")


def found_by(ranks):
    """'word search #2, meaning search #5' instead of a dict."""
    parts = [f"{RETRIEVER_NAMES.get(n, n)} #{r}" for n, r in (ranks or {}).items() if r]
    return ", ".join(parts) or "-"


def show_sources(out):
    st.markdown("#### 📄 Passages the answer is based on")
    st.caption("How the system searched: " + out["plan"].get("why", ""))
    for s in out["sources"]:
        where = " · ".join(x for x in [s["region"] if s["region"] in ("US", "EU") else "", str(s["date"] or "")] if x)
        with st.expander(f"Source {s['n']}: {s['title'][:80]} – {s['section'] or ''}   ({where})"):
            st.write(s["text"])
            st.caption(f"Found by: {found_by(s['ranks'])} · document id: {s['doc_id']}")


# ------------------------------------------------------------------ sidebar: settings
with st.sidebar:
    st.header("Settings")
    st.caption("Answers are written for a hospital analyst: precise, with trial names, doses and time "
               "points, and a verdict first when you check a claim. Personal medical advice is never given.")

    with st.expander("Advanced settings"):
        search_label = st.radio("Search method", list(SEARCHES))
        st.caption(SEARCHES[search_label][1])
        k = st.slider("Passages given to the model", 3, 8, config.TOP_K,
                      help="More passages = more evidence, but slower and the model can get confused.")
    st.divider()
    st.caption(f"Answer model: {answer_model_name()}  \nChecking model: {config.NLI_MODEL.split('/')[-1]}")



# ------------------------------------------------------------------ the collection (requirement A)
# WHY cache_data with a "version": the files change when a document is uploaded. The version is the
# file's modification time, so the tables are re-read only after an upload.
def chunks_version():
    return os.path.getmtime(os.path.join(ROOT, "data", "processed", "chunks.jsonl"))


@st.cache_data(show_spinner=False)
def collection_data(version):
    from src.ingest import overview
    from src.retrieval.graph import EntityGraph
    chunks = overview.load_chunks()
    return (overview.load_documents(), chunks, overview.load_duplicates(),
            overview.entity_counts(chunks), EntityGraph.build(chunks))


def show_document_card(card, graph):
    """Everything extracted from one document: metadata, entities, duplicates, relations."""
    from src.ingest.overview import relations_table
    a, b, c, d = st.columns(4)
    a.metric("Type", card["type"].split(" (")[0])
    b.metric("Region", card["region"] or "–")
    c.metric("Date", card["date"] or "–")
    d.metric("Passages", card["passages"])
    st.markdown("**Entities found** (most frequent first)")
    st.dataframe(pd.DataFrame([{"kind": k, "found": ", ".join(v) or "–"} for k, v in card["entities"].items()]),
                 hide_index=True, width="stretch")
    dup = (f"{card['exact_duplicates_removed']} exact copies removed, "
           f"{card['near_duplicate_passages']} passages grouped as near-duplicates")
    if card["near_duplicate_of"]:
        dup += " (of passages in: " + ", ".join(f"{k} ×{v}" for k, v in card["near_duplicate_of"].items()) + ")"
    st.markdown("**Duplicates:** " + dup)
    names = {card["doc_id"]} | {b.title() for b in card["entities"].get("Brand", [])}
    rel = pd.concat([relations_table(graph, n) for n in names], ignore_index=True)
    if len(rel):
        st.markdown("**Relations in the graph**")
        st.dataframe(rel, hide_index=True, width="stretch")

# ------------------------------------------------------------------ main
st.title("💊 GLP-1 Investigator")
st.markdown("Ask about **semaglutide** (Ozempic, Wegovy, Rybelsus) and **tirzepatide** (Mounjaro, Zepbound). "
            "Answers come only from 42 official documents (trial results, FDA and EMA labels, research articles), "
            "and **every sentence is checked** before it is shown.")

ask_tab, compare_tab, collection_tab, add_tab, how_tab = st.tabs(
    ["Ask", "Compare searches", "Document collection", "Add a document", "How it works"])

with ask_tab:
    st.markdown("**Try an example:**")
    cols = st.columns(4)                         # two rows of four, so the questions stay readable
    for i, ex in enumerate(EXAMPLES):
        short = ex if len(ex) <= 60 else ex[:57] + "..."
        cols[i % 4].button(short, on_click=use_example, args=(ex,), help=ex, width="stretch", key=f"example_{i}")

    question = st.text_area("Your question", key="question", height=80,
                            placeholder="e.g. What are the side effects of Zepbound?")
    if st.button("Ask", type="primary", disabled=not question.strip()):
        system = load_system()
        with st.spinner("1. Finding passages → 2. Writing the answer → 3. Checking every sentence..."):
            st.session_state["out"] = system.ask(question.strip(),
                                                 strategy=SEARCHES[search_label][0], k=k)

    out = st.session_state.get("out")
    if out:
        st.divider()
        show_steps(out)
        show_answer(out)
        show_analysis(out)
        show_removed(out)
        show_sources(out)

with compare_tab:
    st.markdown("The same question through each search method. This only searches (no answer is written), "
                "so it is instant. Passages that several methods find are marked with ⭐.")
    q2 = st.text_input("Question", value=EXAMPLES[1], key="q2")
    k2 = st.slider("Show top", 3, 10, 5, key="k2")
    if st.button("Compare", disabled=not q2.strip()):
        system = load_system()
        results = {}
        for label, (strategy, _) in SEARCHES.items():
            t = time.time()
            hits, plan = system.retriever.search(q2.strip(), k=k2, strategy=strategy)
            results[label] = (hits, plan, (time.time() - t) * 1000)
        counts = pd.Series([h["chunk_id"] for hits, _, _ in results.values() for h in hits]).value_counts()
        for col, (label, (hits, plan, ms)) in zip(st.columns(len(results)), results.items()):
            with col:
                st.markdown(f"**{label.split(' (')[0]}**")
                st.caption(f"{ms:.0f} ms" + (f" · chose: {plan.get('strategy')}" if SEARCHES[label][0] == "auto" else ""))
                for i, h in enumerate(hits, 1):
                    star = " ⭐" if counts[h["chunk_id"]] > 1 else ""
                    st.markdown(f"{i}. {h['title'][:50]}{star}  \n<small>{h['section'] or ''}</small>",
                                unsafe_allow_html=True)

with collection_tab:
    docs, chunks, dups, ents, graph = collection_data(chunks_version())
    st.markdown("What the system has read, and what it extracted, **before** any question is asked.")
    a, b, c, d, e = st.columns(5)
    a.metric("Documents", len(docs))
    b.metric("File formats", docs["format"].nunique())
    c.metric("Passages", f"{len(chunks):,}")
    d.metric("Duplicate pairs", f"{len(dups):,}")
    e.metric("Relation facts", len(graph.triples))

    st.markdown("#### 1. Documents, formats and types")
    st.caption("Type comes from the source for the 42 downloaded documents; an uploaded document's type is "
               "**predicted** by the document classifier (TF-IDF + logistic regression, 42/42 correct in "
               "leave-one-document-out).")
    left, right = st.columns([1, 2])
    left.dataframe(docs.groupby(["format", "type"]).size().reset_index(name="documents"),
                   hide_index=True, width="stretch")
    right.bar_chart(docs.groupby(["type", "format"]).size().unstack(fill_value=0), horizontal=True)
    st.dataframe(docs[["doc_id", "title", "format", "type", "region", "date", "n_chunks"]]
                 .rename(columns={"n_chunks": "passages"}), hide_index=True, width="stretch", height=250)

    st.markdown("#### 2. Duplicates (MinHash + LSH, written from scratch)")
    st.caption("Exact copies are removed. Near-duplicates (≥ 80% similar) are kept but grouped, because two "
               "almost identical label paragraphs can differ in the one number that matters (e.g. 2.4 mg vs 2 mg).")
    counts = dups["type"].value_counts()
    x, y = st.columns(2)
    x.metric("Exact duplicates removed", int(counts.get("exact", 0)))
    y.metric("Near-duplicate pairs grouped", int(counts.get("near", 0)))
    near = dups[dups["type"] == "near"].sort_values("similarity").reset_index(drop=True)
    if len(near):
        by_id = {ch["chunk_id"]: ch for ch in chunks}
        near = near[near["chunk_a"].isin(by_id) & near["chunk_b"].isin(by_id)].reset_index(drop=True)
        i = st.slider("Look at a near-duplicate pair (sorted from least to most similar)", 0, len(near) - 1, 0)
        row = near.iloc[i]
        st.caption(f"Similarity {row['similarity']:.2f}")
        p, q = st.columns(2)
        for col, cid in ((p, row["chunk_a"]), (q, row["chunk_b"])):
            col.markdown(f"**{cid}**")
            col.write(by_id[cid]["text"][:700])

    st.markdown("#### 3. Entities and relations")
    st.caption("Entities are extracted from every passage with rules (drug, brand, dose, time point, population, "
               "topic); counted once per document. Relations are (subject, relation, object) facts from trial "
               "records and labels: e.g. *SURPASS-2 – tests_drug – semaglutide*, *Wegovy – label_in – US*.")
    kind = st.selectbox("Entity kind", sorted(ents["kind"].unique()))
    st.bar_chart(ents[ents["kind"] == kind].head(15).set_index("entity")["documents"], horizontal=True)
    from src.ingest.overview import relations_table
    rel = relations_table(graph)
    rel_kind = st.multiselect("Relation", sorted(rel["relation"].unique()), placeholder="all relations")
    st.dataframe(rel[rel["relation"].isin(rel_kind)] if rel_kind else rel, hide_index=True, width="stretch", height=250)

    st.markdown("#### 4. One document in detail")
    from src.ingest.overview import document_card
    pick = st.selectbox("Document", docs["doc_id"], format_func=lambda i: f"{i} – {docs.set_index('doc_id').loc[i, 'title'][:70]}")
    show_document_card(document_card(pick, chunks, dups), graph)

with add_tab:
    st.markdown("Upload a new document. The system reads it, cuts it into passages, **checks whether it "
                "duplicates a document it already has** (a copy is refused), **predicts what kind of document it "
                "is** (trial record, US label, EU product information, EU assessment report or research article), "
                "and makes it searchable at once.")
    st.caption("Formats: PDF, JSON (ClinicalTrials.gov / openFDA), XML (PubMed Central), HTML, TXT, MD.")
    up = st.file_uploader("File", type=["pdf", "json", "xml", "html", "txt", "md"])
    if up is not None and st.button("Add to the collection", type="primary"):
        import build_corpus
        os.makedirs(UPLOADS, exist_ok=True)
        path = os.path.join(UPLOADS, os.path.basename(up.name))
        with open(path, "wb") as f:
            f.write(up.getbuffer())
        system = load_system()
        t = time.time()
        report = build_corpus.add_documents([path], 150, 30)
        msg = report[0][1] if report else "nothing happened"
        if msg.startswith("added"):
            known = system.retriever.by_id
            new = [c for c in (json.loads(line) for line in
                               open(os.path.join(ROOT, "data", "processed", "chunks.jsonl"), encoding="utf-8"))
                   if c["chunk_id"] not in known]
            system.retriever.add_chunks(new)
            drugs = sorted({m for c in new for m in c["molecules"]}) or ["no GLP-1 drug mentioned"]
            st.success(f"Added: {msg}. You can ask about it now ({time.time() - t:.1f} s).")
            st.caption("Drugs found in it: " + ", ".join(drugs))
            if new:
                from src.ingest.overview import document_card
                st.markdown("#### What the system extracted from it")
                show_document_card(document_card(new[0]["doc_id"], new), system.retriever.graph)
        else:
            st.warning(f"Not added – {msg}")

with how_tab:
    st.markdown("#### The idea: an open-book exam")
    st.markdown("A language model alone may invent facts, and it does not know labels updated after it was "
                "trained. So it is not asked from memory: it gets the **relevant pages** and may only answer "
                "from them. Then a **second, separate model checks** every sentence against those pages.")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontname="Helvetica", fontsize=11];
  subgraph cluster_once { label="Prepared once"; style=dashed; fontname="Helvetica";
    docs [label="42 documents"]; chunks [label="6,159 passages\\n(150 words each)"]; idx [label="3 search indexes\\nwords · meaning · graph"];
    docs -> chunks -> idx; }
  subgraph cluster_q { label="For every question"; style=dashed; fontname="Helvetica";
    q [label="Question"]; find [label="1. Find passages\\n(top 5)"]; write [label="2. LLM writes answer\\nfrom passages only"];
    check [label="3. Check every sentence\\nNLI model + numbers"]; show [label="Show confirmed\\nsentences"];
    q -> find -> write -> check -> show; }
  idx -> find [style=dashed];
}""")
    st.markdown("""
| Step | What happens | Why |
|---|---|---|
| **Find passages** | Word search, meaning search and a relation graph each rank passages; the rankings are merged | each method misses things the others find |
| **Write the answer** | Qwen2.5 3B (runs on this laptop) writes sentences, each citing a passage number | the model may only use the passages |
| **Check every sentence** | A separate model (NLI) decides: does the passage say this? Every number must appear in the passage | the model is never asked to grade itself |
| **Show or refuse** | Only confirmed sentences are shown. Too few confirmed: search again once, then say "not enough evidence" | better no answer than a wrong one |
""")
