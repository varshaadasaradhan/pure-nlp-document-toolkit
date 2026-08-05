"""
app.py
------
Streamlit web app for the Pure-NLP project:
  1. Extractive Summarization (TextRank)
  2. Mind Map generation (RAKE keyphrases + graph)
  3. Question Answering (TF-IDF retrieval + rule-based extraction)
  4. Benchmarks (ROUGE on CNN/DailyMail, EM/F1 on SQuAD 2.0)

Run with:  streamlit run app.py
"""

import os
import html
import tempfile
import streamlit as st
import networkx as nx
from pyvis.network import Network

from modules.file_reader import extract_text
from modules.summarizer import summarize
from modules.mindmap import build_mindmap
from modules.qa import answer_question
from modules.preprocessing import sentence_tokenize

st.set_page_config(page_title="Pure-NLP Toolkit", layout="wide")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "doc_text" not in st.session_state:
    st.session_state.doc_text = ""
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""

# ---------------------------------------------------------------------------
# Sidebar: input
# ---------------------------------------------------------------------------
st.sidebar.title("NLP Toolkit")


input_mode = st.sidebar.radio("Input method", ["Paste text", "Upload file (pdf/doc/txt)"])

if input_mode == "Paste text":
    pasted = st.sidebar.text_area("Paste a paragraph or article", height=200)
    if st.sidebar.button("Load pasted text", use_container_width=True):
        st.session_state.doc_text = pasted
        st.session_state.doc_name = "Pasted text"
else:
    uploaded = st.sidebar.file_uploader("Upload a .pdf, .docx or .txt file", type=["pdf", "docx", "txt"])
    if uploaded is not None and st.sidebar.button("Load file", use_container_width=True):
        try:
            text = extract_text(uploaded.name, uploaded.read())
            st.session_state.doc_text = text
            st.session_state.doc_name = uploaded.name
        except Exception as e:
            st.sidebar.error(f"Could not read file: {e}")

if st.session_state.doc_text:
    n_words = len(st.session_state.doc_text.split())
    st.sidebar.success(f"Loaded: **{st.session_state.doc_name}** ({n_words} words)")
    if st.sidebar.button("Clear document", use_container_width=True):
        st.session_state.doc_text = ""
        st.session_state.doc_name = ""
        st.rerun()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
st.title("NLP Document Toolkit")

tabs = st.tabs(["Summary", "Mind Map", "Q&A", "Benchmarks", "How it works"])

# ---- Summary tab -----------------------------------------------------------
with tabs[0]:
    if not st.session_state.doc_text:
        st.info("Load a document or paste text from the sidebar to get started.")
    else:
        col1, col2 = st.columns([1, 3])
        with col1:
            mode = st.radio("Summary length by", ["Number of sentences", "Ratio of original"])
            if mode == "Number of sentences":
                num_sentences = st.slider("Sentences to keep", 1, 15, 3)
                ratio = None
            else:
                ratio = st.slider("Fraction of sentences to keep", 0.05, 0.9, 0.3)
                num_sentences = 3
            run = st.button("Generate summary", type="primary", use_container_width=True)

        if run or "last_summary" in st.session_state:
            result = summarize(st.session_state.doc_text, num_sentences=num_sentences, ratio=ratio)
            st.session_state.last_summary = result

        if "last_summary" in st.session_state:
            result = st.session_state.last_summary
            with col2:
                st.subheader("Summary")
                st.write(result["summary"])
                st.caption(f"{len(result['selected_sentences'])} of {len(result['all_sentences'])} "
                           f"sentences kept ({len(result['summary'].split())} words).")

            st.divider()
            st.subheader("Original text (summary sentences highlighted)")
            selected_idx = set(result.get("selected_indices", []))
            parts = []
            for i, sent in enumerate(result["all_sentences"]):
                esc = html.escape(sent)
                if i in selected_idx:
                    parts.append(f'<mark style="background-color:#ffe58f">{esc}</mark>')
                else:
                    parts.append(esc)
            st.markdown(" ".join(parts), unsafe_allow_html=True)

# ---- Mind Map tab -----------------------------------------------------------
with tabs[1]:
    if not st.session_state.doc_text:
        st.info("Load a document or paste text from the sidebar to get started.")
    else:
        col1, col2 = st.columns([1, 3])
        with col1:
            num_branches = st.slider("Number of main branches", 3, 12, 6)
            gen = st.button("Generate mind map", type="primary", use_container_width=True)

        if gen or "last_mindmap" in st.session_state:
            if gen:
                st.session_state.last_mindmap = build_mindmap(st.session_state.doc_text, num_branches=num_branches)
            mm = st.session_state.last_mindmap

            net = Network(height="600px", width="100%", bgcolor="#ffffff", directed=True)
            for node, data in mm["graph"].nodes(data=True):
                level = data.get("level", 0)
                if level == 0:
                    net.add_node(node, label=node, color="#ff6b6b", size=35, font={"size": 22})
                elif level == 1:
                    net.add_node(node, label=node, color="#4dabf7", size=22, font={"size": 16})
                else:
                    net.add_node(node, label=data.get("label", node), color="#adb5bd", size=12,
                                  title=data.get("full_text", ""), font={"size": 11})
            for u, v in mm["graph"].edges():
                net.add_edge(u, v)
            net.repulsion(node_distance=180, spring_length=150)

            out_path = os.path.join(tempfile.gettempdir(), "mindmap.html")
            net.write_html(out_path, notebook=False)
            with open(out_path, "r", encoding="utf-8") as f:
                html_src = f.read()
            st.components.v1.html(html_src, height=620, scrolling=True)

            with st.expander("Branch details (keyphrase → supporting sentences)"):
                for branch, sents in mm["branches"].items():
                    st.markdown(f"**{branch}**")
                    for s in sents:
                        st.markdown(f"- {s}")

# ---- Q&A tab -----------------------------------------------------------
with tabs[2]:
    if not st.session_state.doc_text:
        st.info("Load a document or paste text from the sidebar to get started.")
    else:
        question = st.text_input("Ask a question about the document")
        if st.button("Get answer", type="primary") and question.strip():
            result = answer_question(question, st.session_state.doc_text)
            st.markdown(f"### Answer: {result['answer']}")
            st.caption(f"Question type detected: **{result['question_type']}** · "
                       f"confidence score: **{result['confidence']}**")
            with st.expander("Source sentence used"):
                st.write(result["answer_sentence"])

# ---- Benchmarks tab -----------------------------------------------------------
with tabs[3]:
    st.subheader("Benchmark against real datasets")
    st.caption("Runs the exact same pipeline used above, evaluated against the "
               "CNN/DailyMail summarization dataset and SQuAD 2.0 question-answering dataset.")

    from evaluation.evaluate_summarizer import evaluate as eval_summarizer
    from evaluation.evaluate_qa import evaluate as eval_qa

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("#### Summarization — ROUGE (CNN/DailyMail)")
        csv_path = st.text_input("CSV path", "data/sample.csv")
        n1 = st.slider("Number of articles", 10, 200, 50, key="n1")
        if st.button("Run summarization benchmark"):
            if os.path.exists(csv_path):
                with st.spinner("Scoring..."):
                    report, count = eval_summarizer(csv_path, n=n1)
                st.success(f"Evaluated on {count} articles")
                st.json({k: round(v, 4) for k, v in report.items()})
            else:
                st.error(f"File not found: {csv_path}")

    with b2:
        st.markdown("#### Q&A — Exact Match / F1 (SQuAD 2.0)")
        xlsx_path = st.text_input("XLSX path", "data/squad_dev.xlsx")
        n2 = st.slider("Number of questions", 20, 500, 100, key="n2")
        if st.button("Run Q&A benchmark"):
            if os.path.exists(xlsx_path):
                with st.spinner("Scoring... (this can take a minute)"):
                    report, count = eval_qa(xlsx_path, n=n2)
                st.success(f"Evaluated on {count} questions")
                st.json({
                    "exact_match_%": round(report["exact_match"] * 100, 2),
                    "f1_%": round(report["f1"] * 100, 2),
                })
            else:
                st.error(f"File not found: {xlsx_path}")

# ---- How it works tab -----------------------------------------------------------
with tabs[4]:
    st.markdown("""
### Pipeline overview — 100% classical NLP, no neural networks

**1. Summarization — TextRank**
- Split document into sentences (rule-based sentence boundary detection)
- Represent each sentence as a TF-IDF vector
- Build a sentence-similarity graph (cosine similarity)
- Run PageRank over the graph to score sentence importance
- Return the top-N highest scoring sentences, in original order

**2. Mind Map — RAKE + Graph**
- RAKE (Rapid Automatic Keyword Extraction) splits text on stop-words/punctuation
  into candidate phrases and scores words by co-occurrence degree ÷ frequency
- Highest scoring phrase becomes the central topic node
- Next-highest phrases become branch nodes
- Sentences containing each phrase become leaf (supporting-evidence) nodes

**3. Question Answering — Retrieval + Rules**
- Classify the question type from its wh-word (who / where / when / how many / which...)
- Retrieve the most relevant sentence(s) via TF-IDF cosine similarity between
  question and each sentence
- Extract a typed answer span using regex/heuristics (dates, numbers, proper-noun
  sequences), preferring candidates positionally close to words shared with the question

**4. Evaluation**
- Summarizer scored with self-implemented ROUGE-1 / ROUGE-2 / ROUGE-L against
  CNN/DailyMail human-written highlights
- QA scored with the standard SQuAD Exact-Match and token-F1 metrics
    """)
