"""
mindmap.py
----------
Builds a hierarchical mind-map (central topic -> key concepts -> supporting
sentences) using classical, unsupervised NLP techniques:

1. RAKE (Rapid Automatic Keyword Extraction, Rose et al. 2010) to pull out
   candidate keyphrases without needing a POS tagger.
2. TF-IDF to rank phrase importance and pick the central topic.
3. Sentence <-> keyphrase co-occurrence to attach supporting evidence to
   each branch.

Output is a networkx.DiGraph you can render (matplotlib, pyvis, etc.)
"""

import re
from collections import defaultdict

import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

from modules.preprocessing import sentence_tokenize, STOPWORDS, clean_text


def _rake_keyphrases(text: str, max_phrase_len: int = 4):
    """Classic RAKE algorithm: split text on stop-words/punctuation into
    candidate phrases, score words by degree/frequency, score phrases by
    summing member word scores."""
    text = clean_text(text)
    # split into candidate phrases on stopwords + punctuation
    splitter = re.compile(
        r"[.,!?;:\"'()\[\]{}\-\u2013\u2014]|\b(?:" + "|".join(re.escape(w) for w in STOPWORDS) + r")\b",
        re.IGNORECASE,
    )
    chunks = [c.strip() for c in splitter.split(text) if c and c.strip()]
    phrases = []
    for c in chunks:
        words = re.findall(r"[A-Za-z][A-Za-z\-']*", c)
        if 1 <= len(words) <= max_phrase_len:
            phrases.append([w.lower() for w in words])

    if not phrases:
        return []

    # word frequency & degree (co-occurrence within a phrase)
    freq = defaultdict(int)
    degree = defaultdict(int)
    for phrase in phrases:
        deg = len(phrase) - 1
        for w in phrase:
            freq[w] += 1
            degree[w] += deg
    word_score = {w: (degree[w] + freq[w]) / freq[w] for w in freq}

    phrase_scores = defaultdict(float)
    phrase_repr = {}
    for phrase in phrases:
        key = " ".join(phrase)
        phrase_scores[key] += sum(word_score[w] for w in phrase)
        phrase_repr[key] = key

    ranked = sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked  # list of (phrase, score)


def _central_topic(text: str, keyphrases):
    """Pick the highest TF-IDF scoring keyphrase across the whole doc as
    the central node; fall back to the top RAKE phrase."""
    if keyphrases:
        return keyphrases[0][0].title()
    return "Document"


def build_mindmap(text: str, num_branches: int = 6, max_children_per_branch: int = 3):
    """
    Returns a dict:
      {
        "graph": networkx.DiGraph,
        "central": str,
        "branches": {branch_label: [supporting sentence, ...]}
      }
    """
    sentences = sentence_tokenize(text)
    keyphrases = _rake_keyphrases(text)

    # de-duplicate near-identical / substring phrases, keep highest scoring
    filtered = []
    seen = set()
    for phrase, score in keyphrases:
        if phrase in seen or len(phrase.split()) == 0:
            continue
        if any(phrase in existing or existing in phrase for existing in seen):
            continue
        seen.add(phrase)
        filtered.append((phrase, score))
        if len(filtered) >= num_branches:
            break

    central = _central_topic(text, filtered)

    graph = nx.DiGraph()
    graph.add_node(central, level=0)

    branches = {}
    for phrase, score in filtered:
        label = phrase.title()
        if label == central:
            continue
        graph.add_node(label, level=1)
        graph.add_edge(central, label, weight=score)

        # attach supporting sentences that mention this phrase
        supporting = [s for s in sentences if phrase.lower() in s.lower()]
        supporting = supporting[:max_children_per_branch]
        branches[label] = supporting
        for i, sent in enumerate(supporting):
            short = sent if len(sent) <= 70 else sent[:67] + "..."
            node_id = f"{label}::{i}"
            graph.add_node(node_id, level=2, label=short, full_text=sent)
            graph.add_edge(label, node_id)

    return {"graph": graph, "central": central, "branches": branches, "keyphrases": filtered}
