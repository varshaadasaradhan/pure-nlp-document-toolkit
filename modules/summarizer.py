"""
summarizer.py
-------------
Extractive summarisation using the TextRank algorithm (Mihalcea & Tarau,
2004): sentences are represented as TF-IDF vectors, pairwise cosine
similarity forms a graph, and PageRank ranks sentences by importance.
The top-ranked sentences are returned in their original order.

This is 100% classical NLP — no neural networks, no pretrained
embeddings, just TF-IDF + graph centrality.
"""

import numpy as np
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.preprocessing import sentence_tokenize, STOPWORDS


def _build_similarity_matrix(sentences):
    vectorizer = TfidfVectorizer(stop_words=list(STOPWORDS))
    try:
        tfidf = vectorizer.fit_transform(sentences)
    except ValueError:
        # e.g. all sentences were pure stop-words / empty vocabulary
        return np.zeros((len(sentences), len(sentences)))
    sim_matrix = cosine_similarity(tfidf)
    np.fill_diagonal(sim_matrix, 0)  # a sentence isn't "similar" to itself for ranking
    return sim_matrix


def rank_sentences(text: str):
    """Return list of (sentence, score) sorted by TextRank score, plus the
    original sentence list (index-aligned)."""
    sentences = sentence_tokenize(text)
    if len(sentences) <= 1:
        return sentences, {i: 1.0 for i in range(len(sentences))}

    sim_matrix = _build_similarity_matrix(sentences)
    graph = nx.from_numpy_array(sim_matrix)

    try:
        scores = nx.pagerank(graph, max_iter=200)
    except nx.PowerIterationFailedConvergence:
        scores = {i: 1.0 for i in range(len(sentences))}

    return sentences, scores


def summarize(text: str, num_sentences: int = 3, ratio: float = None):
    """
    Produce an extractive summary.

    Parameters
    ----------
    text : source document / paragraph
    num_sentences : how many sentences to keep (ignored if `ratio` given)
    ratio : fraction of original sentences to keep (0 < ratio <= 1)

    Returns
    -------
    dict with keys: summary (str), selected_sentences (list),
    all_sentences (list), scores (dict idx->score)
    """
    sentences, scores = rank_sentences(text)
    n = len(sentences)
    if n == 0:
        return {"summary": "", "selected_sentences": [], "all_sentences": [], "scores": {}}

    if ratio is not None:
        k = max(1, int(round(n * ratio)))
    else:
        k = min(num_sentences, n)

    top_indices = sorted(sorted(scores, key=scores.get, reverse=True)[:k])
    selected = [sentences[i] for i in top_indices]

    return {
        "summary": " ".join(selected),
        "selected_sentences": selected,
        "all_sentences": sentences,
        "scores": scores,
        "selected_indices": top_indices,
    }
