"""
qa.py
-----
Classical (non-neural) extractive question answering, in the spirit of
early open-domain QA systems (e.g. AskMSR, TextRunner): the pipeline

  1. classifies the question type from its wh-word,
  2. retrieves the sentence(s) in the document most similar to the
     question (TF-IDF + cosine similarity),
  3. extracts a candidate answer span from those sentences using
     regex / rule-based patterns tailored to the question type.

No neural network, no pretrained embeddings — just TF-IDF, regex and
hand-written heuristics.
"""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.preprocessing import sentence_tokenize, STOPWORDS

# --- regex patterns for typed answer extraction -----------------------------
_RE_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_RE_DATE = re.compile(
    r"\b(?:\d{1,2}\s+)?(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)(?:\s+\d{1,2})?,?\s*\d{0,4}\b|"
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    re.IGNORECASE,
)
_RE_CENTURY = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)(?:\s+and\s+\d{1,2}(?:st|nd|rd|th))?\s+century(?:ies)?)\b",
    re.IGNORECASE,
)
_RE_NUMBER = re.compile(r"\b\d[\d,\.]*\b")
_RE_PERCENT = re.compile(r"\b\d[\d,\.]*\s?%|\b\d[\d,\.]*\s?percent\b", re.IGNORECASE)
_RE_PROPER_NOUN_SEQ = re.compile(r"\b([A-Z][a-zA-Z'\-]*(?:\s+[A-Z][a-zA-Z'\-]*)*)\b")


def _classify_question(question: str) -> str:
    """Look at the wh-word anywhere in the (short) question span, since
    it's frequently not the first word, e.g. 'In what country ...'."""
    q = " " + question.strip().lower() + " "
    if re.search(r"\b(who|whom|whose)\b", q):
        return "person"
    if re.search(r"\bwhere\b", q):
        return "place"
    if re.search(r"\bwhen\b", q):
        return "time"
    if re.search(r"\bhow many\b|\bhow much\b", q):
        return "quantity"
    if "percent" in q or "%" in q:
        return "quantity"
    if re.search(r"\bwhy\b", q):
        return "reason"
    if re.search(r"\bwhich\b|\bwhat\b", q):
        return "entity"
    return "generic"


def _retrieve_sentences(question: str, sentences, top_k: int = 2):
    if not sentences:
        return []
    vectorizer = TfidfVectorizer(stop_words=list(STOPWORDS))
    try:
        matrix = vectorizer.fit_transform(sentences + [question])
    except ValueError:
        return list(range(min(top_k, len(sentences))))
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = np.argsort(sims)[::-1][:top_k]
    return [i for i in ranked if sims[i] > 0] or [int(np.argmax(sims))]


def _extract_proper_nouns(sentence: str):
    matches = _RE_PROPER_NOUN_SEQ.findall(sentence)
    # drop matches that are just the sentence-initial word (weak signal) unless
    # they are multi-word (likely a real named entity)
    return [m for m in matches if len(m.split()) > 1 or m.lower() not in STOPWORDS]


def _nearest_candidate_by_keyword_proximity(sentence: str, candidates, question_words):
    """Classic proximity heuristic: the answer is often adjacent (in word
    distance) to a content word shared between question and sentence
    (e.g. 'leader' in both Q and passage points at the nearby name)."""
    tokens = re.findall(r"[A-Za-z']+|\S", sentence)
    lower_tokens = [t.lower() for t in tokens]
    shared_positions = [i for i, t in enumerate(lower_tokens) if t in question_words and len(t) > 3]

    if not shared_positions or not candidates:
        return max(candidates, key=len) if candidates else None

    best, best_dist = None, float("inf")
    for cand in candidates:
        cand_first_word = cand.split()[0].lower()
        cand_positions = [i for i, t in enumerate(lower_tokens) if t.lower() == cand_first_word]
        if not cand_positions:
            continue
        dist = min(abs(cp - sp) for cp in cand_positions for sp in shared_positions)
        if dist < best_dist:
            best, best_dist = cand, dist
    return best or max(candidates, key=len)


def _extract_answer(question_type: str, sentence: str, question_words):
    if question_type == "time":
        m = _RE_CENTURY.search(sentence) or _RE_DATE.search(sentence) or _RE_YEAR.search(sentence)
        if m:
            return m.group(0)
    elif question_type == "quantity":
        m = _RE_PERCENT.search(sentence) or _RE_NUMBER.search(sentence)
        if m:
            return m.group(0)
    elif question_type in ("person", "place", "entity"):
        candidates = _extract_proper_nouns(sentence)
        # prefer the candidate with the least overlap with the question's
        # own words (so we don't just echo the question back)
        candidates = [c for c in candidates if c.lower() not in question_words]
        if candidates:
            return _nearest_candidate_by_keyword_proximity(sentence, candidates, question_words)

    # fallback: return the whole sentence (still a valid, if coarse, answer)
    return sentence.strip()


def answer_question(question: str, text: str, top_k_sentences: int = 2):
    """
    Returns dict: {answer, answer_sentence, question_type, confidence}
    """
    sentences = sentence_tokenize(text)
    if not sentences:
        return {"answer": "", "answer_sentence": "", "question_type": "generic", "confidence": 0.0}

    q_type = _classify_question(question)
    top_idx = _retrieve_sentences(question, sentences, top_k=top_k_sentences)
    question_words = set(w.lower() for w in re.findall(r"[A-Za-z']+", question))

    best_answer, best_sentence, best_conf = "", "", 0.0
    for rank, idx in enumerate(top_idx):
        sent = sentences[idx]
        candidate = _extract_answer(q_type, sent, question_words)
        confidence = 1.0 / (rank + 1)
        if candidate and (not best_answer or confidence > best_conf):
            best_answer, best_sentence, best_conf = candidate, sent, confidence

    return {
        "answer": best_answer,
        "answer_sentence": best_sentence,
        "question_type": q_type,
        "confidence": round(best_conf, 3),
    }
