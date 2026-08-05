"""
preprocessing.py
-----------------
Pure-Python text preprocessing utilities: sentence splitting, word
tokenising, stop-word removal and basic cleaning. No external NLP
downloads (nltk/spacy data) are required, so the project works
completely offline.
"""

import re

# ---------------------------------------------------------------------------
# A hand-curated English stop-word list (classic pure-NLP resource, no
# download required).
# ---------------------------------------------------------------------------
STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be
because been before being below between both but by can't cannot could
couldn't did didn't do does doesn't doing don't down during each few for
from further had hadn't has hasn't have haven't having he he'd he'll he's
her here here's hers herself him himself his how how's i i'd i'll i'm i've
if in into is isn't it it's its itself let's me more most mustn't my myself
no nor not of off on once only or other ought our ours ourselves out over
own same shan't she she'd she'll she's should shouldn't so some such than
that that's the their theirs them themselves then there there's these they
they'd they'll they're they've this those through to too under until up
very was wasn't we we'd we'll we're we've were weren't what what's when
when's where where's which while who who's whom why why's with won't would
wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())

# Common abbreviations that should NOT trigger a sentence break on the
# following period (very small, extensible list — classic rule-based trick
# used by early sentence boundary detectors).
_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
    "etc.", "e.g.", "i.e.", "u.s.", "u.k.", "a.m.", "p.m.", "inc.", "ltd.",
    "co.", "no.", "fig.", "eq.",
}


def clean_text(text: str) -> str:
    """Normalise whitespace and strip control characters."""
    if not text:
        return ""
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def sentence_tokenize(text: str):
    """
    Rule-based sentence splitter.

    Splits on '.', '!', '?' followed by whitespace + capital letter, while
    guarding against common abbreviations and decimal numbers. This is the
    classic regex/heuristic approach used before statistical sentence
    boundary detectors.
    """
    text = clean_text(text)
    if not text:
        return []

    # Protect abbreviations & decimal numbers by temporarily replacing
    # their periods with a placeholder.
    protected = text
    for abbr in _ABBREVIATIONS:
        protected = re.sub(re.escape(abbr), abbr.replace(".", "<DOT>"), protected, flags=re.IGNORECASE)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", protected)  # decimals like 3.14

    # Split on sentence-ending punctuation followed by a space + capital
    # letter or end of string.
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", protected)

    sentences = []
    for s in raw_sentences:
        s = s.replace("<DOT>", ".").strip()
        if s:
            sentences.append(s)
    return sentences


def word_tokenize(text: str):
    """Simple regex word tokenizer: keeps alphanumeric tokens and hyphenated words."""
    return re.findall(r"[A-Za-z][A-Za-z\-']*|\d+(?:\.\d+)?", text)


def remove_stopwords(words):
    return [w for w in words if w.lower() not in STOPWORDS]


def normalize_word(w: str) -> str:
    """Very light stemming: strips common suffixes (s, es, ed, ing).
    A tiny rule-based stemmer in the spirit of Porter's stemmer, kept
    intentionally simple for transparency."""
    w = w.lower()
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) > 2:
            return w[: -len(suffix)]
    return w
