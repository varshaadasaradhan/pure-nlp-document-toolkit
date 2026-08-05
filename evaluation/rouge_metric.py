"""
rouge_metric.py
----------------
A small, dependency-free implementation of ROUGE-N (unigram/bigram
overlap) and ROUGE-L (longest common subsequence) — the standard metrics
for evaluating extractive/abstractive summaries against reference
summaries. Implemented from scratch so the project has no dependency on
an external `rouge` package.
"""

import re
from collections import Counter


def _tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(tokens, n):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def rouge_n(candidate: str, reference: str, n: int = 1):
    cand_tokens = _tokenize(candidate)
    ref_tokens = _tokenize(reference)
    cand_ngrams = Counter(_ngrams(cand_tokens, n))
    ref_ngrams = Counter(_ngrams(ref_tokens, n))

    overlap = sum((cand_ngrams & ref_ngrams).values())
    ref_count = sum(ref_ngrams.values())
    cand_count = sum(cand_ngrams.values())

    recall = overlap / ref_count if ref_count else 0.0
    precision = overlap / cand_count if cand_count else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _lcs_length(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def rouge_l(candidate: str, reference: str):
    cand_tokens = _tokenize(candidate)
    ref_tokens = _tokenize(reference)
    lcs = _lcs_length(cand_tokens, ref_tokens)

    recall = lcs / len(ref_tokens) if ref_tokens else 0.0
    precision = lcs / len(cand_tokens) if cand_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_scores(candidate: str, reference: str):
    return {
        "rouge-1": rouge_n(candidate, reference, 1),
        "rouge-2": rouge_n(candidate, reference, 2),
        "rouge-l": rouge_l(candidate, reference),
    }
