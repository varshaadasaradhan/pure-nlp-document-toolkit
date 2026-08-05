"""
evaluate_qa.py
---------------
Benchmarks the classical QA pipeline against SQuAD 2.0 using the
official-style Exact Match (EM) and token-F1 metrics.

Usage:
    python evaluation/evaluate_qa.py --xlsx data/squad_2_0_dev_complete_11873.xlsx --n 300
"""

import argparse
import ast
import re
import string
import sys
import os
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from modules.qa import answer_question


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(prediction: str, ground_truths):
    pred = _normalize(prediction)
    return max(int(pred == _normalize(gt)) for gt in ground_truths) if ground_truths else 0


def token_f1(prediction: str, ground_truths):
    best = 0.0
    pred_tokens = _normalize(prediction).split()
    for gt in ground_truths:
        gt_tokens = _normalize(gt).split()
        common = Counter(pred_tokens) & Counter(gt_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gt_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best


def _parse_context(raw):
    """Context column is stored as a python-list-looking string, e.g. "['...text...']" """
    if isinstance(raw, list):
        return raw[0]
    try:
        parsed = ast.literal_eval(raw)
        return parsed[0] if isinstance(parsed, list) else str(parsed)
    except (ValueError, SyntaxError):
        return str(raw)


def _parse_answers(raw):
    if isinstance(raw, list):
        return raw
    try:
        parsed = ast.literal_eval(raw)
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [str(raw)]


def evaluate(xlsx_path: str, n: int = 300):
    df = pd.read_excel(xlsx_path)
    # Skip unanswerable (is_impossible) rows — this classical pipeline
    # always extracts something, so it isn't fit for abstention questions.
    if "is_impossible" in df.columns:
        df = df[df["is_impossible"] == False]  # noqa: E712
    if n:
        df = df.head(n)

    em_scores, f1_scores = [], []
    context_cache = {}

    for _, row in df.iterrows():
        context_raw = row["context"]
        if context_raw not in context_cache:
            context_cache[context_raw] = _parse_context(context_raw)
        context = context_cache[context_raw]

        question = row["question"]
        ground_truths = _parse_answers(row["answers"])
        ground_truths = [g for g in ground_truths if g and str(g).strip()]
        if not ground_truths:
            continue

        result = answer_question(question, context)
        pred = result["answer"]

        em_scores.append(exact_match(pred, ground_truths))
        f1_scores.append(token_f1(pred, ground_truths))

    em = sum(em_scores) / len(em_scores) if em_scores else 0.0
    f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    return {"exact_match": em, "f1": f1}, len(em_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", default="data/squad_2_0_dev_complete_11873.xlsx")
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()

    report, count = evaluate(args.xlsx, args.n)
    print(f"Evaluated on {count} questions from {args.xlsx}")
    print(f"  Exact Match: {report['exact_match']*100:.2f}%")
    print(f"  Token F1:    {report['f1']*100:.2f}%")
