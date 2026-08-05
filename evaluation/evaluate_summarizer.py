"""
evaluate_summarizer.py
-----------------------
Benchmarks the TextRank extractive summarizer against the CNN/DailyMail
dataset (article -> human-written highlights) using ROUGE-1/2/L.

Usage:
    python evaluation/evaluate_summarizer.py --csv data/sample.csv --n 100
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from modules.summarizer import summarize
from evaluation.rouge_metric import rouge_scores


def evaluate(csv_path: str, n: int = 100, num_sentences: int = 3):
    df = pd.read_csv(csv_path)
    if n:
        df = df.head(n)

    totals = {"rouge-1": [], "rouge-2": [], "rouge-l": []}

    for _, row in df.iterrows():
        article, reference = row["article"], row["highlights"]
        if not isinstance(article, str) or not isinstance(reference, str):
            continue
        result = summarize(article, num_sentences=num_sentences)
        scores = rouge_scores(result["summary"], reference)
        for k in totals:
            totals[k].append(scores[k]["f1"])

    report = {k: (sum(v) / len(v) if v else 0.0) for k, v in totals.items()}
    return report, len(totals["rouge-1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/sample.csv")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--sentences", type=int, default=3)
    args = parser.parse_args()

    report, count = evaluate(args.csv, args.n, args.sentences)
    print(f"Evaluated on {count} articles from {args.csv}")
    for metric, score in report.items():
        print(f"  {metric}: F1 = {score:.4f}")
