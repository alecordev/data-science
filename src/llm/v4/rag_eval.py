"""Measure retrieval quality on questions with a known source document (rag_eval.jsonl).

  python rag_eval.py            # recall@1/@3/@5 and mean reciprocal rank at document level
  python rag_eval.py --show     # also list the questions whose document was not found in the top 5

A question counts as a hit at rank r when the r-th best passage comes from the expected document.
The check is about retrieval only; it says nothing about the language model's answers.
The questions are written in different words from the article titles, so keyword matching alone is not enough.
"""
import argparse
import json
from pathlib import Path

from config import RAG_DB
from rag import Retriever


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=RAG_DB)
    ap.add_argument("--file", type=Path, default=Path(__file__).resolve().parent / "rag_eval.jsonl")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    r = Retriever(a.db)
    items = [json.loads(line) for line in open(a.file, encoding="utf-8") if line.strip()]
    ranks, best = [], []
    for it in items:
        hits = r.search(it["question"], k=50, min_score=-1)
        docs = [h["doc"] for h in hits]
        rank = docs.index(it["doc"]) + 1 if it["doc"] in docs else None
        ranks.append(rank)
        best.append(hits[0]["score"])
        if a.show and (rank is None or rank > 5):
            print(f"MISS rank={rank}  {it['question']}\n     expected {it['doc']}, got {docs[0]} ({hits[0]['score']:.2f})")
    n = len(items)
    for k in (1, 3, 5):
        print(f"recall@{k}: {sum(1 for x in ranks if x and x <= k) / n:.2f}")
    print(f"MRR: {sum(1 / x for x in ranks if x) / n:.2f}  ({n} questions, {r.embedder_name} embedder, "
          f"{len(r.rows):,} passages)")
    print(f"best-passage score: min {min(best):.2f}, median {sorted(best)[n // 2]:.2f}  "
          f"(threshold {r.min_score})")


if __name__ == "__main__":
    main()
