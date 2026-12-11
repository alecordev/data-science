"""Check the embedding model on retrieval: does the right article come first for a question?

  python eval_retrieval.py                       # our model
  python eval_retrieval.py --compare minilm      # same test for all-MiniLM-L6-v2 (needs sentence-transformers)

Needs ../v3/rag/chunks.jsonl (run ../v3/rag_prep.py) and ../v3/rag_eval.jsonl (53 questions, each with one
expected article). Every passage is embedded; a question is a hit at rank r if the r-th closest passage comes from
the expected article. Reports recall@1/3/5 and mean reciprocal rank. With the default prepare.py those 53 articles
were never trained on; with --no-holdout they were, and the scores are no longer a fair test.
"""
import argparse
import json

import numpy as np

from config import EVAL_CHUNKS, EVAL_QUESTIONS, MODEL_DIR, pick_device


def score(encode, chunks, questions, label):
    docs = [c["doc"] for c in chunks]
    P = encode([f"{c['title']}. {c['text']}" for c in chunks])
    Q = encode([q["question"] for q in questions])
    ranks = []
    for q, s in zip(questions, Q @ P.T):
        seen = []
        for i in np.argsort(-s):
            if docs[i] not in seen:
                seen.append(docs[i])
        ranks.append(seen.index(q["doc"]) + 1 if q["doc"] in seen else None)
    n = len(ranks)
    r = lambda k: sum(1 for x in ranks if x and x <= k) / n
    print(f"{label:8s} recall@1 {r(1):.2f}  @3 {r(3):.2f}  @5 {r(5):.2f}  MRR {sum(1 / x for x in ranks if x) / n:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--compare", nargs="*", default=[], choices=["minilm"])
    a = ap.parse_args()
    chunks = [json.loads(l) for l in open(EVAL_CHUNKS, encoding="utf-8")]
    questions = [json.loads(l) for l in open(EVAL_QUESTIONS, encoding="utf-8")]
    print(f"{len(questions)} questions, {len(chunks):,} passages")
    from embed import Embedder
    score(Embedder(a.model_dir, pick_device()).encode, chunks, questions, "ours")
    if "minilm" in a.compare:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        score(lambda t: m.encode(t, batch_size=64, normalize_embeddings=True, show_progress_bar=False), chunks, questions, "minilm")


if __name__ == "__main__":
    main()
