"""Try retrieval on its own (no language model needed).

  python rag_search.py "Why is the Amazon important for the climate?"
  python rag_search.py "how do vaccines work" -k 5 --min-score 0
"""
import argparse

from config import RAG_DB
from rag import Retriever


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--min-score", type=float, help="default: the embedder's threshold from rag.py")
    ap.add_argument("--db", default=RAG_DB)
    a = ap.parse_args()
    r = Retriever(a.db)
    hits = r.search(a.query, a.k, a.min_score)
    print(f"{len(hits)} passage(s) above {r.min_score if a.min_score is None else a.min_score} "
          f"({r.embedder_name} embedder, {len(r.rows):,} passages indexed)")
    for h in hits:
        print(f"\n{h['score']:.3f}  {h['id']}  [{h['title']} / {h['section'] or '-'}]\n{h['text']}")


if __name__ == "__main__":
    main()
