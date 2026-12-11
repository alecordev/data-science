"""RAG step 2: embed every passage and store text + vector in a SQLite file (rag/rag.sqlite, git-ignored).

  python rag_index.py                      # hash embedder: no download, bit-for-bit reproducible
  python rag_index.py --embedder minilm    # sentence embeddings (needs: uv sync --extra rag; downloads ~90 MB)

The database is rebuilt from scratch every run (built beside the old file and swapped in only on success).
Same chunks.jsonl + same embedder + same options -> the same database; the `meta` table records the
chunk file's SHA-256, the embedder and its settings, so you can check what an index was built from.
Vectors are float32 little-endian BLOBs, one row per passage; search is a brute-force cosine product (rag.py).
"""
import argparse
import json
import os
import sqlite3
from pathlib import Path

import numpy as np

from config import RAG_CHUNKS, RAG_DB
from rag import EMBEDDERS, HashEmbedder, SCHEMA, embed_text, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedder", choices=list(EMBEDDERS), default="hash")
    ap.add_argument("--dim", type=int, default=1024, help="hash embedder only: vector size (multiple of 512 is cheapest)")
    ap.add_argument("--chunks", type=Path, default=RAG_CHUNKS)
    ap.add_argument("--db", type=Path, default=RAG_DB)
    a = ap.parse_args()
    if not a.chunks.exists():
        raise SystemExit(f"{a.chunks} not found. Run rag_prep.py first.")
    rows = [json.loads(line) for line in open(a.chunks, encoding="utf-8") if line.strip()]
    texts = [embed_text(r["title"], r["text"]) for r in rows]

    embedder = HashEmbedder(a.dim) if a.embedder == "hash" else EMBEDDERS[a.embedder]()
    print(f"embedding {len(rows):,} passages with {a.embedder} ...", flush=True)
    vectors = embedder.fit(texts).encode(texts)

    tmp = a.db.with_suffix(".tmp")
    a.db.parent.mkdir(parents=True, exist_ok=True)
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)
    meta = {"embedder": a.embedder, "embedder_state": json.dumps(embedder.state(), sort_keys=True),
            "dim": str(vectors.shape[1]), "n_chunks": str(len(rows)), "chunks_sha256": sha256_file(a.chunks),
            "format": "float32 little-endian, L2-normalised"}
    con.executemany("INSERT INTO meta VALUES (?, ?)", sorted(meta.items()))
    con.executemany(
        "INSERT INTO chunks (id, doc, title, section, pos, n_words, text, embedding) VALUES (?,?,?,?,?,?,?,?)",
        [(r["id"], r["doc"], r["title"], r["section"], r["pos"], r["n_words"], r["text"],
          np.asarray(v, dtype="<f4").tobytes()) for r, v in zip(rows, vectors)])
    con.commit()
    con.execute("VACUUM")
    con.close()
    os.replace(tmp, a.db)
    print(f"{len(rows):,} passages x {vectors.shape[1]} dimensions -> {a.db} ({a.db.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
