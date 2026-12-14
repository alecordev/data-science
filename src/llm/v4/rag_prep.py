"""RAG step 1: cut documents into short passages (rag/chunks.jsonl). No model, no network, fully deterministic.

  python rag_prep.py                                  # the tracked synthetic articles in ../data/synthetic_docs/
  python rag_prep.py --source ../data/raw_docs        # other folders of .md/.txt files (can repeat --source)
  python rag_prep.py --max-words 90                   # smaller passages (the chat model's context is short)

A passage is one or more whole paragraphs (long paragraphs are split at sentence ends), under --max-words
words: about 1.35 tokens per word, so the default 110 words is roughly 150 tokens and two passages fit
in the 512-token context of the gpu_large preset together with a question and an answer.
Each line of chunks.jsonl: id, doc, title, section (nearest "##" heading), pos, n_words, text.
Run rag_index.py next.
"""
import argparse
import json
import re
from pathlib import Path

from config import RAG_CHUNKS, SYNTHETIC_DOCS

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def clean(text: str) -> str:
    """Light markdown clean-up: drop emphasis and link syntax, keep the words."""
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`]{1,3}", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def split_long(paragraph: str, max_words: int) -> list:
    """Split a paragraph that is too long at sentence ends (a single over-long sentence is kept whole)."""
    pieces, current = [], []
    for sentence in SENTENCE_END.split(paragraph):
        if current and len(" ".join(current + [sentence]).split()) > max_words:
            pieces.append(" ".join(current))
            current = []
        current.append(sentence)
    pieces.append(" ".join(current))
    return pieces


def chunk_document(path: Path, max_words: int, min_words: int):
    """Yield (section, text) passages for one document."""
    lines = path.read_text(encoding="utf-8").splitlines()
    title, section, blocks, buf = path.stem, "", [], []

    def flush():
        if buf:
            blocks.append((section, clean(" ".join(buf))))
            buf.clear()

    for line in lines:
        if line.startswith("# ") and title == path.stem:
            title = clean(line[2:])
        elif line.startswith("#"):
            flush()
            section = clean(line.lstrip("#"))
        elif not line.strip():
            flush()
        else:
            buf.append(line.strip())
    flush()

    # pack whole paragraphs of the same section into passages up to max_words
    out, cur_section, cur = [], None, []
    for sec, para in blocks:
        for piece in (split_long(para, max_words) if len(para.split()) > max_words else [para]):
            n = len(piece.split())
            if cur and (sec != cur_section or sum(len(c.split()) for c in cur) + n > max_words):
                out.append((cur_section, " ".join(cur)))
                cur = []
            cur_section = sec
            cur.append(piece)
    if cur:
        out.append((cur_section, " ".join(cur)))
    # a tiny trailing passage is merged into the one before it (same section) instead of standing alone
    merged = []
    for sec, text in out:
        if merged and len(text.split()) < min_words and merged[-1][0] == sec:
            merged[-1] = (sec, merged[-1][1] + " " + text)
        else:
            merged.append((sec, text))
    return title, merged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", type=Path, help="folder of .md/.txt files; repeatable "
                    "(default: ../data/synthetic_docs)")
    ap.add_argument("--max-words", type=int, default=110)
    ap.add_argument("--min-words", type=int, default=25, help="shorter passages are merged into the previous one")
    ap.add_argument("--out", type=Path, default=RAG_CHUNKS)
    a = ap.parse_args()

    files = []
    for folder in a.source or [SYNTHETIC_DOCS]:
        found = sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".md", ".txt"))
        if not found:
            raise SystemExit(f"No .md or .txt files in {folder}")
        files += found
    a.out.parent.mkdir(parents=True, exist_ok=True)
    seen, total_words, n = set(), 0, 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for path in files:
            doc = re.sub(r"-ai-generated$", "", path.stem)
            if doc in seen:
                raise SystemExit(f"Two documents share the name {doc}; rename one.")
            seen.add(doc)
            title, passages = chunk_document(path, a.max_words, a.min_words)
            for pos, (section, text) in enumerate(passages):
                row = {"id": f"{doc}#{pos:03d}", "doc": doc, "title": title, "section": section,
                       "pos": pos, "n_words": len(text.split()), "text": text}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_words += row["n_words"]
                n += 1
    print(f"{len(files)} documents -> {n:,} passages, {total_words / n:.0f} words on average -> {a.out}")


if __name__ == "__main__":
    main()
