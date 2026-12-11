"""Step 1: collect passages from the shared text and train the tokenizer.

  python prepare.py                 # synthetic articles + Gutenberg books (+ web shards if present)
  python prepare.py --no-holdout    # also train on the articles used by the retrieval check (final model)

Writes artifacts/passages.jsonl (one passage per line) and artifacts/tokenizer.json (WordPiece, 16384 words and
pieces, lower-case). A passage is a paragraph of 25 to 120 words. Fields: id, doc, source (synthetic | books | web),
title, section, text, holdout.

By default the articles that ../v3/rag_eval.jsonl expects as answers are marked holdout: train.py never trains on
them, so retrieval on them measures generalisation instead of memorisation. Books and web passages are sampled
with a fixed seed (--max-books, --max-web), so the same inputs give the same file.
"""
import argparse
import json
import random
import re
from pathlib import Path

from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers

from config import (ARTIFACTS, EVAL_QUESTIONS, PASSAGES, RAW_DOCS, SEED, SPECIAL_TOKENS, SYNTHETIC_DOCS, TOKENIZER,
                    VOCAB_SIZE, WEB_DIR, UNK)

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
MIN_WORDS, MAX_WORDS = 25, 120


def clean(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    return re.sub(r"\s+", " ", re.sub(r"[*_`]{1,3}", "", text)).strip()


def pieces(paragraph: str):
    """A paragraph, or its sentence-boundary pieces if it is longer than MAX_WORDS."""
    if len(paragraph.split()) <= MAX_WORDS:
        yield paragraph
        return
    cur = []
    for s in SENTENCE_END.split(paragraph):
        if cur and len(" ".join(cur + [s]).split()) > MAX_WORDS:
            yield " ".join(cur)
            cur = []
        cur.append(s)
    yield " ".join(cur)


def markdown_passages(path: Path):
    title, section, buf, out = path.stem, "", [], []

    def flush():
        if buf:
            out.extend((section, p) for p in pieces(clean(" ".join(buf))))
            buf.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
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
    return title, out


def plain_passages(text: str):
    """Paragraphs of a plain-text book or web page: blank-line separated, hard line wraps joined."""
    m = re.search(r"\*\*\* ?START OF[^\n]*\n(.*?)\*\*\* ?END OF", text, flags=re.S)   # drop the Gutenberg licence
    for para in re.split(r"\n\s*\n", m.group(1) if m else text):
        para = clean(para)
        if para and para.upper() != para:                       # skip all-capital headings
            yield from pieces(para)


def add(rows, source, doc, title, section, text, holdout=False):
    if MIN_WORDS <= len(text.split()):
        rows.append({"id": "", "doc": doc, "source": source, "title": title, "section": section, "text": text,
                     "holdout": holdout})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-holdout", action="store_true", help="train on every article (for the final model)")
    ap.add_argument("--max-books", type=int, default=40000, help="book passages to keep (0 = no books)")
    ap.add_argument("--max-web", type=int, default=60000, help="web passages to keep (0 = none)")
    a = ap.parse_args()
    rng = random.Random(SEED)
    ARTIFACTS.mkdir(exist_ok=True)

    held = set()
    if not a.no_holdout and EVAL_QUESTIONS.exists():
        held = {json.loads(l)["doc"] for l in open(EVAL_QUESTIONS, encoding="utf-8") if l.strip()}
    rows = []
    for path in sorted(SYNTHETIC_DOCS.glob("*.md")):
        doc = re.sub(r"-ai-generated$", "", path.stem)
        title, paras = markdown_passages(path)
        for section, text in paras:
            add(rows, "synthetic", doc, title, section, text, doc in held)
    n_syn = len(rows)

    books = []
    for path in sorted(RAW_DOCS.glob("*.txt")) if a.max_books else []:
        for text in plain_passages(path.read_text(encoding="utf-8", errors="ignore")):
            if len(text.split()) >= MIN_WORDS:
                books.append((path.stem, text))
    rng.shuffle(books)
    for doc, text in books[:a.max_books]:
        add(rows, "books", doc, "", "", text)

    web = []
    for shard in sorted(WEB_DIR.rglob("*.jsonl")) if a.max_web and WEB_DIR.exists() else []:
        for line in open(shard, encoding="utf-8"):
            d = json.loads(line)
            web += [(d.get("id", shard.stem), t) for t in plain_passages(d["text"]) if len(t.split()) >= MIN_WORDS]
            if len(web) > 4 * a.max_web:
                break
    rng.shuffle(web)
    for doc, text in web[:a.max_web]:
        add(rows, "web", str(doc), "", "", text)

    for i, r in enumerate(rows):        # ids are unique and stable: position in the file
        r["id"] = f"{r['source']}-{i:07d}"
    with open(PASSAGES, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    by = {s: sum(1 for r in rows if r["source"] == s) for s in ("synthetic", "books", "web")}
    print(f"{len(rows):,} passages {by}; {sum(r['holdout'] for r in rows):,} held out "
          f"({len(held)} articles) -> {PASSAGES}")

    tok = Tokenizer(models.WordPiece(unk_token=UNK))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece()
    tok.train_from_iterator((r["text"] for r in rows), trainers.WordPieceTrainer(
        vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS, show_progress=False))
    assert tok.token_to_id(SPECIAL_TOKENS[0]) == 0
    tok.save(str(TOKENIZER))
    print(f"tokenizer: {tok.get_vocab_size()} entries -> {TOKENIZER}")


if __name__ == "__main__":
    main()
