"""Data preparation: shared sources -> tokenizer -> token streams, plus chat encoding.

Sources (all under src/llm/data/, see config.py): Gutenberg books, synthetic articles, and the
web/ shards (FineWeb-Edu, Wikipedia) written by download_web.py. Documents are streamed from
disk, never all held in memory, so this scales to hundreds of millions of tokens.
Run `python preprocessing.py` once before training the base model.
"""
import argparse
import hashlib
import html
import json
import re
from html.parser import HTMLParser

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from config import (RAW_DOCS, SYNTHETIC_DOCS, WEB_DIR, TOKENIZER_DIR, TOKENS_DIR, SPECIAL_TOKENS, EOT, USER,
                    ASSISTANT, VOCAB_SIZE, VAL_PERMILLE)

MIN_CHARS = 2000            # books and articles
MIN_WEB_CHARS = 500         # web and Wikipedia documents
MIN_ALPHA_FRACTION = 0.6    # web documents: share of characters that are letters
MIN_UNIQUE_LINES = 0.6      # web documents: share of lines that are different from each other
TOKENIZER_CHARS_PER_SOURCE = 60_000_000   # the tokenizer is trained on at most this much text per source
BATCH_DOCS = 500            # documents tokenized per call


# ---------- 1. raw_docs -> docs ----------
class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style")
        if tag in ("p", "br", "div", "h1", "h2", "h3", "li"):
            self.parts.append("\n\n")

    def handle_endtag(self, tag):
        self.skip -= tag in ("script", "style") and self.skip > 0

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def strip_gutenberg(text: str) -> str:
    """Remove the Project Gutenberg licence header and footer, if present."""
    m = re.search(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    if m:
        text = text[m.end():]
    m = re.search(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG", text)
    if m:
        text = text[:m.start()]
    return text


def clean(text: str, suffix: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("﻿", "")
    if suffix in (".html", ".htm"):
        p = _Text()
        p.feed(text)
        text = html.unescape("".join(p.parts))
    text = strip_gutenberg(text)
    text = re.sub(r"\[(?:Illustration|Footnote)[^\]]*\]", "", text)
    text = re.sub(r"\b_([^_\n]+)_\b", r"\1", text)  # _italic_ markers
    paragraphs = re.split(r"\n\s*\n", text)
    out = []
    for p in paragraphs:
        # .txt files are hard-wrapped: join the lines of each paragraph. Markdown keeps its lines.
        p = p.strip() if suffix == ".md" else " ".join(p.split())
        if p:
            out.append(p)
    return "\n\n".join(out) + "\n"


def clean_web(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufeff", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


# ---------- 1. sources -> documents (streamed) ----------
def is_val(doc_id: str) -> bool:
    """Hold out whole documents, chosen by a hash of the id: stable when sources are added."""
    return int(hashlib.md5(doc_id.encode()).hexdigest()[:8], 16) % 1000 < VAL_PERMILLE


def iter_files(source: str, folder, exts):
    """Books or articles: one document per file."""
    seen = set()
    for path in sorted(folder.iterdir()) if folder.exists() else []:
        if path.suffix.lower() not in exts:
            continue
        text = clean(path.read_text(encoding="utf-8", errors="replace"), path.suffix.lower())
        digest = hashlib.md5(text.encode()).hexdigest()
        if len(text) < MIN_CHARS or digest in seen:
            continue
        seen.add(digest)
        yield f"{source}/{path.name}", text


FILTERED = {"short": 0, "low_quality": 0, "duplicate": 0}   # web documents dropped; reset by build_tokens


def quality_ok(text: str) -> bool:
    """Cheap heuristics for web pages that are mostly not prose: menus, tables, lists of links, repeated lines."""
    if sum(c.isalpha() for c in text) < MIN_ALPHA_FRACTION * len(text):
        return False
    lines = [ln for ln in text.split("\n") if ln.strip()]
    return len(lines) < 5 or len(set(lines)) >= MIN_UNIQUE_LINES * len(lines)


def fingerprint(text: str) -> int:
    """64-bit hash of the text with case and whitespace normalised, to find exact duplicates."""
    return int.from_bytes(hashlib.md5(" ".join(text.lower().split()).encode()).digest()[:8], "big")


def iter_jsonl(source: str):
    """Web shards written by download_web.py: WEB_DIR/<source>/*.jsonl, one {"id", "text"} per line.
    Short pages, pages that are not mostly prose and exact duplicates are skipped (counted in FILTERED)."""
    seen = set()
    for shard in sorted((WEB_DIR / source).glob("*.jsonl")):
        with open(shard, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                text = clean_web(row["text"])
                if len(text) < MIN_WEB_CHARS:
                    FILTERED["short"] += 1
                elif not quality_ok(text):
                    FILTERED["low_quality"] += 1
                elif (fp := fingerprint(text)) in seen:
                    FILTERED["duplicate"] += 1
                else:
                    seen.add(fp)
                    yield f"{source}/{row['id']}", text


SOURCES = {
    "books": lambda: iter_files("books", RAW_DOCS, (".txt", ".md", ".html", ".htm")),
    "synthetic": lambda: iter_files("synthetic", SYNTHETIC_DOCS, (".md",)),
    "fineweb_edu": lambda: iter_jsonl("fineweb_edu"),
    "wikipedia": lambda: iter_jsonl("wikipedia"),
}


def iter_docs(split: str = None, source: str = None):
    """Yield (source, doc_id, text), optionally only one split ('train' or 'val') or one source."""
    for name, make in SOURCES.items():
        if source and name != source:
            continue
        for doc_id, text in make():
            if split is None or is_val(doc_id) == (split == "val"):
                yield name, doc_id, text


# ---------- 2. tokenizer ----------
def tokenizer_texts():
    """Training documents only, at most TOKENIZER_CHARS_PER_SOURCE characters from each source."""
    for name in SOURCES:
        chars = 0
        for _, _, text in iter_docs("train", name):
            yield text
            chars += len(text)
            if chars >= TOKENIZER_CHARS_PER_SOURCE:
                break


def train_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(tokenizer_texts(), trainer)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(str(TOKENIZER_DIR / "tokenizer.json"))
    return tok


def load_tokenizer(path=None) -> Tokenizer:
    return Tokenizer.from_file(str(path or TOKENIZER_DIR / "tokenizer.json"))


# ---------- 3. documents -> token streams ----------
def build_tokens(tok: Tokenizer) -> None:
    eot = tok.token_to_id(EOT)
    TOKENS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"vocab_size": tok.get_vocab_size(), "train_tokens": 0, "val_tokens": 0, "by_source": {}}
    FILTERED.update(short=0, low_quality=0, duplicate=0)
    manifest = WEB_DIR / "manifest.json"
    if manifest.exists():
        meta["web_manifest"] = json.loads(manifest.read_text())
    files = {s: open(TOKENS_DIR / f"{s}.bin", "wb") for s in ("train", "val")}
    batch, count = [], 0

    def flush():
        nonlocal batch
        if not batch:
            return
        for (source, split, _), enc in zip(batch, tok.encode_batch([t for _, _, t in batch])):
            ids = enc.ids + [eot]
            np.array(ids, dtype=np.uint16).tofile(files[split])
            meta[f"{split}_tokens"] += len(ids)
            row = meta["by_source"].setdefault(source, {"train_docs": 0, "val_docs": 0,
                                                        "train_tokens": 0, "val_tokens": 0})
            row[f"{split}_docs"] += 1
            row[f"{split}_tokens"] += len(ids)
        batch = []

    for source, doc_id, text in iter_docs():
        batch.append((source, "val" if is_val(doc_id) else "train", text))
        count += 1
        if len(batch) >= BATCH_DOCS:
            flush()
        if count % 20000 == 0:
            print(f"  {count:,} documents, {meta['train_tokens'] + meta['val_tokens']:,} tokens", flush=True)
    flush()
    for f in files.values():
        f.close()
    meta["web_filtered"] = dict(FILTERED)
    (TOKENS_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"web documents dropped: {FILTERED}")
    print(f"vocab {meta['vocab_size']}, train tokens {meta['train_tokens']:,}, val tokens {meta['val_tokens']:,}")
    for name, row in meta["by_source"].items():
        print(f"  {name:12s} {row['train_docs']:>8,} train docs {row['train_tokens']:>14,} tokens | "
              f"{row['val_docs']:>6,} val docs {row['val_tokens']:>12,} tokens")


def load_tokens(split: str) -> np.ndarray:
    return np.memmap(TOKENS_DIR / f"{split}.bin", dtype=np.uint16, mode="r")


# ---------- 4. chat encoding ----------
def encode_messages(tok: Tokenizer, messages: list, generation_prompt: bool = False):
    """Format: <|user|>text<|assistant|>reply<|endoftext|> ... Returns (ids, labels);
    labels are -100 everywhere except assistant replies (loss is computed on replies only).
    With generation_prompt=True a final <|assistant|> is appended, ready for generation."""
    u, a, e = (tok.token_to_id(t) for t in (USER, ASSISTANT, EOT))
    ids, labels = [], []
    for m in messages:
        if m["role"] == "user":
            t = [u] + tok.encode(m["content"].strip()).ids
            ids += t
            labels += [-100] * len(t)
        else:
            r = tok.encode(m["content"].strip()).ids + [e]
            ids += [a] + r
            labels += [-100] + r
    if generation_prompt:
        ids.append(a)
        labels.append(-100)
    return ids, labels


def load_sft(tok: Tokenizer, path, block_size: int):
    examples = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            ids, labels = encode_messages(tok, json.loads(line)["messages"])
            examples.append((ids[:block_size + 1], labels[:block_size + 1]))
    return examples


def collate(batch: list, pad_id: int, device: str):
    """Pad (ids, labels) pairs into x, y tensors; y is x shifted by one token."""
    n = max(len(i) for i, _ in batch)
    x = torch.full((len(batch), n - 1), pad_id, dtype=torch.long)
    y = torch.full((len(batch), n - 1), -100, dtype=torch.long)
    for k, (ids, labels) in enumerate(batch):
        x[k, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[k, :len(ids) - 1] = torch.tensor(labels[1:])
    return x.to(device), y.to(device)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    if next(iter_docs(), None) is None:
        raise SystemExit("No data. Run download_web.py and/or download_reference.py first.")
    print("training tokenizer on training documents ...", flush=True)
    tok = train_tokenizer()
    print("tokenizing all documents ...", flush=True)
    build_tokens(tok)


if __name__ == "__main__":
    main()
