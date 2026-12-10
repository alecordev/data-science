"""Data preparation: raw_docs/ -> docs/ -> tokenizer -> token streams, plus chat encoding.

Run `python preprocessing.py` once before training the base model.
"""
import argparse
import hashlib
import html
import json
import random
import re
from html.parser import HTMLParser

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

from config import (RAW_DOCS, SYNTHETIC_DOCS, DOCS, TOKENIZER_DIR, TOKENS_DIR, SPECIAL_TOKENS, EOT, USER,
                    ASSISTANT, VOCAB_SIZE, VAL_FRACTION, SEED)

MIN_CHARS = 2000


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


def build_docs() -> list:
    DOCS.mkdir(parents=True, exist_ok=True)
    seen, written = set(), []
    sources = [p for d in (RAW_DOCS, SYNTHETIC_DOCS) if d.exists() for p in sorted(d.iterdir())]
    for path in sources:
        if path.suffix.lower() not in (".txt", ".md", ".html", ".htm"):
            continue
        text = clean(path.read_text(encoding="utf-8", errors="replace"), path.suffix.lower())
        digest = hashlib.md5(text.encode()).hexdigest()
        if len(text) < MIN_CHARS or digest in seen:
            print(f"skipped {path.name} (too short or duplicate)")
            continue
        seen.add(digest)
        out = DOCS / (path.stem + (".md" if path.suffix.lower() == ".md" else ".txt"))
        out.write_text(text, encoding="utf-8")
        written.append(out)
    print(f"{len(written)} docs written to {DOCS}")
    return written


# ---------- 2. tokenizer ----------
def train_tokenizer(texts: list) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer)
    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    tok.save(str(TOKENIZER_DIR / "tokenizer.json"))
    return tok


def load_tokenizer(path=None) -> Tokenizer:
    return Tokenizer.from_file(str(path or TOKENIZER_DIR / "tokenizer.json"))


# ---------- 3. docs -> token streams ----------
def split_docs(files: list):
    """Hold out whole documents for validation. With a single document, split its text."""
    files = sorted(files)
    texts = {f.name: f.read_text(encoding="utf-8") for f in files}
    if len(files) == 1:
        t = texts[files[0].name]
        cut = int(len(t) * (1 - VAL_FRACTION))
        return {"train": [t[:cut]], "val": [t[cut:]]}, {"train": [files[0].name], "val": []}
    random.Random(SEED).shuffle(files)
    n_val = max(1, round(len(files) * VAL_FRACTION))
    val, train = files[:n_val], files[n_val:]
    return ({"train": [texts[f.name] for f in train], "val": [texts[f.name] for f in val]},
            {"train": [f.name for f in train], "val": [f.name for f in val]})


def build_tokens(files: list) -> None:
    splits, names = split_docs(files)
    tok = train_tokenizer(splits["train"])  # vocabulary from training docs only
    eot = tok.token_to_id(EOT)
    TOKENS_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"vocab_size": tok.get_vocab_size(), "docs": names}
    for split, texts in splits.items():
        ids = []
        for t in texts:
            ids += tok.encode(t).ids + [eot]
        np.array(ids, dtype=np.uint16).tofile(TOKENS_DIR / f"{split}.bin")
        meta[f"{split}_tokens"] = len(ids)
    (TOKENS_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"vocab {meta['vocab_size']}, train tokens {meta['train_tokens']:,}, "
          f"val tokens {meta['val_tokens']:,} (val docs: {names['val']})")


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
    files = build_docs()
    if not files:
        raise SystemExit("No usable files in raw_docs/. Run download_reference.py or add your own.")
    build_tokens(files)


if __name__ == "__main__":
    main()
