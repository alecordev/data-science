# llm/v1: a minimal GPT trained from scratch

> A newer iteration with more data, a larger model and instruction tuning is in `../v2/`. This version is kept as is.

Two models from one codebase, runs on CPU or CUDA (picked automatically):

1. **base** (`artifacts/base/`): predicts the next token. Continues text, does not follow instructions.
2. **chat** (`artifacts/chat/`): the base model fine-tuned on prompt/response examples, so it answers in a conversation.

## Setup

```bash
cd src/llm/v1
uv sync                      # Windows: CUDA 13.0 torch from the PyTorch index; Linux: PyPI (CUDA build); macOS: CPU/MPS. All run on CPU too
# if your NVIDIA driver is too old for the default wheel, pick a matching one, e.g.:
# uv pip install --torch-backend cu126 torch
```

## Pipeline

```bash
uv run python download_reference.py   # ~50 public-domain books from Project Gutenberg -> ../data/raw_docs/ (~40 MB)
uv run python preprocessing.py        # ../data/raw_docs/ -> docs/ (clean text) -> tokenizer + token streams
uv run python train.py --stage base   # -> artifacts/base/
uv run python make_sft.py             # starter chat data -> sft/
uv run python train.py --stage chat   # -> artifacts/chat/
uv run python evaluate.py --model base
uv run python evaluate.py --model chat
uv run python inference.py --model base --prompt "It was a dark and stormy night"
uv run python inference.py --model chat
```

Use your own text instead: put `.txt`, `.md` or `.html` files in `../data/raw_docs/` and run `preprocessing.py`
(PDFs are not supported; convert them to text first).

`preprocessing.py` reads both `../data/raw_docs/` and `../data/synthetic_docs/`. The latter holds 100 short articles and 70 book chapters (five books) written by Claude
(about 59,000 words: history, technology, psychology, philosophy, geography, science; filenames end in `-ai-generated.md`).
They add modern vocabulary and encyclopaedic prose to the 19th-century books, but they are only about 4% of the tokens, and
they were not fact-checked line by line. Delete the folder, or add more files, and rerun `preprocessing.py` to change the mix.

## Files

| File | Purpose |
|---|---|
| `config.py` | Paths, special tokens, CPU and GPU presets, device and mixed-precision selection |
| `model.py` | Decoder-only transformer (causal attention, tied embeddings) |
| `preprocessing.py` | raw_docs to docs, BPE tokenizer (4096 tokens), train/val split by document, chat encoding |
| `train.py` | `--stage base` or `--stage chat`. AdamW, warm-up + cosine decay, clipping, mixed precision, best-checkpoint saving |
| `evaluate.py` | Validation loss, perplexity, bits/token, sample generations |
| `postprocessing.py` | Save/load artifacts, sampling (temperature, top-k, top-p), decoding, chat replies |
| `inference.py` | Text completion or interactive chat |
| `download_reference.py`, `make_sft.py` | Reference data and starter chat examples |

## Folders

```
../data/raw_docs/    input files (ignored by git)          docs/        cleaned text (ignored)
../data/synthetic_docs/  170 AI-written markdown files (tracked)
sft/         chat examples, JSONL (tracked)        artifacts/   everything produced by training (ignored)
artifacts/tokenizer/   tokenizer.json              artifacts/tokens/   train.bin, val.bin, meta.json
artifacts/base/ , artifacts/chat/   model.pt, config.json (architecture, metrics, loss history), tokenizer.json
```

Each model folder is self-contained: copy it to another machine and `inference.py` works there.
Train on the GPU machine, then copy `artifacts/base` and `artifacts/chat` back.

## Presets

| | cpu | gpu (used when CUDA is available) |
|---|---|---|
| Layers / heads / width | 4 / 4 / 128 | 6 / 6 / 384 |
| Context length | 128 | 256 |
| Parameters | 1.3M | about 11M |
| Base steps, batch | 1500, 32 | 6000, 64 |

Override with `--preset`, `--steps`, `--lr`, `--batch-size`, `--device`. On older cards such as the RTX 2080 Ti
(no bfloat16) training uses fp16 with a gradient scaler; on Ampere or newer it uses bfloat16.

## Your own chat data

Add any `sft/*.jsonl` file with one conversation per line (`val.jsonl` is reserved for validation):

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Training format is `<|user|>text<|assistant|>reply<|endoftext|>`, with loss on replies only.

## What to expect

The corpus is about 10M training tokens of 19th-century literature. A model of this size learns
spelling, grammar and the style of the books, and can produce plausible but meaningless prose.
It does not reason and its answers are unreliable beyond the templated question types in the starter data
(authors of the books, a few greetings, passage continuation). A large, general conversational model needs
orders of magnitude more data and compute. If validation loss starts rising while training loss falls, the
model is overfitting: the best checkpoint is kept automatically.

## Later: retrieval (RAG)

Not included. A vector store (for example Postgres with pgvector) would hold embeddings of document chunks and
put the relevant ones into the chat prompt at question time. It does not change the model weights, so it
can be added beside this code without touching training.
