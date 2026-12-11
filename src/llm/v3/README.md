# llm/v3: v2 plus simple retrieval (RAG) from a local SQLite vector store

v3 is v2 (below) plus a simple retrieval-augmented chat (RAG): passages are cut from documents, embedded, stored with
their vectors in a SQLite file, and the best ones are shown to the chat model with each question. See
[Retrieval (RAG)](#retrieval-rag). v1 and v2 are unchanged; v3 is an independent copy of v2's code, so models and
tokens do not mix between versions. All three read the shared text in `../data/`.

The v2 changes from v1:

| Change from v1 | Why |
|---|---|
| `download_web.py`: streams FineWeb-Edu and Wikipedia into `../data/web/` | v1 had ~10M tokens of 19th-century books, far too little and the wrong register. Default budget is ~900 MB of text, about 225M tokens |
| `preprocessing.py` streams documents and writes token files in batches | Scales to hundreds of millions of tokens without loading them into memory |
| Validation documents chosen by a hash of the document id (2%) | Stable when sources are added; validation mixes all sources |
| Vocabulary 16384 (was 4096) | More text supports a larger vocabulary, so fewer tokens per document |
| `gpu_large` preset: 10 layers, 8 heads, width 512, context 512, ~40M parameters, gradient accumulation | About 20 tokens per parameter is the compute-optimal target, so a bigger model needs this much data |
| `make_sft.py` loads public instruction sets (Dolly, SmolTalk) | v1 had ~700 templated examples; this gives tens of thousands of varied, multi-turn ones |
| `evaluate_tokens` samples validation windows across the whole stream | The validation file mixes sources, so the first windows alone are not representative |

## Setup and pipeline

```bash
cd src/llm/v3
uv sync                                # Windows: CUDA torch (see pyproject.toml); Linux: PyPI; runs on CPU too
uv run python download_web.py          # FineWeb-Edu + Wikipedia -> ../data/web/ (git-ignored), needs network
uv run python download_reference.py    # optional: Gutenberg books -> ../data/raw_docs/ (skipped if v1 already fetched them)
uv run python preprocessing.py         # tokenizer + artifacts/tokens/ (train.bin, val.bin, meta.json)
uv run python train.py --stage base    # -> artifacts/base/
uv run python make_sft.py              # instruction data -> sft/train.jsonl, sft/val.jsonl
uv run python train.py --stage chat    # -> artifacts/chat/
uv run python evaluate.py --model base
uv run python inference.py --model chat

# retrieval (independent of training; the first two steps need no GPU and no network)
uv run python rag_prep.py              # documents -> rag/chunks.jsonl
uv run python rag_index.py             # chunks -> rag/rag.sqlite (git-ignored)
uv run python rag_eval.py              # does retrieval find the right article?
uv run python inference.py --rag       # chat that looks things up
```

`RUNBOOK.md` lists every command and when to use it.

## Folders

```
../data/raw_docs/        Gutenberg books (git-ignored)          ../data/synthetic_docs/   AI-written articles and book chapters (tracked)
../data/curated_chat/     hand-written chat examples, .chat (tracked)
../data/web/             fineweb_edu/, wikipedia/ jsonl shards + manifest.json (git-ignored)
sft/                     chat examples, JSONL (git-ignored: regenerate with make_sft.py)
rag/                     chunks.jsonl and rag.sqlite (git-ignored: regenerate with rag_prep.py, rag_index.py)
artifacts/               tokenizer/, tokens/, base/, chat/ (git-ignored)
```

`../data/web/manifest.json` records the dataset, config, seed, document and character counts of each download,
and is copied into `artifacts/tokens/meta.json`, so a run can be traced back to its data.

## Presets

| | cpu | gpu | gpu_large (auto on CUDA) |
|---|---|---|---|
| Layers / heads / width | 4 / 4 / 128 | 6 / 6 / 384 | 10 / 8 / 512 |
| Context length | 128 | 256 | 512 |
| Parameters (vocab 16384) | 2.9M | 17.0M | 40.2M |
| Base steps | 1500 | 6000 | 20000 |
| Sequences per step (micro-batch x accumulation) | 32 x 1 | 64 x 1 | 16 x 4 |
| Tokens per step | 4k | 16k | 33k |
| Tokens seen in total | 6M | 98M | 655M (about 3 epochs of 225M) |

Override with `--preset`, `--steps`, `--lr`, `--batch-size`, `--grad-accum`, `--device`. If `gpu_large` runs out of
memory on an 11 GB card, lower the micro-batch and raise the accumulation, for example
`--batch-size 8 --grad-accum 8`: the effective batch stays 64 sequences. On a card without bfloat16 (RTX 2080 Ti)
training uses fp16 with a gradient scaler. The full run is expected to take hours; the speed in tok/s is printed at
every evaluation, and the time is steps x tokens per step / tok/s. The parameter counts above were computed; the
speed and memory use were not measured, because no GPU was available while writing this.

## Reading the results

- `train.py` prints the number of epochs the run covers. Much more than about 4 epochs on the same tokens leads to
  memorisation: watch for validation loss rising while training loss falls. The best checkpoint is saved anyway.
- Loss is only comparable between runs that share a tokenizer (the same `preprocessing.py` output). v1 and v2 losses
  are not comparable (different vocabulary and data).
- The chat model can only be as good as the base model. Expect fluent-looking but often wrong answers from 40M
  parameters; facts need retrieval (RAG), which is still deferred.

## Retrieval (RAG)

A 40M-parameter model remembers few facts, but it can learn to answer from a passage placed in front of it.
So each question is first searched in a local index, and the best passages are put in the prompt.

| Step | Script | Reads | Writes | Needs |
|---|---|---|---|---|
| 1 Prepare | `rag_prep.py` | `../data/synthetic_docs/*.md` (or `--source DIR`, repeatable) | `rag/chunks.jsonl` | nothing |
| 2 Index | `rag_index.py` | `rag/chunks.jsonl` | `rag/rag.sqlite` | nothing (`hash`) or `uv sync --extra rag` (`minilm`) |
| 3 Try | `rag_search.py "question"`, `rag_eval.py` | `rag/rag.sqlite` | | |
| 4 Chat | `inference.py --rag` | the index and `artifacts/chat/` | | the trained chat model |

- **Preparation is separate from vectorisation.** Step 1 cuts each document at paragraph and sentence boundaries into
  passages of at most 110 words (about 150 tokens), keeping title and section. It uses no model, so you can inspect
  and change `chunks.jsonl` before embedding it.
- **Store:** one SQLite file with a `chunks` table (id, document, title, section, text, vector as a float32 BLOB) and a
  `meta` table (embedder, its settings, number of passages, SHA-256 of `chunks.jsonl`). Search is a brute-force cosine
  product over all vectors, which is instant for a few thousand passages. The file is git-ignored.
- **Embedders:** `hash` (default) is TF-IDF over the corpus vocabulary, compressed to 1024 dimensions by a fixed random
  projection: no download, and the same bytes on every machine. `minilm` is `all-MiniLM-L6-v2` (384 dimensions): better
  at paraphrases, needs the `rag` extra and a ~90 MB download, and its vectors can differ in the last decimals between
  machines. The index records which embedder built it, and search uses the same one automatically.
- **Reproducible:** `rag_prep.py` and `rag_index.py --embedder hash` give identical files from the same documents.
  Check with `sha256sum rag/chunks.jsonl rag/rag.sqlite` after a second run; `meta` shows what an index was built from.
- **Measured retrieval quality** (`rag_eval.py`: 53 questions written in words different from the article titles, one
  expected article each; the two embedders were each tried once on the 2,511 passages of the 142 synthetic articles present at the time):

  | embedder | recall@1 | recall@3 | recall@5 | MRR |
  |---|---|---|---|---|
  | hash | 0.92 | 0.96 | 0.98 | 0.95 |
  | minilm | 0.98 | 1.00 | 1.00 | 0.99 |

  The questions were written with the articles in view, so treat these as an upper-bound sanity check, not a benchmark.
- **When nothing is relevant:** a passage is used only if its cosine score reaches a threshold (`hash` 0.25, `minilm`
  0.45, in `rag.py`; override with `--min-score`). Small talk and general questions then go to the model unchanged.
  The thresholds were set from about a dozen off-topic probes, so a few borderline questions will go either way.
- **The prompt** (`rag.py`): an instruction to answer only from the text, the numbered passages, then `Question: ...`.
  `make_sft.py` writes training examples in exactly this format (source `rag`: Dolly questions with a passage, with a
  distractor passage, and unanswerable ones whose answer is "The text does not say.", plus 32 hand-written examples
  in `rag_examples.py`). **The chat model must be trained on this data**; a v2 chat model has never seen the format.
- **Context budget:** the passages are dropped, or the last one shortened, so that the reply still fits. The `cpu`
  preset (context 128) has no room for passages; use `gpu` (256) or `gpu_large` (512). Defaults: two passages.
- **Sources are printed** under each reply (`sources: id (score)`), so you can check an answer against the passage.
- **Not done:** the answers' faithfulness to the passages has not been measured, and the full chat model has not been
  trained on this data yet. Retrieval itself is tested; the generation side is a design that still needs a training run.
