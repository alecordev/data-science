# llm/v4: v3 with a modern model, cleaner data and an answer-quality evaluation

v4 is an independent copy of v3 (v2 plus retrieval) with three kinds of change. v1 to v3 stay as they were. The reasons
and trade-offs for every version are in [`../DESIGN.md`](../DESIGN.md). **v4 has not been trained**: the model was
checked for output shapes, causality and the RoPE relative-position property on a CPU (forward passes only), and the
evaluation script was run end to end on an untrained model. There are no quality results yet.

| Change from v3 | Why |
|---|---|
| Rotary position embeddings (RoPE) in place of learned absolute positions | Positions enter as rotations of queries and keys, so attention depends on relative distance; no position table to train; a better base for longer context |
| RMSNorm in place of LayerNorm, and no bias terms | Fewer operations and parameters, same quality in practice, what current open models use |
| SwiGLU feed-forward in place of a GELU block | A gated feed-forward layer, consistently a little better at equal parameters |
| Grouped-query attention (`n_kv_head`; 8 query heads share 2 key/value heads in `gpu_large`) | Smaller key/value tensors and fewer parameters; matters for the cache at long contexts, so it is mainly a design exercise at this size |
| Context 1024 in `gpu_large` (was 512), 30,000 steps of 32k tokens | Room for several retrieved passages plus a conversation; about 1B tokens seen, about 2 epochs of the default 500M-token data |
| `download_web.py` defaults raised to ~1.5 GB FineWeb-Edu + ~0.5 GB Wikipedia (about 500M tokens) | A 37M-parameter model should see on the order of 20 tokens per parameter or more; v3's 225M tokens were repeated about 3 times |
| `preprocessing.py` drops web pages that are mostly not prose and exact duplicates | Menus, tables and repeated pages waste tokens and teach repetition. Near-duplicates are not detected |
| `eval_chat.py` and `eval_prompts.jsonl`: ~100 fixed prompts, greedy decoding, automatic pass/fail rules | Validation loss does not measure whether the model follows instructions or stays faithful to a passage. The same script can score v3 for a like-for-like comparison |
| `train.py` refuses to run without a GPU | Training is only done on the GPU machine |

Unchanged from v3: the tokenizer (BPE, 16,384), the training loop, the chat format, the data sources, the curated chats
and the retrieval pipeline.

## Setup and pipeline

```bash
cd src/llm/v4
uv sync                                # Windows: CUDA torch (see pyproject.toml); Linux: PyPI; runs on CPU too
uv run python download_web.py          # FineWeb-Edu + Wikipedia -> ../data/web/ (git-ignored), needs network
uv run python download_reference.py    # optional: Gutenberg books -> ../data/raw_docs/ (skipped if v1 already fetched them)
uv run python preprocessing.py         # tokenizer + artifacts/tokens/ (train.bin, val.bin, meta.json)
uv run python train.py --stage base    # -> artifacts/base/
uv run python make_sft.py              # instruction data -> sft/train.jsonl, sft/val.jsonl
uv run python train.py --stage chat    # -> artifacts/chat/
uv run python evaluate.py --model base
uv run python eval_chat.py --show      # ~100 prompts with pass/fail rules (answer quality, not just loss)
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
eval_prompts.jsonl       the prompts and pass rules used by eval_chat.py; eval_results/ holds its output (git-ignored)
```

`../data/web/manifest.json` records the dataset, config, seed, document and character counts of each download,
and is copied into `artifacts/tokens/meta.json`, so a run can be traced back to its data.

## Presets

| | cpu (reference only) | gpu | gpu_large (auto on CUDA) |
|---|---|---|---|
| Layers / query heads / key-value heads / width | 4 / 4 / 2 / 128 | 6 / 6 / 3 / 384 | 10 / 8 / 2 / 512 |
| Context length | 128 | 256 | 1024 |
| Parameters (vocab 16384, computed) | 2.9M | 16.0M | 36.6M |
| Base steps | 1500 | 6000 | 30000 |
| Sequences per step (micro-batch x accumulation) | 32 x 1 | 64 x 1 | 8 x 4 |
| Tokens per step | 4k | 16k | 33k |
| Tokens seen in total | 6M | 98M | 983M (about 2 epochs of 500M) |

The `cpu` preset exists so the code can be read and checked; `train.py` will not train with it. Override with `--preset`,
`--steps`, `--lr`, `--batch-size`, `--grad-accum`, `--device`. The parameter counts were computed from the code; speed and
memory use were not measured, because no GPU was available while writing this. On a card without bfloat16 (RTX 2080 Ti)
training uses fp16 with a gradient scaler. If `gpu_large` runs out of memory, lower the micro-batch and raise the
accumulation, for example `--batch-size 4 --grad-accum 8`.

## Reading the results

- `train.py` prints the number of epochs the run covers. Much more than about 4 epochs on the same tokens leads to
  memorisation: watch for validation loss rising while training loss falls. The best checkpoint is saved anyway.
- Loss is only comparable between runs that share a tokenizer and data. v4 and v3 use the same tokenizer recipe but
  different text (v4 filters and has more), so compare them with `eval_chat.py`, not with loss.
- `eval_chat.py` reports a pass rate per category and for prompts not seen in the curated chats. Treat a difference of
  a few prompts as noise (101 prompts, one greedy run each).

## Retrieval (RAG)

A 37M-parameter model remembers few facts, but it can learn to answer from a passage placed in front of it.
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
  preset (context 128) has no room for passages; use `gpu` (256) or `gpu_large` (1024). Defaults: two passages.
- **Sources are printed** under each reply (`sources: id (score)`), so you can check an answer against the passage.
- **Faithfulness** is what `eval_chat.py` measures with its `grounded` and `unanswerable` prompts; retrieval itself
  is tested by `rag_eval.py`. No v4 chat model has been trained yet, so there are no generation results.
