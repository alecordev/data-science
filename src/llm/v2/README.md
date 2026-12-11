# llm/v2: from-scratch GPT with web-scale data, a larger preset and instruction tuning

v1 stays as it was (a 10M-token book corpus, ~11M parameters). v2 is an independent copy of the same code
with the changes below. Both read the shared text in `../data/`.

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
cd src/llm/v2
uv sync                                # Windows: CUDA torch (see pyproject.toml); Linux: PyPI; runs on CPU too
uv run python download_web.py          # FineWeb-Edu + Wikipedia -> ../data/web/ (git-ignored), needs network
uv run python download_reference.py    # optional: Gutenberg books -> ../data/raw_docs/ (skipped if v1 already fetched them)
uv run python preprocessing.py         # tokenizer + artifacts/tokens/ (train.bin, val.bin, meta.json)
uv run python train.py --stage base    # -> artifacts/base/
uv run python make_sft.py              # instruction data -> sft/train.jsonl, sft/val.jsonl
uv run python train.py --stage chat    # -> artifacts/chat/
uv run python evaluate.py --model base
uv run python inference.py --model chat
```

`RUNBOOK.md` lists every command and when to use it.

## Folders

```
../data/raw_docs/        Gutenberg books (git-ignored)          ../data/synthetic_docs/   170 AI-written articles and book chapters (tracked)
../data/curated_chat/     hand-written chat examples, .chat (tracked)
../data/web/             fineweb_edu/, wikipedia/ jsonl shards + manifest.json (git-ignored)
sft/                     chat examples, JSONL (git-ignored: regenerate with make_sft.py)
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
