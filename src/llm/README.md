# llm: small language models built from scratch

Everything here is written to be read and run end to end: tokenizer, GPT, training loop, chat fine-tuning, retrieval
and a sentence-embedding model. Nothing uses pretrained weights, apart from the optional `minilm` embedder in `v3`.

## Map

| Folder | What it is | Start with |
|---|---|---|
| `v1/` | Minimal GPT. About 12M parameters, ~10M tokens of public-domain books, templated chat data. Kept as is | `v1/RUNBOOK.md` |
| `v2/` | v1 plus web-scale text (FineWeb-Edu, Wikipedia), a ~40M-parameter `gpu_large` preset, public instruction data (Dolly, SmolTalk) and hand-written chats | `v2/RUNBOOK.md` |
| `v3/` | v2 plus simple retrieval (RAG): documents, chunks, vectors in SQLite, top passages shown to the chat model | `v3/RUNBOOK.md` |
| `v4/` | v3 with a modern model (RoPE, RMSNorm, SwiGLU, grouped-query attention, 1024-token context), filtered web data and `eval_chat.py`, a 101-prompt answer-quality check. Not trained yet | `v4/RUNBOOK.md` |
| `embedding_model/` | Our own sentence-embedding model, trained with contrastive learning on the same text. Plugs into `v3` as the `own` embedder. GPU only | `embedding_model/README.md` |
| `data/` | Text shared by all of the above (see below) | |

`v1` to `v4` are independent uv projects. Each has its own `pyproject.toml`, `uv.lock`, code copy, and
git-ignored `artifacts/`, so models and token files never mix between versions. `embedding_model` is a separate
project too, not another LLM version. Run commands from inside the folder you are using.

## How the pipeline works

Every version follows the same two stages:

1. **Base model** (`preprocessing.py`, `train.py --stage base`): train a BPE tokenizer, turn the text into one token
   stream, and train a GPT to predict the next token. The result continues text but does not follow instructions.
2. **Chat model** (`make_sft.py`, `train.py --stage chat`): fine-tune the base model on conversations written as
   `<|user|> ... <|assistant|> ... <|endoftext|>`, with the loss counted only on the assistant's tokens.

Both stages train for a fixed number of steps set by the preset, with warmup and a cosine learning-rate decay. They
save the checkpoint with the lowest validation loss. There is no early stopping. `evaluate.py` reports validation
loss and perplexity, and `inference.py` is the interactive test.

Presets pick the size: `cpu` (small, for checking the code), `gpu`, and `gpu_large` (v2 to v4).
**Training is meant for a GPU.** `v4/train.py` and `embedding_model/train.py` refuse to run without one.

### What each version adds

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Base text | Gutenberg books | + FineWeb-Edu, Wikipedia | same as v2 | ~500M tokens, filtered, deduplicated |
| Vocabulary | 4,096 | 16,384 | 16,384 | 16,384 |
| Largest preset | `gpu` (12M) | `gpu_large` (~40M, context 512) | same as v2 | `gpu_large` (~37M, context 1024) |
| Architecture | GPT | same | same | RoPE, RMSNorm, SwiGLU, grouped-query attention |
| Chat data | templated starter set | Dolly, SmolTalk and `data/curated_chat/` | v2 plus RAG-style prompts | same as v3, longer examples allowed |
| Retrieval | no | no | `rag_*.py`, `inference.py --rag` | same as v3 |
| Quality check | validation loss | validation loss | retrieval recall | `eval_chat.py` (scores any version) |

Why each version looks the way it does, with the theory and trade-offs, is in [`DESIGN.md`](DESIGN.md).

### Retrieval in v3

`rag_prep.py` cuts `data/synthetic_docs/` into passages, `rag_index.py` embeds them into a git-ignored
`rag/rag.sqlite`, and `inference.py --rag` finds the closest passages for each question and puts them in the prompt.
`make_sft.py` there adds examples in that same prompt format, including questions the passages cannot answer, so the
model learns to say so. Embedders: `hash` (no download, runs anywhere), `minilm` (pretrained, optional extra) and
`own` (from `embedding_model/`). `rag_eval.py` measures retrieval on 53 questions with a known source article.

## Shared data (`data/`)

| Path | Contents | Tracked? |
|---|---|---|
| `synthetic_docs/` | AI-written markdown: 100 short articles and chapters of five books (`*-ai-generated.md`) | yes |
| `synthetic_books/` | Those books consolidated by `build_book.py`. Not read by the pipelines, to avoid counting text twice | yes |
| `curated_chat/` | About 1,000 hand-written conversations in 14 `.chat` files (`###` starts a block, `U:` and `A:` start turns). Read by `make_sft.py` in v2 and v3 | yes |
| `raw_docs/`, `web/` | Downloaded books and web text | no |

## Quick start (GPU machine)

```bash
cd src/llm/v4        # or v1, v2, v3
uv sync
# then follow RUNBOOK.md step by step; each command is `uv run python ...`
```

## Status and limits

- The four RUNBOOKs give the exact command order, ending in an interactive test.
- v4 has not been trained: its model code was checked for shapes and causality, and `eval_chat.py` was run on an
  untrained model, but there are no quality results and no v3-versus-v4 comparison yet.
- `embedding_model` has no trained checkpoint yet, so `--embedder own` is untested for quality and its relevance
  threshold in `v3/rag.py` is a placeholder until it is trained and calibrated.
- These models are small. Expect fluent-looking but often wrong text, and rely on retrieval for facts.
