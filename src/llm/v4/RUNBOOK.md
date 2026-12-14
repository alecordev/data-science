# Runbook: step by step (v4, GPU)

Run every command from `src/llm/v4/`, in this order. v4 is v3 (v2 plus retrieval) with a modern model (RoPE, RMSNorm,
SwiGLU, grouped-query attention, 1024-token context), cleaner web data and an answer-quality evaluation. On CUDA the
`gpu_large` preset (~37M parameters) is picked automatically. The full run is expected to take hours (the speed was not
measured on a real GPU). v4 has never been trained: the model code was checked for shapes and causality only.
Steps 8 and 9 need no GPU and no trained model, and can be done at any time.

## 1. Set up (once per machine)

```bash
cd src/llm/v4
uv sync
uv run python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```
The second command must print `True` and a CUDA version. If it prints `False`, stop and fix the install first
(see Troubleshooting below): `train.py` refuses to run without a GPU.

## 2. Get the data (needs network)

```bash
uv run python download_web.py           # ~1.5 GB FineWeb-Edu + ~0.5 GB Wikipedia -> ../data/web/ (git-ignored)
uv run python download_reference.py     # optional: ~50 Gutenberg books -> ../data/raw_docs/ (skips existing)
```
Data downloaded earlier for v2 or v3 is reused if its budget is at least this large; a larger budget replaces the shared
`../data/web/` files, so v2 and v3 would also read the bigger set if you retrain them. For a small test first:
`uv run python download_web.py --fineweb-mb 100 --wiki-mb 50`.

## 3. Preprocess (about 1 GB of disk for the token files)

```bash
uv run python preprocessing.py          # tokenizer + token files; prints how many web documents were filtered out
```

## 4. Train the base model

```bash
uv run python train.py --stage base     # -> artifacts/base/ (best validation checkpoint)
```
It prints the tokens per step and how many epochs the step count covers (about 2 with the default data). Out of GPU
memory? Use `--batch-size 4 --grad-accum 8`: same effective batch, less memory. Memory use at a 1024-token context was
not measured.

## 5. Check the base model

```bash
uv run python evaluate.py --model base
uv run python inference.py --model base --prompt "The French Revolution began in 1789 when"
```

## 6. Make the chat data and train the chat model

```bash
uv run python make_sft.py               # Dolly + SmolTalk + curated chats + retrieval-format examples -> sft/
uv run python train.py --stage chat     # starts from artifacts/base/ -> artifacts/chat/
uv run python evaluate.py --model chat
```

## 7. Score the answers (the main v4 check)

```bash
uv run python eval_chat.py --show       # ~100 fixed prompts, greedy decoding; prints pass rates and the failures
```
Score v3 with the same prompts to see whether v4 is better (needs v3's trained chat model and its own environment):
```bash
uv run --project ../v3 python eval_chat.py --code ../v3 --show
```
Compare the `ALL unseen` lines first: prompts also present in `../data/curated_chat/` may have been memorised. Replies
and reasons are saved in `eval_results/<name>.json`. The pass rules are crude; read the failing replies.

## 8. Build the retrieval index (no GPU, no network for the default embedder)

```bash
uv run python rag_prep.py               # ../data/synthetic_docs -> rag/chunks.jsonl
uv run python rag_index.py              # embeds them -> rag/rag.sqlite (git-ignored, reproducible)
```
Better paraphrase matching (downloads ~90 MB): `uv run --extra rag python rag_index.py --embedder minilm`.
To use the model from `../embedding_model/` once it is trained: `uv run python rag_index.py --embedder own`.

## 9. Check retrieval on its own

```bash
uv run python rag_eval.py --show        # recall@1/3/5 and MRR on 53 questions with a known article
uv run python rag_search.py "How do vaccines train the immune system?" -k 3
```

## 10. Final interactive test

```bash
uv run python inference.py --rag --show-prompt
```
Type a message after `you>` and press Enter. An empty line (or Ctrl-D) quits. For each question you see the prompt
sent to the model, the reply, and a `sources:` line. Try:
- `What is the Socratic method?` and `How do solar panels produce electricity?` (passages used, sources listed)
- `Hello!` and `Tell me a joke.` (no related passage: `sources: none`)
- A conversation of several turns: the context is 1024 tokens, and the oldest turns are dropped first when it fills.

Compare with `uv run python inference.py --model chat` (no retrieval) on the same questions.

---

## Reference: options, other workflows, troubleshooting

All commands run from `src/llm/v4/`. Prefix with `uv run` (or activate `.venv`). Device and preset are picked automatically: CUDA gets the `gpu_large` preset (~37M parameters, 1024-token context). `train.py` refuses to run without a GPU.

## First-time setup
Use once per machine.
```bash
uv sync   # Windows gets the CUDA 13.0 wheel (pyproject.toml); Linux gets PyPI's CUDA wheel; no GPU: runs on CPU
# Driver too old for CUDA 13 (Windows) or the default wheel (Linux)? Install a matching one:
uv pip install --torch-backend cu126 torch
python -c "import torch; print(torch.cuda.is_available())"   # check the GPU is visible
```

## Get data
Use when `../data/web/` is empty or you want a different amount of text. Needs network access.
```bash
python download_web.py                                  # ~1.5 GB FineWeb-Edu + ~0.5 GB Wikipedia (about 500M tokens)
python download_web.py --fineweb-mb 100 --wiki-mb 50    # a small sample for testing
python download_web.py --only wikipedia --wiki-mb 600   # change one source; others are skipped
python download_web.py --force                          # download again even if the manifest is large enough
python download_reference.py                            # optional ~50 Gutenberg books -> ../data/raw_docs/ (skips existing)
```
The downloads are shuffled with a fixed seed, so the same budget gives the same documents.
`../data/synthetic_docs/` (AI-written articles and book chapters, tracked) is read automatically.
Your own text: add `.txt`, `.md` or `.html` files to `../data/raw_docs/`.

## Preprocess
Use after any change to the data in `../data/`. Retrains the tokenizer, so **retrain the models afterwards**.
Reads about 2 GB of text (not timed) and needs about 1 GB of disk for the token files. Prints how many web documents were dropped (too short, mostly not prose, exact duplicates).
```bash
python preprocessing.py    # ../data/* -> artifacts/tokenizer + artifacts/tokens (prints tokens per source)
```

## Train the base model (text prediction)
Use first. The chat stage needs it.
```bash
python train.py --stage base                      # preset chosen automatically
python train.py --stage base --steps 10000 --lr 3e-4    # override preset settings
python train.py --stage base --batch-size 8 --grad-accum 8   # out of GPU memory: smaller micro-batch, same effective batch
python train.py --stage base --preset gpu                # the 16M-parameter preset
```
Output: `artifacts/base/` (best validation checkpoint, saved whenever it improves).

## Create chat data
Use after `preprocessing.py` (it needs the tokenizer) and before the chat stage. Needs network access.
```bash
python make_sft.py                         # Dolly + SmolTalk (~30k examples) -> sft/train.jsonl and sft/val.jsonl
python make_sft.py --max-per-source 5000   # fewer examples per source
python make_sft.py --sources dolly everyday rewrite --max-tokens 256   # choose sources; match the preset's context length
```
Examples longer than `--max-tokens` are skipped. Use 1024 with `gpu_large` (the default), 256 with `gpu`.
Hand-written conversations in `../data/curated_chat/*.chat` are included automatically (repeated `--curated-repeat` times, default 3; about 5% held out for validation). Blocks start with `###`; turns start with `U:` and `A:`; a bad block stops the script with its file and block number.
Add your own conversations as extra `sft/*.jsonl` files (`val.jsonl` is reserved for validation):
`{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`

## Train the chat model
Use after the base model exists and `sft/` has data. Starts from `artifacts/base/`.
```bash
python train.py --stage chat
python train.py --stage chat --steps 5000 --lr 3e-5   # more steps or a lower rate
```
Output: `artifacts/chat/`.

## Evaluate
Use after training to check quality, or to compare runs.
```bash
python evaluate.py --model base   # validation loss, perplexity, bits/token, sample continuations
python evaluate.py --model chat   # the same, plus chat validation loss and sample replies
```
Lower loss is better, and loss is only comparable between models with the same tokenizer.
Each artifact's `config.json` also holds the best loss and the loss history.

## Use the models
```bash
python inference.py --model base --prompt "The French Revolution began in 1789 when"   # continue text
python inference.py --model base                                              # interactive completion
python inference.py --model chat                                              # interactive chat, empty line quits
python inference.py --model chat --prompt "Explain what a black hole is." --seed 1          # one reply
python inference.py --model chat --temperature 0 --max-new-tokens 80          # deterministic, shorter
```
Sampling flags: `--temperature` (0 is greedy), `--top-k`, `--top-p`.

## Move models between machines
Use to train on the GPU box and run elsewhere. Each folder is self-contained (weights, config, tokenizer).
```bash
scp -r user@gpu-box:path/to/src/llm/v4/artifacts/base  artifacts/
scp -r user@gpu-box:path/to/src/llm/v4/artifacts/chat  artifacts/
```

## Typical sequences
| Goal | Commands |
|---|---|
| Full run from scratch | `uv sync` → `download_web.py` → `preprocessing.py` → `train.py --stage base` → `make_sft.py` → `train.py --stage chat` → `evaluate.py` |
| Check the code on the GPU first (minutes) | `download_web.py --fineweb-mb 20 --wiki-mb 10` → `preprocessing.py` → `train.py --stage base --steps 50` → `make_sft.py --max-per-source 300` → `train.py --stage chat --steps 20` |
| More or different text | edit `../data/` → `preprocessing.py` → retrain base → `make_sft.py` → retrain chat |
| Better chat only | edit `sft/*.jsonl` or rerun `make_sft.py` → `train.py --stage chat` (base unchanged) |

## Troubleshooting
| Symptom | Likely cause and fix |
|---|---|
| `No model in artifacts/...` | That stage has not been trained yet. Train it first. |
| `Missing sft data` | Run `make_sft.py` or add `sft/*.jsonl` and `sft/val.jsonl`. |
| `FileNotFoundError` for `meta.json` or `train.bin` | Run `preprocessing.py`. |
| CUDA out of memory | Lower `--batch-size` and raise `--grad-accum` to keep the effective batch (for example 8 and 8), or use `--preset gpu`. |
| `torch.cuda.is_available()` is False | Driver or wheel mismatch: see first-time setup. On Windows check `uv run python -c "import torch;print(torch.__version__, torch.version.cuda)"`: it must say `+cu130`, not `+cpu`. If not, `uv sync --reinstall-package torch`. `train.py` stops with "No GPU found" until this is fixed. |
| Loss is `nan` on an older GPU | fp16 with a gradient scaler is used on cards without bfloat16; try a lower `--lr` (for example 3e-4) first. |
| Validation loss rises while training loss falls | Overfitting. The best checkpoint is kept automatically; use fewer steps, more text or more dropout (`config.py`). |
| Chat answers are gibberish or off-topic | Expected for a small model on a small corpus. More text and a bigger model help most; check the base model first with `evaluate.py --model base`. |
| Changed `../data/` but results look the same | `preprocessing.py` was not rerun, or the models were not retrained. |

## Retrieval (RAG)
Use after the chat model is trained, or any time to inspect retrieval. Steps 1 to 3 need no GPU or torch run.
```bash
python rag_prep.py                       # documents -> rag/chunks.jsonl (default: ../data/synthetic_docs)
python rag_prep.py --source ../data/raw_docs --source ../data/synthetic_docs   # choose other folders
python rag_index.py                      # embed -> rag/rag.sqlite (hash embedder: no download, reproducible)
uv run --extra rag python rag_index.py --embedder minilm   # sentence embeddings (downloads ~90 MB)
python rag_search.py "How do vaccines work?" -k 3   # look at the passages found
python rag_eval.py --show                # recall@k and MRR on rag_eval.jsonl; lists misses
python make_sft.py && python train.py --stage chat   # chat data now includes the retrieval format
python inference.py --rag                # interactive; add --show-prompt to see what the model receives
python inference.py --rag --prompt "What is the Socratic method?" --temperature 0
```
Rebuild the index after any change to the documents (steps 1 and 2 again). To check reproducibility, run both
steps twice and compare `sha256sum rag/chunks.jsonl rag/rag.sqlite`. `--rag` needs the `gpu` or `gpu_large`
preset: the `cpu` context (128 tokens) cannot hold a passage.
