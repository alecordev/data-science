# Runbook: step by step (v3, GPU, with retrieval)

Run every command from `src/llm/v3/`, in this order. v3 is v2 plus retrieval (RAG): the chat model is trained on a
prompt format that includes retrieved passages, and `inference.py --rag` looks them up in a local SQLite index.
On CUDA the `gpu_large` preset (~40M parameters, 512-token context) is picked automatically. The full run is
expected to take hours (the speed was not measured on a real GPU). Steps 7 to 9 are the retrieval part;
7 and 8 need no GPU and no trained model, so they can be done at any time.

## 1. Set up (once per machine)

```bash
cd src/llm/v3
uv sync
uv run python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```
The second command must print `True` and a CUDA version. If it prints `False`, stop and fix the install first
(see Troubleshooting below): the steps that follow assume a GPU. On Windows the version must not say `+cpu`.

## 2. Get the data (needs network)

```bash
uv run python download_web.py           # ~600 MB FineWeb-Edu + ~300 MB Wikipedia -> ../data/web/ (git-ignored)
uv run python download_reference.py     # optional: ~50 Gutenberg books -> ../data/raw_docs/ (skips existing)
```
For a small test sample first: `uv run python download_web.py --fineweb-mb 100 --wiki-mb 50`.
`../data/synthetic_docs/` (tracked) is read automatically, and it is also the text that retrieval searches.

## 3. Preprocess (about 1 GB of disk for the token files)

```bash
uv run python preprocessing.py          # trains the tokenizer, writes artifacts/tokenizer and artifacts/tokens
```

## 4. Train the base model

```bash
uv run python train.py --stage base     # -> artifacts/base/ (best validation checkpoint)
```
Out of GPU memory? Use `--batch-size 8 --grad-accum 8`: same effective batch, less memory.

## 5. Check the base model

```bash
uv run python evaluate.py --model base
uv run python inference.py --model base --prompt "The French Revolution began in 1789 when"
```

## 6. Make the chat data (includes the retrieval prompt format) and train the chat model

```bash
uv run python make_sft.py               # Dolly + SmolTalk + curated chats + retrieval-format examples -> sft/
uv run python train.py --stage chat     # starts from artifacts/base/ -> artifacts/chat/
uv run python evaluate.py --model chat
```
`make_sft.py` needs the tokenizer from step 3 and network access. A v2 chat model cannot be used with `--rag`: it never
saw the format.

## 7. Build the retrieval index (no GPU, no network for the default embedder)

```bash
uv run python rag_prep.py               # ../data/synthetic_docs -> rag/chunks.jsonl (passages of up to 110 words)
uv run python rag_index.py              # embeds them -> rag/rag.sqlite (git-ignored, reproducible)
```
Better paraphrase matching (downloads ~90 MB): `uv run --extra rag python rag_index.py --embedder minilm`
(the `rag` extra installs sentence-transformers; search then uses the same embedder automatically). To use the model from `../embedding_model/` once you have trained it
there: `uv run python rag_index.py --embedder own`. Rebuild the index after any change to the documents.

## 8. Check retrieval on its own

```bash
uv run python rag_eval.py --show        # recall@1/3/5 and MRR on 53 questions with a known article
uv run python rag_search.py "How do vaccines train the immune system?" -k 3
```
The `hash` embedder reached recall@1 of 0.92 and `minilm` 0.98 in the last measurement. If recall is low, fix retrieval
before judging the chat model.

## 9. Final interactive test

```bash
uv run python inference.py --rag --show-prompt
```
Type a message after `you>` and press Enter. An empty line (or Ctrl-D) quits. For each question you see the prompt
sent to the model (passages and question), the reply, and a `sources:` line. Try:
- `What is the Socratic method?` and `How do solar panels produce electricity?` (should use passages, sources listed)
- `What is the capital of Japan?` (may use a passage or not; check what the text says)
- `Hello!` and `Tell me a joke.` (no related passage: `sources: none`, the model answers on its own)

Compare with the same questions without retrieval: `uv run python inference.py --model chat`. The generation side
(answers staying faithful to the passages) has not been measured; judge it from these replies, and look for answers
that ignore the passages or invent details.
`--rag` needs the `gpu_large` or `gpu` preset: a 128-token context cannot hold a passage.

---

## Reference: options, other workflows, troubleshooting

All commands run from `src/llm/v3/`. Prefix with `uv run` (or activate `.venv`). Device and preset are picked automatically: CUDA gets the `gpu_large` preset (~40M parameters), otherwise `cpu`.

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
python download_web.py                                  # ~600 MB FineWeb-Edu + ~300 MB Wikipedia (about 225M tokens)
python download_web.py --fineweb-mb 100 --wiki-mb 50    # a small sample for testing
python download_web.py --only wikipedia --wiki-mb 600   # change one source; others are skipped
python download_web.py --force                          # download again even if the manifest is large enough
python download_reference.py                            # optional ~50 Gutenberg books -> ../data/raw_docs/ (skips existing)
```
The downloads are shuffled with a fixed seed, so the same budget gives the same documents.
`../data/synthetic_docs/` (114 AI-written articles and book chapters, tracked) is read automatically.
Your own text: add `.txt`, `.md` or `.html` files to `../data/raw_docs/`.

## Preprocess
Use after any change to the data in `../data/`. Retrains the tokenizer, so **retrain the models afterwards**.
Takes minutes for ~225M tokens and needs about 1 GB of disk for the token files.
```bash
python preprocessing.py    # ../data/* -> artifacts/tokenizer + artifacts/tokens (prints tokens per source)
```

## Train the base model (text prediction)
Use first. The chat stage needs it.
```bash
python train.py --stage base                      # preset chosen automatically
python train.py --stage base --preset cpu --steps 200   # fast smoke test on any machine
python train.py --stage base --steps 10000 --lr 3e-4    # override preset settings
python train.py --stage base --batch-size 8 --grad-accum 8   # out of GPU memory: smaller micro-batch, same effective batch
python train.py --stage base --preset gpu                # the 17M-parameter preset
```
Output: `artifacts/base/` (best validation checkpoint, saved whenever it improves).

## Create chat data
Use after `preprocessing.py` (it needs the tokenizer) and before the chat stage. Needs network access.
```bash
python make_sft.py                         # Dolly + SmolTalk (~30k examples) -> sft/train.jsonl and sft/val.jsonl
python make_sft.py --max-per-source 5000   # fewer examples per source
python make_sft.py --sources dolly everyday rewrite --max-tokens 256   # choose sources; match the preset's context length
```
Examples longer than `--max-tokens` are skipped. Use 512 with `gpu_large`, 256 with `gpu`, 128 with `cpu`.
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
scp -r user@gpu-box:path/to/src/llm/v3/artifacts/base  artifacts/
scp -r user@gpu-box:path/to/src/llm/v3/artifacts/chat  artifacts/
```

## Typical sequences
| Goal | Commands |
|---|---|
| Full run from scratch | `uv sync` → `download_web.py` → `preprocessing.py` → `train.py --stage base` → `make_sft.py` → `train.py --stage chat` → `evaluate.py` |
| Check the code works (CPU, minutes) | `download_web.py --fineweb-mb 20 --wiki-mb 10` → `preprocessing.py` → `train.py --stage base --preset cpu --steps 50` → `make_sft.py --max-per-source 300 --max-tokens 128` → `train.py --stage chat --preset cpu --steps 20` |
| More or different text | edit `../data/` → `preprocessing.py` → retrain base → `make_sft.py` → retrain chat |
| Better chat only | edit `sft/*.jsonl` or rerun `make_sft.py` → `train.py --stage chat` (base unchanged) |

## Troubleshooting
| Symptom | Likely cause and fix |
|---|---|
| `No model in artifacts/...` | That stage has not been trained yet. Train it first. |
| `Missing sft data` | Run `make_sft.py` or add `sft/*.jsonl` and `sft/val.jsonl`. |
| `FileNotFoundError` for `meta.json` or `train.bin` | Run `preprocessing.py`. |
| CUDA out of memory | Lower `--batch-size` and raise `--grad-accum` to keep the effective batch (for example 8 and 8), or use `--preset gpu`. |
| `torch.cuda.is_available()` is False | Driver or wheel mismatch: see first-time setup. On Windows check `uv run python -c "import torch;print(torch.__version__, torch.version.cuda)"`: it must say `+cu130`, not `+cpu`. If not, `uv sync --reinstall-package torch`. Training still runs on CPU, slowly. |
| Loss is `nan` on an older GPU | Try `--device cpu` for a few steps to compare, and report it. fp16 is used on cards without bfloat16. |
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
