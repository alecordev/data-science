# Runbook

All commands run from `src/llm/v1/`. Prefix with `uv run` (or activate `.venv`). Device and preset are picked automatically: CUDA gets the `gpu` preset, otherwise `cpu`.

## First-time setup
Use once per machine.
```bash
uv sync   # Windows gets the CUDA 13.0 wheel (pyproject.toml); Linux gets PyPI's CUDA wheel; no GPU: runs on CPU
# Driver too old for CUDA 13 (Windows) or the default wheel (Linux)? Install a matching one:
uv pip install --torch-backend cu126 torch
python -c "import torch; print(torch.cuda.is_available())"   # check the GPU is visible
```

## Get data
Use when `raw_docs/` is empty or you want the reference corpus.
```bash
python download_reference.py            # ~50 Gutenberg books -> raw_docs/ (~41 MB), skips existing files
python download_reference.py --limit 5  # quick test with a few books
```
`synthetic_docs/` (100 AI-written articles, tracked in git) is read automatically; delete or add files there to change the mix.
To use your own text instead, copy `.txt`, `.md` or `.html` files into `raw_docs/` (PDFs: convert to text first).

## Preprocess
Use after any change to `raw_docs/` or `synthetic_docs/`. Retrains the tokenizer, so **retrain the models afterwards**.
```bash
python preprocessing.py    # raw_docs/ -> docs/ -> artifacts/tokenizer + artifacts/tokens
```

## Train the base model (text prediction)
Use first. The chat stage needs it.
```bash
python train.py --stage base                      # preset chosen automatically
python train.py --stage base --preset cpu --steps 200   # fast smoke test on any machine
python train.py --stage base --steps 10000 --lr 3e-4    # override preset settings
python train.py --stage base --batch-size 32            # lower it if you run out of GPU memory
```
Output: `artifacts/base/` (best validation checkpoint, saved whenever it improves).

## Create chat data
Use before the chat stage, and again if the books in `raw_docs/` change.
```bash
python make_sft.py    # writes sft/generated.jsonl and sft/val.jsonl
```
Add your own conversations as extra `sft/*.jsonl` files (`val.jsonl` is reserved for validation):
`{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`

## Train the chat model
Use after the base model exists and `sft/` has data. Starts from `artifacts/base/`.
```bash
python train.py --stage chat
python train.py --stage chat --steps 1000 --lr 5e-5   # more steps or a lower rate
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
python inference.py --model base --prompt "It was a dark and stormy night"   # continue text
python inference.py --model base                                              # interactive completion
python inference.py --model chat                                              # interactive chat, empty line quits
python inference.py --model chat --prompt "Who wrote Emma?" --seed 1          # one reply
python inference.py --model chat --temperature 0 --max-new-tokens 80          # deterministic, shorter
```
Sampling flags: `--temperature` (0 is greedy), `--top-k`, `--top-p`.

## Move models between machines
Use to train on the GPU box and run elsewhere. Each folder is self-contained (weights, config, tokenizer).
```bash
scp -r user@gpu-box:path/to/src/llm/v1/artifacts/base  artifacts/
scp -r user@gpu-box:path/to/src/llm/v1/artifacts/chat  artifacts/
```

## Typical sequences
| Goal | Commands |
|---|---|
| Full run from scratch | `uv sync` → `download_reference.py` → `preprocessing.py` → `train.py --stage base` → `make_sft.py` → `train.py --stage chat` → `evaluate.py` |
| New text, same pipeline | add files to `raw_docs/` → `preprocessing.py` → retrain base → retrain chat |
| Better chat only | edit `sft/*.jsonl` → `train.py --stage chat` (base unchanged) |
| Check the code works | `train.py --stage base --steps 200` → `make_sft.py` → `train.py --stage chat --steps 60` → `evaluate.py --model chat` |

## Troubleshooting
| Symptom | Likely cause and fix |
|---|---|
| `No model in artifacts/...` | That stage has not been trained yet. Train it first. |
| `Missing sft data` | Run `make_sft.py` or add `sft/*.jsonl` and `sft/val.jsonl`. |
| `FileNotFoundError` for `meta.json` or `train.bin` | Run `preprocessing.py`. |
| CUDA out of memory | Lower `--batch-size`. |
| `torch.cuda.is_available()` is False | Driver or wheel mismatch: see first-time setup. On Windows check `uv run python -c "import torch;print(torch.__version__, torch.version.cuda)"`: it must say `+cu130`, not `+cpu`. If not, `uv sync --reinstall-package torch`. Training still runs on CPU, slowly. |
| Loss is `nan` on an older GPU | Try `--device cpu` for a few steps to compare, and report it. fp16 is used on cards without bfloat16. |
| Validation loss rises while training loss falls | Overfitting. The best checkpoint is kept automatically; use fewer steps, more text or more dropout (`config.py`). |
| Chat answers are gibberish or off-topic | Expected for a small model on a small corpus. Add chat examples, train longer, or use a larger preset. |
| Changed `raw_docs/` but results look the same | `preprocessing.py` was not rerun, or the models were not retrained. |
