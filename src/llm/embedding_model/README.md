# llm/embedding_model: our own sentence-embedding model

A small transformer that turns a text into one vector, so that texts with similar meaning get vectors that point the
same way. It is trained from scratch, with no pretrained weights, on the text the LLM versions already use
(`../data/`), and it plugs into the retrieval in `../v3` as a third embedder next to `hash` and `minilm`.

It is a separate project, not another LLM version: it has its own tokenizer, model, training and artifacts, and it
only shares the data folder. Every file here is a short, readable script.

## How it works

- **Model** (`model.py`): a bidirectional transformer encoder (every token sees every other token, unlike the GPT
  in `../v3`), mean pooling of the token vectors, L2 normalisation. `gpu` preset: 6 layers, width 384, about the size
  of `all-MiniLM-L6-v2`. (The `cpu` preset, 4 layers and width 256, is kept for reference only: `train.py` refuses to
  run without a GPU.)
- **Tokenizer** (`prepare.py`): lower-case WordPiece, 16,384 entries, trained on the passages.
- **Training** (`train.py`): contrastive learning. Each example is a pair (anchor, positive) that should end up close;
  the other positives in the batch are the negatives (InfoNCE, temperature 0.05). Pairs are made afresh at every step:

  | Pair | Anchor | Positive | Needs labels? |
  |---|---|---|---|
  | `ict` (inverse cloze) | one sentence of a passage | the rest of the passage | no, so it works on any text |
  | `title` | article title (+ section heading) | a passage of that article | no, comes from the markdown |
  | `qa` | a question from `../data/curated_chat` | its answer | hand-written |

- **Data** (`prepare.py`): paragraphs of 25 to 120 words from the synthetic articles (tracked), the Gutenberg books
  (git-ignored, 40,000 sampled with a fixed seed) and web shards if `../data/web/` exists.
- **Held-out check:** by default the 53 articles that `../v3/rag_eval.jsonl` expects as answers are marked `holdout`
  and never trained on, so retrieval on them measures generalisation. Pass `--no-holdout` to `prepare.py` for a final
  model that uses every article (its scores on that file are then no longer a fair test).

## Run it

```bash
cd src/llm/embedding_model
uv sync                                   # torch, tokenizers, numpy
uv run python prepare.py                  # -> artifacts/passages.jsonl, artifacts/tokenizer.json   (seconds)
uv run python train.py                    # GPU only -> artifacts/model/
uv run python embed.py "How do vaccines work?" "Vaccines train the immune system." "The Nile is a river."
(cd ../v3 && uv run python rag_prep.py)   # chunks for the retrieval check (once)
uv run python eval_retrieval.py           # recall@k on the 53 questions (add: --compare minilm, needs --extra compare)
```

Use it in the RAG of `../v3`:
```bash
cd ../v3 && uv run python rag_index.py --embedder own && uv run python rag_eval.py && uv run python inference.py --rag
```
`artifacts/model/` is self-contained (weights, config, tokenizer): copy it to another machine to use it there.

## Results

Not trained yet. Training needs a GPU, and none was available while this was written, so there are no
retrieval numbers. After training, run `eval_retrieval.py --compare minilm` and `../v3/rag_eval.py` with
`--embedder own`, then set `own` in `DEFAULT_MIN_SCORE` (`../v3/rag.py`, currently a placeholder copied from
minilm) from a few off-topic probes with `../v3/rag_search.py`.

## Where it can improve (not done)

- **Pretrain first:** the encoder has only ever seen contrastive pairs. Masked-word pretraining on the books, web text
  and articles (as BERT does) before the contrastive stage is the usual first step and likely the biggest gain.
- **More and better data:** download web text (`../v3/download_web.py`) so `prepare.py` can use it, and add real
  question and passage pairs (for example from public question-answering sets).
- **Hard negatives and a larger batch:** the other passages of the same article are the hardest negatives; a batch of
  256 or more (the `gpu` preset) makes the task harder and the vectors better.
- **Length:** passages longer than 128 tokens are cut; the `cpu` preset context is 128.
