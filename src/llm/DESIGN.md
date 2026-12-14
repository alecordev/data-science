# Design notes: concepts, theory and trade-offs of v1 to v4

How each version works, why it was built that way, and what each choice costs. For commands see each version's
`RUNBOOK.md`; for file lists see its `README.md`.

**How to read the claims.** Statements about what the code does come from the code. Statements about theory or about
other models' practice are general knowledge, not measured here. Measured results are labelled as such; the only
measurements in this repository are the retrieval scores in the v3 section and the checks listed under "What has and has
not been verified" at the end. No version's chat model has had its answer quality scored yet: `v4/eval_chat.py` was
written for that.

Contents: [Shared concepts](#1-shared-concepts) · [v1](#2-v1-the-minimal-gpt) · [v2](#3-v2-more-data-a-bigger-model-and-instruction-data) ·
[v3](#4-v3-retrieval-rag) · [embedding_model](#5-embedding_model-our-own-retriever) · [v4](#6-v4-a-modern-model-cleaner-data-and-a-real-evaluation) ·
[Comparison](#7-the-versions-side-by-side) · [Verified or not](#8-what-has-and-has-not-been-verified)

---

## 1. Shared concepts

**Language model.** A function that gives the probability of the next token given the tokens before it. Everything
else (continuing text, answering questions) is that one skill used repeatedly: pick a token, append it, repeat.

**Tokens and BPE.** Text is cut into tokens, pieces between single bytes and whole words. Byte-pair encoding starts
from bytes and repeatedly merges the most frequent adjacent pair until the vocabulary reaches a target size. It never
meets an unknown character (bytes are the base), and common words become one token. *Trade-off:* a larger vocabulary
means fewer tokens per text (cheaper attention, more text per context) but a bigger embedding table, and rare tokens
get few training examples. v1 uses 4,096 entries (tiny corpus), v2 to v4 use 16,384.

**The transformer decoder.** Token embeddings pass through a stack of blocks. Each block has *self-attention* (every
position looks at earlier positions and mixes their information, weighted by learned relevance) and a *feed-forward*
network (a per-position nonlinear transformation), each wrapped in a residual connection so a block only has to learn a
correction. A causal mask stops a position from seeing later ones, which is what lets one pass train on every position
at once. The last layer turns each vector into scores over the vocabulary.

**Training objective.** Cross-entropy between the predicted distribution and the actual next token. Perplexity is
`exp(loss)`: the effective number of equally likely choices the model hesitates between (lower is better). Loss depends
on the tokenizer and the validation text, so it is only comparable between runs that share both.

**Two stages.**
1. *Base training:* next-token prediction on raw text. Gives fluent continuation and whatever knowledge the text held.
2. *Chat fine-tuning (supervised fine-tuning, SFT):* continue training on conversations written as
   `<|user|> ... <|assistant|> ... <|endoftext|>`. The loss is counted only on the assistant's tokens (labels of
   `-100` are ignored), so the model learns to answer, not to imitate the user. Examples longer than the context are
   skipped rather than cut, so the model never learns to stop mid-sentence.

**Optimisation choices shared by all versions** (`train.py`, `model.py`):
- *AdamW* with betas (0.9, 0.95) and weight decay 0.1 on weight matrices only (not on biases and norm gains).
- *Warmup then cosine decay* to 10% of the peak rate. The rate schedule is tied to the planned step count, which is why
  training runs a fixed number of steps and has no early stopping (stopping on a plateau while the rate is still high
  would cut off the gain from the low-rate tail). The checkpoint with the best validation loss is kept.
- *Gradient clipping* at 1.0 against rare loss spikes.
- *Residual projections initialised smaller* (scaled by 1/sqrt(2 x layers)), so the residual stream does not grow with
  depth at the start.
- *Weight tying:* the output layer reuses the embedding matrix. It saves vocab x width parameters (a large share of a
  small model) and usually does not hurt.
- *Mixed precision* on CUDA: bfloat16 on cards that support it, otherwise fp16 with a loss scaler. Faster and lighter,
  with a small numerical risk (the loss itself is computed in fp32).
- *Held-out validation:* whole documents, never random windows from the same document, so memorised text does not
  inflate the score.

**Scale rule of thumb.** For a compute-optimal run, train on roughly 20 tokens per parameter (a general finding from
scaling-law studies, not measured here). Smaller models are often trained on far more than that, because the cost of
using a model depends on its size while training is paid once. Repeating the same data for more than a few epochs
risks memorisation, which shows as validation loss rising while training loss falls.

**Sampling.** Greedy decoding (temperature 0) always picks the most likely token: deterministic, but repetitive.
Temperature, top-k and top-p (nucleus) sampling trade accuracy for variety. Evaluations here use greedy decoding so a
rerun gives the same answer.

---

## 2. v1: the minimal GPT

**Goal.** The smallest complete pipeline that can be read in an evening: tokenizer, GPT, training loop, chat
fine-tune, inference, evaluation, on a laptop CPU or a modest GPU.

**Design.**
- *Data:* about 50 public-domain Project Gutenberg books plus the repository's AI-written articles, about 10M tokens.
  10% of the documents are held out for validation.
- *Model:* the GPT of section 1: pre-norm blocks (norm before attention and feed-forward), LayerNorm, learned absolute
  position embeddings, GELU feed-forward 4x wide, fused query/key/value projection. `gpu` preset 12.3M parameters
  (6 layers, 384 wide, 256 context, dropout 0.2); `cpu` preset 1.3M (computed from the code).
- *Chat data:* about 700 examples generated by templates from the books (questions about the books, continue-this-passage
  tasks) plus a dozen hand-written turns.

**Why this way.**
- A small tokenizer (4,096) matches a small corpus: with 10M tokens a larger vocabulary leaves too many rare tokens.
- High dropout and best-checkpoint saving fight overfitting, because the model is trained for many passes over little text.
- Templated chat data is free and reproducible, and enough to show the mechanics of SFT.

**Trade-offs and limits.**
- Public-domain books are 19th-century prose: the model writes in that register and knows little about the modern world.
- 10M tokens is far below the 20 tokens per parameter rule for a 12M-parameter model (it needs about 250M), so the model
  memorises more than it generalises.
- Templated chat data teaches the format, not the content: replies are repetitive and tied to the books.
- Kept as is, on purpose, as the baseline the later versions are compared against.

---

## 3. v2: more data, a bigger model and instruction data

**Goal.** Fix v1's three bottlenecks: too little text, the wrong kind of text, and thin chat data.

**Changes and rationale.**
| Change | Rationale | Cost |
|---|---|---|
| FineWeb-Edu and Wikipedia streamed from Hugging Face (`download_web.py`); default budget ~900 MB, about 225M tokens | Modern, factual, varied text; educational web pages are filtered for quality upstream | Needs network and disk; licences must be checked for any use beyond learning; the data is large to re-download |
| Streaming preprocessing, token files in `uint16` | Hundreds of millions of tokens without holding them in memory; `uint16` halves disk use (vocabulary below 65,536) | One pass to build, no random edits to the stream |
| Validation documents picked by a hash of the document id (2%) | Adding or removing sources does not move documents between train and validation | Validation is only as varied as the hash sample |
| Vocabulary 16,384 | More text supports more merges; fewer tokens per document | Bigger embedding table |
| `gpu_large` preset: 10 layers, 8 heads, 512 wide, 512 context, about 40M parameters, gradient accumulation (16 x 4 sequences per step) | About 225M tokens supports a model this size under the 20 tokens per parameter rule; accumulation keeps a large effective batch on an 11 GB card | Hours of GPU time (not measured here); needs care with memory |
| Chat data from Dolly (human-written instructions) and SmolTalk subsets (everyday conversations, constraints, rewrite, summarise) | Tens of thousands of varied examples in place of 700 templated ones | Public datasets vary in quality and style; some answers are long, so those that exceed the context are skipped |
| About 1,000 hand-written conversations in `../data/curated_chat/` (identity, conduct, knowledge, text tasks, maths, code, multi-turn), repeated three times | High-quality, consistent behaviour: honest about being a small model, no made-up claims, polite refusals, correcting myths | See below |
| Validation windows sampled across the whole token stream | The validation file mixes sources, so its first windows are not representative | |

**The curated chats, in detail.**
- About 5% of the curated conversations are held out for validation *before* repeating, so repeated copies cannot leak
  into validation.
- Repeating three times weights the best data more heavily than its share of the mix. *Trade-off:* more repetition
  means a stronger imprint of those answers and a higher risk of verbatim recall, and a model that sounds scripted.
- Hand-written data is small but dense: it controls identity and conduct, which large public sets cannot. It does not add
  knowledge: one conversation per fact is a poor way to teach facts, and the model is too small to store many.

**Limits.** A 40M-parameter model trained on 225M tokens still knows few facts and often states wrong ones fluently.
This is what motivates v3.

---

## 4. v3: retrieval (RAG)

**The idea.** Instead of expecting a small model to remember facts, look them up and put them in front of the model:
*retrieval-augmented generation*. The model's job shrinks from "know" to "read and answer", which small models can learn.

**Pipeline.**
1. *Prepare* (`rag_prep.py`): cut documents at paragraph and sentence boundaries into passages of at most 110 words,
   merging passages under 25 words, keeping title and section. No model involved, so the chunks can be inspected.
2. *Index* (`rag_index.py`): embed every passage and store text and vector in one SQLite file (vector as a float32
   BLOB, plus a `meta` table recording the embedder and the SHA-256 of the chunks file). Git-ignored.
3. *Search* (`rag.py`): embed the question, take the cosine similarity to every stored vector (brute force, instant for a
   few thousand passages), keep the best k that reach a relevance threshold.
4. *Prompt:* an instruction ("answer using only the text below; if it does not contain the answer, say so"), the numbered
   passages, then the question.
5. *Chat model* answers; the sources are printed under the reply.

**Embeddings in theory.** An embedding maps text to a vector so that similar meaning gives nearby vectors; cosine
similarity (the angle between vectors) measures closeness, independent of length. Two families here:
- `hash`: TF-IDF over the corpus vocabulary (words weighted up when rare, so "mitochondria" counts for more than "the"),
  compressed to 1,024 dimensions by a fixed ±1 random projection built from blake2b hashes. No download, identical bytes on
  every machine. It matches words, not meaning: a paraphrase with different words scores low.
- `minilm`: `all-MiniLM-L6-v2`, a pretrained 384-dimension sentence encoder. Handles paraphrase, but needs a 90 MB
  download and its vectors can differ in the last decimals between machines.
- `own`: our model from section 5.

**Design choices and trade-offs.**
| Choice | Why | Cost |
|---|---|---|
| Brute-force search in SQLite | Simple, one file, exact results, reproducible | Does not scale past about a million passages |
| Preparation separate from vectorisation | Chunks can be reviewed and edited; re-embedding does not re-chunk | Two steps to run |
| Relevance threshold (`hash` 0.25, `minilm` 0.45) | Small talk and general questions should not receive an unrelated passage | Set from about a dozen probes: borderline questions go either way. The `own` value is a placeholder |
| Prompt format shared by training and inference (`RAG_INSTRUCTION`, `NOT_IN_TEXT`) | The model learns exactly the format it is later shown | A model trained before this format existed cannot use `--rag` |
| History keeps the plain question, not the passages | Later turns do not fill the context with old passages | The model cannot refer back to an earlier passage |
| Passages dropped or shortened to leave room for the reply | Never overflow the context | A short context (128) cannot hold any passage |

**Training the model to use passages** (`make_sft.py`, source `rag`): Dolly's closed-QA and information-extraction
examples are rewritten into the prompt format; some add a distractor passage, and some are made unanswerable, with the
target "The text does not say.". Plus 32 hand-written examples. The unanswerable cases matter most: without them the
model learns to always answer from the passage, including when the answer is absent.

**Measured retrieval quality** (`rag_eval.py`, 53 questions with one expected article each, 2,511 passages from 142
articles): `hash` recall@1 0.92, recall@3 0.96, recall@5 0.98, MRR 0.95; `minilm` 0.98, 1.00, 1.00, 0.99. The questions
were written with the articles in view, so these are upper-bound sanity checks, not a benchmark. Recall@k is the share of
questions whose expected article appears in the top k results; MRR is the mean of 1/rank of the first correct result.

**Limits.** Whether generated answers stay faithful to the passages has not been measured. Retrieval can fail silently (a
wrong passage looks as authoritative as a right one), and a small model may ignore the passage or copy from it badly.

---

## 5. `embedding_model`: our own retriever

**Goal.** Replace the pretrained MiniLM with an embedder trained from scratch on the same text, as a learning exercise
and to keep every part of the retrieval stack understandable.

**Design.** A 6-layer bidirectional transformer encoder (every token sees every other token, unlike the GPT's causal mask),
mean pooling over tokens, L2 normalisation, a WordPiece tokenizer of 16,384 entries. Training is *contrastive*: given a
batch of (anchor, positive) pairs, each anchor should be closer to its own positive than to every other positive in the
batch (the InfoNCE loss, temperature 0.05). Pairs need no manual labels:
- *Inverse cloze:* one sentence versus the rest of its passage.
- *Title:* a document's title and section versus a passage from it.
- *Question-answer:* a question versus its answer from the curated chats.

**Trade-offs.** In-batch negatives are cheap but easy; harder negatives would sharpen the model. Inverse-cloze pairs teach
topical similarity, not paraphrase, so it is unlikely to match a pretrained model trained on far more data. The 53 articles
used for the retrieval evaluation are held out of training by default, so the evaluation is not contaminated.

**Status.** Written and smoke-tested, never trained (training requires a GPU). It has no quality results and the `own`
relevance threshold is uncalibrated.

---

## 6. v4: a modern model, cleaner data and a real evaluation

v4 changes three things at once: the model architecture, the data, and the way answers are judged. It has not been trained.

### 6.1 Architecture

| Component | v1 to v3 | v4 | Why | Cost or caveat |
|---|---|---|---|---|
| Position information | Learned absolute position table (`wpe`) added to token embeddings | *Rotary embeddings (RoPE)*: each query and key vector is rotated by an angle proportional to its position | The attention score then depends on the *relative* offset between two tokens (verified numerically in the v4 checks), with no position table to learn | Behaviour beyond the trained length is not guaranteed; rotation adds a little compute; applied in fp32 for precision |
| Normalisation | LayerNorm (subtract mean, divide by std, scale and shift) | *RMSNorm* (divide by root mean square, scale only) | Fewer operations and parameters; in published comparisons about as good | Marginal at this size |
| Feed-forward | `GELU(xW1)W2`, hidden width 4x | *SwiGLU*: `(silu(xW_gate) * xW_up)W_down`, hidden width about 8/3x (1,408 for width 512) | A gated layer is consistently a little better at equal parameter count in published studies | Three matrices instead of two |
| Biases | On | Off everywhere | Slightly fewer parameters; normalised networks rarely need them | |
| Attention heads | 8 heads each with its own keys and values | *Grouped-query attention*: 8 query heads share 2 key/value heads (`n_kv_head`) | Shrinks the key/value projection (and, in a generating system with a cache, the cache) | See below |
| Context | 512 (`gpu_large`) | 1,024 | Room for several passages plus a conversation | Attention cost grows with the square of length; memory per step doubles for the same batch, so the micro-batch is 8 (was 16) |
| Dropout | 0.1 | 0.1, deliberately unchanged | Keeps the comparison to v3 about architecture and data, not regularisation | Modern pretraining often uses none; may be worth testing |

Parameters: `gpu_large` about 36.6M (v3: 40.2M); the saving comes from grouped-query attention and the removed biases.

**An honest note on grouped-query attention.** Its real benefit is a smaller *key/value cache* during generation. This
codebase has no cache: `generate()` recomputes the whole sequence for every new token, and training expands the shared
key/value heads back to full size before attention. So here it saves some parameters and nothing else; it is in v4 to
show the design, and it is the right thing to have if a cache is added. It could also cost a little quality, unmeasured.

**What was checked** (CPU, forward passes only, no training): output and loss shapes; the initial loss is close to
ln(vocabulary), as expected for an untrained model; changing future tokens does not change earlier logits (causality);
the RoPE score depends only on the relative position; the grouped-query variants run; the RoPE tables are not saved with
the weights (they are rebuilt from the config).

### 6.2 Data

- **More text:** the default download is raised to about 2 GB (about 500M tokens), and the `gpu_large` run sees about 1B
  tokens (30,000 steps of 32,768 tokens), about 2 epochs, against v3's roughly 3 epochs of 225M. *Rationale:* fewer passes
  over more distinct text means less memorisation. *Cost:* a bigger download and longer preprocessing; the shared
  `../data/web/` is replaced when a larger budget is requested, so v2 and v3 see the bigger set too if retrained.
- **Filtering:** web pages are dropped if they are short, if fewer than 60% of their characters are letters, if fewer than
  60% of their lines are distinct, or if they are exact duplicates after normalising case and whitespace; the counts are
  printed and stored in `meta.json`. *Rationale:* menus, tables and repeated pages teach repetition. *Cost and limits:* the
  rules are heuristics and will drop some good pages (lists, tables, code); near-duplicates (the same article with small
  edits) are not found: that needs fuzzy hashing such as MinHash.
- **Document boundaries:** the base stream is documents joined by an end-of-text token, sampled in random windows.
  A window can cross a boundary, and attention is not masked across it. Masking it (block-diagonal attention) needs an
  explicit mask, which gives up the fast fused attention path; for this size the small amount of cross-document leakage
  was judged acceptable.
- **Longer chat examples:** `make_sft.py` now admits examples up to 1,024 tokens. *Consequence:* the chat data differs from
  v3's (which skipped anything over 512), so v3-versus-v4 differences cannot be put down to architecture alone.

### 6.3 Evaluation

`eval_chat.py` runs 101 fixed prompts with greedy decoding and applies automatic rules: the reply must contain one of a
set of acceptable phrases, must not contain forbidden ones (for example another assistant's brand name), and may have a
length limit. Categories: identity, knowledge, conduct (myths, risky requests), maths, code, text tasks, grounded answers
from a given passage, unanswerable-from-passage, and multi-turn.
- *Why:* validation loss measures prediction of text, not helpfulness, honesty or faithfulness to a passage. A change can
  lower loss and worsen answers.
- *Seen versus unseen:* prompts that also appear in the curated chats are marked, because a model may have memorised the
  answer; compare on the unseen subset.
- *Limits:* substring rules are crude (a correct answer in other words fails, a lucky match passes); 101 prompts and one
  greedy run each give a noisy score, so differences of a few prompts mean nothing; the prompts were written by the same
  author as the training data and share its style. The script can score v3 with the same prompts (`--code ../v3`), the
  like-for-like comparison.

### 6.4 What v4 deliberately does not do
- *No bigger model:* more parameters without more data would overfit; the data change comes first.
- *No preference tuning or tool use:* too much machinery for this scale before the basic answers are measured.
- *No early stopping:* see section 1; training length is a fixed budget with the best checkpoint kept.
- *No attribution of gains:* v4 changes architecture, data and chat-data length together and is run once. To learn which
  change helped, train v4's model on v3's data (or the reverse) and compare.

---

## 7. The versions side by side

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Purpose | Smallest readable pipeline | Real data and more capacity | Look facts up instead of memorising | Modern model, cleaner data, measured answers |
| Text | ~10M tokens of books | ~225M tokens of web and Wikipedia | same as v2 | ~500M tokens, filtered and deduplicated |
| Vocabulary | 4,096 | 16,384 | 16,384 | 16,384 |
| Largest model | 12.3M parameters, context 256 | ~40M, context 512 | ~40M, context 512 | ~37M, context 1,024 |
| Architecture | GPT: learned positions, LayerNorm, GELU | same | same | RoPE, RMSNorm, SwiGLU, grouped-query attention |
| Chat data | ~700 templated | Dolly, SmolTalk, ~1,000 curated chats | v2 plus retrieval-format examples | v3 data, examples up to 1,024 tokens |
| Retrieval | none | none | SQLite vector store, `hash`, `minilm`, `own` | same as v3 |
| Answer-quality check | validation loss | validation loss | retrieval recall and MRR | 101-prompt scored evaluation |
| Trained and measured | trained earlier | trained earlier | retrieval measured; generation not | not trained |

## 8. What has and has not been verified

**Verified by running code on a CPU (no training):** the curated chat files parse (1,016 conversations, no duplicate prompts);
v3 data generation and the retrieval pipeline (including reproducible, byte-identical `hash` indexes); retrieval scores in
section 4; v3 end to end with an untrained model (retrieval, prompt construction, context fitting); v4 model shape,
causality and RoPE checks, the web filter on three example texts, the evaluation script's judging rules and a full run on an
untrained model.

**Not verified:** any v4 training run (speed, memory at a 1,024 context, loss curve); whether v4 beats v3; answer quality
and passage faithfulness of any chat model; the `embedding_model` after training; the `own` relevance threshold; the
`minilm` embedder through `inference.py`.

**Next steps that need a GPU:** run v4's training and `eval_chat.py` for v4 and v3; train `embedding_model` and compare
it with `minilm` using `eval_retrieval.py --compare minilm`; calibrate the `own` threshold.
