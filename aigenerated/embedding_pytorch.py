"""Train a tiny text embedding model with contrastive learning (CPU only).

Task: each movie has 5 plot keywords. A "query" holds 2 of them and the matching
"document" holds the other 3. They never share a whole keyword, though they can
share a word (for example "war" in "gulf war" and "world war one"). The model must
learn which words appear together, so that the right document ranks high among all
documents. Quality is measured with recall@k and nDCG@k.

Run from this directory:
    uv run embedding_pytorch.py
"""

import random
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "imdb-5000-dataset.csv"
KS = (1, 10, 50)
# Settings chosen by comparing recall@10 on the validation set (never on the test set).
DIM, TEMPERATURE, LR, WEIGHT_DECAY, EPOCHS = 128, 0.3, 0.01, 0.0, 40


# ---------- Metrics (these work for any retrieval system) ----------

def evaluate(scores, relevant, ks=KS):
    """scores[i, j]: how well document j matches query i.
    relevant[i, j]: True if document j is a correct answer for query i."""
    ranking = scores.argsort(dim=1, descending=True)   # best document first
    hits = relevant.gather(1, ranking).float()         # 1 where the ranked document is relevant
    n_relevant = relevant.sum(1).float()
    results = {}
    for k in ks:
        # recall@k: share of the relevant documents found in the top k
        results[f"recall@{k}"] = (hits[:, :k].sum(1) / n_relevant).mean().item()
        # nDCG@k: finding relevant documents higher up scores more (1/log2(rank+1)),
        # divided by the best score possible so that 1.0 means a perfect ranking.
        discount = 1 / torch.log2(torch.arange(2, k + 2).float())
        dcg = (hits[:, :k] * discount).sum(1)
        ideal = torch.stack([discount[: min(int(n), k)].sum() for n in n_relevant])
        results[f"ndcg@{k}"] = (dcg / ideal).mean().item()
    return results


def show(name, results):
    print(f"{name:<18}" + "  ".join(f"{key} {value:.3f}" for key, value in results.items()))


# ---------- Data ----------

def load_movies():
    df = pd.read_csv(DATA_PATH).dropna(subset=["plot_keywords"])
    df = df.drop_duplicates("movie_title")  # duplicates could leak between splits
    movies = [kw.split("|") for kw in df["plot_keywords"]]
    return [m for m in movies if len(m) == 5]


def split_keywords(keywords, rng):
    shuffled = rng.sample(keywords, len(keywords))
    return shuffled[:2], shuffled[2:]  # (query keywords, document keywords)


def words(keywords):
    return [word for keyword in keywords for word in keyword.split()]


# ---------- Model ----------

class Embedder(nn.Module):
    """Text -> vector: look up a vector for each word, average them, normalize to length 1."""

    def __init__(self, vocab_size, dim=DIM):
        super().__init__()
        self.words = nn.EmbeddingBag(vocab_size, dim, mode="mean")

    def forward(self, ids, offsets):
        return F.normalize(self.words(ids, offsets), dim=1)


def encode(model, texts, vocab):
    """Turn lists of words into word ids (unknown words are dropped), then embed them."""
    ids, offsets = [], []
    for text in texts:
        offsets.append(len(ids))
        ids += [vocab[w] for w in text if w in vocab] or [0]  # id 0 = "no known word"
    return model(torch.tensor(ids), torch.tensor(offsets))


def main():
    torch.manual_seed(42)
    rng = random.Random(42)

    movies = load_movies()
    rng.shuffle(movies)
    n = len(movies)
    train, val, test = movies[: int(0.7 * n)], movies[int(0.7 * n): int(0.85 * n)], movies[int(0.85 * n):]
    print(f"{len(train)} train / {len(val)} validation / {len(test)} test movies")

    # Vocabulary comes from the training movies only (index 0 is reserved).
    vocab = {w: i + 1 for i, w in enumerate(sorted({w for m in train for w in words(m)}))}

    def make_eval_set(split):
        pairs = [split_keywords(m, rng) for m in split]  # fixed once, so scores are comparable
        return [words(q) for q, _ in pairs], [words(d) for _, d in pairs]

    val_q, val_d = make_eval_set(val)
    test_q, test_d = make_eval_set(test)

    def evaluate_model(model, queries, docs):
        model.eval()
        with torch.no_grad():
            scores = encode(model, queries, vocab) @ encode(model, docs, vocab).T
        return evaluate(scores, torch.eye(len(queries), dtype=torch.bool))  # query i -> document i

    model = Embedder(len(vocab) + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    temperature = TEMPERATURE  # small value = sharper contrast between right and wrong documents

    # ---------- Training ----------
    # Each step: a batch of movies, the query vector of each movie should be closest to
    # its own document vector. The other documents in the batch act as wrong answers
    # ("in-batch negatives"), so no labelled negatives are needed.
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng.shuffle(train)
        total = 0.0
        for start in range(0, len(train), 128):
            pairs = [split_keywords(m, rng) for m in train[start: start + 128]]  # new random split each time
            q = encode(model, [words(a) for a, _ in pairs], vocab)
            d = encode(model, [words(b) for _, b in pairs], vocab)
            logits = q @ d.T / temperature        # similarity of every query with every document
            target = torch.arange(len(pairs))     # the right document is on the diagonal
            loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(pairs)
        if epoch % 10 == 0:
            val_scores = evaluate_model(model, val_q, val_d)
            print(f"Epoch {epoch:2d}  loss {total / len(train):.3f}  validation recall@10 {val_scores['recall@10']:.3f}")

    # ---------- Test ----------
    print(f"\nTest set: {len(test)} queries, each ranked against {len(test)} documents "
          f"(random guessing gives recall@10 of about {10 / len(test):.3f})")
    show("Random", evaluate(torch.rand(len(test), len(test)), torch.eye(len(test), dtype=torch.bool)))

    tfidf = TfidfVectorizer(analyzer=lambda text: text).fit([words(m) for m in train])
    tfidf_scores = torch.tensor((tfidf.transform(test_q) @ tfidf.transform(test_d).T).toarray())
    show("TF-IDF (words)", evaluate(tfidf_scores, torch.eye(len(test), dtype=torch.bool)))
    show("Trained embedding", evaluate_model(model, test_q, test_d))

    # ---------- Use it: search the test movies for a new query ----------
    model.eval()
    docs = [", ".join(m) for m in test]  # show each movie's full keyword list
    with torch.no_grad():
        doc_vectors = encode(model, [words(m) for m in test], vocab)
        query = ["war", "soldier"]
        top = (encode(model, [query], vocab) @ doc_vectors.T)[0].topk(3)
    print(f"\nQuery: {query}")
    for score, i in zip(top.values, top.indices):
        print(f"  {score:.2f}  {docs[i]}")


if __name__ == "__main__":
    main()
