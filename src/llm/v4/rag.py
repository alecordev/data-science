"""Retrieval for the chat model: embedders, the prompt format and a SQLite-backed Retriever.

This module needs only numpy (sentence-transformers is imported lazily, and only for the minilm embedder),
so the retrieval side works without torch. The prompt template lives here so training data (make_sft.py)
and inference (inference.py) cannot drift apart.

Pipeline (each step is a separate script):
  rag_prep.py    documents  -> rag/chunks.jsonl     (cut into short passages; no model involved)
  rag_index.py   chunks     -> rag/rag.sqlite       (embed every passage, store text + vector)
  rag_search.py  question   -> top passages         (try retrieval on its own)
"""
import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np

# ---------- the prompt the chat model sees (must match its training examples) ----------
RAG_INSTRUCTION = "Answer the question using only the text below. If the text does not contain the answer, say so."
NOT_IN_TEXT = "The text does not say."


def format_passages(passages: list) -> str:
    return "\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))


def build_rag_prompt(question: str, passages: list) -> str:
    return f"{RAG_INSTRUCTION}\n\n{format_passages(passages)}\n\nQuestion: {question.strip()}"


# ---------- embedders ----------
STOPWORDS = frozenset("""a an and are as at be been but by can did do does for from had has have he her his how i if in
into is it its of on or our she so than that the their them then there these they this those to was we were what when
where which who whom why will with would you your""".split())
WORD = re.compile(r"[a-z0-9]+")


def term_vector(term: str, dim: int) -> np.ndarray:
    """A fixed pseudo-random +1/-1 vector for a term, from blake2b (so identical on every machine,
    unlike the built-in hash() or numpy's random streams across versions)."""
    bits = b"".join(hashlib.blake2b(term.encode("utf-8"), digest_size=64, salt=i.to_bytes(8, "little")).digest()
                    for i in range(-(-dim // 512)))
    return np.unpackbits(np.frombuffer(bits, dtype=np.uint8))[:dim].astype(np.float32) * 2 - 1


class HashEmbedder:
    """TF-IDF over the corpus vocabulary (words and word pairs), compressed to `dim` dimensions with a
    fixed random +1/-1 projection, then L2-normalised. No model and no download, and exactly
    reproducible. It matches on shared words, so it is good at keyword-style questions and weaker than
    a neural embedder at paraphrases. fit() learns the vocabulary and IDF weights; both are stored in the
    database. Words not seen while fitting are ignored when embedding a question."""
    name = "hash"

    def __init__(self, dim: int = 1024, vocab: dict = None):
        self.dim = dim
        self.vocab = vocab or {}          # term -> idf
        self._vectors = {}

    @staticmethod
    def _terms(text: str) -> list:
        words = [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def fit(self, texts: list) -> "HashEmbedder":
        df = {}
        for t in texts:
            for term in set(self._terms(t)):
                df[term] = df.get(term, 0) + 1
        n = len(texts)
        # word pairs seen once are mostly noise and make up most of the vocabulary
        self.vocab = {t: float(np.log((1 + n) / (1 + c)) + 1) for t, c in sorted(df.items())
                      if c >= 2 or "_" not in t}
        return self

    def encode(self, texts: list) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = {}
            for term in self._terms(text):
                if term in self.vocab:
                    counts[term] = counts.get(term, 0) + 1
            for term, c in counts.items():
                if term not in self._vectors:
                    self._vectors[term] = term_vector(term, self.dim)
                out[row] += (1 + np.log(c)) * self.vocab[term] * self._vectors[term]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)

    def state(self) -> dict:
        return {"dim": self.dim, "terms": list(self.vocab), "idf": [round(v, 6) for v in self.vocab.values()]}

    @classmethod
    def from_state(cls, state: dict) -> "HashEmbedder":
        return cls(state["dim"], dict(zip(state["terms"], state["idf"])))


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 sentence embeddings (384 dimensions) on the CPU. Needs `uv sync --extra rag`
    and a one-time model download. Results can differ in the last decimals between machines."""
    name = "minilm"
    MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    dim = 384

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise SystemExit("The minilm embedder needs sentence-transformers: uv sync --extra rag "
                             "(or use --embedder hash).")
        self.model = SentenceTransformer(self.MODEL, device="cpu")

    def fit(self, texts: list) -> "MiniLMEmbedder":
        return self

    def encode(self, texts: list) -> np.ndarray:
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)

    def state(self) -> dict:
        import sentence_transformers
        return {"model": self.MODEL, "sentence_transformers": sentence_transformers.__version__}

    @classmethod
    def from_state(cls, state: dict) -> "MiniLMEmbedder":
        return cls()


def _load_own_embedder():
    """Import embedding_model/embed.py. Both projects have modules called config.py and model.py, so the
    other project's modules are swapped out of sys.modules for the duration of the import."""
    import importlib.util
    import sys
    folder = Path(__file__).resolve().parent.parent / "embedding_model"
    if not (folder / "embed.py").exists():
        raise SystemExit(f"{folder} not found")
    saved = {k: sys.modules.pop(k) for k in ("config", "model", "embed") if k in sys.modules}
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location("own_embed", folder / "embed.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(folder))
        for k in ("config", "model", "embed"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
    return module.Embedder, folder


class OwnEmbedder:
    """The embedding model trained in ../embedding_model (train it there first). Needs torch."""
    name = "own"

    def __init__(self):
        embedder_class, folder = _load_own_embedder()
        self.model_dir = folder / "artifacts" / "model"
        self.embedder = embedder_class(self.model_dir)
        self.dim = self.embedder.dim

    def fit(self, texts: list) -> "OwnEmbedder":
        return self

    def encode(self, texts: list) -> np.ndarray:
        return self.embedder.encode(texts)

    def state(self) -> dict:
        info = self.embedder.info
        return {"weights_sha256": sha256_file(self.model_dir / "model.pt"), "step": info["step"],
                "val_loss": info["val_loss"], "preset": info["preset"]}

    @classmethod
    def from_state(cls, state: dict) -> "OwnEmbedder":
        return cls()


EMBEDDERS = {"hash": HashEmbedder, "minilm": MiniLMEmbedder, "own": OwnEmbedder}
# Cosine score below which the best passage is treated as unrelated to the question.
# Chosen on this corpus: related questions scored above these, small talk and general-knowledge questions below
# (about a dozen off-topic probes, so rough). Check with rag_search.py after changing the corpus or the embedder.
DEFAULT_MIN_SCORE = {"hash": 0.25, "minilm": 0.45, "own": 0.45}


def embed_text(title: str, text: str) -> str:
    """What gets embedded for a passage: the title helps short passages stay on topic."""
    return f"{title}. {text}"


# ---------- storage ----------
SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE chunks (
    id TEXT PRIMARY KEY, doc TEXT NOT NULL, title TEXT NOT NULL, section TEXT NOT NULL,
    pos INTEGER NOT NULL, n_words INTEGER NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL
);
"""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Retriever:
    """Brute-force cosine search over every passage in the database (a few thousand vectors: a single
    matrix product, no index needed)."""

    def __init__(self, db_path: Path):
        db_path = Path(db_path)
        if not db_path.exists():
            raise SystemExit(f"No index at {db_path}. Run: python rag_prep.py && python rag_index.py")
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        self.meta = dict(con.execute("SELECT key, value FROM meta"))
        rows = con.execute("SELECT id, doc, title, section, pos, text, embedding FROM chunks ORDER BY rowid").fetchall()
        con.close()
        self.rows = [dict(zip(("id", "doc", "title", "section", "pos", "text"), r[:6])) for r in rows]
        self.matrix = np.vstack([np.frombuffer(r[6], dtype="<f4") for r in rows])
        self.embedder_name = self.meta["embedder"]
        self.embedder = EMBEDDERS[self.embedder_name].from_state(json.loads(self.meta["embedder_state"]))
        self.min_score = DEFAULT_MIN_SCORE[self.embedder_name]

    def search(self, query: str, k: int = 3, min_score: float = None) -> list:
        """Top-k passages by cosine similarity, best first, each with a "score". Passages scoring below
        min_score are dropped (default: the embedder's), so an unrelated question returns an empty list."""
        floor = self.min_score if min_score is None else min_score
        q = self.embedder.encode([query])[0]
        scores = self.matrix @ q
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]  # ties: earlier passage first
        return [{**self.rows[i], "score": float(scores[i])} for i in order if scores[i] >= floor]
