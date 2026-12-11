"""Paths, special tokens, presets and device helpers for the embedding model."""
import contextlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SHARED_DATA = ROOT.parent / "data"                 # the same text the LLM versions use: src/llm/data/
SYNTHETIC_DOCS = SHARED_DATA / "synthetic_docs"    # tracked articles (markdown with # and ## headings)
RAW_DOCS = SHARED_DATA / "raw_docs"                # Gutenberg books (git-ignored, see ../v3/download_reference.py)
WEB_DIR = SHARED_DATA / "web"                      # optional FineWeb-Edu / Wikipedia shards (git-ignored)
CURATED_CHAT = SHARED_DATA / "curated_chat"        # hand-written chats: question/answer pairs become training pairs
EVAL_QUESTIONS = ROOT.parent / "v3" / "rag_eval.jsonl"   # 53 questions with an expected article (retrieval check)
EVAL_CHUNKS = ROOT.parent / "v3" / "rag" / "chunks.jsonl"  # made by ../v3/rag_prep.py

ARTIFACTS = ROOT / "artifacts"                     # git-ignored
PASSAGES = ARTIFACTS / "passages.jsonl"            # prepare.py output: the text the model trains on
TOKENIZER = ARTIFACTS / "tokenizer.json"
MODEL_DIR = ARTIFACTS / "model"                    # model.pt + config.json + tokenizer.json (self-contained)

PAD, UNK, CLS, SEP = "[PAD]", "[UNK]", "[CLS]", "[SEP]"
SPECIAL_TOKENS = [PAD, UNK, CLS, SEP]              # PAD must be id 0
VOCAB_SIZE = 16384
SEED = 1337

# cpu: trains in minutes on a laptop. gpu: about the size of all-MiniLM-L6-v2 (6 layers, width 384).
PRESETS = {
    "cpu": dict(n_layer=4, n_head=4, n_embd=256, max_len=128, batch_size=64, steps=3000, lr=5e-4, eval_every=250),
    "gpu": dict(n_layer=6, n_head=6, n_embd=384, max_len=128, batch_size=256, steps=20000, lr=3e-4, eval_every=1000),
}
MODEL_KEYS = ("n_layer", "n_head", "n_embd", "max_len")


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def pick_preset(name: str, device: str) -> str:
    return name if name != "auto" else ("gpu" if device in ("cuda", "mps") else "cpu")


def autocast_and_scaler(device: str):
    """bf16 on Ampere+, fp16 with a scaler on older CUDA cards, plain fp32 elsewhere."""
    if device != "cuda":
        return contextlib.nullcontext(), None
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")
