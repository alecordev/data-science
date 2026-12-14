"""Paths, special tokens, presets and device helpers shared by every script."""
import contextlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SHARED_DATA = ROOT.parent / "data"        # shared by v1 to v4: src/llm/data/
RAW_DOCS = SHARED_DATA / "raw_docs"       # Gutenberg books (git-ignored), see download_reference.py
SYNTHETIC_DOCS = SHARED_DATA / "synthetic_docs"  # AI-written markdown articles (tracked)
WEB_DIR = SHARED_DATA / "web"             # fineweb_edu/ and wikipedia/ jsonl shards (git-ignored)
SFT_DIR = ROOT / "sft"                    # chat examples (JSONL)
RAG_DIR = ROOT / "rag"                    # generated and git-ignored: chunks.jsonl, rag.sqlite
RAG_CHUNKS = RAG_DIR / "chunks.jsonl"     # step 1 output (rag_prep.py): documents cut into passages
RAG_DB = RAG_DIR / "rag.sqlite"           # step 2 output (rag_index.py): passages + their vectors
ARTIFACTS = ROOT / "artifacts"
TOKENIZER_DIR = ARTIFACTS / "tokenizer"
TOKENS_DIR = ARTIFACTS / "tokens"         # train.bin / val.bin / meta.json
BASE_DIR = ARTIFACTS / "base"             # text-prediction model
CHAT_DIR = ARTIFACTS / "chat"             # conversational model

EOT, USER, ASSISTANT = "<|endoftext|>", "<|user|>", "<|assistant|>"
SPECIAL_TOKENS = [EOT, USER, ASSISTANT]
VOCAB_SIZE = 16384                        # uint16 token files allow up to 65535
VAL_PERMILLE = 20                         # 2% of documents (chosen by hash of the doc id) are held out
SEED = 1337

# Model size and training length. "auto" picks gpu_large on CUDA, gpu on Apple MPS, cpu otherwise.
# Effective batch = batch_size * grad_accum sequences. gpu_large is ~40M parameters, 8 query heads sharing 2 key/value heads (see README).
PRESETS = {
    "cpu": dict(n_layer=4, n_head=4, n_kv_head=2, n_embd=128, block_size=128, dropout=0.1,
                batch_size=32, grad_accum=1, steps=1500, lr=1e-3, eval_every=100,
                chat_steps=300, chat_lr=3e-4, chat_batch_size=16),
    "gpu": dict(n_layer=6, n_head=6, n_kv_head=3, n_embd=384, block_size=256, dropout=0.1,
                batch_size=64, grad_accum=1, steps=6000, lr=6e-4, eval_every=250,
                chat_steps=1000, chat_lr=1e-4, chat_batch_size=32),
    "gpu_large": dict(n_layer=10, n_head=8, n_kv_head=2, n_embd=512, block_size=1024, dropout=0.1,
                      batch_size=8, grad_accum=4, steps=30000, lr=6e-4, eval_every=500,
                      chat_steps=3000, chat_lr=5e-5, chat_batch_size=16),
}
MODEL_KEYS = ("n_layer", "n_head", "n_kv_head", "n_embd", "block_size", "dropout")


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_preset(name: str, device: str) -> str:
    if name != "auto":
        return name
    return {"cuda": "gpu_large", "mps": "gpu"}.get(device, "cpu")


def autocast_and_scaler(device: str):
    """Mixed precision on CUDA only: bf16 on Ampere+, fp16 (with a scaler) on older cards
    such as the RTX 2080 Ti. Plain fp32 elsewhere."""
    if device != "cuda":
        return contextlib.nullcontext(), None
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")
