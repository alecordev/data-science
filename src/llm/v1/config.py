"""Paths, special tokens, presets and device helpers shared by every script."""
import contextlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SHARED_DATA = ROOT.parent / "data"      # shared by v1 and v2: src/llm/data/
RAW_DOCS = SHARED_DATA / "raw_docs"     # input: txt / md / html (Gutenberg books, git-ignored)
SYNTHETIC_DOCS = SHARED_DATA / "synthetic_docs"  # AI-written markdown (tracked); also fed to preprocessing
DOCS = ROOT / "docs"                  # cleaned plaintext used for training
SFT_DIR = ROOT / "sft"                  # chat examples (JSONL)
ARTIFACTS = ROOT / "artifacts"
TOKENIZER_DIR = ARTIFACTS / "tokenizer"
TOKENS_DIR = ARTIFACTS / "tokens"       # train.bin / val.bin / meta.json
BASE_DIR = ARTIFACTS / "base"           # text-prediction model
CHAT_DIR = ARTIFACTS / "chat"           # conversational model

EOT, USER, ASSISTANT = "<|endoftext|>", "<|user|>", "<|assistant|>"
SPECIAL_TOKENS = [EOT, USER, ASSISTANT]
VOCAB_SIZE = 4096
VAL_FRACTION = 0.1                      # share of documents held out for validation
SEED = 1337

# Model size and training length. "auto" picks gpu if CUDA is available.
# The corpus is only a few million tokens, so the gpu model stays small
# (about 11M parameters) and relies on dropout and best-checkpoint saving.
PRESETS = {
    "cpu": dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.1,
                batch_size=32, steps=1500, lr=1e-3, eval_every=100,
                chat_steps=300, chat_lr=3e-4, chat_batch_size=16),
    "gpu": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2,
                batch_size=64, steps=6000, lr=6e-4, eval_every=250,
                chat_steps=600, chat_lr=1e-4, chat_batch_size=32),
}
MODEL_KEYS = ("n_layer", "n_head", "n_embd", "block_size", "dropout")


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_preset(name: str, device: str) -> str:
    return name if name != "auto" else ("gpu" if device != "cpu" else "cpu")


def autocast_and_scaler(device: str):
    """Mixed precision on CUDA only: bf16 on Ampere+, fp16 (with a scaler) on older cards
    such as the RTX 2080 Ti. Plain fp32 elsewhere."""
    if device != "cuda":
        return contextlib.nullcontext(), None
    if torch.cuda.get_device_capability()[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16), None
    return torch.autocast("cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")
