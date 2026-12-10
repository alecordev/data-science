"""After training: saving and loading model artifacts, sampling, decoding and chat replies."""
import json
import shutil
import time
from pathlib import Path

import torch

from config import TOKENIZER_DIR, EOT
from model import GPT, ModelConfig
from preprocessing import load_tokenizer, encode_messages


# ---------- artifacts ----------
# artifacts/<name>/ is self-contained: model.pt, config.json (architecture, stage, metrics)
# and tokenizer.json. Copy a folder to another machine and inference.py works there.
def save_artifact(out_dir: Path, model: GPT, stage: str, metrics: dict, extra: dict = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    shutil.copy(TOKENIZER_DIR / "tokenizer.json", out_dir / "tokenizer.json")
    info = {"stage": stage, "model": model.config.to_dict(), "params": model.num_params(),
            "metrics": metrics, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
    (out_dir / "config.json").write_text(json.dumps(info, indent=1))


def load_artifact(out_dir: Path, device: str = "cpu"):
    out_dir = Path(out_dir)
    if not (out_dir / "model.pt").exists():
        raise SystemExit(f"No model in {out_dir}. Train it first (see README).")
    info = json.loads((out_dir / "config.json").read_text())
    model = GPT(ModelConfig(**info["model"]))
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu"))
    return model.to(device).eval(), load_tokenizer(out_dir / "tokenizer.json"), info


# ---------- sampling ----------
def sample_next(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits / temperature
    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True)
        probs = sorted_logits.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p  # keep the smallest set reaching top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1)


@torch.no_grad()
def generate(model: GPT, ids: list, max_new_tokens: int = 200, temperature: float = 0.8,
             top_k: int = 50, top_p: float = 0.95, stop_id: int = None) -> list:
    """Return only the newly generated token ids. Stops early at stop_id (not included)."""
    device = next(model.parameters()).device
    block = model.config.block_size
    x = torch.tensor([ids], dtype=torch.long, device=device)
    new = []
    for _ in range(max_new_tokens):
        logits, _ = model(x[:, -block:])
        nxt = sample_next(logits[:, -1, :].float(), temperature, top_k, top_p)
        if stop_id is not None and nxt.item() == stop_id:
            break
        new.append(nxt.item())
        x = torch.cat([x, nxt], dim=1)
    return new


# ---------- text and chat helpers ----------
def complete(model, tok, prompt: str, **kw) -> str:
    """Base-model text continuation. Returns the prompt plus the continuation."""
    ids = tok.encode(prompt).ids
    return prompt + tok.decode(generate(model, ids, stop_id=tok.token_to_id(EOT), **kw))


def chat_reply(model, tok, messages: list, max_new_tokens: int = 150, **kw) -> str:
    """Reply to a conversation (list of {"role", "content"}); oldest turns are dropped to fit."""
    block = model.config.block_size
    msgs = list(messages)
    while True:
        ids, _ = encode_messages(tok, msgs, generation_prompt=True)
        if len(ids) + max_new_tokens <= block or len(msgs) <= 1:
            break
        msgs.pop(0)
        while msgs and msgs[0]["role"] != "user":
            msgs.pop(0)
    ids = ids[-(block - 1):]  # a single over-long message is cut from the left
    out = generate(model, ids, max_new_tokens=min(max_new_tokens, block - len(ids)),
                   stop_id=tok.token_to_id(EOT), **kw)
    return tok.decode(out).strip()
