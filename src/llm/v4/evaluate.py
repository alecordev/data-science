"""Evaluate a trained model: validation loss, perplexity and sample generations.

Usage: python evaluate.py --model base|chat [--device auto]
"""
import argparse
import math

import numpy as np
import torch

from config import BASE_DIR, CHAT_DIR, SFT_DIR, autocast_and_scaler, pick_device
from postprocessing import load_artifact, complete, chat_reply
from preprocessing import load_tokens, load_sft, collate

BASE_PROMPTS = ["The French Revolution began in 1789 when", "Photosynthesis is the process by which",
                "A relational database stores data in", "It was a dark and stormy night"]
CHAT_PROMPTS = ["Hello! Who are you?", "Explain what a black hole is in two sentences.",
                "Give me three tips for sleeping better.", "Write a short poem about the sea."]


@torch.no_grad()
def evaluate_tokens(model, data: np.ndarray, batch_size: int, device: str, max_batches: int = None) -> float:
    """Mean cross-entropy over non-overlapping windows. With max_batches, the windows are spread
    evenly over the whole stream (it mixes several sources, so the first windows would not do)."""
    model.eval()
    T = model.config.block_size
    starts = list(range(0, len(data) - T - 1, T))
    if max_batches is not None and len(starts) > max_batches * batch_size:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_batches * batch_size).astype(int)]
    ctx, _ = autocast_and_scaler(device)
    losses = []
    for b in range(0, len(starts), batch_size):
        if max_batches is not None and len(losses) >= max_batches:
            break
        s = starts[b:b + batch_size]
        x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in s]).to(device)
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in s]).to(device)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def evaluate_sft(model, examples: list, pad_id: int, batch_size: int, device: str) -> float:
    """Mean loss per assistant token over chat examples."""
    model.eval()
    ctx, _ = autocast_and_scaler(device)
    total, count = 0.0, 0
    for b in range(0, len(examples), batch_size):
        x, y = collate(examples[b:b + batch_size], pad_id, device)
        with ctx:
            _, loss = model(x, y)
        n = (y != -100).sum().item()
        total += loss.item() * n
        count += n
    return total / max(count, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["base", "chat"], default="base")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    model, tok, info = load_artifact(BASE_DIR if args.model == "base" else CHAT_DIR, device)
    print(f"{args.model} model: {info['params']:,} parameters on {device}; saved {info['saved_at']}")

    loss = evaluate_tokens(model, load_tokens("val"), 32, device)
    print(f"validation text: loss {loss:.3f}, perplexity {math.exp(loss):.1f}, "
          f"{loss / math.log(2):.2f} bits/token")
    if args.model == "chat":
        sft_val = SFT_DIR / "val.jsonl"
        if sft_val.exists():
            ex = load_sft(tok, sft_val, model.config.block_size)
            print(f"chat validation: loss {evaluate_sft(model, ex, tok.token_to_id('<|endoftext|>'), 16, device):.3f}"
                  f" on {len(ex)} examples")

    torch.manual_seed(0)
    print("\n--- samples ---")
    for p in (BASE_PROMPTS if args.model == "base" else CHAT_PROMPTS):
        out = (complete(model, tok, p, max_new_tokens=80) if args.model == "base"
               else chat_reply(model, tok, [{"role": "user", "content": p}]))
        print(f">>> {p}\n{out}\n")


if __name__ == "__main__":
    main()
