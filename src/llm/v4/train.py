"""Train the model in two stages.

  python train.py --stage base   # next-token prediction on docs  -> artifacts/base/
  python train.py --stage chat   # fine-tune base on sft/*.jsonl  -> artifacts/chat/

Runs on CUDA when available, otherwise CPU. Defaults come from the presets in config.py.
"""
import argparse
import math
import random
import time

import numpy as np
import torch

from config import (BASE_DIR, CHAT_DIR, SFT_DIR, PRESETS, MODEL_KEYS, SEED, pick_device,
                    pick_preset, autocast_and_scaler)
from evaluate import evaluate_tokens, evaluate_sft
from model import GPT, ModelConfig
from postprocessing import save_artifact, load_artifact
from preprocessing import load_tokens, load_sft, load_tokenizer, TOKENS_DIR
import json


def fit(model, device, get_batch, val_fn, steps, lr, eval_every, out_dir, stage, extra, warmup=None,
        grad_accum=1):
    """Generic loop: AdamW, warm-up + cosine decay, grad clipping, mixed precision,
    and saving the checkpoint with the best validation loss."""
    ctx, scaler = autocast_and_scaler(device)
    opt = model.make_optimizer(lr)
    warmup = warmup if warmup is not None else max(1, min(500, steps // 20))

    def lr_at(s):
        if s < warmup:
            return lr * (s + 1) / warmup
        p = (s - warmup) / max(1, steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    best, best_step, t0, tokens = float("inf"), 0, time.time(), 0
    history = []
    for step in range(steps + 1):
        if step % eval_every == 0 or step == steps:
            val = val_fn()
            history.append({"step": step, "val_loss": round(val, 4)})
            mark = ""
            if val < best:
                best, best_step, mark = val, step, " *saved"
                save_artifact(out_dir, model, stage, {"best_val_loss": best, "best_step": step,
                                                      "perplexity": math.exp(best)}, extra)
            print(f"step {step:5d}/{steps}  val loss {val:.3f}  ppl {math.exp(val):8.1f}  "
                  f"{tokens / max(time.time() - t0, 1e-9):,.0f} tok/s{mark}", flush=True)
            if step == steps:
                break
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):  # gradient accumulation: several micro-batches per update
            x, y = get_batch()
            with ctx:
                _, loss = model(x, y)
            (scaler.scale(loss / grad_accum) if scaler else loss / grad_accum).backward()
            tokens += x.numel()
        if scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if step % 50 == 0:
            print(f"step {step:5d}  train loss {loss.item():.3f}", flush=True)
    # record the full curve next to the best checkpoint
    info_path = out_dir / "config.json"
    info = json.loads(info_path.read_text())
    info["history"] = history
    info_path.write_text(json.dumps(info, indent=1))
    print(f"best val loss {best:.3f} (ppl {math.exp(best):.1f}) at step {best_step} -> {out_dir}")


def train_base(a, preset, device):
    meta = json.loads((TOKENS_DIR / "meta.json").read_text())
    cfg = ModelConfig(vocab_size=meta["vocab_size"], **{k: preset[k] for k in MODEL_KEYS})
    model = GPT(cfg).to(device)
    accum = a.grad_accum or preset["grad_accum"]
    print(f"base model: {model.num_params():,} parameters, train tokens {meta['train_tokens']:,}")
    train, val = load_tokens("train"), load_tokens("val")
    T, B = cfg.block_size, a.batch_size or preset["batch_size"]
    assert len(train) > T + 1 and len(val) > T + 1, "not enough tokens; add more docs"
    rng = np.random.default_rng(SEED)

    def get_batch():
        ix = rng.integers(0, len(train) - T - 1, B)
        x = np.stack([train[i:i + T] for i in ix]).astype(np.int64)
        y = np.stack([train[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    steps = a.steps or preset["steps"]
    seen = steps * B * accum * T
    print(f"{B} x {accum} sequences of {T} tokens per step = {B * accum * T:,} tokens; "
          f"{steps} steps see {seen:,} tokens = {seen / meta['train_tokens']:.1f} epochs")
    fit(model, device, get_batch, lambda: evaluate_tokens(model, val, B, device, max_batches=50),
        steps, a.lr or preset["lr"], preset["eval_every"], BASE_DIR, "base",
        {"preset": a.preset_name, "train_tokens": meta["train_tokens"], "effective_batch": B * accum},
        grad_accum=accum)


def train_chat(a, preset, device):
    model, tok, info = load_artifact(BASE_DIR, device)
    pad = tok.token_to_id("<|endoftext|>")
    block = model.config.block_size
    train_files = [f for f in sorted(SFT_DIR.glob("*.jsonl")) if f.name != "val.jsonl"]
    if not train_files or not (SFT_DIR / "val.jsonl").exists():
        raise SystemExit("Missing sft data. Run make_sft.py or add sft/*.jsonl and sft/val.jsonl.")
    train = [e for f in train_files for e in load_sft(tok, f, block)]
    val = load_sft(tok, SFT_DIR / "val.jsonl", block)
    B = a.batch_size or preset["chat_batch_size"]
    print(f"chat fine-tune from base ({info['params']:,} params): "
          f"{len(train)} train / {len(val)} val examples")
    from preprocessing import collate
    rng = random.Random(SEED)

    def get_batch():
        return collate(rng.sample(train, min(B, len(train))), pad, device)

    fit(model, device, get_batch, lambda: evaluate_sft(model, val, pad, B, device),
        a.steps or preset["chat_steps"], a.lr or preset["chat_lr"], max(10, preset["chat_steps"] // 15),
        CHAT_DIR, "chat", {"preset": a.preset_name, "base_val_loss": info["metrics"]["best_val_loss"],
                          "train_examples": len(train)}, warmup=10)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["base", "chat"], required=True)
    ap.add_argument("--preset", choices=["auto", *PRESETS], default="auto")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, help="override the preset's step count")
    ap.add_argument("--lr", type=float, help="override the preset's learning rate")
    ap.add_argument("--batch-size", type=int, help="micro-batch size (lower it if the GPU runs out of memory)")
    ap.add_argument("--grad-accum", type=int, help="micro-batches per update (base stage); raise it when lowering --batch-size")
    a = ap.parse_args()
    torch.manual_seed(SEED)
    device = pick_device(a.device)
    if device == "cpu":
        raise SystemExit("No GPU found. Training is only done on a GPU (CUDA or Apple MPS); run this on the GPU machine.")
    a.preset_name = pick_preset(a.preset, device)
    print(f"device {device}, preset {a.preset_name}")
    (train_base if a.stage == "base" else train_chat)(a, PRESETS[a.preset_name], device)


if __name__ == "__main__":
    main()
