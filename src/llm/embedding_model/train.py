"""Step 2: train the embedding model with contrastive learning (needs prepare.py first).

  python train.py                        # needs a GPU (CUDA or Apple MPS); refuses to run on a CPU
  python train.py --steps 5000 --batch-size 128

Every training example is a pair (anchor, positive) that should end up close together. The other positives in
the batch act as negatives (InfoNCE, symmetric, temperature 0.05), so a bigger batch is a harder test. Pairs come
from three sources, sampled afresh at every step:
  ict    "inverse cloze": one sentence of a passage (anchor) and the rest of the passage (positive). It needs no
         labels, so it works on books and web text too, and teaches that a sentence belongs with its context.
  title  an article's title (plus section heading) and one of its passages. Synthetic articles only.
  qa     a question and its answer from the hand-written chats in ../data/curated_chat/ (not the retrieval-format
         examples). Few pairs, but the closest thing to the real use: matching a question to text that answers it.
Validation uses held-out documents (chosen by a hash of the document id) and reports the in-batch top-1 accuracy:
how often the right positive is picked out of a batch of 128. Articles marked holdout by prepare.py are never used.
"""
import argparse
import json
import math
import random
import re
import shutil
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from config import (CURATED_CHAT, MODEL_DIR, MODEL_KEYS, PASSAGES, PRESETS, SEED, TOKENIZER, VOCAB_SIZE, CLS, SEP,
                    autocast_and_scaler, pick_device, pick_preset)
from model import Encoder, EncoderConfig

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
TEMPERATURE = 0.05


def is_val(key: str) -> bool:
    """About 2% of documents (and of questions) are validation, chosen by hash so the split is stable."""
    return zlib.crc32(key.encode("utf-8")) % 50 == 0


def load_qa() -> list:
    """(question, answer) from the first turn of every curated chat block."""
    pairs = []
    for f in sorted(CURATED_CHAT.glob("*.chat")):
        for block in re.split(r"^###.*$", f.read_text(encoding="utf-8"), flags=re.M):
            m = re.match(r"\s*U:\s?(.*?)\n(?:A:)\s?(.*?)(?=\nU:|\Z)", block, flags=re.S)
            if m and len(m[2].split()) >= 4:
                pairs.append((m[1].strip(), m[2].strip()))
    return pairs


class PairSampler:
    """Draws (anchor, positive) text pairs from the training or the validation pool."""

    def __init__(self, split: str, weights: dict):
        rows = [json.loads(l) for l in open(PASSAGES, encoding="utf-8")]
        rows = [r for r in rows if not r["holdout"] and is_val(r["doc"]) == (split == "val")]
        self.ict = [r["text"] for r in rows if len(SENTENCE_END.split(r["text"])) >= 3]
        self.title = [r for r in rows if r["source"] == "synthetic" and r["title"]]
        self.qa = [p for p in load_qa() if is_val(p[0]) == (split == "val")]
        self.weights = {k: w for k, w in weights.items() if getattr(self, k)}

    def counts(self) -> str:
        return f"ict {len(self.ict):,}, title {len(self.title):,}, qa {len(self.qa):,}"

    def sample(self, rng: random.Random):
        kind = rng.choices(list(self.weights), list(self.weights.values()))[0]
        if kind == "qa":
            return rng.choice(self.qa)
        if kind == "title":
            r = rng.choice(self.title)
            return (f"{r['title']}: {r['section']}" if r["section"] else r["title"]), r["text"]
        sentences = SENTENCE_END.split(rng.choice(self.ict))
        i = rng.randrange(len(sentences))
        rest = sentences[:i] + sentences[i + 1:] if rng.random() < 0.9 else sentences   # sometimes keep the sentence
        return sentences[i], " ".join(rest)

    def batch(self, n: int, rng: random.Random):
        pairs = [self.sample(rng) for _ in range(n)]
        return [p[0] for p in pairs], [p[1] for p in pairs]


def encode_ids(tok: Tokenizer, texts: list, max_len: int, device: str) -> torch.Tensor:
    cls, sep = tok.token_to_id(CLS), tok.token_to_id(SEP)
    seqs = [[cls] + e.ids[:max_len - 2] + [sep] for e in tok.encode_batch(texts, add_special_tokens=False)]
    out = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = torch.tensor(s)
    return out.to(device)


def contrastive_loss(a: torch.Tensor, p: torch.Tensor):
    logits = a @ p.T / TEMPERATURE
    target = torch.arange(len(a), device=a.device)
    loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
    return loss, (logits.argmax(1) == target).float().mean().item()


@torch.no_grad()
def evaluate(model, tok, val_pairs, max_len, device, batch=128):
    model.eval()
    losses, accs = [], []
    for i in range(0, len(val_pairs[0]) - batch + 1, batch):
        a = model(encode_ids(tok, val_pairs[0][i:i + batch], max_len, device))
        p = model(encode_ids(tok, val_pairs[1][i:i + batch], max_len, device))
        loss, acc = contrastive_loss(a, p)
        losses.append(loss.item())
        accs.append(acc)
    model.train()
    return float(np.mean(losses)), float(np.mean(accs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="auto", choices=["auto", *PRESETS])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--mix", default="ict=0.7,title=0.15,qa=0.15", help="share of each pair source")
    a = ap.parse_args()
    if not PASSAGES.exists():
        raise SystemExit("Run prepare.py first.")
    device = pick_device(a.device)
    if device == "cpu":
        raise SystemExit("No GPU found. Training is only done on a GPU (CUDA or Apple MPS); run this on the GPU machine.")
    name = pick_preset(a.preset, device)
    P = PRESETS[name]
    steps, lr, B = a.steps or P["steps"], a.lr or P["lr"], a.batch_size or P["batch_size"]
    weights = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    tok = Tokenizer.from_file(str(TOKENIZER))
    tok.no_truncation()
    train, val = PairSampler("train", weights), PairSampler("val", weights)
    print(f"device {device}, preset {name}; train pairs available: {train.counts()}; val: {val.counts()}")
    vrng = random.Random(SEED + 1)
    val_pairs = val.batch(1024, vrng)

    model = Encoder(EncoderConfig(vocab_size=VOCAB_SIZE, **{k: P[k] for k in MODEL_KEYS})).to(device)
    print(f"{model.num_params():,} parameters, batch {B}, {steps} steps")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    warm = max(1, steps // 20)
    schedule = lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    ctx, scaler = autocast_and_scaler(device)
    best, history, t0 = float("inf"), [], time.time()
    for step in range(steps + 1):
        if step % P["eval_every"] == 0 or step == steps:
            vloss, vacc = evaluate(model, tok, val_pairs, P["max_len"], device)
            tag = ""
            if vloss < best:
                best, tag = vloss, "*saved"
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), MODEL_DIR / "model.pt")
                shutil.copy(TOKENIZER, MODEL_DIR / "tokenizer.json")
                (MODEL_DIR / "config.json").write_text(json.dumps({
                    "model": model.config.to_dict(), "preset": name, "params": model.num_params(), "step": step,
                    "val_loss": vloss, "val_top1_in_batch_128": vacc, "mix": weights, "steps": steps, "batch_size": B,
                    "history": history + [{"step": step, "val_loss": vloss, "val_acc": vacc}]}, indent=1))
            history.append({"step": step, "val_loss": round(vloss, 4), "val_acc": round(vacc, 4)})
            print(f"step {step:5d}/{steps}  val loss {vloss:.3f}  top-1 in batch of 128 {vacc:.3f}  "
                  f"{(time.time() - t0) / 60:.1f} min {tag}", flush=True)
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr * schedule(step)
        anchors, positives = train.batch(B, rng)
        xa, xp = (encode_ids(tok, t, P["max_len"], device) for t in (anchors, positives))
        with ctx:
            loss, acc = contrastive_loss(model(xa), model(xp))
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt) if scaler else opt.step()
        if scaler:
            scaler.update()
    print(f"best val loss {best:.3f} -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
