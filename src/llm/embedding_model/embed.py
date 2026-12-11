"""Use the trained embedding model.

  python embed.py "How do vaccines work?" "Vaccines train the immune system." "The Nile is a river."
      -> prints the cosine similarity of the first text to each of the others

In code:
  from embed import Embedder
  vectors = Embedder().encode(["some text", "more text"])   # numpy array (n, dim), each row has length 1
"""
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from config import CLS, MODEL_DIR, SEP, pick_device
from model import Encoder, EncoderConfig


class Embedder:
    name = "own"

    def __init__(self, model_dir: Path = MODEL_DIR, device: str = "cpu"):
        import json
        model_dir = Path(model_dir)
        if not (model_dir / "model.pt").exists():
            raise SystemExit(f"No model in {model_dir}. Run prepare.py and train.py first.")
        info = json.loads((model_dir / "config.json").read_text())
        self.model = Encoder(EncoderConfig(**info["model"]))
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
        self.model.to(device).eval()
        self.device, self.max_len, self.dim = device, info["model"]["max_len"], info["model"]["n_embd"]
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.no_truncation()
        self.info = info

    @torch.no_grad()
    def encode(self, texts: list, batch_size: int = 64) -> np.ndarray:
        cls, sep = self.tok.token_to_id(CLS), self.tok.token_to_id(SEP)
        out = []
        # sort by length so batches hold similar lengths (less padding); put the results back in order
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            seqs = [[cls] + e.ids[:self.max_len - 2] + [sep]
                    for e in self.tok.encode_batch([texts[i] for i in idx], add_special_tokens=False)]
            x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
            for i, q in enumerate(seqs):
                x[i, :len(q)] = torch.tensor(q)
            out.append(self.model(x.to(self.device)).cpu().numpy())
        vectors = np.vstack(out).astype(np.float32)
        result = np.empty_like(vectors)
        result[order] = vectors
        return result


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    texts = sys.argv[1:]
    v = Embedder(device=pick_device()).encode(texts)
    for t, s in zip(texts[1:], v[1:] @ v[0]):
        print(f"{s:6.3f}  {t}")


if __name__ == "__main__":
    main()
