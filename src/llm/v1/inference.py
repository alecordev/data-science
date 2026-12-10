"""Use a trained model.

  python inference.py --model base --prompt "It was a dark and stormy night"
  python inference.py --model chat            # interactive chat, empty line or Ctrl-D to quit
"""
import argparse

import torch

from config import BASE_DIR, CHAT_DIR, pick_device
from postprocessing import load_artifact, complete, chat_reply


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["base", "chat"], default="chat")
    ap.add_argument("--prompt", help="base: text to continue; chat: a single message (non-interactive)")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.seed is not None:
        torch.manual_seed(a.seed)
    model, tok, _ = load_artifact(BASE_DIR if a.model == "base" else CHAT_DIR, pick_device(a.device))
    kw = dict(max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p)

    if a.model == "base":
        prompts = [a.prompt] if a.prompt else iter(lambda: input("prompt> "), "")
        for p in prompts:
            print(complete(model, tok, p, **kw), "\n")
        return

    history = []
    while True:
        try:
            msg = a.prompt if a.prompt and not history else input("you> ")
        except EOFError:
            break
        if not msg.strip():
            break
        history.append({"role": "user", "content": msg})
        reply = chat_reply(model, tok, history, **kw)
        history.append({"role": "assistant", "content": reply})
        print(f"bot> {reply}\n")
        if a.prompt:
            break


if __name__ == "__main__":
    main()
