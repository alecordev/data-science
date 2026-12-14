"""Use a trained model.

  python inference.py --model base --prompt "It was a dark and stormy night"
  python inference.py --model chat            # interactive chat, empty line or Ctrl-D to quit
  python inference.py --rag                   # chat that looks up passages first (needs rag_prep.py + rag_index.py)

With --rag, each question is searched in rag/rag.sqlite. If a passage is related enough (see rag.py), the
model is shown the best passages together with the question and told to answer only from them; the sources
are printed under the reply. Unrelated questions (small talk, general knowledge) are sent unchanged.
The chat model must be trained on data from this folder's make_sft.py (it includes the grounded format).
"""
import argparse

import torch

from config import BASE_DIR, CHAT_DIR, RAG_DB, pick_device
from postprocessing import load_artifact, complete, chat_reply
from preprocessing import encode_messages
from rag import Retriever, build_rag_prompt


def grounded_message(tok, retriever, question: str, block_size: int, reserve: int, k: int, min_score=None):
    """Return (message for the model, passages used). The passages are dropped, or the last one shortened,
    until the prompt leaves `reserve` tokens of the context window for the reply."""
    hits = retriever.search(question, k, min_score)
    texts = [h["text"] for h in hits]
    while texts:
        msg = build_rag_prompt(question, texts)
        if len(encode_messages(tok, [{"role": "user", "content": msg}], generation_prompt=True)[0]) <= block_size - reserve:
            return msg, hits[:len(texts)]
        if len(texts) > 1:
            texts.pop()
        elif len(texts[0].split()) > 20:
            texts[0] = " ".join(texts[0].split()[:int(len(texts[0].split()) * 0.8)])
        else:
            break
    return question, []   # the model's context window is too small to hold any passage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["base", "chat"], default="chat")
    ap.add_argument("--prompt", help="base: text to continue; chat: a single message (non-interactive)")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--rag", action="store_true", help="chat only: retrieve passages for each question")
    ap.add_argument("--rag-k", type=int, default=2, help="passages to retrieve (fewer are used if the context is short)")
    ap.add_argument("--min-score", type=float, help="relevance threshold (default: the embedder's, see rag.py)")
    ap.add_argument("--rag-db", default=RAG_DB)
    ap.add_argument("--show-prompt", action="store_true", help="print the full prompt sent to the model")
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

    retriever = Retriever(a.rag_db) if a.rag and a.model == "chat" else None
    block = model.config.block_size
    reserve = min(a.max_new_tokens, block // 3)
    history = []
    while True:
        try:
            msg = a.prompt if a.prompt and not history else input("you> ")
        except EOFError:
            break
        if not msg.strip():
            break
        sources, sent = [], msg
        if retriever:
            sent, sources = grounded_message(tok, retriever, msg, block, reserve, a.rag_k, a.min_score)
            if a.show_prompt:
                print(f"--- prompt ---\n{sent}\n--------------")
        history.append({"role": "user", "content": msg})   # later turns keep the plain question, not the passages
        reply = chat_reply(model, tok, history[:-1] + [{"role": "user", "content": sent}], **kw)
        history.append({"role": "assistant", "content": reply})
        print(f"bot> {reply}")
        if retriever:
            print("     sources: " + (", ".join(f"{h['id']} ({h['score']:.2f})" for h in sources) or "none (answered without passages)"))
        print()
        if a.prompt:
            break


if __name__ == "__main__":
    main()
