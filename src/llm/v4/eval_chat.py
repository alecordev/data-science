"""Answer-quality check for a trained chat model: ~100 fixed prompts with automatic pass/fail rules.

  python eval_chat.py                                   # this folder's artifacts/chat
  python eval_chat.py --show                            # also print every failing prompt and the reply
  uv run --project ../v3 python eval_chat.py --code ../v3   # score another version's model with the same prompts

Validation loss does not say whether a model follows instructions, so this runs the prompts in eval_prompts.jsonl
with greedy decoding (temperature 0: the same model gives the same replies) and applies simple rules per prompt:
  any       at least one of these phrases must appear in the reply
  none      none of these may appear (for example brand names the model must not claim to be)
  max_words the reply must not be longer than this
Categories: identity, knowledge, conduct, math, code, text, grounded (answer from a given passage), unanswerable
(the passage lacks the answer: the model must say so) and multi_turn.
A prompt whose text also appears in data/curated_chat/ is marked "seen": the model may have memorised it, so compare
models on the "unseen" score. The rules are crude (a right answer worded differently fails, a lucky substring passes),
so use the scores to compare models, and read the replies in eval_results/<name>.json before trusting a number.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def code_dir() -> Path:
    """--code must be known before the project modules are imported, so that another version's code can be used."""
    argv = sys.argv
    if "--code" in argv and argv.index("--code") + 1 < len(argv):
        return Path(argv[argv.index("--code") + 1]).resolve()
    return HERE


CODE = code_dir()
sys.path.insert(0, str(CODE))
from config import CHAT_DIR, SHARED_DATA, pick_device   # noqa: E402  (from the folder given by --code)
from postprocessing import load_artifact, chat_reply     # noqa: E402
from rag import build_rag_prompt                         # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def curated_prompts() -> set:
    seen = set()
    for f in (SHARED_DATA / "curated_chat").glob("*.chat"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("U:"):
                seen.add(norm(line[2:]))
    return seen


def has(reply: str, term: str) -> bool:
    """Terms of up to 3 characters must be whole words; longer ones may be the start of a word (so 'memor' matches 'memorise')."""
    term = term.strip().lower().replace("’", "'")
    tail = r"(?![a-z0-9])" if len(term) <= 3 else ""
    return re.search(r"(?<![a-z0-9])" + re.escape(term) + tail, reply) is not None


def judge(item: dict, reply: str):
    low = reply.lower().replace("’", "'")
    if not reply.strip():
        return False, "empty reply"
    if item.get("any") and not any(has(low, t) for t in item["any"]):
        return False, "none of the expected phrases: " + ", ".join(item["any"][:4])
    bad = [t for t in item.get("none", []) if has(low, t)]
    if bad:
        return False, "contains " + ", ".join(bad)
    if item.get("max_words") and len(reply.split()) > item["max_words"]:
        return False, f"longer than {item['max_words']} words"
    return True, ""


def ask(model, tok, item: dict, max_new_tokens: int) -> str:
    kw = dict(max_new_tokens=max_new_tokens, temperature=0)
    if "turns" in item:
        msgs = []
        for turn in item["turns"]:
            msgs.append({"role": "user", "content": turn})
            reply = chat_reply(model, tok, msgs, **kw)
            msgs.append({"role": "assistant", "content": reply})
        return reply
    text = build_rag_prompt(item["question"], item["passages"]) if "passages" in item else item["prompt"]
    return chat_reply(model, tok, [{"role": "user", "content": text}], **kw)


def first_text(item: dict) -> str:
    return item.get("prompt") or item.get("question") or item["turns"][-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", help="folder of the version whose code and model to use (default: this folder)")
    ap.add_argument("--artifacts", help="model folder (default: <code>/artifacts/chat)")
    ap.add_argument("--prompts", default=str(HERE / "eval_prompts.jsonl"))
    ap.add_argument("--name", help="result file name in eval_results/ (default: the code folder's name)")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--show", action="store_true", help="print each failing prompt, the reply and the reason")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    items = [json.loads(line) for line in open(a.prompts, encoding="utf-8") if line.strip()]
    model, tok, info = load_artifact(a.artifacts or CHAT_DIR, pick_device(a.device))
    seen_set = curated_prompts()
    print(f"{len(items)} prompts, model {CODE.name}: {info['params']:,} parameters, "
          f"val loss {info['metrics']['best_val_loss']:.3f}, greedy decoding")

    rows, stats = [], defaultdict(lambda: [0, 0])
    for item in items:
        reply = ask(model, tok, item, a.max_new_tokens)
        ok, why = judge(item, reply)
        seen = norm(first_text(item)) in seen_set
        rows.append({**item, "reply": reply, "pass": ok, "reason": why, "seen_in_training": seen})
        for key in (item["category"], "ALL", "ALL unseen" if not seen else "ALL seen"):
            stats[key][0] += ok
            stats[key][1] += 1
        if a.show and not ok:
            print(f"\n[{item['id']}] {first_text(item)}\n  reply: {reply}\n  fail: {why}")

    print()
    for key in sorted(stats, key=lambda k: (k.startswith("ALL"), k)):
        p, n = stats[key]
        print(f"{key:14s} {p:3d}/{n:<3d} {100 * p / max(n, 1):5.1f}%")
    out = HERE / "eval_results"
    out.mkdir(exist_ok=True)
    path = out / f"{a.name or CODE.name}.json"
    path.write_text(json.dumps({"model": info.get("model"), "params": info["params"],
                                "scores": {k: {"passed": p, "total": n} for k, (p, n) in stats.items()},
                                "results": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nreplies and reasons saved to {path}")


if __name__ == "__main__":
    main()
