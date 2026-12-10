"""Generate starter chat examples (sft/generated.jsonl and sft/val.jsonl).

The examples come from three sources: a few hand-written chat turns, questions about the
books in raw_docs/manifest.json, and "continue this passage" tasks built from docs/.
Put your own examples in any other sft/*.jsonl file (one {"messages": [...]} per line);
train.py reads all of them. sft/val.jsonl is always used for validation.
"""
import json
import random
import re

from config import DOCS, RAW_DOCS, SFT_DIR, SEED

HANDWRITTEN = [
    ("Hello!", "Hello! I am a small language model trained on classic books. What would you like to talk about?"),
    ("Hi there", "Hi! Ask me about the books I was trained on, or give me a passage to continue."),
    ("Who are you?", "I am a small language model trained from scratch on public-domain books. I can continue passages and answer simple questions about those books."),
    ("What can you do?", "I can continue a piece of text in the style of classic literature and answer simple questions about the books I was trained on."),
    ("Thank you", "You are welcome."),
    ("Thanks!", "Happy to help."),
    ("Goodbye", "Goodbye. Come back whenever you like."),
    ("How are you?", "I am a language model, so I have no feelings, but I am ready to help."),
    ("What is your name?", "I do not have a name. I am a small language model."),
    ("Are you a person?", "No. I am a small language model, a program that predicts the next word of a text."),
    ("Can you write a story?", "I can try. Give me the opening line and I will continue it."),
    ("Tell me about yourself.", "I am a small neural network trained on novels and essays in the public domain. My knowledge is limited to those books, and I can make mistakes."),
]


def sentences(par: str) -> list:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", par) if s.strip()]


def msg(q: str, a: str) -> dict:
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def book_questions(rng) -> list:
    path = RAW_DOCS / "manifest.json"
    if not path.exists():
        return []
    out = []
    by_author = {}
    for b in json.loads(path.read_text()).values():
        t = re.split(r"[;:]", b["title"])[0].strip()  # drop subtitles
        a = re.sub(r"^(graf|Emperor of Rome)\s+", "", b["author"])
        if not t or not a or len(t) > 60:
            continue
        by_author.setdefault(a, []).append(t)
        out += [msg(f"Who wrote {t}?", f"{a} wrote {t}."),
                msg(f"Who is the author of {t}?", f"The author of {t} is {a}."),
                msg(f"Who wrote the book \"{t}\"?", f"\"{t}\" was written by {a}.")]
    for a, titles in by_author.items():
        out.append(msg(f"Name a book by {a}.", f"{a} wrote {rng.choice(titles)}."))
        if len(titles) > 1:
            out.append(msg(f"Which books by {a} do you know?", f"I know {', '.join(titles[:-1])} and {titles[-1]}, all by {a}."))
    return out


def continuations(rng, n: int) -> list:
    pars = []
    for f in sorted(DOCS.glob("*.txt")):
        for p in f.read_text(encoding="utf-8").split("\n\n"):
            s = sentences(p)
            if 5 <= len(s) <= 12 and 400 <= len(p) <= 1200:
                pars.append(s)
    rng.shuffle(pars)
    out = []
    for s in pars[:n]:
        k = 2
        out.append(msg("Continue this passage:\n\n" + " ".join(s[:k]), " ".join(s[k:k + 3])))
    return out


def main() -> None:
    rng = random.Random(SEED)
    examples = ([msg(q, a) for q, a in HANDWRITTEN] * 3 + book_questions(rng) + continuations(rng, 600))
    rng.shuffle(examples)
    n_val = max(1, len(examples) // 10)
    SFT_DIR.mkdir(exist_ok=True)
    for name, rows in (("val.jsonl", examples[:n_val]), ("generated.jsonl", examples[n_val:])):
        with open(SFT_DIR / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)} examples")


if __name__ == "__main__":
    main()
