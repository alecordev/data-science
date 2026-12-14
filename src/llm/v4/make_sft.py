"""Build chat training data from public instruction sets (sft/train.jsonl and sft/val.jsonl).

  python make_sft.py                       # defaults below
  python make_sft.py --max-per-source 5000 --max-tokens 1024

Sources (streamed from Hugging Face, so it needs network access and a trained tokenizer):
  dolly         databricks/databricks-dolly-15k (human-written instructions, CC BY-SA 3.0)
  everyday      HuggingFaceTB/smoltalk, everyday-conversations (short multi-turn chat)
  constraints   HuggingFaceTB/smoltalk, smol-constraints (instructions with explicit constraints)
  rewrite       HuggingFaceTB/smoltalk, smol-rewrite (rewrite or edit a text)
  summarize     HuggingFaceTB/smoltalk, smol-summarize (summarise a text)
  rag           Dolly questions with a passage, rewritten into the retrieval prompt format (rag.py): answerable,
                answerable beside a distractor passage, and unanswerable ("The text does not say."). Needed by
                inference.py --rag. Plus ~30 hand-written grounded examples (rag_examples.py), always included.
  magpie        HuggingFaceTB/smoltalk, smol-magpie-ultra (varied general chat, but answers are long:
                under 1% fit in 512 tokens, so it is off by default and scans the whole set)
Plus a few hand-written identity turns and the curated conversations in ../data/curated_chat/*.chat
(tracked, hand-written; format: blocks starting with "###", turns starting "U:" and "A:"; repeated
--curated-repeat times because they are the highest quality data). System messages are dropped, and examples longer than
--max-tokens are skipped (not truncated, so the model never learns to stop mid-sentence).
Put your own examples in any other sft/*.jsonl file; train.py reads them all.
sft/val.jsonl is held out for validation. Check each dataset's licence before reuse.
"""
import argparse
import json
import random
import re

from datasets import load_dataset

from config import ROOT, SFT_DIR, TOKENIZER_DIR, SEED
from preprocessing import load_tokenizer, encode_messages
from rag import NOT_IN_TEXT, build_rag_prompt
from rag_examples import GROUNDED

IDENTITY = [
    ("Hello!", "Hello! I am a small language model trained from scratch. How can I help?"),
    ("Hi there", "Hi! Ask me a question or give me a short task."),
    ("Who are you?", "I am a small language model, trained from scratch on web text, Wikipedia and books. I can make mistakes, so please check important facts."),
    ("What can you do?", "I can answer simple questions, explain concepts, summarise short texts and continue a piece of writing. I am small, so my knowledge is limited."),
    ("Thank you", "You are welcome."),
    ("Thanks!", "Happy to help."),
    ("Goodbye", "Goodbye. Come back whenever you like."),
    ("How are you?", "I am a language model, so I have no feelings, but I am ready to help."),
    ("What is your name?", "I do not have a name. I am a small language model."),
    ("Are you a person?", "No. I am a small language model, a program that predicts the next word of a text."),
]


CURATED_DIR = ROOT.parent / "data" / "curated_chat"


def parse_chat(text: str, name: str = "?"):
    """Parse the .chat format into lists of {"role", "content"} turns. Raises ValueError on a bad block."""
    out = []
    for n, block in enumerate(re.split(r"^###.*$", text, flags=re.M)):
        if not block.strip():
            continue
        turns = []
        for line in block.strip("\n").split("\n"):
            m = re.match(r"^([UA]):\s?(.*)$", line)
            if m:
                turns.append({"role": "user" if m[1] == "U" else "assistant", "content": m[2]})
            elif turns:
                turns[-1]["content"] += "\n" + line
            else:
                raise ValueError(f"{name} block {n}: text before first turn")
        for t in turns:
            t["content"] = t["content"].strip()
        ex = as_example(turns)
        if ex is None:
            raise ValueError(f"{name} block {n}: turns must alternate U/A, start with U, end with A: {turns[0]['content'][:50]!r}")
        out.append(ex)
    return out


def grounded_examples():
    """The hand-written retrieval-format conversations in rag_examples.py."""
    for passages, question, answer in GROUNDED:
        yield [{"role": "user", "content": build_rag_prompt(question, passages)}, {"role": "assistant", "content": answer}]


def curated():
    for f in sorted(CURATED_DIR.glob("*.chat")):
        yield from parse_chat(f.read_text(encoding="utf-8"), f.name)
    yield from grounded_examples()


def as_example(turns: list):
    """Keep user/assistant turns only, starting with user, alternating, ending with assistant."""
    turns = [{"role": t["role"], "content": t["content"].strip()} for t in turns if t["role"] != "system"]
    if len(turns) < 2 or len(turns) % 2:
        return None
    if any(t["role"] != ("user" if i % 2 == 0 else "assistant") or not t["content"]
           for i, t in enumerate(turns)):
        return None
    return turns


def dolly():
    for r in load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True):
        q = r["instruction"].strip() + (f"\n\n{r['context'].strip()}" if r["context"].strip() else "")
        yield [{"role": "user", "content": q}, {"role": "assistant", "content": r["response"]}]


def rag_dolly():
    """Dolly questions that come with a passage (closed_qa, information_extraction), in the retrieval prompt format
    used by inference.py --rag. Three variants teach what retrieval will actually produce:
      answerable with one passage; answerable with a second, unrelated passage next to it (a distractor);
      unanswerable (the passage belongs to a different question) -> "The text does not say." """
    recs = [r for r in load_dataset("databricks/databricks-dolly-15k", split="train")
            if r["category"] in ("closed_qa", "information_extraction") and r["context"].strip() and r["response"].strip()]
    rng = random.Random(SEED)
    ask = lambda q, passages, a: [{"role": "user", "content": build_rag_prompt(q, passages)}, {"role": "assistant", "content": a}]
    for i, r in enumerate(recs):
        q, ctx = r["instruction"].strip(), r["context"].strip()
        other = recs[rng.randrange(len(recs))]["context"].strip()
        if other == ctx:
            continue
        if i % 3 == 1:
            yield ask(q, rng.sample([ctx, other], 2), r["response"])
        else:
            yield ask(q, [ctx], r["response"])
        if i % 4 == 0:
            yield ask(q, [other], NOT_IN_TEXT)


def smoltalk(config: str):
    ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True)
    for r in ds.shuffle(seed=SEED, buffer_size=5000):
        yield r["messages"]


SOURCES = {"dolly": dolly, "rag": rag_dolly, "everyday": lambda: smoltalk("everyday-conversations"),
           "constraints": lambda: smoltalk("smol-constraints"), "rewrite": lambda: smoltalk("smol-rewrite"),
           "summarize": lambda: smoltalk("smol-summarize"), "magpie": lambda: smoltalk("smol-magpie-ultra")}
DEFAULT_SOURCES = ["dolly", "everyday", "constraints", "rewrite", "summarize", "rag"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-per-source", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=1024, help="match the model's block_size (skip longer examples)")
    ap.add_argument("--sources", nargs="+", choices=list(SOURCES), default=DEFAULT_SOURCES)
    ap.add_argument("--curated-repeat", type=int, default=3, help="times each curated conversation is included")
    ap.add_argument("--val", type=int, default=500, help="validation examples")
    a = ap.parse_args()
    if not (TOKENIZER_DIR / "tokenizer.json").exists():
        raise SystemExit("Run preprocessing.py first (the tokenizer is needed to measure lengths).")
    tok = load_tokenizer()
    rng = random.Random(SEED)

    examples = [[{"role": "user", "content": q}, {"role": "assistant", "content": r}] for q, r in IDENTITY] * 3
    cur = []
    for ex in curated():
        if len(encode_messages(tok, ex)[0]) <= a.max_tokens:
            cur.append(ex)
        else:
            print("curated example too long, skipped:", ex[0]["content"][:60])
    rng.shuffle(cur)
    cur_val, cur_train = cur[:len(cur) // 20], cur[len(cur) // 20:]   # held out once, never repeated
    print(f"curated: {len(cur_train):,} train x {a.curated_repeat}, {len(cur_val):,} validation")
    for name in a.sources:
        kept = seen = 0
        for turns in SOURCES[name]():
            seen += 1
            ex = as_example(turns)
            if ex and len(encode_messages(tok, ex)[0]) <= a.max_tokens:
                examples.append(ex)
                kept += 1
                if kept >= a.max_per_source:
                    break
        print(f"{name}: kept {kept:,} of {seen:,} examples read")
    rng.shuffle(examples)
    n_val = min(a.val, max(1, len(examples) // 20))
    val_rows = examples[:n_val] + cur_val
    train_rows = examples[n_val:] + cur_train * a.curated_repeat
    rng.shuffle(train_rows)
    SFT_DIR.mkdir(exist_ok=True)
    for name, rows in (("val.jsonl", val_rows), ("train.jsonl", train_rows)):
        with open(SFT_DIR / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"messages": r}, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows):,} examples")


if __name__ == "__main__":
    main()
