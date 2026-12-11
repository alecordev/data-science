"""Consolidate chapter files in synthetic_docs/ into books in synthetic_books/.

  python build_book.py              # build every book
  python build_book.py thinking     # build one (by prefix)

A book is a set of chapter files named <prefix>-NN-<slug>-ai-generated.md. Each book gets a title page,
a contents list and the chapters in order (each "# Title" becomes "## Chapter N: Title"; deeper headings
move down one level). synthetic_books/ is NOT read by the v1/v2 pipelines (they read the chapter files),
so the text is not counted twice in training. Standard library only.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAPTERS = HERE / "synthetic_docs"
OUT_DIR = HERE / "synthetic_books"
NOTE = ("*This book was written by an AI model as synthetic training text. Facts, figures and research summaries "
        "are given from general knowledge without checking original sources, and may contain errors. "
        "Check important details elsewhere before relying on them.*")

BOOKS = {
    "communication": ("The Craft of Clear Communication",
                      "Listening, asking, answering, writing, explaining and reasoning with evidence",
                      "This book is about the everyday craft of making yourself understood and understanding others: how to "
                      "listen, ask and answer questions well, write plain and precise prose, explain ideas, handle difficult "
                      "conversations, argue honestly, choose the right channel, and communicate evidence and uncertainty."),
    "thinking": ("Thinking It Through",
                 "Worked problems and plain reasoning for everyday life",
                 "This book teaches practical reasoning by working through problems step by step: arithmetic, estimation, "
                 "units, money, time, logic, probability, data, decisions, troubleshooting and claims. Every chapter shows "
                 "the reasoning, checks the answer, and ends with exercises."),
    "everyday": ("The Everyday Handbook",
                 "How things work and how to do them",
                 "This handbook explains how common things work and how to handle everyday tasks: cooking, cleaning, home "
                 "care, money, health literacy, technology, travel, living with others, work, vehicles and emergencies. It "
                 "gives general information only. Practices vary by country, product and person; it is not medical, legal, "
                 "financial or electrical advice, and a qualified professional should be consulted when the stakes are high."),
    "stories": ("Small Stories and Real Conversations",
                "Short fiction, dialogues, fables and tales in plain modern English",
                "This book is a collection of short stories, realistic conversations, fables, small mysteries and nature "
                "writing. The conversations are written as lines of dialogue, so they also serve as models of how people "
                "ask, answer, explain, disagree and help each other."),
    "writing": ("The Writer's Companion",
                "Models for everyday writing: emails, summaries, explanations, reports, letters and rewrites",
                "This companion gives worked models of the writing most people do: emails, messages, summaries, "
                "explanations, reports, letters, descriptions, arguments, instructions and results, with before-and-after "
                "rewrites, checklists and exercises."),
}


def build(prefix: str) -> None:
    title, subtitle, about = BOOKS[prefix]
    files = sorted(CHAPTERS.glob(f"{prefix}-[0-9][0-9]-*-ai-generated.md"))
    if not files:
        print(f"{prefix}: no chapter files found, skipped")
        return
    chapters = []
    for n, f in enumerate(files, 1):
        text = f.read_text(encoding="utf-8").strip()
        m = re.match(r"# (.+?)\n", text)
        body = text[m.end():]
        body = re.sub(r"^\s*\*Chapter \d+ of [^*]+\*\s*", "", body)  # standalone-file subtitle
        body = re.sub(r"^(#{2,5}) ", lambda g: g.group(1) + "# ", body, flags=re.M)  # one level down
        chapters.append((n, m.group(1).strip(), body.strip()))
    toc = "\n".join(f"{n}. {t}" for n, t, _ in chapters)
    parts = [f"# {title}\n\n*{subtitle}*\n\n{NOTE}\n\n## About this book\n\n{about}", "## Contents\n\n" + toc]
    parts += [f"## Chapter {n}: {t}\n\n{b}" for n, t, b in chapters]
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / (re.sub(r"[^a-z0-9]+", "-", title.lower().replace("'", "")).strip("-") + "-ai-generated.md")
    out.write_text("\n\n---\n\n".join(parts) + "\n", encoding="utf-8")
    words = sum(len(f.read_text(encoding="utf-8").split()) for f in files)
    print(f"{prefix}: {len(chapters)} chapters, about {words:,} words -> {out.name}")


def main() -> None:
    wanted = sys.argv[1:] or list(BOOKS)
    for prefix in wanted:
        build(prefix)


if __name__ == "__main__":
    main()
