"""Download public-domain reference books from Project Gutenberg into raw_docs/.

Usage: python download_reference.py [--limit N]

Books that already exist are skipped. Titles and authors are read from each
file's own header and saved to raw_docs/manifest.json (used by make_sft.py).
"""
import argparse
import json
import re
import time
import urllib.request

from config import RAW_DOCS

# Project Gutenberg ebook numbers. The real title is read from each file.
BOOK_IDS = [
    1342, 158, 161, 105, 121, 141,          # Austen
    11, 12,                                  # Carroll
    1661, 2852, 244,                         # Conan Doyle
    84, 2701, 345,                           # Shelley, Melville, Stoker
    1400, 98, 730, 766, 786,                 # Dickens
    1260, 768, 174, 120, 43,                 # Brontes, Wilde, Stevenson
    76, 74, 35, 36, 5230, 215,               # Twain, Wells, London
    521, 829, 16, 55, 64317, 219,            # Defoe, Swift, Barrie, Baum, Fitzgerald, Conrad
    2554, 1399, 2600, 135, 1184, 1257,       # Russian and French novels
    205, 2009, 3300, 1497, 2680, 1232,       # non-fiction and philosophy
    1952, 2814,                              # short fiction
]
URL = "https://www.gutenberg.org/cache/epub/{0}/pg{0}.txt"
HEADERS = {"User-Agent": "llm-v3-reference-downloader"}


def fetch(book_id: int) -> str:
    req = urllib.request.Request(URL.format(book_id), headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8-sig", errors="replace")


def header_field(text: str, field: str) -> str:
    m = re.search(rf"^{field}:\s*(.+)$", text[:5000], re.M)
    return m.group(1).strip() if m else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only fetch the first N books")
    args = ap.parse_args()

    RAW_DOCS.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW_DOCS / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for book_id in BOOK_IDS[: args.limit]:
        path = RAW_DOCS / f"pg{book_id}.txt"
        if path.exists() and str(book_id) in manifest:
            continue
        try:
            text = fetch(book_id) if not path.exists() else path.read_text(encoding="utf-8")
        except Exception as e:  # network errors, 404s
            print(f"skip {book_id}: {e}")
            continue
        path.write_text(text, encoding="utf-8")
        manifest[str(book_id)] = {
            "title": header_field(text, "Title"),
            "author": header_field(text, "Author"),
            "file": path.name,
        }
        manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
        print(f"ok   {book_id}: {manifest[str(book_id)]['title']} ({len(text) / 1e6:.1f} MB)")
        time.sleep(1)  # be polite to the server


if __name__ == "__main__":
    main()
