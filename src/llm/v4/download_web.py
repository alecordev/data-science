"""Stream web text from Hugging Face into src/llm/data/web/ (shared by v2, v3 and v4, git-ignored).

  python download_web.py                          # ~1.5 GB FineWeb-Edu + ~0.5 GB Wikipedia
  python download_web.py --fineweb-mb 100 --wiki-mb 50   # a smaller sample
  python download_web.py --only wikipedia

Sources (streamed, so nothing larger than the budget is downloaded):
  fineweb_edu  HuggingFaceFW/fineweb-edu, config sample-10BT (web pages rated educational)
  wikipedia    wikimedia/wikipedia, config 20231101.en (English Wikipedia, plain text)
Both are shuffled with a fixed seed, so the same budget gives the same documents again.
Roughly 4 characters per token: 2 GB is about 500M tokens. Each source is skipped if its
manifest entry already covers the requested budget; use --force to download it again.
Check the datasets' licences before using the models for anything beyond learning.
"""
import argparse
import json
import shutil
import time

from datasets import load_dataset

from config import WEB_DIR, SEED

SOURCES = {
    "fineweb_edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", min_chars=500),
    "wikipedia": dict(path="wikimedia/wikipedia", name="20231101.en", min_chars=1500),
}
SHARD_BYTES = 50_000_000


def row_to_doc(source: str, row: dict) -> dict:
    if source == "wikipedia":
        return {"id": row["id"], "text": f"{row['title']}\n\n{row['text']}"}
    return {"id": row["id"], "text": row["text"]}


def download(source: str, budget_bytes: int) -> dict:
    spec = SOURCES[source]
    out = WEB_DIR / source
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ds = load_dataset(spec["path"], spec["name"], split="train", streaming=True)
    ds = ds.shuffle(seed=SEED, buffer_size=10_000)
    total, docs, shard, shard_bytes, f, t0 = 0, 0, 0, 0, None, time.time()
    for row in ds:
        doc = row_to_doc(source, row)
        if len(doc["text"]) < spec["min_chars"]:
            continue
        if f is None or shard_bytes >= SHARD_BYTES:
            if f:
                f.close()
            f = open(out / f"shard-{shard:04d}.jsonl", "w", encoding="utf-8")
            shard, shard_bytes = shard + 1, 0
        line = json.dumps(doc, ensure_ascii=False) + "\n"
        f.write(line)
        n = len(line.encode("utf-8"))
        shard_bytes, total, docs = shard_bytes + n, total + len(doc["text"]), docs + 1
        if docs % 5000 == 0:
            print(f"  {source}: {docs:,} docs, {total / 1e6:,.0f} MB text", flush=True)
        if total >= budget_bytes:
            break
    if f:
        f.close()
    print(f"{source}: {docs:,} docs, {total / 1e6:,.0f} MB text in {time.time() - t0:,.0f}s -> {out}")
    return {"dataset": spec["path"], "config": spec["name"], "shuffle_seed": SEED, "docs": docs,
            "chars": total, "budget_chars": budget_bytes, "min_chars": spec["min_chars"],
            "downloaded": time.strftime("%Y-%m-%d")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fineweb-mb", type=int, default=1500, help="characters of text to keep, in millions")
    ap.add_argument("--wiki-mb", type=int, default=500)
    ap.add_argument("--only", choices=list(SOURCES))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    budgets = {"fineweb_edu": a.fineweb_mb, "wikipedia": a.wiki_mb}
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    path = WEB_DIR / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    for source, mb in budgets.items():
        if a.only and source != a.only or mb <= 0:
            continue
        have = manifest.get(source)
        if have and not a.force and have["budget_chars"] >= mb * 1_000_000 and (WEB_DIR / source).exists():
            print(f"{source}: already downloaded ({have['chars'] / 1e6:,.0f} MB), skipping (--force to redo)")
            continue
        manifest[source] = download(source, mb * 1_000_000)
        path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
