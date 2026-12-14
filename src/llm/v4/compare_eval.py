"""Compare two eval_chat.py result files prompt by prompt.

  python compare_eval.py eval_results/v3.json eval_results/v4.json
  python compare_eval.py eval_results/v3.json eval_results/v4.json --replies    # also print both replies for each change

Prints the pass rate per category for each model, then counts the prompts where only one model passed, with a sign test
(is the difference larger than chance?), and lists those prompts. Needs only the standard library.
"""
import argparse
import json
from collections import defaultdict
from math import comb


def load(path):
    data = json.loads(open(path, encoding="utf-8").read())
    return data, {r["id"]: r for r in data["results"]}


def sign_test(a_only: int, b_only: int) -> float:
    """Two-sided exact p-value that a_only and b_only come from a fair coin (ties are ignored)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(a_only, b_only) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="result file of the baseline, for example eval_results/v3.json")
    ap.add_argument("b", help="result file of the new model, for example eval_results/v4.json")
    ap.add_argument("--replies", action="store_true", help="print both replies for every prompt that changed")
    args = ap.parse_args()
    (da, ra), (db, rb) = load(args.a), load(args.b)
    ids = [i for i in ra if i in rb]
    if len(ids) != len(ra) or len(ids) != len(rb):
        print(f"warning: only {len(ids)} prompts are in both files ({len(ra)} and {len(rb)}); comparing those")
    print(f"A = {args.a}  ({da['params']:,} parameters)\nB = {args.b}  ({db['params']:,} parameters)\n")

    rows = defaultdict(lambda: [0, 0, 0])   # passes in A, passes in B, total
    for i in ids:
        x, y = ra[i], rb[i]
        for key in (x["category"], "ALL", "ALL seen" if x["seen_in_training"] else "ALL unseen"):
            rows[key][0] += x["pass"]
            rows[key][1] += y["pass"]
            rows[key][2] += 1
    print(f"{'':14s} {'A':>9s} {'B':>9s} {'B - A':>7s}")
    for key in sorted(rows, key=lambda k: (k.startswith("ALL"), k)):
        a, b, n = rows[key]
        print(f"{key:14s} {a:3d}/{n:<3d} {100 * a / n:3.0f}% {b:3d}/{n:<3d} {100 * b / n:3.0f}% {b - a:+4d}")

    only_a = [i for i in ids if ra[i]["pass"] and not rb[i]["pass"]]
    only_b = [i for i in ids if rb[i]["pass"] and not ra[i]["pass"]]
    p = sign_test(len(only_a), len(only_b))
    print(f"\nonly A passes: {len(only_a)}   only B passes: {len(only_b)}   same result: {len(ids) - len(only_a) - len(only_b)}")
    print(f"sign test p = {p:.3f}  ({'unlikely to be chance' if p < 0.05 else 'could easily be chance'}; "
          f"this assumes the prompts are independent, and one greedy run each)")
    for title, group, first, second in (("Only B passes", only_b, rb, ra), ("Only A passes", only_a, ra, rb)):
        print(f"\n{title}:")
        for i in group:
            print(f"  [{i}] {(ra[i].get('prompt') or ra[i].get('question') or ra[i]['turns'][-1])[:90]}")
            if args.replies:
                print(f"      passing : {first[i]['reply'][:200]!r}\n      failing : {second[i]['reply'][:200]!r}  ({second[i]['reason']})")


if __name__ == "__main__":
    main()
