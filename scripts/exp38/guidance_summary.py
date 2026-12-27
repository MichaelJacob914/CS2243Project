"""exp38 Q5: paired summary of robocasa_guidance.py episodes.csv files (login-node safe: stdlib only).
Per condition vs the paired base (same scenes, same x_T): success, lifted, action change, scenes better / worse than base,
two-sided sign-test p over the discordant scenes, mean steps of successful episodes, chunks before the lift.
    python3 scripts/exp38/guidance_summary.py <episodes.csv> [<base episodes.csv>]"""
import csv
import sys
from collections import defaultdict


def comb(n, k):
    r = 1
    for j in range(k):
        r = r * (n - j) // (j + 1)
    return r


def main(path, base_path=None):
    d = defaultdict(dict)
    for p in [path] + ([base_path] if base_path else []):
        for r in csv.DictReader(open(p)):
            d[r["condition"]].setdefault(int(r["scene"]), r)
    b = d["base"]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    print("condition    n  success lifted   disp  better worse  sign-p  steps|succ  chunks")
    for c, rows in d.items():
        s = sorted(set(b) & set(rows))
        succ = [int(rows[i]["success"]) for i in s]
        up = sum(int(rows[i]["success"]) > int(b[i]["success"]) for i in s)
        dn = sum(int(rows[i]["success"]) < int(b[i]["success"]) for i in s)
        n, k = up + dn, min(up, dn)
        p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0
        print(f"{c:11s} {len(s):2d}  {mean(succ):.3f}  {mean([int(rows[i]['lifted']) for i in s]):.3f}  "
              f"{mean([float(rows[i]['disp']) for i in s]):.4f}  {up:5d} {dn:5d}  {p:.4f}  "
              f"{mean([int(rows[i]['steps']) for i in s if rows[i]['success'] == '1']):9.0f}  "
              f"{mean([float(rows[i]['active_chunks']) for i in s]):6.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
