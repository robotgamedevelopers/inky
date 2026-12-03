#!/usr/bin/env python3
"""Per-position NLL of the real next token, by distance band, and collapses between engines.

usage: nllbands.py LABEL=FILE [LABEL=FILE ...]     (FILE: "pos nll" lines from ref_dump --nll or INK_REFDUMP_NLL)

Bands are by position (how much context precedes the token). A collapse from A to B is a position where A gives the
real token NLL < 0.1 and B gives it NLL > 1: a confident, correct prediction that B loses.
"""
import sys

runs = []
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    d = {}
    for line in open(path):
        p, v = line.split()
        d[int(p)] = float(v)
    runs.append((label, d))
common = sorted(set.intersection(*(set(d) for _, d in runs)))
edges = [0, 1024, 2048, 4096, 8192, 16384, 1 << 30]
print(f"{len(common)} positions in common")
head = "band".ljust(14) + "".join(l.rjust(12) for l, _ in runs)
print(head)
for lo, hi in zip(edges, edges[1:]):
    ps = [p for p in common if lo <= p < hi]
    if not ps:
        continue
    print(f"[{lo},{min(hi, common[-1] + 1)})".ljust(14) + "".join(f"{sum(d[p] for p in ps) / len(ps):12.4f}" for _, d in runs) + f"   n={len(ps)}")
print("all".ljust(14) + "".join(f"{sum(d[p] for p in common) / len(common):12.4f}" for _, d in runs))
print("collapses per 1000 positions (row: from, column: to)")
print("".ljust(14) + "".join(l.rjust(12) for l, _ in runs))
for la, da in runs:
    cells = []
    for lb, db in runs:
        n = sum(1 for p in common if da[p] < 0.1 and db[p] > 1.0)
        cells.append(f"{1000 * n / len(common):12.2f}" if la != lb else "-".rjust(12))
    print(la.ljust(14) + "".join(cells))
