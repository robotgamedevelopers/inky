# summ.py REF CAND FIX...: per fixture, mean NLL (ref, cand) of the real next token over every NLL row, top-1
# agreement over every row (from .top), and collapses (ref NLL < 0.1, cand NLL > 1) per 1000 rows.
import sys
ref, cand = sys.argv[1], sys.argv[2]
def load(p):
    d = {}
    for l in open(p):
        a, b = l.split(); d[int(a)] = float(b)
    return d
print("%-12s %6s %8s %8s %8s %9s %10s %10s" % ("fixture", "rows", "nll_ref", "nll_cand", "dNLL", "top1_all", "coll_r>c", "coll_c>r"))
for f in sys.argv[3:]:
    nr, nc = load("out/%s.%s.nll" % (f, ref)), load("out/%s.%s.nll" % (f, cand))
    tr, tc = load("out/%s.%s.top" % (f, ref)), load("out/%s.%s.top" % (f, cand))
    ps = sorted(set(nr) & set(nc))
    a = sum(nr[p] for p in ps) / len(ps); b = sum(nc[p] for p in ps) / len(ps)
    agree = sum(tr[p] == tc[p] for p in ps)
    c1 = sum(1 for p in ps if nr[p] < 0.1 and nc[p] > 1.0)
    c2 = sum(1 for p in ps if nc[p] < 0.1 and nr[p] > 1.0)
    print("%-12s %6d %8.4f %8.4f %+8.4f %8.2f%% %10.2f %10.2f" % (f, len(ps), a, b, b - a, 100.0 * agree / len(ps), 1000.0 * c1 / len(ps), 1000.0 * c2 / len(ps)))
