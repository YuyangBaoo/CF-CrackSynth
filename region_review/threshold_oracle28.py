"""Post-score sensitivity. At R's observed pixel budget, could decoder thresholds recover as much?
No fit, threshold, sample, endpoint or decision in the original study is changed.
Python 3.12+ and NumPy 2.x. Does not read scores from another survey for a decision.
"""
import argparse
import json
from pathlib import Path
from fractions import Fraction
import numpy as np


def upper(x, y):
    # Integer upper concave hull of possibly repeated threshold endpoints.
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    last = np.r_[np.diff(x) != 0, True]
    x, y = x[last], y[last]
    a, b = [], []
    for u, v in zip(x.tolist(), y.tolist()):
        while len(a) >= 2 and (b[-1] - b[-2]) * (u - a[-1]) <= (v - b[-1]) * (a[-1] - a[-2]):
            a.pop()
            b.pop()
        a.append(u)
        b.append(v)
    assert a[0] == 0 and all(lo <= hi for lo, hi in zip(b, b[1:]))
    assert np.all(np.interp(x, a, b) + 1.e-6 >= y)
    return np.array(a), np.array(b)


def make(hist):
    # Stored order is high score to low. An empty prediction is allowed.
    y, x = np.cumsum(hist, axis=1, dtype=np.int64)
    last = np.r_[np.diff(x) != 0, True]
    return upper(np.r_[0, x[last]], np.r_[0, y[last]])


def union(items):
    return upper(*[np.concatenate(z) for z in zip(*items)])


def at(curve, cap):
    x, y = curve
    assert x[0] == 0 and 0 <= cap <= x[-1]
    return float(np.interp(cap, x, y))


def allocate(curves, cap):
    # Each lot's concave returns are non-increasing, so take all the lots'
    # marginal segments together, highest slope first. Exact rational ordering.
    base = sum(int(y[0]) for x, y in curves)
    pieces = [(Fraction(int(h), int(w)), int(w)) for x, y in curves
              for w, h in zip(np.diff(x), np.diff(y))]
    total = Fraction(base)
    for slope, width in sorted(pieces, reverse=True):
        if cap <= 0:
            break
        n = min(width, cap)
        total += n * slope
        cap -= n
    assert cap == 0
    return float(total)


def brute(xs, ys, cap):
    candidates = [y for x, y in zip(xs, ys) if x == cap]
    for x, y in zip(xs, ys):
        for u, v in zip(xs, ys):
            if x < cap < u:
                candidates.append(y + (v-y)*(cap-x)/(u-x))
    return max(candidates)


def selftest():
    rng = np.random.default_rng(87409)
    for _ in range(80):
        blocks = []
        for _ in range(2):
            h = rng.integers(0, 6, (2, 5))
            x, y = np.r_[0, h[1].cumsum()], np.r_[0, h[0].cumsum()]
            hull = make(h)
            for k in range(1+int(x[-1])):
                assert abs(at(hull, k) - brute(x.tolist(), y.tolist(), k)) < 1.e-7
            blocks.append((hull, (x, y)))
        xx, yy = [np.add.outer(a,b).ravel().tolist() for a,b in zip(blocks[0][1], blocks[1][1])]
        for k in [0, max(xx)//3, max(xx)//2, max(xx)]:
            assert abs(allocate([p[0] for p in blocks], k) - brute(xx, yy, k)) < 1.e-7
    print("verified against enumeration of 80 pairs of small lots", flush=True)


def solve(counts, hist):
    # counts is [lot, (R TP, R FP)] under frozen operating decisions.
    budget = int(counts[:,1].sum())
    total = hist.sum(0, dtype=np.int64)
    positives, negatives = total[0].sum(axis=1).tolist()
    assert positives and negatives
    props = {"locked_R": float(counts[:,0].sum()), "FPR": 100.0*budget/negatives}
    packs = []
    for group in [total, *hist]:
        allc = [make(group[j]) for j in (0,1,2,3,7)]
        # The oracle for any4 can randomize between cutoffs of different fields.
        packs.append((allc[0], allc[1], union(allc[:4]), allc[-1]))
    for key, group in zip(("D","S","any4","R"), zip(*packs)):
        global_one = at(group[0], budget)
        exact = sum(at(c, int(q)) for c,q in zip(group[1:], counts[:,1]))
        free = allocate(group[1:], budget)
        assert free + 1.e-5 >= max(global_one, exact)
        for constraint, v in zip(("one","matched","free"),(global_one,exact,free)):
            props[constraint+"_"+key] = v
    for k in props:
        if k != "FPR":
            props[k] *= 100.0 / positives
    for constraint in ("one","matched","free"):
        for method in ("D","S","any4"):
            v = props[constraint+"_"+method]
            props["locked_minus_"+constraint+"_"+method] = props["locked_R"] - v
            props["symmetric_"+constraint+"_"+method] = props[constraint+"_R"] - v
    return props


def run(root, name, formal):
    out = []
    for draw in range(3):
        with np.load(root/"data"/(name+str(draw)+".npz")) as f:
            assert tuple(f["names"]) == ("decoder","self","low_decoder","high_decoder","update",
                                         "low_update","high_update","review")
            loc = f["lot"]
            assert np.array_equal(np.unique(loc), np.arange(loc.max()+1))
            hs = f["hist"]
            g = f["sizes"][:,:,7,0,:,2:].sum(-2, dtype=np.int64)
            lots = np.asarray([g[loc == i].sum(0) for i in range(hs.shape[0])])
            assert np.array_equal(lots.sum(0), g.sum(0))
            for fit in range(3):
                q = solve(lots[:,fit], hs[:,fit])
                out.append(dict(draw=draw, fit=fit, points=q))
        print(name, draw, "done", flush=True)
    for k, label in [("locked_R","recall"), ("FPR","fpr")]:
        assert abs(np.mean([r["points"][k] for r in out])-formal["values"]["review"][label]) < 1.e-8
    return out


def summary(rows):
    def agg(v):
        return dict(mean=float(np.mean(v)), min=float(min(v)), max=float(max(v)),
                    positive=int(np.sum(np.asarray(v)>0)), total=len(v))
    return {k: agg([t["points"][k] for t in rows]) for k in rows[0]["points"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("expected", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    selftest()
    form = json.loads(args.expected.read_bytes())["basic"]
    runs = {k:run(args.data, k, form[k]) for k in ("seg","liu","laser")}
    groups = {k: summary(u) for k,u in runs.items()}
    groups["photos"] = summary(runs["seg"] + runs["liu"])
    args.output.write_text(json.dumps(dict(rows=runs, summary=groups), indent=1, allow_nan=False)+"\n",encoding="utf8")
    for k, q in groups["photos"].items():
        print(k, round(q["mean"],6), round(q["min"],6), q["positive"])


if __name__ == "__main__":
    main()
