"""Independent count certificate for the pooled budget results of threshold_oracle28.py.
Uses no hull or sorting code. Each linear maximization scans raw nonempty thresholds.
"""
import argparse
import json
from pathlib import Path
from fractions import Fraction
import numpy as np


def actions(block, idx):
    # Keep the empty action and every threshold at which the hit count rises.
    # A threshold adding only false pixels cannot raise hits minus a nonnegative price.
    a = block[list(idx)]
    cum = np.cumsum(a, axis=-1, dtype=np.int64)
    positive = a[:,0] > 0
    return np.r_[0, cum[:,1][positive]], np.r_[0, cum[:,0][positive]]


def dual(blocks, cap, p, n):
    # The two policies below are feasible without using any labels.
    lo, hi = (0,0), (n,p)
    assert 0 <= cap <= n and 2*n*p < np.iinfo(np.int64).max
    for it in range(1, 257):
        num, den = hi[1]-lo[1], hi[0]-lo[0]
        assert num >= 0 and den > 0
        x = y = 0
        for fp, tp in blocks:
            i = int(np.argmax(den*tp - num*fp))
            x += int(fp[i])
            y += int(tp[i])
        # Every lot's attainable pair obeys den*TP - num*FP <= its maximum.
        # The archive bound is attained by mixing the two bracket policies.
        gap = den*(y-lo[1]) - num*(x-lo[0])
        assert gap >= 0
        if gap == 0 or x == cap:
            bound = Fraction(den*y+num*(cap-x), den)
            if x == cap:
                lo = hi = (x,y)
            else:
                frac = Fraction(cap-lo[0], hi[0]-lo[0])
                assert 0 <= frac <= 1
                assert (1-frac)*lo[1] + frac*hi[1] == bound
            return {"slope":[num,den], "lo":lo, "hi":hi, "budget":cap, "hits":float(bound),
                    "recall":float(100*bound/p), "iterations":it}
        if x > cap:
            hi = x,y
        else:
            lo = x,y
    raise ArithmeticError("no certificate")


def run(root, earlier):
    certificates = {}
    for name in ("seg","liu","laser"):
        rows = []
        for draw in range(3):
            with np.load(root/"data"/(name+str(draw)+".npz")) as a:
                h = a["hist"]
                p,n = map(int,a["posneg"].sum(axis=0))
                budgets = a["sizes"][:,:,7,0,:,3].sum(axis=(0,2))
            for fit in range(3):
                row = {"fit":fit, "draw":draw}
                predicted = earlier["rows"][name][3*draw+fit]
                assert predicted["fit"]==fit and predicted["draw"]==draw
                for key, axes in [("any4", (0,1,2,3)), ("R", (7,))]:
                    block = [actions(g[fit],axes) for g in h]
                    z = dual(block, int(budgets[fit]), p, n)
                    assert abs(z["recall"]-predicted["points"]["free_"+key]) < 1.e-9
                    row[key] = z
                rows.append(row)
            print(name, draw, "both bounds certified", flush=True)
        certificates[name] = rows
    return certificates


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    d = run(args.data, json.loads(args.results.read_bytes()))
    args.output.write_text(json.dumps(d,indent=1,allow_nan=False)+"\n",encoding="utf8")
    print("All 54 bounds certified")
