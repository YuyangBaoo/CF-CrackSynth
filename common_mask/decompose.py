"""Historical factorial diagnostic. 'Include' refers to the point-readout pathway."""
from pathlib import Path
import argparse
import json
import numpy as np
from compare import HISTORICAL, lots, point, limits, interpolate, weights


def read(path,k):
    with np.load(path/f"{k}_factor.npz") as a:
        hist = a["hist"]
        lot = a["lot"]
        posneg = lots(lot,a["posneg"])
        w, _ = weights(k,posneg,5000)
        p,b = (w@posneg).T
        n = w@np.bincount(lot)
        q = lots(lot,a["sizes"])
        result = {}
        for arm,key in enumerate(a["arms"]):
            parts = q[:,:,arm]
            marks = parts.sum(-2).mean(1)
            _,false,tp,fp = (w@marks).T
            tallies = hist[:,:,arm]
            assert np.array_equal(parts[:,:,:,2:].sum(2),tallies[:,:,:,:32768].sum(3))
            r1 = np.mean([interpolate(tallies[:,s],w,{"r1":100})["r1"] for s in range(3)],0)
            result[str(key)] = dict(r1=r1, recall=100*tp/p, fpr=100*fp/b,
                                    false=false/n,large=w@parts[...,3:,1].sum(-1).mean(1)/n)
        return result


def diff(r,op,base):
    return {m:r[op][m]-r[base][m] for m in r[op]}


def report(values):
    all_values = dict(values)
    for family in ("one","eight"):
        all_values[family+"_effect_of_group"] = diff(values, family+"_include",family+"_exclude")
    for group in ("include","exclude"):
        all_values[group+"_effect_of_context"] = diff(values,"one_"+group,"eight_"+group)
    all_values["interaction"] = diff(all_values,"one_effect_of_group","eight_effect_of_group")
    all_values["joint_change"] = diff(values,"one_include","eight_exclude")
    return {k:{metric:limits(num) for metric,num in a.items()} for k,a in all_values.items()}


def run(args):
    panels = {k:read(args.path,k) for k in args.panels}
    v = next(iter(panels.values()))
    pooled = {k:{metric:np.mean([pan[k][metric] for pan in panels.values()],0) for metric in nums}
              for k,nums in v.items()}
    out = {k:report(r) for k,r in panels.items()}
    out["mean"] = report(pooled)
    for k,r in out["mean"].items():
        print(k,*(round(x[0],4) for x in r.values()))
    args.output.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--panels",nargs="+",default=HISTORICAL)
    run(parser.parse_args())
